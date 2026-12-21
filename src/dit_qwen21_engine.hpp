#pragma once
// dit_qwen21_engine.hpp — BLACKADDER v2.1 Native Zero-ROCm Vulkan 1.2 Qwen-Image-2.1 Engine
// Ground-truth verified against stable-diffusion.cpp:
//   - src/model/diffusion/qwen_image_2_1.hpp (32L single-stream DiT, shared modulation.1, segment-causal attn)
//   - src/conditioning/conditioner.hpp:2555-2615 (Qwen3-VL-8B prompt template, out_layers={36}, drop system prefix)
//   - src/runtime/denoiser.hpp:725-786,1299-1354,1765-1780 (FluxScheduler, DiscreteFlowDenoiser, Euler step)
//   - src/model/vae/wan_vae.hpp:1072-1090,1366-1401 (64-ch 16x Wan2.2 VAE)
// Uses 29.57 TF DP4A gemm_s4_idp (Q4_K) / gemm_s8_idp (Q6_K/Q8_0) + Wave32 Flash qwen21_dit_ops.comp
// + FP16 KV Prefix Cache (50% less VRAM than sd.cpp FP32) + DoRA/LoRA FP32 JIT fusion (0% runtime overhead).
#include "lora_jit.hpp"
#include "vae_flux_2d.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if __has_include("vae_qwen21.hpp")
#include "vae_qwen21.hpp"
#define BLACKADDER_HAS_QWEN21_VAE 1
#else
#define BLACKADDER_HAS_QWEN21_VAE 0
#endif

namespace orochi {

// --- Ground-truth Qwen-Image-2.1 math helpers (shared verbatim with tests/test_qwen21_dit.cpp) ---

static inline const char* qwen21_system_prefix() {
    return "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
}

// Exact conditioner.hpp:2560-2615 (note empty text becomes single space " ")
static inline std::string qwen21_prompt_wrap(const std::string& prompt) {
    return std::string(qwen21_system_prefix()) +
           "<|im_start|>user\n" +
           (prompt.empty() ? " " : prompt) +
           "<|im_end|>\n<|im_start|>assistant\n";
}

// Exact FluxScheduler::compute_mu() (denoiser.hpp:754-760)
static inline float qwen21_flux_mu(int image_seq_len, float base_shift = 0.5f, float max_shift = 1.15f) {
    constexpr float base_anchor = 256.0f;
    constexpr float max_anchor  = 4096.0f;
    float m = (max_shift - base_shift) / (max_anchor - base_anchor);
    float b = base_shift - m * base_anchor;
    return (float)image_seq_len * m + b;
}

static inline float qwen21_flux_time_shift(float mu, float t) {
    float em = std::exp(mu);
    return em / (em + (1.0f / t - 1.0f));
}

// Exact FluxScheduler::get_sigmas() (denoiser.hpp:762-785)
// shift_override > 0 overrides mu directly; <= 0 uses exact resolution-dependent FluxScheduler mu.
static inline std::vector<float> qwen21_build_sigmas(int steps, int image_seq_len,
                                                     float base_shift = 0.5f, float max_shift = 1.15f,
                                                     float mu_override = -1.0f) {
    std::vector<float> sigmas;
    if (steps <= 0) {
        sigmas.push_back(1.0f);
        return sigmas;
    }
    sigmas.reserve((size_t)steps + 1u);
    float mu = (mu_override > 0.0f) ? mu_override : qwen21_flux_mu(image_seq_len, base_shift, max_shift);
    for (int i = 0; i <= steps; ++i) {
        float t = 1.0f - (float)i / (float)steps;
        if (t <= 0.0f) sigmas.push_back(0.0f);
        else           sigmas.push_back(qwen21_flux_time_shift(mu, t));
    }
    sigmas[(size_t)steps] = 0.0f;
    return sigmas;
}

// Exact DiscreteFlowDenoiser::sigma_to_t() (denoiser.hpp:1325-1327): t_input = sigma * 1000.0f
static inline float qwen21_sigma_to_t(float sigma) {
    return sigma * 1000.0f;
}

// Exact ggml_timestep_embedding (cos first, sin second, max_period=10000)
static inline void qwen21_timestep_embed(float t_input, int dim, float* out, int max_period = 10000) {
    int half = dim / 2;
    float log_mp = std::log((float)max_period);
    for (int j = 0; j < half; ++j) {
        float freq = std::exp(-log_mp * (float)j / (float)half);
        float arg = t_input * freq;
        out[j]        = std::cos(arg);
        out[j + half] = std::sin(arg);
    }
    if ((dim & 1) != 0) out[2 * half] = 0.0f;
}

static inline float qwen21_silu(float x) {
    return x / (1.0f + std::exp(-std::max(-80.0f, std::min(80.0f, x))));
}

// Exact ggml GELU (tanh approximation matching PyTorch GELU(approximate="tanh"))
static inline float qwen21_gelu(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float c = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(c));
}

// Exact QwenImage21ZeroCenterRMSNorm (qwen_image_2_1.hpp:136-148): rms_norm(x, eps) * (1 + w)
static inline void qwen21_zero_center_rmsnorm(const float* x, const float* w, float* out, int dim, float eps = 1e-6f) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
}

// Exact LayerNorm (no affine, eps=1e-6)
static inline void qwen21_layernorm_no_affine(const float* x, float* out, int dim, float eps = 1e-6f) {
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) sum += (double)x[i];
    float mean = (float)(sum / (double)dim);
    double var = 0.0;
    for (int i = 0; i < dim; ++i) {
        double d = (double)x[i] - (double)mean;
        var += d * d;
    }
    float inv = 1.0f / std::sqrt((float)(var / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) out[i] = (x[i] - mean) * inv;
}

// Exact QwenImage21Model shared modulation.1 slicing (qwen_image_2_1.hpp:242-254,300-306)
// mod_2x4H laid out as [row 0: target (t=sigma*1000), row 1: prefix (t=0)], each row = [attn_sc, attn_gate, mlp_sc, mlp_gate]
static inline const float* qwen21_mod_slice(const float* mod_2x4H, int row, int slot, int H) {
    return mod_2x4H + ((size_t)row * 4u + (size_t)slot) * (size_t)H;
}

// Exact modulate apply for unit tests & CPU reference
static inline void qwen21_modulate_ref(const float* x, const float* mod_2x4H, int slot, int T, int prefix_len, int H, bool is_gate, float* out) {
    for (int t = 0; t < T; ++t) {
        int row = (t < prefix_len) ? 1 : 0;
        const float* p = qwen21_mod_slice(mod_2x4H, row, slot, H);
        const float* xr = x + (size_t)t * (size_t)H;
        float* yr = out + (size_t)t * (size_t)H;
        for (int i = 0; i < H; ++i) {
            float m = is_gate ? std::tanh(p[i]) : (1.0f + p[i]);
            yr[i] = xr[i] * m;
        }
    }
}

// Exact ClassifierFreeGuidance + DiscreteFlow Euler step
static inline void qwen21_cfg_combine(const float* v_cond, const float* v_uncond, float cfg, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = v_uncond[i] + cfg * (v_cond[i] - v_uncond[i]);
}

// IEEE-754 float32 <-> float16 round-to-nearest-even with [-65000, 65000] clamp (matches qwen21_dit_ops.comp)
static inline uint16_t qwen21_pack_f16(float f) {
    if (f > 65000.0f) f = 65000.0f;
    if (f < -65000.0f) f = -65000.0f;
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_lsb = 1u << (shift - 1u);
        uint32_t rounded = (mant + half_lsb - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t h_mant = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (h_mant & 0x00800000u) {
        h_mant = 0;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (h_mant >> 13));
}

static inline float qwen21_unpack_f16(uint16_t h) {
    return lora::detail::fp16_bits_to_f32(h);
}

// Exact 1x1 patchify: NCHW [C, H, W] -> token-major [H*W, C] (qwen_image_2_1.hpp:310)
static inline void qwen21_patchify_1x1(const float* nchw, int C, int H, int W, std::vector<float>& out_tok) {
    int HW = H * W;
    out_tok.resize((size_t)HW * (size_t)C);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int t = y * W + x;
            float* dst = out_tok.data() + (size_t)t * (size_t)C;
            for (int c = 0; c < C; ++c) dst[c] = nchw[(size_t)c * (size_t)HW + (size_t)t];
        }
    }
}

// Exact 1x1 unpatchify: token-major [H*W, C] -> NCHW [C, H, W] (qwen_image_2_1.hpp:342)
static inline void qwen21_unpatchify_1x1(const float* tok, int C, int H, int W, std::vector<float>& out_nchw) {
    int HW = H * W;
    out_nchw.resize((size_t)C * (size_t)HW);
    for (int t = 0; t < HW; ++t) {
        const float* src = tok + (size_t)t * (size_t)C;
        for (int c = 0; c < C; ++c) out_nchw[(size_t)c * (size_t)HW + (size_t)t] = src[c];
    }
}

// Exact QwenImage21Segment & QwenImage21Layout (qwen_image_2_1.hpp:60-122)
struct Qwen21Segment {
    int64_t start = 0;
    int64_t end = 0;
    int64_t context_start = 0;
    int image_index = -1; // -1 = text (causal), 0..n_ref-1 = ref image, n_ref = target image
};

struct Qwen21Layout {
    std::vector<Qwen21Segment> segments;
    std::vector<std::array<float, 3>> positions;
    int64_t prefix_length = 0;

    static Qwen21Layout build(int64_t text_length,
                              const std::vector<int32_t>& image_slots,
                              const std::vector<std::pair<int64_t, int64_t>>& image_shapes) {
        if (image_shapes.empty() || (!image_slots.empty() && (int64_t)image_slots.size() != text_length)) {
            throw std::runtime_error("Qwen Image 2.1: invalid image token layout");
        }
        Qwen21Layout layout;
        int64_t position = 0;
        int next_image = 0;
        auto append_image = [&](int index, int64_t context_start) {
            int64_t height = image_shapes[(size_t)index].first;
            int64_t width  = image_shapes[(size_t)index].second;
            int64_t start  = (int64_t)layout.positions.size();
            layout.segments.push_back({start, start + height * width, context_start, index});
            for (int64_t h = 0; h < height; ++h) {
                for (int64_t w = 0; w < width; ++w) {
                    layout.positions.push_back({(float)position,
                                                (float)(h - (height - height / 2)),
                                                (float)(w - (width - width / 2))});
                }
            }
            position += std::max(height, width);
        };
        for (int64_t i = 0; i < text_length;) {
            int tag = image_slots.empty() ? 0 : image_slots[(size_t)i];
            int64_t begin = i++;
            while (i < text_length && (image_slots.empty() ? 0 : image_slots[(size_t)i]) == tag) ++i;
            if (tag != 0) {
                if (tag != next_image + 1 || next_image + 1 >= (int)image_shapes.size() ||
                    (i - begin) * 4 != image_shapes[(size_t)next_image].first * image_shapes[(size_t)next_image].second) {
                    throw std::runtime_error("Qwen Image 2.1: vision slots and reference latents must have matching sizes");
                }
                append_image(next_image++, begin);
            } else {
                int64_t start = (int64_t)layout.positions.size();
                layout.segments.push_back({start, start + (i - begin), begin, -1});
                for (int64_t j = begin; j < i; ++j, ++position) {
                    float p = (float)position;
                    layout.positions.push_back({p, p, p});
                }
            }
        }
        if (next_image + 1 != (int)image_shapes.size()) {
            throw std::runtime_error("Qwen Image 2.1: missing reference image slots");
        }
        layout.prefix_length = (int64_t)layout.positions.size();
        append_image(next_image, text_length);
        return layout;
    }
};

// Exact 3-axis Qwen-Image-2.1 RoPE table builder (axes_dim={16,56,56}, theta=10000.0f)
// Output: [T, head_dim] laid out as (cos0, sin0, cos1, sin1, ...) per token matching interleaved apply_rope.
static inline void qwen21_build_rope_table(const std::vector<std::array<float, 3>>& positions,
                                           const int axes_dim[3], float theta,
                                           std::vector<float>& out_cs) {
    int head_dim = axes_dim[0] + axes_dim[1] + axes_dim[2];
    size_t T = positions.size();
    out_cs.assign(T * (size_t)head_dim, 0.0f);

    std::vector<float> omega[3];
    for (int a = 0; a < 3; ++a) {
        int hd = axes_dim[a] / 2;
        omega[a].resize((size_t)hd);
        for (int j = 0; j < hd; ++j) {
            float sc = (2.0f * (float)j) / (float)axes_dim[a];
            omega[a][(size_t)j] = 1.0f / std::pow(theta, sc);
        }
    }
    for (size_t t = 0; t < T; ++t) {
        float* dst = out_cs.data() + t * (size_t)head_dim;
        int pair_off = 0;
        for (int a = 0; a < 3; ++a) {
            int hd = axes_dim[a] / 2;
            float p = positions[t][(size_t)a];
            for (int j = 0; j < hd; ++j) {
                float ang = p * omega[a][(size_t)j];
                dst[(pair_off + j) * 2 + 0] = std::cos(ang);
                dst[(pair_off + j) * 2 + 1] = std::sin(ang);
            }
            pair_off += hd;
        }
    }
}

static inline void qwen21_apply_rope_ref(const float* x, const float* cs, float* out, int head_dim = 128) {
    int half = head_dim / 2;
    for (int k = 0; k < half; ++k) {
        float x0 = x[2 * k], x1 = x[2 * k + 1];
        float c = cs[2 * k], s = cs[2 * k + 1];
        out[2 * k]     = x0 * c - x1 * s;
        out[2 * k + 1] = x0 * s + x1 * c;
    }
}

// Pure-C++ PNG encoder (RGB24 when !keep_alpha, RGBA32 color-type=6 when keep_alpha)
static inline std::vector<uint8_t> qwen21_encode_png_rgba(int w, int h, const uint8_t* rgba, bool keep_alpha) {
    if (!rgba || w <= 0 || h <= 0) return {};
    if (!keep_alpha) {
        std::vector<uint8_t> rgb((size_t)w * (size_t)h * 3u);
        size_t px = (size_t)w * (size_t)h;
        for (size_t i = 0; i < px; ++i) {
            rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
            rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
            rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
        }
        return encode_png_rgb24(w, h, rgb.data());
    }
    size_t row_bytes = (size_t)w * 4u;
    size_t raw_sz = (row_bytes + 1u) * (size_t)h;
    std::vector<uint8_t> raw(raw_sz);
    for (int y = 0; y < h; ++y) {
        uint8_t* dst = raw.data() + (size_t)y * (row_bytes + 1u);
        dst[0] = 0;
        std::memcpy(dst + 1u, rgba + (size_t)y * row_bytes, row_bytes);
    }
    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw_sz + (raw_sz / 65535u + 2u) * 5u + 6u);
    zbuf.push_back(0x78);
    zbuf.push_back(0x01);
    size_t off = 0;
    while (off < raw_sz) {
        size_t chunk = std::min<size_t>(65535u, raw_sz - off);
        uint8_t last = (off + chunk == raw_sz) ? 1 : 0;
        uint16_t len = (uint16_t)chunk;
        uint16_t nlen = (uint16_t)~len;
        zbuf.push_back(last);
        zbuf.push_back((uint8_t)(len & 0xFFu));
        zbuf.push_back((uint8_t)((len >> 8) & 0xFFu));
        zbuf.push_back((uint8_t)(nlen & 0xFFu));
        zbuf.push_back((uint8_t)((nlen >> 8) & 0xFFu));
        zbuf.insert(zbuf.end(), raw.begin() + (ptrdiff_t)off, raw.begin() + (ptrdiff_t)(off + chunk));
        off += chunk;
    }
    png_internal::put_be32(zbuf, png_internal::adler32_compute(raw.data(), raw_sz));
    std::vector<uint8_t> png;
    static const uint8_t SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.reserve(8 + 25 + 12 + zbuf.size() + 12);
    png.insert(png.end(), SIG, SIG + 8);
    std::vector<uint8_t> ihdr;
    png_internal::put_be32(ihdr, (uint32_t)w);
    png_internal::put_be32(ihdr, (uint32_t)h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(6); // color type RGBA
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    png_internal::put_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    png_internal::put_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    png_internal::put_chunk(png, "IEND", nullptr, 0);
    return png;
}

static inline void qwen21_resize_rgba_bilinear(const unsigned char* src, int sw, int sh,
                                               int dst_w, int dst_h, std::vector<uint8_t>& out_rgba) {
    out_rgba.resize((size_t)dst_w * (size_t)dst_h * 4u);
    if (sw == dst_w && sh == dst_h) {
        std::memcpy(out_rgba.data(), src, out_rgba.size());
        return;
    }
    for (int y = 0; y < dst_h; ++y) {
        float fy = (((float)y + 0.5f) * (float)sh / (float)dst_h) - 0.5f;
        fy = std::max(0.0f, std::min((float)(sh - 1), fy));
        int y0 = (int)std::floor(fy);
        int y1 = std::min(sh - 1, y0 + 1);
        float wy = fy - (float)y0;
        for (int x = 0; x < dst_w; ++x) {
            float fx = (((float)x + 0.5f) * (float)sw / (float)dst_w) - 0.5f;
            fx = std::max(0.0f, std::min((float)(sw - 1), fx));
            int x0 = (int)std::floor(fx);
            int x1 = std::min(sw - 1, x0 + 1);
            float wx = fx - (float)x0;
            for (int c = 0; c < 4; ++c) {
                float v00 = (float)src[((size_t)y0 * (size_t)sw + (size_t)x0) * 4u + (size_t)c];
                float v01 = (float)src[((size_t)y0 * (size_t)sw + (size_t)x1) * 4u + (size_t)c];
                float v10 = (float)src[((size_t)y1 * (size_t)sw + (size_t)x0) * 4u + (size_t)c];
                float v11 = (float)src[((size_t)y1 * (size_t)sw + (size_t)x1) * 4u + (size_t)c];
                float v0 = v00 + (v01 - v00) * wx;
                float v1 = v10 + (v11 - v10) * wx;
                float v = v0 + (v1 - v0) * wy;
                out_rgba[((size_t)y * (size_t)dst_w + (size_t)x) * 4u + (size_t)c] =
                    (uint8_t)std::max(0, std::min(255, (int)std::lround(v)));
            }
        }
    }
}

// Decode encoded image bytes in memory (used by HTTP data:image/...;base64,... — never touches filesystem!)
static inline bool qwen21_load_image_rgba_mem(const uint8_t* bytes, size_t len, int dst_w, int dst_h,
                                              std::vector<uint8_t>& out_rgba, std::string& out_err) {
    if (!bytes || len == 0 || len > (64ULL << 20)) {
        out_err = "Invalid reference image buffer size";
        return false;
    }
    int sw = 0, sh = 0, comp = 0;
    unsigned char* src = stbi_load_from_memory(bytes, (int)len, &sw, &sh, &comp, 4);
    if (!src || sw <= 0 || sh <= 0) {
        out_err = "Failed decoding reference image from memory";
        if (src) stbi_image_free(src);
        return false;
    }
    if (dst_w <= 0 || dst_h <= 0) {
        dst_w = std::max(32, ((sw + 16) / 32) * 32);
        dst_h = std::max(32, ((sh + 16) / 32) * 32);
    }
    qwen21_resize_rgba_bilinear(src, sw, sh, dst_w, dst_h, out_rgba);
    stbi_image_free(src);
    return true;
}

// Load PNG/JPG/BMP/etc from CLI path via vendored stb_image.h and bilinearly resize to exact (dst_w, dst_h) RGBA
static inline bool qwen21_load_image_rgba(const std::string& path, int dst_w, int dst_h,
                                          std::vector<uint8_t>& out_rgba, std::string& out_err) {
    int sw = 0, sh = 0, comp = 0;
    unsigned char* src = stbi_load(path.c_str(), &sw, &sh, &comp, 4);
    if (!src || sw <= 0 || sh <= 0) {
        out_err = "Failed loading reference image: " + path;
        if (src) stbi_image_free(src);
        return false;
    }
    if (dst_w <= 0 || dst_h <= 0) {
        dst_w = std::max(32, ((sw + 16) / 32) * 32);
        dst_h = std::max(32, ((sh + 16) / 32) * 32);
    }
    qwen21_resize_rgba_bilinear(src, sw, sh, dst_w, dst_h, out_rgba);
    stbi_image_free(src);
    return true;
}

// Fast (<1 ms) GGUF header auto-detection for Qwen-Image-2.1 vs Z-Image-Turbo
static inline bool is_qwen21_dit_gguf(const std::string& path) {
    if (path.empty() || !gguf::is_gguf_spec(path)) return false;
    gguf::GgufIndex idx;
    if (!gguf::parse_single_gguf_header(path, 0, false, idx)) return false;
    return idx.has_tensor("transformer_blocks.0.img_mlp.gate_layer.weight") ||
           idx.has_tensor("transformer_blocks.0.img_mlp.gate_up.weight");
}

struct Qwen21Config {
    int in_channels = 64;
    int out_channels = 64;
    int hidden_size = 4096;
    int context_dim = 4096;
    int head_dim = 128;
    int num_heads = 32;
    int ffn_hidden = 12288;
    int num_layers = 32;
    bool fused_mlp = false;
    float norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int axes_dim[3] = {16, 56, 56};
    int vae_scale_factor = 16;
};

struct Qwen21Mat {
    S4Matrix m{};
    bool is_s8 = false;
};

struct Qwen21BlockMats {
    Qwen21Mat to_q{}, to_k{}, to_v{}, to_out{};
    Qwen21Mat gate_layer{}, proj{}, mlp_out{};
    uint32_t norm_q_v4 = 0, norm_k_v4 = 0;
};

class QwenImage21Engine {
public:
    Qwen21Config cfg;
    bool loaded = false;
    bool use_idp = false;
    std::string lora_summary;

    // Weight GPU buffers
    VkBuf b_s4{}, b_s8{}, b_f32{};
    Qwen21Mat m_mod{}; // modulation.1 (4096 -> 16384)
    std::vector<Qwen21BlockMats> blocks;

    // Tiny / low-frequency host FP32 weights (100% lossless, fast multi-threaded CPU)
    std::vector<float> h_img_in_w;          // [4096, 64]
    std::vector<float> h_txt_norm_w;        // [4096]
    std::vector<float> h_txt_in1_w;         // [4096, 4096]
    std::vector<float> h_txt_in2_w;         // [4096, 4096]
    std::vector<float> h_t_lin1_w;          // [4096, 256]
    std::vector<float> h_t_lin2_w;          // [4096, 4096]
    std::vector<float> h_norm_out_lin_w;    // [4096, 4096]
    std::vector<float> h_proj_out_w;        // [64, 4096]

    // Activation workspace GPU buffers
    uint32_t cap_T = 0, cap_N_img = 0;
    uint32_t cap_pfx_slots = 0, cap_pfx_len = 0;
    VkBuf b_x{}, b_xn{}, b_q{}, b_k{}, b_v{}, b_gate{}, b_up{}, b_aout{};
    VkBuf b_xq{}, b_xs{}, b_rope{}, b_temb{}, b_mod{}, b_norm_out_sc{};
    VkBuf b_pfx_k{}, b_pfx_v{}; // FP16-packed [slots * num_layers * cap_pfx_len * H]
    VkBuf b_rb_final{};

    // Compute pipelines (strictly distinct bindings for every read/write role)
    VkPipe p_norm{}, p_norm_out{}, p_gate{};
    VkPipe p_rope_q{}, p_rope_k{}, p_attn{}, p_swiglu{};
    VkPipe p_pack_k{}, p_pack_v{};
    VkPipe p_copy_x_aout{}, p_copy_aout_x{};
    VkPipe p_qx_xn{}, p_qx_aout{}, p_qx_gate{};
    VkPipe p_s4_q{}, p_s4_k{}, p_s4_v{}, p_s4_out{}, p_s4_gate{}, p_s4_proj{}, p_s4_mlp_out{}, p_s4_mod{};
    VkPipe p_s8_q{}, p_s8_k{}, p_s8_v{}, p_s8_out{}, p_s8_gate{}, p_s8_proj{}, p_s8_mlp_out{}, p_s8_mod{};

    struct DitPC {
        uint32_t mode, T, H, N, w_off, b_off, a_off, extra;
        float eps, alpha;
    };
    struct GemmPC { uint32_t q, s, x_str, y_str, M, K, B; float sc; };
    struct GemvPC { uint32_t q, s, xo, yo, M, K, add; float sc; };
    struct QuantPC { uint32_t x_str_v4, K, B, mode; };

    void free_prefix_cache(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_attn);
        eng.free_pipe(p_pack_k);
        eng.free_pipe(p_pack_v);
        eng.free_buf(b_pfx_k);
        eng.free_buf(b_pfx_v);
        cap_pfx_slots = 0;
        cap_pfx_len = 0;
    }

    void free_workspace(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_norm); eng.free_pipe(p_norm_out); eng.free_pipe(p_gate);
        eng.free_pipe(p_rope_q); eng.free_pipe(p_rope_k); eng.free_pipe(p_attn); eng.free_pipe(p_swiglu);
        eng.free_pipe(p_pack_k); eng.free_pipe(p_pack_v);
        eng.free_pipe(p_copy_x_aout); eng.free_pipe(p_copy_aout_x);
        eng.free_pipe(p_qx_xn); eng.free_pipe(p_qx_aout); eng.free_pipe(p_qx_gate);
        eng.free_pipe(p_s4_q); eng.free_pipe(p_s4_k); eng.free_pipe(p_s4_v); eng.free_pipe(p_s4_out);
        eng.free_pipe(p_s4_gate); eng.free_pipe(p_s4_proj); eng.free_pipe(p_s4_mlp_out); eng.free_pipe(p_s4_mod);
        eng.free_pipe(p_s8_q); eng.free_pipe(p_s8_k); eng.free_pipe(p_s8_v); eng.free_pipe(p_s8_out);
        eng.free_pipe(p_s8_gate); eng.free_pipe(p_s8_proj); eng.free_pipe(p_s8_mlp_out); eng.free_pipe(p_s8_mod);
        eng.free_buf(b_x); eng.free_buf(b_xn); eng.free_buf(b_q); eng.free_buf(b_k); eng.free_buf(b_v);
        eng.free_buf(b_gate); eng.free_buf(b_up); eng.free_buf(b_aout);
        eng.free_buf(b_xq); eng.free_buf(b_xs); eng.free_buf(b_rope);
        eng.free_buf(b_temb); eng.free_buf(b_mod); eng.free_buf(b_norm_out_sc);
        eng.free_buf(b_pfx_k); eng.free_buf(b_pfx_v);
        eng.free_buf(b_rb_final);
        cap_T = 0; cap_N_img = 0; cap_pfx_slots = 0; cap_pfx_len = 0;
    }

    void free_vulkan(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        free_workspace(eng);
        eng.free_buf(b_s4); eng.free_buf(b_s8); eng.free_buf(b_f32);
        loaded = false;
    }

    static void cpu_linear_f32(const float* x, const float* w, float* y, int N, int M, int K, int threads = 8) {
        auto worker = [&](int t, int nw) {
            int r0 = (t * N) / nw, r1 = ((t + 1) * N) / nw;
            if (N == 1) {
                int m0 = (t * M) / nw, m1 = ((t + 1) * M) / nw;
                for (int m = m0; m < m1; ++m) {
                    const float* wr = w + (size_t)m * (size_t)K;
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc += x[k] * wr[k];
                    y[m] = acc;
                }
                return;
            }
            for (int n = r0; n < r1; ++n) {
                const float* xr = x + (size_t)n * (size_t)K;
                float* yr = y + (size_t)n * (size_t)M;
                for (int m = 0; m < M; ++m) {
                    const float* wr = w + (size_t)m * (size_t)K;
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                    yr[m] = acc;
                }
            }
        };
        int nw = std::max(1, std::min(threads, (N == 1 ? (M >= 512 ? 8 : 1) : (N >= 16 ? 8 : 1))));
        if (nw == 1) { worker(0, 1); return; }
        std::vector<std::thread> ths;
        for (int t = 0; t < nw; ++t) ths.emplace_back(worker, t, nw);
        for (auto& th : ths) th.join();
    }

    bool load(DenseVulkanEngine& eng, const std::string& gguf_path, const std::vector<std::string>& lora_specs, int threads = 8) {
        free_vulkan(eng);
        gguf::GgufIndex idx;
        if (!gguf::parse_single_gguf_header(gguf_path, 0, false, idx)) {
            fprintf(stderr, "[QWEN21 DIT ERR] Failed parsing GGUF header: %s\n", gguf_path.c_str());
            return false;
        }
        idx.files.push_back(gguf_path);

        // Auto-detect dimensions from weights (matches qwen_image_2_1.hpp:19-57)
        if (auto it = idx.tensors.find("img_in.weight"); it != idx.tensors.end()) {
            cfg.in_channels = (int)it->second.dims[0];
            cfg.hidden_size = (int)it->second.dims[1];
        }
        if (auto it = idx.tensors.find("proj_out.weight"); it != idx.tensors.end()) {
            cfg.out_channels = (int)it->second.dims[1];
        }
        if (auto it = idx.tensors.find("txt_in.in_layer.weight"); it != idx.tensors.end()) {
            cfg.context_dim = (int)it->second.dims[0];
        }
        if (auto it = idx.tensors.find("transformer_blocks.0.attn.norm_q.weight"); it != idx.tensors.end()) {
            cfg.head_dim = (int)it->second.dims[0];
        }
        cfg.num_heads = cfg.hidden_size / cfg.head_dim;
        if (auto it = idx.tensors.find("transformer_blocks.0.img_mlp.gate_up.weight"); it != idx.tensors.end()) {
            cfg.ffn_hidden = (int)it->second.dims[1] / 2;
            cfg.fused_mlp = true;
        } else if (auto it2 = idx.tensors.find("transformer_blocks.0.img_mlp.proj.weight"); it2 != idx.tensors.end()) {
            cfg.ffn_hidden = (int)it2->second.dims[1];
            cfg.fused_mlp = false;
        }
        int detected_layers = 0;
        for (const auto& kv : idx.tensors) {
            const std::string pfx = "transformer_blocks.";
            if (kv.first.compare(0, pfx.size(), pfx) == 0) {
                detected_layers = std::max(detected_layers, std::atoi(kv.first.c_str() + pfx.size()) + 1);
            }
        }
        if (detected_layers > 0) cfg.num_layers = detected_layers;

        if (cfg.head_dim != 128 || (cfg.hidden_size % 128) != 0 || (cfg.ffn_hidden % 128) != 0) {
            fprintf(stderr, "[QWEN21 DIT ERR] Unsupported dims: H=%d F=%d D=%d\n",
                    cfg.hidden_size, cfg.ffn_hidden, cfg.head_dim);
            return false;
        }

        lora::LoraSet loras;
        if (!lora_specs.empty()) {
            std::string lerr;
            if (!loras.load_all(lora_specs, lerr)) {
                fprintf(stderr, "[QWEN21 DIT ERR] LoRA load failed: %s\n", lerr.c_str());
                return false;
            }
            lora_summary = loras.summary_string();
        }

        auto find_t = [&](const std::string& n) -> const gguf::GgufTensor* {
            auto it = idx.tensors.find(n);
            return it == idx.tensors.end() ? nullptr : &it->second;
        };
        auto read_f32_tensor = [&](const std::string& n, std::vector<float>& dst) -> bool {
            const auto* gt = find_t(n);
            if (!gt) {
                fprintf(stderr, "[QWEN21 DIT ERR] Missing tensor '%s'\n", n.c_str());
                return false;
            }
            int K = (int)gt->dims[0];
            int M = (gt->ndims >= 2) ? (int)gt->dims[1] : 1;
            size_t rb = gguf::ggml_row_bytes(gt->type, K);
            FILE* f = std::fopen(gguf_path.c_str(), "rb");
            if (!f) { fprintf(stderr, "[QWEN21 DIT ERR] Cannot open %s\n", gguf_path.c_str()); return false; }
            std::vector<uint8_t> raw(rb);
            dst.resize((size_t)M * (size_t)K);
            auto lidxs = loras.find_matches(gt->name, M, K);
            if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            gguf::fseek64(f, gt->abs_offset);
            for (int r = 0; r < M; ++r) {
                if (!gguf::read_exact(f, raw.data(), rb) ||
                    !gguf::dequant_ggml_row(raw.data(), gt->type, K, dst.data() + (size_t)r * (size_t)K)) {
                    std::fclose(f);
                    fprintf(stderr, "[QWEN21 DIT ERR] Dequant failed for '%s'\n", n.c_str());
                    return false;
                }
                if (!lidxs.empty()) loras.apply_row_matches(lidxs, gt->name, r, K, dst.data() + (size_t)r * (size_t)K);
            }
            std::fclose(f);
            return true;
        };

        if (!read_f32_tensor("img_in.weight", h_img_in_w) ||
            !read_f32_tensor("txt_in.text_norm.weight", h_txt_norm_w) ||
            !read_f32_tensor("txt_in.in_layer.weight", h_txt_in1_w) ||
            !read_f32_tensor("txt_in.out_layer.weight", h_txt_in2_w) ||
            !read_f32_tensor("time_text_embed.timestep_embedder.linear_1.weight", h_t_lin1_w) ||
            !read_f32_tensor("time_text_embed.timestep_embedder.linear_2.weight", h_t_lin2_w) ||
            !read_f32_tensor("norm_out.linear.weight", h_norm_out_lin_w) ||
            !read_f32_tensor("proj_out.weight", h_proj_out_w)) {
            return false;
        }

        std::vector<float> host_f32;
        auto push_f32_vec = [&](const std::vector<float>& v) -> uint32_t {
            while ((host_f32.size() & 3u) != 0u) host_f32.push_back(0.0f);
            uint32_t v4 = (uint32_t)(host_f32.size() >> 2u);
            host_f32.insert(host_f32.end(), v.begin(), v.end());
            return v4;
        };

        uint64_t s4_cur = 0, s8_cur = 0;
        auto alloc_mat = [&](int M, int K, bool is_s8) -> Qwen21Mat {
            Qwen21Mat qm;
            qm.is_s8 = is_s8;
            qm.m.M = M; qm.m.K = K;
            if (is_s8) {
                qm.m.fmt = FMT_S8;
                uint64_t qb = s8_q_bytes(M, K);
                uint64_t sb = s8_scale_bytes(M, K);
                qm.m.off_q = s8_cur; s8_cur += qb;
                qm.m.off_s = s8_cur; s8_cur += sb;
            } else {
                qm.m.fmt = FMT_S4;
                uint64_t qb = ((uint64_t)M * (uint64_t)(K / 2) + 15ULL) & ~15ULL;
                uint64_t sb = s4_scale_bytes(M, K);
                qm.m.off_q = s4_cur; s4_cur += qb;
                qm.m.off_s = s4_cur; s4_cur += sb;
            }
            return qm;
        };

        struct PackJob { std::string name; int row_off; Qwen21Mat qm; };
        std::vector<PackJob> jobs;
        auto choose_s8 = [](uint32_t ggml_type) -> bool {
            // Keep Q4_K (12) in native S4 magic; promote Q6_K (14), Q8_0 (8), BF16 (30), F16 (1), F32 (0) to crisp S8
            return ggml_type != 12u;
        };
        auto reg = [&](const std::string& tn, Qwen21Mat& dst) -> bool {
            const auto* gt = find_t(tn);
            if (!gt) {
                fprintf(stderr, "[QWEN21 DIT ERR] Missing tensor '%s'\n", tn.c_str());
                return false;
            }
            int K = (int)gt->dims[0], M = (int)gt->dims[1];
            dst = alloc_mat(M, K, choose_s8(gt->type));
            jobs.push_back({tn, 0, dst});
            return true;
        };

        if (!reg("modulation.1.weight", m_mod)) return false;

        blocks.resize((size_t)cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i) {
            std::string pfx = "transformer_blocks." + std::to_string(i);
            auto& bm = blocks[(size_t)i];
            std::vector<float> nq, nk;
            if (!read_f32_tensor(pfx + ".attn.norm_q.weight", nq) ||
                !read_f32_tensor(pfx + ".attn.norm_k.weight", nk)) {
                return false;
            }
            bm.norm_q_v4 = push_f32_vec(nq);
            bm.norm_k_v4 = push_f32_vec(nk);
            if (!reg(pfx + ".attn.to_q.weight", bm.to_q) ||
                !reg(pfx + ".attn.to_k.weight", bm.to_k) ||
                !reg(pfx + ".attn.to_v.weight", bm.to_v) ||
                !reg(pfx + ".attn.to_out.0.weight", bm.to_out) ||
                !reg(pfx + ".img_mlp.out.weight", bm.mlp_out)) {
                return false;
            }
            if (cfg.fused_mlp) {
                const auto* gu = find_t(pfx + ".img_mlp.gate_up.weight");
                if (!gu) {
                    fprintf(stderr, "[QWEN21 DIT ERR] Missing fused gate_up in block %d\n", i);
                    return false;
                }
                int K = (int)gu->dims[0], halfM = (int)gu->dims[1] / 2;
                bool is_s8 = choose_s8(gu->type);
                bm.gate_layer = alloc_mat(halfM, K, is_s8);
                bm.proj = alloc_mat(halfM, K, is_s8);
                jobs.push_back({gu->name, 0, bm.gate_layer});
                jobs.push_back({gu->name, halfM, bm.proj});
            } else {
                if (!reg(pfx + ".img_mlp.gate_layer.weight", bm.gate_layer) ||
                    !reg(pfx + ".img_mlp.proj.weight", bm.proj)) {
                    return false;
                }
            }
        }

        std::vector<uint8_t> host_s4(std::max<uint64_t>(16, s4_cur), 0);
        std::vector<uint8_t> host_s8(std::max<uint64_t>(16, s8_cur), 0);
        int nt = std::max(1, std::min(threads, 16));
        std::atomic<bool> pack_err{false};
        for (const auto& j : jobs) {
            const auto* gt = find_t(j.name);
            int M = j.qm.m.M, K = j.qm.m.K;
            size_t rb = gguf::ggml_row_bytes(gt->type, K);
            // Map split gate_up LoRA targets cleanly onto gate_layer / proj names
            std::string lora_name = j.name;
            if (cfg.fused_mlp && j.name.size() > 14 &&
                j.name.compare(j.name.size() - 14, 14, "gate_up.weight") == 0) {
                std::string bp = j.name.substr(0, j.name.size() - 14);
                lora_name = bp + (j.row_off == 0 ? "gate_layer.weight" : "proj.weight");
            }
            auto lidxs = loras.find_matches(lora_name, M, K);
            if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            uint8_t* slab = j.qm.is_s8 ? host_s8.data() : host_s4.data();
            int workers = (M >= 64) ? nt : 1;
            auto worker = [&](int t) {
                FILE* f = std::fopen(gguf_path.c_str(), "rb");
                if (!f) { pack_err.store(true); return; }
                std::vector<uint8_t> raw(rb);
                std::vector<float> row_f((size_t)K);
                int r0 = (t * M) / workers, r1 = ((t + 1) * M) / workers;
                gguf::fseek64(f, gt->abs_offset + (uint64_t)(j.row_off + r0) * rb);
                if (j.qm.is_s8) {
                    size_t s_str = s8_row_s16_stride(K);
                    int ng32 = K >> 5;
                    int8_t* qd = (int8_t*)(slab + j.qm.m.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.qm.m.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) ||
                            !gguf::dequant_ggml_row(raw.data(), gt->type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (!lidxs.empty()) loras.apply_row_matches(lidxs, lora_name, r, K, row_f.data());
                        for (int g = 0; g < ng32; ++g)
                            quant32_s8(row_f.data() + (g << 5),
                                       qd + (size_t)r * (size_t)K + (g << 5),
                                       sd + (size_t)r * s_str + g);
                    }
                } else {
                    size_t s_str = s4_row_s16_stride(K);
                    int ng128 = K >> 7;
                    uint32_t* qd = (uint32_t*)(slab + j.qm.m.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.qm.m.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) ||
                            !gguf::dequant_ggml_row(raw.data(), gt->type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (!lidxs.empty()) loras.apply_row_matches(lidxs, lora_name, r, K, row_f.data());
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(row_f.data() + (g << 7),
                                              qd + (size_t)r * (size_t)(K / 8) + (g << 4),
                                              sd + (size_t)r * s_str + g);
                    }
                }
                std::fclose(f);
            };
            if (workers == 1) worker(0);
            else {
                std::vector<std::thread> ths;
                for (int t = 0; t < workers; ++t) ths.emplace_back(worker, t);
                for (auto& th : ths) th.join();
            }
            if (pack_err.load()) {
                fprintf(stderr, "[QWEN21 DIT ERR] Failed packing '%s'\n", j.name.c_str());
                return false;
            }
        }

        auto u_dst = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_s4  = eng.make_weight_buf(host_s4.size(), u_dst);
        b_s8  = eng.make_weight_buf(host_s8.size(), u_dst);
        b_f32 = eng.make_weight_buf(std::max<VkDeviceSize>(16, host_f32.size() * 4ULL), u_dst);
        eng.upload_chunked(b_s4, host_s4.data(), host_s4.size());
        eng.upload_chunked(b_s8, host_s8.data(), host_s8.size());
        eng.upload_chunked(b_f32, host_f32.data(), host_f32.size() * 4ULL);
        use_idp = eng.has_int_dot_4x8_signed;
        loaded = true;
        printf("[QWEN21 DIT] Loaded %dL H=%d F=%d (S4=%.2f GiB, S8=%.2f GiB, F32=%.1f MiB, DP4A=%s%s%s, LoRAFused=%llu)\n",
               cfg.num_layers, cfg.hidden_size, cfg.ffn_hidden,
               (double)host_s4.size() / 1073741824.0,
               (double)host_s8.size() / 1073741824.0,
               (double)host_f32.size() * 4.0 / 1048576.0,
               use_idp ? "ON" : "FALLBACK",
               lora_summary.empty() ? "" : ", LoRA=", lora_summary.c_str(),
               (unsigned long long)loras.fused_tensors.load());
        if (!loras.empty()) loras.report_fusion_telemetry("QWEN21 DIT");
        fflush(stdout);
        return true;
    }

    bool ensure_workspace(DenseVulkanEngine& eng, uint32_t T_max, uint32_t N_img_max,
                          uint32_t pfx_slots, uint32_t pfx_len_max) {
        bool need_pfx = (pfx_slots > cap_pfx_slots || pfx_len_max > cap_pfx_len || !b_pfx_k.buf);
        if (cap_T >= T_max && cap_N_img >= N_img_max && !need_pfx && b_x.buf) return true;
        free_workspace(eng);

        uint32_t H = (uint32_t)cfg.hidden_size;
        uint32_t F = (uint32_t)cfg.ffn_hidden;
        auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        b_x           = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xn          = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_q           = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_k           = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_v           = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_gate        = eng.make_buf((VkDeviceSize)T_max * F * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_up          = eng.make_buf((VkDeviceSize)T_max * F * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_aout        = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xq          = eng.make_buf((VkDeviceSize)T_max * F, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xs          = eng.make_buf((VkDeviceSize)T_max * (F / 32u) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rope        = eng.make_buf((VkDeviceSize)T_max * (uint32_t)cfg.head_dim * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_temb        = eng.make_buf((VkDeviceSize)(2u * H) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_mod         = eng.make_buf((VkDeviceSize)(8u * H) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_norm_out_sc = eng.make_buf((VkDeviceSize)H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb_final    = eng.make_host_cached_buf((VkDeviceSize)N_img_max * H * 4ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        VkDeviceSize pfx_bytes = (pfx_slots > 0 && pfx_len_max > 0)
            ? (VkDeviceSize)pfx_slots * (VkDeviceSize)cfg.num_layers * (VkDeviceSize)pfx_len_max * (VkDeviceSize)H * 2ULL
            : 16ULL;
        b_pfx_k = eng.make_buf(pfx_bytes, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_pfx_v = eng.make_buf(pfx_bytes, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        auto mk_q21 = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d,
                          const VkBuf& e, const VkBuf& kp, const VkBuf& vp, const VkBuf& po) {
            return eng.make_pipe_mem(qwen21_dit_ops_spv, qwen21_dit_ops_spv_len,
                                     {a, b, c, d, e, kp, vp, po}, sizeof(DitPC), true);
        };
        p_norm        = mk_q21(b_x, b_xn, b_mod, b_rope, b_aout, b_f32, b_f32, b_gate);
        p_norm_out    = mk_q21(b_x, b_xn, b_norm_out_sc, b_rope, b_aout, b_f32, b_f32, b_gate);
        p_gate        = mk_q21(b_x, b_aout, b_mod, b_rope, b_xn, b_f32, b_f32, b_gate);
        p_rope_q      = mk_q21(b_x, b_q, b_f32, b_rope, b_aout, b_f32, b_f32, b_gate);
        p_rope_k      = mk_q21(b_x, b_k, b_f32, b_rope, b_aout, b_f32, b_f32, b_gate);
        p_attn        = mk_q21(b_x, b_q, b_k, b_v, b_aout, b_pfx_k, b_pfx_v, b_xn);
        p_swiglu      = mk_q21(b_x, b_gate, b_up, b_rope, b_aout, b_f32, b_f32, b_xn);
        p_pack_k      = mk_q21(b_x, b_k, b_f32, b_rope, b_aout, b_f32, b_f32, b_pfx_k);
        p_pack_v      = mk_q21(b_x, b_v, b_f32, b_rope, b_aout, b_f32, b_f32, b_pfx_v);
        p_copy_x_aout = mk_q21(b_x, b_xn, b_mod, b_rope, b_aout, b_f32, b_f32, b_gate);
        p_copy_aout_x = mk_q21(b_aout, b_xn, b_mod, b_rope, b_x, b_f32, b_f32, b_gate);

        p_qx_xn   = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_xn, b_xq, b_xs}, sizeof(QuantPC), false);
        p_qx_aout = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_aout, b_xq, b_xs}, sizeof(QuantPC), false);
        p_qx_gate = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_gate, b_xq, b_xs}, sizeof(QuantPC), false);

        const unsigned char* s4_spv = use_idp ? gemm_s4_idp_spv : gemm_s4_batch_spv;
        unsigned int s4_len         = use_idp ? gemm_s4_idp_spv_len : gemm_s4_batch_spv_len;
        const unsigned char* s8_spv = use_idp ? gemm_s8_idp_spv : gemm_s8_batch_spv;
        unsigned int s8_len         = use_idp ? gemm_s8_idp_spv_len : gemm_s8_batch_spv_len;

        auto mk_gemm = [&](const unsigned char* spv, unsigned int len, const VkBuf& slab, const VkBuf& x, const VkBuf& y) {
            if (use_idp) return eng.make_pipe_mem(spv, len, {slab, slab, b_xq, b_xs, y}, sizeof(GemmPC), false);
            return eng.make_pipe_mem(spv, len, {slab, slab, x, y}, sizeof(GemmPC), false);
        };
        p_s4_q       = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_q);
        p_s4_k       = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_k);
        p_s4_v       = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_v);
        p_s4_out     = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_aout);
        p_s4_gate    = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_gate);
        p_s4_proj    = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_up);
        p_s4_mlp_out = mk_gemm(s4_spv, s4_len, b_s4, b_gate, b_aout);
        p_s4_mod     = eng.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_s4, b_s4, b_temb, b_mod}, sizeof(GemvPC), true);

        p_s8_q       = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_q);
        p_s8_k       = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_k);
        p_s8_v       = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_v);
        p_s8_out     = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_aout);
        p_s8_gate    = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_gate);
        p_s8_proj    = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_up);
        p_s8_mlp_out = mk_gemm(s8_spv, s8_len, b_s8, b_gate, b_aout);
        p_s8_mod     = eng.make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_s8, b_s8, b_temb, b_mod}, sizeof(GemvPC), true);

        cap_T = T_max;
        cap_N_img = N_img_max;
        cap_pfx_slots = pfx_slots;
        cap_pfx_len = pfx_len_max;
        return true;
    }

    // One DiT forward pass -> out_v_nchw [64, H_lat, W_lat]
    // cache_mode: 0 = NONE (full pass, no store), 1 = STORE (full pass + pack FP16 prefix KV), 2 = REUSE (target tokens only!)
    bool forward_once(DenseVulkanEngine& eng,
                      const std::vector<float>& x_nchw, int h_lat, int w_lat, float sigma,
                      const std::vector<float>& txt_proj, const std::vector<std::vector<float>>& ref_latents_nchw,
                      const Qwen21Layout& layout, uint32_t rope_off_full_v4, uint32_t rope_off_img_v4,
                      int cache_slot, int cache_mode, uint32_t pfx_len_stride,
                      std::vector<float>& out_v_nchw) {
        int H = cfg.hidden_size;
        int F = cfg.ffn_hidden;
        int C = cfg.in_channels;
        int NH = cfg.num_heads;
        uint32_t h_v4 = (uint32_t)(H >> 2);
        int n_img = h_lat * w_lat;
        int n_pfx = (int)layout.prefix_length;
        bool is_reuse = (cache_mode == 2);
        uint32_t T = is_reuse ? (uint32_t)n_img : (uint32_t)layout.positions.size();
        uint32_t mod_pfx = is_reuse ? 0u : (uint32_t)n_pfx;

        // 1. Timestep embedding for 2 rows: row 0 = sigma*1000 (target), row 1 = 0 (prefix)
        std::vector<float> tf0(256), tf1(256), tm(H), temb((size_t)2 * (size_t)H), norm_out_sc(H);
        qwen21_timestep_embed(qwen21_sigma_to_t(sigma), 256, tf0.data());
        qwen21_timestep_embed(0.0f, 256, tf1.data());
        auto build_temb_row = [&](const float* tf, float* dst_row) {
            cpu_linear_f32(tf, h_t_lin1_w.data(), tm.data(), 1, H, 256);
            for (int i = 0; i < H; ++i) tm[(size_t)i] = qwen21_silu(tm[(size_t)i]);
            cpu_linear_f32(tm.data(), h_t_lin2_w.data(), dst_row, 1, H, H);
            for (int i = 0; i < H; ++i) dst_row[i] = qwen21_silu(dst_row[i]);
        };
        build_temb_row(tf0.data(), temb.data());
        build_temb_row(tf1.data(), temb.data() + (size_t)H);
        cpu_linear_f32(temb.data(), h_norm_out_lin_w.data(), norm_out_sc.data(), 1, H, H);

        // 2. Build input token buffer [T, H] on host (patchify 1x1 + img_in)
        std::vector<float> joint((size_t)T * (size_t)H), tok_buf, emb_buf;
        if (is_reuse) {
            qwen21_patchify_1x1(x_nchw.data(), C, h_lat, w_lat, tok_buf);
            cpu_linear_f32(tok_buf.data(), h_img_in_w.data(), joint.data(), n_img, H, C);
        } else {
            for (const auto& seg : layout.segments) {
                int seg_len = (int)(seg.end - seg.start);
                if (seg.image_index < 0) {
                    std::memcpy(joint.data() + (size_t)seg.start * (size_t)H,
                                txt_proj.data() + (size_t)seg.context_start * (size_t)H,
                                (size_t)seg_len * (size_t)H * 4ULL);
                } else {
                    const auto& img_lat = (seg.image_index == (int)ref_latents_nchw.size())
                        ? x_nchw : ref_latents_nchw[(size_t)seg.image_index];
                    qwen21_patchify_1x1(img_lat.data(), C, (int)(seg_len > 0 ? (seg.image_index == (int)ref_latents_nchw.size() ? h_lat : 1) : 1),
                                        (int)(seg_len > 0 ? (seg.image_index == (int)ref_latents_nchw.size() ? w_lat : seg_len) : 1),
                                        tok_buf);
                    // Note: patchify_1x1 depends only on total HW=H*W for contiguous [C, H*W] planes!
                    emb_buf.resize((size_t)seg_len * (size_t)H);
                    cpu_linear_f32(tok_buf.data(), h_img_in_w.data(), emb_buf.data(), seg_len, H, C);
                    std::memcpy(joint.data() + (size_t)seg.start * (size_t)H,
                                emb_buf.data(), emb_buf.size() * 4ULL);
                }
            }
        }

        eng.upload_chunked(b_temb, temb.data(), temb.size() * 4ULL);
        eng.upload_chunked(b_norm_out_sc, norm_out_sc.data(), norm_out_sc.size() * 4ULL);
        eng.upload_chunked(b_x, joint.data(), joint.size() * 4ULL);

        auto emit_gemm = [&](const VkPipe& ps4, const VkPipe& ps8, const Qwen21Mat& qm) {
            uint32_t x_str = (uint32_t)qm.m.K >> 2u;
            GemmPC pc{(uint32_t)(qm.m.off_q >> 4), (uint32_t)(qm.m.off_s >> 2),
                      x_str, (uint32_t)qm.m.M, (uint32_t)qm.m.M, (uint32_t)qm.m.K, T, 1.0f};
            const VkPipe& p = qm.is_s8 ? ps8 : ps4;
            if (use_idp) eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)qm.m.M + 63u) / 64u, (T + 63u) / 64u);
            else         eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)qm.m.M + 15u) / 16u, (T + 15u) / 16u);
        };
        auto emit_quant = [&](const VkPipe& qp, uint32_t K) {
            if (!use_idp) return;
            QuantPC qpc{K >> 2u, K, T, 0u};
            eng.dispatch(qp, &qpc, sizeof(qpc), ((T * (K >> 5u)) + 255u) / 256u);
            eng.barrier();
        };

        eng.begin_cmd();
        // 3. Shared modulation.1 (2 rows x 16384 = 4 * H)
        {
            const VkPipe& mp = m_mod.is_s8 ? p_s8_mod : p_s4_mod;
            GemvPC g0{(uint32_t)(m_mod.m.off_q >> 4), (uint32_t)(m_mod.m.off_s >> 2), 0u, 0u,
                      (uint32_t)m_mod.m.M, (uint32_t)m_mod.m.K, 0u, 1.0f};
            eng.dispatch(mp, &g0, sizeof(g0), ((uint32_t)m_mod.m.M + 7u) / 8u);
            GemvPC g1{(uint32_t)(m_mod.m.off_q >> 4), (uint32_t)(m_mod.m.off_s >> 2), (uint32_t)H >> 2u,
                      (uint32_t)m_mod.m.M, (uint32_t)m_mod.m.M, (uint32_t)m_mod.m.K, 0u, 1.0f};
            eng.dispatch(mp, &g1, sizeof(g1), ((uint32_t)m_mod.m.M + 7u) / 8u);
            eng.barrier();
        }

        uint32_t rope_off = is_reuse ? rope_off_img_v4 : rope_off_full_v4;
        uint32_t slot_layer_stride_u2 = (uint32_t)((uint64_t)pfx_len_stride * (uint64_t)h_v4);
        uint32_t slot_base_u2 = (uint32_t)((uint64_t)cache_slot * (uint64_t)cfg.num_layers * (uint64_t)slot_layer_stride_u2);
        const float attn_sc = 1.0f / std::sqrt((float)cfg.head_dim);

        // 4. 32 identical single-stream transformer blocks
        for (int li = 0; li < cfg.num_layers; ++li) {
            const auto& bm = blocks[(size_t)li];
            uint32_t cache_off_u2 = slot_base_u2 + (uint32_t)li * slot_layer_stride_u2;

            // Pre-attn LayerNorm * (1 + scale_0)
            {
                DitPC pc{0u, T, (uint32_t)H, 0u, 0u, 0u, 0u, mod_pfx, cfg.norm_eps, 0.0f};
                eng.dispatch(p_norm, &pc, sizeof(pc), T);
                eng.barrier();
            }
            // Q, K, V projections
            emit_quant(p_qx_xn, (uint32_t)H);
            emit_gemm(p_s4_q, p_s8_q, bm.to_q);
            emit_gemm(p_s4_k, p_s8_k, bm.to_k);
            emit_gemm(p_s4_v, p_s8_v, bm.to_v);
            eng.barrier();

            // QK-RMSNorm (weight) + 3-axis interleaved M-RoPE
            {
                DitPC pq{2u, T, (uint32_t)cfg.head_dim, (uint32_t)NH, bm.norm_q_v4, 0u, 0u, rope_off, cfg.norm_eps, 0.0f};
                eng.dispatch2d(p_rope_q, &pq, sizeof(pq), T, ((uint32_t)NH + 3u) / 4u);
                DitPC pk{2u, T, (uint32_t)cfg.head_dim, (uint32_t)NH, bm.norm_k_v4, 0u, 0u, rope_off, cfg.norm_eps, 0.0f};
                eng.dispatch2d(p_rope_k, &pk, sizeof(pk), T, ((uint32_t)NH + 3u) / 4u);
                eng.barrier();
            }
            // Optional FP16 KV Prefix Cache STORE (only on step 0)
            if (cache_mode == 1 && n_pfx > 0) {
                uint32_t pfx_v4 = (uint32_t)n_pfx * h_v4;
                DitPC ppk{6u, pfx_v4, 0u, 0u, cache_off_u2, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_pack_k, &ppk, sizeof(ppk), (pfx_v4 + 127u) / 128u);
                DitPC ppv{6u, pfx_v4, 0u, 0u, cache_off_u2, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_pack_v, &ppv, sizeof(ppv), (pfx_v4 + 127u) / 128u);
            }
            // Wave32 Flash-Attention 2 (segment-causal full OR split FP16 prefix-cached!)
            if (is_reuse) {
                DitPC pa{3u, (uint32_t)n_img, 0u, (uint32_t)NH, cache_off_u2, (uint32_t)(n_pfx + n_img),
                         (uint32_t)n_pfx, 0u, 0.0f, attn_sc};
                eng.dispatch2d(p_attn, &pa, sizeof(pa), ((uint32_t)n_img + 15u) / 16u, (uint32_t)NH);
            } else {
                for (const auto& seg : layout.segments) {
                    uint32_t q_len = (uint32_t)(seg.end - seg.start);
                    if (q_len == 0u) continue;
                    uint32_t causal = (seg.image_index < 0) ? 1u : 0u;
                    DitPC pa{3u, q_len, (uint32_t)seg.start, (uint32_t)NH, 0u, (uint32_t)seg.end,
                             0u, causal, 0.0f, attn_sc};
                    eng.dispatch2d(p_attn, &pa, sizeof(pa), (q_len + 15u) / 16u, (uint32_t)NH);
                }
            }
            eng.barrier();

            // to_out.0 projection -> b_aout
            if (use_idp) {
                emit_quant(p_qx_aout, (uint32_t)H);
                emit_gemm(p_s4_out, p_s8_out, bm.to_out);
            } else {
                eng.transfer_barrier();
                VkBufferCopy cp{0, 0, (VkDeviceSize)T * (size_t)H * 4ULL};
                vkCmdCopyBuffer(eng.cmd, b_aout.buf, b_xn.buf, 1, &cp);
                eng.transfer_barrier();
                emit_gemm(p_s4_out, p_s8_out, bm.to_out);
            }
            eng.barrier();

            // Residual + tanh(gate_1)
            {
                DitPC pc{1u, T, (uint32_t)H, 0u, h_v4, 0u, 0u, mod_pfx, 0.0f, 0.0f};
                eng.dispatch(p_gate, &pc, sizeof(pc), T);
                eng.barrier();
            }
            // Pre-MLP LayerNorm * (1 + scale_2)
            {
                DitPC pc{0u, T, (uint32_t)H, 0u, 2u * h_v4, 0u, 0u, mod_pfx, cfg.norm_eps, 0.0f};
                eng.dispatch(p_norm, &pc, sizeof(pc), T);
                eng.barrier();
            }
            // SwiGLU MLP
            emit_quant(p_qx_xn, (uint32_t)H);
            emit_gemm(p_s4_gate, p_s8_gate, bm.gate_layer);
            emit_gemm(p_s4_proj, p_s8_proj, bm.proj);
            eng.barrier();
            {
                uint32_t f_v4 = (T * (uint32_t)F) >> 2u;
                DitPC pc{4u, f_v4, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_swiglu, &pc, sizeof(pc), (f_v4 + 127u) / 128u);
                eng.barrier();
            }
            emit_quant(p_qx_gate, (uint32_t)F);
            emit_gemm(p_s4_mlp_out, p_s8_mlp_out, bm.mlp_out);
            eng.barrier();
            // Residual + tanh(gate_3)
            {
                DitPC pc{1u, T, (uint32_t)H, 0u, 3u * h_v4, 0u, 0u, mod_pfx, 0.0f, 0.0f};
                eng.dispatch(p_gate, &pc, sizeof(pc), T);
                eng.barrier();
            }
        }

        // 5. Slice target image tokens (if full pass) + norm_out.norm * (1 + norm_out_sc) -> readback
        if (!is_reuse && n_pfx > 0) {
            uint32_t img_v4 = (uint32_t)n_img * h_v4;
            uint32_t pfx_v4 = (uint32_t)n_pfx * h_v4;
            DitPC c1{7u, img_v4, 0u, 0u, 0u, 0u, pfx_v4, 0u, 0.0f, 0.0f};
            eng.dispatch(p_copy_x_aout, &c1, sizeof(c1), (img_v4 + 127u) / 128u);
            eng.barrier();
            DitPC c2{7u, img_v4, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_copy_aout_x, &c2, sizeof(c2), (img_v4 + 127u) / 128u);
            eng.barrier();
        }
        {
            DitPC fpc{0u, (uint32_t)n_img, (uint32_t)H, 0u, 0u, 0u, 0u, 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_norm_out, &fpc, sizeof(fpc), (uint32_t)n_img);
            eng.transfer_barrier();
            VkBufferCopy crb{0, 0, (VkDeviceSize)n_img * (size_t)H * 4ULL};
            vkCmdCopyBuffer(eng.cmd, b_xn.buf, b_rb_final.buf, 1, &crb);
        }
        eng.submit_and_wait();

        // 6. proj_out (4096 -> 64) + unpatchify 1x1 -> [64, H_lat, W_lat]
        std::vector<float> out_tok((size_t)n_img * (size_t)cfg.out_channels);
        cpu_linear_f32((const float*)b_rb_final.mapped, h_proj_out_w.data(), out_tok.data(), n_img, cfg.out_channels, H);
        qwen21_unpatchify_1x1(out_tok.data(), cfg.out_channels, h_lat, w_lat, out_v_nchw);
        return true;
    }

    // Run txt_in (text_norm ZeroCenterRMSNorm -> in_layer -> GELU -> out_layer) on CPU FP32 (< 3 ms!)
    void project_text_cond(const float* raw_hidden, int n_tok, std::vector<float>& out_proj) const {
        int cd = cfg.context_dim, H = cfg.hidden_size;
        std::vector<float> norm((size_t)n_tok * (size_t)cd);
        for (int t = 0; t < n_tok; ++t) {
            qwen21_zero_center_rmsnorm(raw_hidden + (size_t)t * (size_t)cd,
                                       h_txt_norm_w.data(),
                                       norm.data() + (size_t)t * (size_t)cd, cd, cfg.norm_eps);
        }
        std::vector<float> mid((size_t)n_tok * (size_t)H);
        cpu_linear_f32(norm.data(), h_txt_in1_w.data(), mid.data(), n_tok, H, cd);
        for (float& v : mid) v = qwen21_gelu(v);
        out_proj.resize((size_t)n_tok * (size_t)H);
        cpu_linear_f32(mid.data(), h_txt_in2_w.data(), out_proj.data(), n_tok, H, H);
    }

    // Full Qwen-Image-2.1 Euler Flow-Matching generation with optional CFG + FP16 KV Prefix Cache + Img2Img/Edit!
    bool generate_latent(DenseVulkanEngine& eng,
                         const float* cond_hidden, int n_cond_txt, const std::vector<int32_t>& cond_slots,
                         const float* uncond_hidden, int n_uncond_txt, const std::vector<int32_t>& uncond_slots,
                         const std::vector<std::vector<float>>& ref_latents_nchw,
                         const std::vector<std::pair<int64_t, int64_t>>& ref_shapes,
                         const float* init_img_latent, float strength,
                         int width, int height, int steps, float cfg_scale, float mu_override,
                         uint64_t seed, bool use_prefix_cache,
                         std::vector<float>& out_latent, double& out_dit_ms, bool& out_pfx_used) {
        out_pfx_used = false;
        if (!loaded || !cond_hidden || n_cond_txt <= 0 || (width % 32) != 0 || (height % 32) != 0) {
            fprintf(stderr, "[QWEN21 DIT ERR] Invalid input dims (%dx%d, n_cond=%d; must be multiples of 32)\n",
                    width, height, n_cond_txt);
            return false;
        }
        const bool do_cfg = (uncond_hidden != nullptr && n_uncond_txt > 0 && std::fabs(cfg_scale - 1.0f) > 1e-4f);
        auto t0 = std::chrono::steady_clock::now();

        int h_lat = height / cfg.vae_scale_factor;
        int w_lat = width / cfg.vae_scale_factor;
        int n_img = h_lat * w_lat;

        std::vector<std::pair<int64_t, int64_t>> shapes = ref_shapes;
        shapes.emplace_back(h_lat, w_lat);

        Qwen21Layout cond_layout, uncond_layout;
        try {
            cond_layout = Qwen21Layout::build(n_cond_txt, cond_slots, shapes);
            if (do_cfg) uncond_layout = Qwen21Layout::build(n_uncond_txt, uncond_slots, shapes);
        } catch (const std::exception& e) {
            fprintf(stderr, "[QWEN21 DIT ERR] %s\n", e.what());
            return false;
        }

        // Pack RoPE table for cond (full + img slice) and uncond (full + img slice) in one GPU upload
        std::vector<float> rope_all, r_tmp;
        auto append_rope = [&](const std::vector<std::array<float, 3>>& pos) -> uint32_t {
            uint32_t v4 = (uint32_t)(rope_all.size() >> 2u);
            qwen21_build_rope_table(pos, cfg.axes_dim, cfg.rope_theta, r_tmp);
            rope_all.insert(rope_all.end(), r_tmp.begin(), r_tmp.end());
            return v4;
        };
        uint32_t cond_rope_full = append_rope(cond_layout.positions);
        uint32_t cond_rope_img = cond_rope_full + (uint32_t)cond_layout.prefix_length * 32u;
        uint32_t uncond_rope_full = 0, uncond_rope_img = 0;
        if (do_cfg) {
            uncond_rope_full = append_rope(uncond_layout.positions);
            uncond_rope_img = uncond_rope_full + (uint32_t)uncond_layout.prefix_length * 32u;
        }

        uint32_t T_max = (uint32_t)cond_layout.positions.size();
        uint32_t pfx_max = (uint32_t)cond_layout.prefix_length;
        if (do_cfg) {
            T_max = std::max(T_max, (uint32_t)uncond_layout.positions.size());
            pfx_max = std::max(pfx_max, (uint32_t)uncond_layout.prefix_length);
        }
        uint64_t pfx_est_bytes = use_prefix_cache
            ? (uint64_t)(do_cfg ? 2u : 1u) * (uint64_t)cfg.num_layers * (uint64_t)pfx_max * (uint64_t)cfg.hidden_size * 2ULL
            : 0ULL;
        if (pfx_est_bytes > (2048ULL << 20)) {
            fprintf(stderr, "[QWEN21 DIT WARN] FP16 prefix cache would need %.2f GiB (>2 GiB cap); disabling prefix cache\n",
                    (double)pfx_est_bytes / 1073741824.0);
            use_prefix_cache = false;
        }
        uint32_t n_slots = use_prefix_cache ? (do_cfg ? 2u : 1u) : 0u;
        if (!ensure_workspace(eng, T_max, (uint32_t)n_img, n_slots, use_prefix_cache ? pfx_max : 0u)) {
            return false;
        }
        // Resize b_rope if combined cond+uncond RoPE exceeded T_max * head_dim floats
        if (rope_all.size() * 4ULL > b_rope.size) {
            eng.free_buf(b_rope);
            auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            b_rope = eng.make_buf((VkDeviceSize)rope_all.size() * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            // Rebind pipes referencing b_rope
            eng.free_pipe(p_norm); eng.free_pipe(p_norm_out); eng.free_pipe(p_gate);
            eng.free_pipe(p_rope_q); eng.free_pipe(p_rope_k); eng.free_pipe(p_attn); eng.free_pipe(p_swiglu);
            eng.free_pipe(p_pack_k); eng.free_pipe(p_pack_v);
            eng.free_pipe(p_copy_x_aout); eng.free_pipe(p_copy_aout_x);
            auto mk_q21 = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d,
                              const VkBuf& e, const VkBuf& kp, const VkBuf& vp, const VkBuf& po) {
                return eng.make_pipe_mem(qwen21_dit_ops_spv, qwen21_dit_ops_spv_len,
                                         {a, b, c, d, e, kp, vp, po}, sizeof(DitPC), true);
            };
            p_norm        = mk_q21(b_x, b_xn, b_mod, b_rope, b_aout, b_f32, b_f32, b_gate);
            p_norm_out    = mk_q21(b_x, b_xn, b_norm_out_sc, b_rope, b_aout, b_f32, b_f32, b_gate);
            p_gate        = mk_q21(b_x, b_aout, b_mod, b_rope, b_xn, b_f32, b_f32, b_gate);
            p_rope_q      = mk_q21(b_x, b_q, b_f32, b_rope, b_aout, b_f32, b_f32, b_gate);
            p_rope_k      = mk_q21(b_x, b_k, b_f32, b_rope, b_aout, b_f32, b_f32, b_gate);
            p_attn        = mk_q21(b_x, b_q, b_k, b_v, b_aout, b_pfx_k, b_pfx_v, b_xn);
            p_swiglu      = mk_q21(b_x, b_gate, b_up, b_rope, b_aout, b_f32, b_f32, b_xn);
            p_pack_k      = mk_q21(b_x, b_k, b_f32, b_rope, b_aout, b_f32, b_f32, b_pfx_k);
            p_pack_v      = mk_q21(b_x, b_v, b_f32, b_rope, b_aout, b_f32, b_f32, b_pfx_v);
            p_copy_x_aout = mk_q21(b_x, b_xn, b_mod, b_rope, b_aout, b_f32, b_f32, b_gate);
            p_copy_aout_x = mk_q21(b_aout, b_xn, b_mod, b_rope, b_x, b_f32, b_f32, b_gate);
        }
        eng.upload_chunked(b_rope, rope_all.data(), rope_all.size() * 4ULL);

        // Project text embeddings once via txt_in
        std::vector<float> cond_proj, uncond_proj;
        project_text_cond(cond_hidden, n_cond_txt, cond_proj);
        if (do_cfg) project_text_cond(uncond_hidden, n_uncond_txt, uncond_proj);

        // Build resolution-dependent FluxScheduler sigmas
        std::vector<float> sigmas = qwen21_build_sigmas(steps, n_img, 0.5f, 1.15f, mu_override);
        int start_step = 0;
        size_t lat_n = (size_t)cfg.in_channels * (size_t)n_img;
        std::vector<float> x(lat_n);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < lat_n; ++i) x[i] = nd(rng);
        if (init_img_latent != nullptr && strength < 1.0f) {
            float st = std::max(0.01f, std::min(1.0f, strength));
            start_step = std::max(0, std::min(steps - 1, (int)std::floor((float)steps * (1.0f - st))));
            float s0 = sigmas[(size_t)start_step];
            for (size_t i = 0; i < lat_n; ++i) x[i] = (1.0f - s0) * init_img_latent[i] + s0 * x[i];
        }

        std::vector<float> v_cond, v_uncond, v_guided(lat_n);
        out_pfx_used = use_prefix_cache;
        for (int s = start_step; s < steps; ++s) {
            float sigma = sigmas[(size_t)s];
            float sigma_next = sigmas[(size_t)(s + 1)];
            int cmode = use_prefix_cache ? ((s == start_step) ? 1 : 2) : 0;

            if (!forward_once(eng, x, h_lat, w_lat, sigma, cond_proj, ref_latents_nchw,
                              cond_layout, cond_rope_full, cond_rope_img, 0, cmode, pfx_max, v_cond)) {
                return false;
            }
            if (do_cfg) {
                if (!forward_once(eng, x, h_lat, w_lat, sigma, uncond_proj, ref_latents_nchw,
                                  uncond_layout, uncond_rope_full, uncond_rope_img, 1, cmode, pfx_max, v_uncond)) {
                    return false;
                }
                qwen21_cfg_combine(v_cond.data(), v_uncond.data(), cfg_scale, v_guided.data(), lat_n);
            } else {
                v_guided.swap(v_cond);
            }
            float dt = sigma_next - sigma;
            for (size_t i = 0; i < lat_n; ++i) x[i] += dt * v_guided[i];
        }

        out_latent = std::move(x);
        out_dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
};

} // namespace orochi
