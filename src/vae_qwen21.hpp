#pragma once
// vae_qwen21.hpp — BLACKADDER v2.1 Native Pure-Vulkan 1.2 Qwen-Image-2.1 VAE Decoder & Encoder
// Target weights: qwen_image_2.1_vae_bf16.safetensors (238 tensors, BF16, z_dim=64, out_ch=4 RGBA, 16x spatial).
// Architecture verified line-by-line vs stable-diffusion.cpp src/model/vae/wan_vae.hpp (VERSION_QWEN_IMAGE_2_1).
// Zero ROCm, zero libpng, zero external deps. Packed FP16 weight SSBO cuts VRAM in half (483 MiB dec / 149 MiB enc).
#include "vae_flux_2d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace orochi {

// Exact Qwen-Image-2.1 VAE constants (verified vs sd.cpp wan_vae.hpp:118, 1293, 1366-1383 & vae.hpp:165)
static constexpr int   QWEN21_VAE_SPATIAL_FACTOR = 16;
static constexpr int   QWEN21_VAE_Z_DIM          = 64;
static constexpr int   QWEN21_VAE_IO_CH          = 4;
static constexpr float QWEN21_VAE_NORM_EPS       = 1e-12f;
static constexpr float QWEN21_VAE_SCALE_FACTOR   = 1.0f;

static constexpr float QWEN21_LATENTS_MEAN[64] = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f, -1.7177f, -0.6510f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
    2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
    -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
    0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f
};

static constexpr float QWEN21_LATENTS_STD[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f
};

// Pure-C++ zero-dependency PNG encoder (CRC32 + Adler32 + zlib stored blocks) supporting RGB (2) & RGBA (6).
static inline std::vector<uint8_t> encode_png_rgba_mem(const uint8_t* rgba, int w, int h, bool keep_alpha = false) {
    std::vector<uint8_t> png;
    if (w <= 0 || h <= 0 || !rgba) return png;
    const size_t bpp = keep_alpha ? 4u : 3u;
    const size_t stride = (size_t)w * bpp;
    const size_t raw_sz = (size_t)h * (1u + stride);
    std::vector<uint8_t> raw(raw_sz);
    for (int y = 0; y < h; ++y) {
        size_t dst = (size_t)y * (1u + stride);
        raw[dst] = 0u; // Filter type 0 (None)
        const uint8_t* src_row = rgba + (size_t)y * (size_t)w * 4u;
        if (keep_alpha) {
            std::memcpy(raw.data() + dst + 1u, src_row, stride);
        } else {
            uint8_t* d = raw.data() + dst + 1u;
            for (int x = 0; x < w; ++x) {
                d[x * 3 + 0] = src_row[x * 4 + 0];
                d[x * 3 + 1] = src_row[x * 4 + 1];
                d[x * 3 + 2] = src_row[x * 4 + 2];
            }
        }
    }

    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw_sz + (raw_sz / 65535u + 2u) * 5u + 6u);
    zbuf.push_back(0x78u); // CMF: DEFLATE, 32K window
    zbuf.push_back(0x01u); // FLG: fastest level (0x7801 % 31 == 0)
    size_t off = 0;
    while (off < raw_sz) {
        uint16_t blen = (uint16_t)std::min<size_t>(65535u, raw_sz - off);
        bool is_last = (off + blen >= raw_sz);
        zbuf.push_back(is_last ? 0x01u : 0x00u);
        uint16_t nlen = (uint16_t)(~blen);
        zbuf.push_back((uint8_t)(blen & 0xFFu));
        zbuf.push_back((uint8_t)((blen >> 8) & 0xFFu));
        zbuf.push_back((uint8_t)(nlen & 0xFFu));
        zbuf.push_back((uint8_t)((nlen >> 8) & 0xFFu));
        zbuf.insert(zbuf.end(), raw.data() + off, raw.data() + off + blen);
        off += blen;
    }
    png_internal::put_be32(zbuf, png_internal::adler32_compute(raw.data(), raw_sz));

    static constexpr uint8_t SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.reserve(8 + 25 + 12 + zbuf.size() + 12);
    png.insert(png.end(), SIG, SIG + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    png_internal::put_be32(ihdr, (uint32_t)w);
    png_internal::put_be32(ihdr, (uint32_t)h);
    ihdr.push_back(8u);                     // bit depth
    ihdr.push_back(keep_alpha ? 6u : 2u);   // color type: 6=RGBA, 2=RGB
    ihdr.push_back(0u);                     // compression
    ihdr.push_back(0u);                     // filter
    ihdr.push_back(0u);                     // interlace
    png_internal::put_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    png_internal::put_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    png_internal::put_chunk(png, "IEND", nullptr, 0);
    return png;
}

// --- Pure-CPU math helpers (also directly exercised by tests/test_vae_qwen21.cpp) ---
namespace qwen21_vae_ref {

static inline void denorm_latents(const float* src_nchw, int lat_h, int lat_w, float* dst_nchw) {
    const size_t hw = (size_t)lat_h * (size_t)lat_w;
    for (int c = 0; c < QWEN21_VAE_Z_DIM; ++c) {
        const float m = QWEN21_LATENTS_MEAN[c];
        const float s = QWEN21_LATENTS_STD[c] / QWEN21_VAE_SCALE_FACTOR;
        const float* sp = src_nchw + (size_t)c * hw;
        float* dp = dst_nchw + (size_t)c * hw;
        for (size_t i = 0; i < hw; ++i) dp[i] = sp[i] * s + m;
    }
}

static inline void norm_latents(const float* src_nchw, int lat_h, int lat_w, float* dst_nchw) {
    const size_t hw = (size_t)lat_h * (size_t)lat_w;
    for (int c = 0; c < QWEN21_VAE_Z_DIM; ++c) {
        const float m = QWEN21_LATENTS_MEAN[c];
        const float inv_s = QWEN21_VAE_SCALE_FACTOR / QWEN21_LATENTS_STD[c];
        const float* sp = src_nchw + (size_t)c * hw;
        float* dp = dst_nchw + (size_t)c * hw;
        for (size_t i = 0; i < hw; ++i) dp[i] = (sp[i] - m) * inv_s;
    }
}

static inline float silu(float x) {
    float xc = std::max(-80.0f, std::min(80.0f, x));
    return x / (1.0f + std::exp(-xc));
}

static inline void rms_norm_silu_nchw(const float* x, const float* gamma, int C, int H, int W,
                                      bool apply_silu, float eps, float* y) {
    const size_t hw = (size_t)H * (size_t)W;
    for (size_t p = 0; p < hw; ++p) {
        double ss = 0.0;
        for (int c = 0; c < C; ++c) {
            double v = (double)x[(size_t)c * hw + p];
            ss += v * v;
        }
        float inv = 1.0f / std::sqrt((float)(ss / (double)C) + eps);
        for (int c = 0; c < C; ++c) {
            float v = x[(size_t)c * hw + p] * inv * gamma[c];
            y[(size_t)c * hw + p] = apply_silu ? silu(v) : v;
        }
    }
}

static inline void conv2d_3x3_nchw(const float* x, const float* w, const float* b,
                                   int Ci, int Co, int H, int W, int stride, bool asym_pad_rb, float* y) {
    const int Ho = asym_pad_rb ? (H / stride) : ((H + 2 - 3) / stride + 1);
    const int Wo = asym_pad_rb ? (W / stride) : ((W + 2 - 3) / stride + 1);
    const int pad_t = asym_pad_rb ? 0 : 1;
    const int pad_l = asym_pad_rb ? 0 : 1;
    for (int oc = 0; oc < Co; ++oc) {
        for (int oy = 0; oy < Ho; ++oy) {
            for (int ox = 0; ox < Wo; ++ox) {
                double acc = b ? (double)b[oc] : 0.0;
                for (int ic = 0; ic < Ci; ++ic) {
                    for (int ky = 0; ky < 3; ++ky) {
                        int iy = oy * stride + ky - pad_t;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            int ix = ox * stride + kx - pad_l;
                            if (ix < 0 || ix >= W) continue;
                            acc += (double)x[((size_t)ic * H + iy) * W + ix] *
                                   (double)w[(((size_t)oc * Ci + ic) * 3 + ky) * 3 + kx];
                        }
                    }
                }
                y[((size_t)oc * Ho + oy) * Wo + ox] = (float)acc;
            }
        }
    }
}

static inline void conv2d_1x1_nchw(const float* x, const float* w, const float* b,
                                   int Ci, int Co, int H, int W, float* y) {
    const size_t hw = (size_t)H * (size_t)W;
    for (int oc = 0; oc < Co; ++oc) {
        for (size_t p = 0; p < hw; ++p) {
            double acc = b ? (double)b[oc] : 0.0;
            for (int ic = 0; ic < Ci; ++ic) {
                acc += (double)x[(size_t)ic * hw + p] * (double)w[(size_t)oc * Ci + ic];
            }
            y[(size_t)oc * hw + p] = (float)acc;
        }
    }
}

// Exact single-frame (T=1, first_chunk=true) DupUp3D matching wan_vae.hpp:322-371
static inline void dup_up_3d_t1(const float* x, int Ci, int Co, int ft, int fs, int H, int W, float* y) {
    const int factor = ft * fs * fs;
    const int repeats = (Co * factor) / Ci;
    const int Ho = H * fs;
    const int Wo = W * fs;
    for (int co = 0; co < Co; ++co) {
        for (int oy = 0; oy < Ho; ++oy) {
            const int sh = oy % fs;
            const int iy = oy / fs;
            for (int ox = 0; ox < Wo; ++ox) {
                const int sw = ox % fs;
                const int ix = ox / fs;
                const int q = ((co * ft + (ft - 1)) * fs + sh) * fs + sw;
                const int ci = q / repeats;
                y[((size_t)co * Ho + oy) * Wo + ox] = x[((size_t)ci * H + iy) * W + ix];
            }
        }
    }
}

// Exact single-frame (T=1, left-padded ft-1 zeros) AvgDown3D matching wan_vae.hpp:275-320
static inline void avg_down_3d_t1(const float* x, int Ci, int Co, int ft, int fs, int H, int W, float* y) {
    const int gs = (Ci * ft * fs * fs) / Co;
    const int Ho = H / fs;
    const int Wo = W / fs;
    for (int co = 0; co < Co; ++co) {
        for (int oy = 0; oy < Ho; ++oy) {
            for (int ox = 0; ox < Wo; ++ox) {
                double sum = 0.0;
                for (int g = 0; g < gs; ++g) {
                    const int q = co * gs + g;
                    const int sw = q % fs;
                    const int sh = (q / fs) % fs;
                    const int t = (q / (fs * fs)) % ft;
                    const int ci = q / (fs * fs * ft);
                    if (t == ft - 1) {
                        sum += (double)x[((size_t)ci * H + oy * fs + sh) * W + ox * fs + sw];
                    }
                }
                y[((size_t)co * Ho + oy) * Wo + ox] = (float)(sum / (double)gs);
            }
        }
    }
}

static inline void upsample_2x_nearest(const float* x, int C, int H, int W, float* y) {
    const int Ho = H * 2, Wo = W * 2;
    for (int c = 0; c < C; ++c) {
        for (int oy = 0; oy < Ho; ++oy) {
            for (int ox = 0; ox < Wo; ++ox) {
                y[((size_t)c * Ho + oy) * Wo + ox] = x[((size_t)c * H + (oy >> 1)) * W + (ox >> 1)];
            }
        }
    }
}

} // namespace qwen21_vae_ref

// Minimal safetensors header parser loading ALL tensors matching prefixes (no decoder-only filter).
namespace qwen21_st {
static inline bool parse_header_all(const std::string& path,
                                    std::unordered_map<std::string, vae_st::Entry>& out,
                                    uint64_t& out_data_base,
                                    bool want_encoder) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[QWEN21-VAE ERR] Cannot open %s\n", path.c_str()); return false; }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64ULL << 20)) {
        std::fclose(f);
        fprintf(stderr, "[QWEN21-VAE ERR] Invalid safetensors header in %s\n", path.c_str());
        return false;
    }
    std::string hdr((size_t)hlen, '\0');
    if (std::fread(&hdr[0], 1, (size_t)hlen, f) != (size_t)hlen) { std::fclose(f); return false; }
    std::fclose(f);
    out_data_base = 8ULL + hlen;

    size_t i = 0;
    vae_st::skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        vae_st::skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') break;
        std::string key = vae_st::parse_str(hdr, i);
        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
        vae_st::skip_ws(hdr, i);
        if (key == "__metadata__" || i >= hdr.size() || hdr[i] != '{') {
            vae_st::skip_val(hdr, i);
        } else {
            vae_st::Entry e{};
            ++i;
            while (i < hdr.size()) {
                vae_st::skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string fk = vae_st::parse_str(hdr, i);
                vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
                vae_st::skip_ws(hdr, i);
                if (fk == "dtype") {
                    e.dtype = vae_st::parse_str(hdr, i);
                } else if (fk == "shape" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    while (i < hdr.size()) {
                        vae_st::skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ']') { ++i; break; }
                        e.shape.push_back(vae_st::parse_i64(hdr, i));
                        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    e.begin = (uint64_t)vae_st::parse_i64(hdr, i);
                    vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    e.end = (uint64_t)vae_st::parse_i64(hdr, i);
                    vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    vae_st::skip_val(hdr, i);
                }
                vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            // Skip unused single-frame time_conv tensors to save VRAM & load time.
            const bool is_time_conv = (key.find(".time_conv.") != std::string::npos);
            const bool is_dec = (key.rfind("decoder.", 0) == 0 || key.rfind("conv2.", 0) == 0);
            const bool is_enc = (key.rfind("encoder.", 0) == 0 || key.rfind("conv1.", 0) == 0);
            if (!is_time_conv && (is_dec || (want_encoder && is_enc))) {
                out.emplace(std::move(key), std::move(e));
            }
        }
        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return !out.empty();
}
} // namespace qwen21_st

struct Qwen21Vae {
    DenseVulkanEngine* vk_ = nullptr;
    bool loaded = false;
    bool encoder_loaded = false;
    uint32_t max_h = 0, max_w = 0;

    VkBuf b_w{}, b_b{};
    VkBuf b_a{}, b_b_act{}, b_c{}, b_copy{};
    VkBuf b_q{}, b_k{}, b_v{};
    VkBuf b_rb{};

    // Strictly alias-free distinct-descriptor pipelines (binding 0=in, 1=w/k, 2=b/v, 3=out, 4=aux)
    VkPipe p_a_b_c{}, p_b_c_a{}, p_c_b_a{}, p_a_c_b{}, p_b_a_c{}, p_b_a_cp{};
    VkPipe p_a_cp_b{}, p_a_cp_c{};
    VkPipe p_a_q{}, p_a_k{}, p_a_v{}, p_attn{}, p_b_a_attn_out{};

    std::unordered_map<std::string, uint32_t> w_off; // uint32 (2xFP16 pair) offset in b_w
    std::unordered_map<std::string, uint32_t> b_off; // float offset in b_b (bias & gamma)

    struct PC {
        uint32_t mode;
        uint32_t C_in;
        uint32_t C_out;
        uint32_t H;
        uint32_t W;
        uint32_t w_off;
        uint32_t b_off;
        uint32_t aux_off;
        uint32_t flags;
        float    eps;
        uint32_t H_out;
        uint32_t W_out;
        uint32_t C_copy;
        uint32_t extra;
    };

    void free_workspace() {
        if (!vk_ || !vk_->dev) return;
        vk_->free_pipe(p_a_b_c); vk_->free_pipe(p_b_c_a); vk_->free_pipe(p_c_b_a);
        vk_->free_pipe(p_a_c_b); vk_->free_pipe(p_b_a_c); vk_->free_pipe(p_b_a_cp);
        vk_->free_pipe(p_a_cp_b); vk_->free_pipe(p_a_cp_c);
        vk_->free_pipe(p_a_q); vk_->free_pipe(p_a_k); vk_->free_pipe(p_a_v);
        vk_->free_pipe(p_attn); vk_->free_pipe(p_b_a_attn_out);
        vk_->free_buf(b_a); vk_->free_buf(b_b_act); vk_->free_buf(b_c); vk_->free_buf(b_copy);
        vk_->free_buf(b_q); vk_->free_buf(b_k); vk_->free_buf(b_v);
        vk_->free_buf(b_rb);
        max_h = max_w = 0;
    }

    void destroy() {
        if (!vk_ || !vk_->dev) {
            vk_ = nullptr;
            loaded = false;
            encoder_loaded = false;
            max_h = max_w = 0;
            w_off.clear();
            b_off.clear();
            return;
        }
        free_workspace();
        vk_->free_buf(b_w);
        vk_->free_buf(b_b);
        w_off.clear();
        b_off.clear();
        vk_ = nullptr;
        loaded = false;
        encoder_loaded = false;
    }

    uint32_t gw(const std::string& n) const {
        auto it = w_off.find(n);
        if (it == w_off.end()) { fprintf(stderr, "[QWEN21-VAE ERR] Missing weight '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }
    uint32_t gb(const std::string& n) const {
        auto it = b_off.find(n);
        if (it == b_off.end()) { fprintf(stderr, "[QWEN21-VAE ERR] Missing bias/gamma '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }

    bool ensure_workspace(uint32_t H, uint32_t W) {
        if (!vk_ || !vk_->dev) return false;
        if (max_h >= H && max_w >= W && b_a.buf) return true;
        free_workspace();

        const uint32_t h_lat = H / (uint32_t)QWEN21_VAE_SPATIAL_FACTOR;
        const uint32_t w_lat = W / (uint32_t)QWEN21_VAE_SPATIAL_FACTOR;
        const VkDeviceSize hw = (VkDeviceSize)H * (VkDeviceSize)W;
        // Exact peak sizes at HxW:
        //   b_a / b_b_act: 288 * H * W * 4 B (1152 MiB @ 1024^2, 288 MiB @ 512^2)
        //   b_c / b_copy : 144 * H * W * 4 B (576 MiB @ 1024^2, 144 MiB @ 512^2)
        //   b_q / b_k / b_v: 1152 * h_lat * w_lat * 4 B (18 MiB each @ 1024^2)
        const VkDeviceSize sz_ab   = std::max<VkDeviceSize>(256ULL, 288ULL * hw * 4ULL);
        const VkDeviceSize sz_cc   = std::max<VkDeviceSize>(256ULL, 144ULL * hw * 4ULL);
        const VkDeviceSize sz_qkv  = std::max<VkDeviceSize>(256ULL, 1152ULL * (VkDeviceSize)h_lat * w_lat * 4ULL);
        const VkDeviceSize sz_rb   = std::max<VkDeviceSize>(256ULL, std::max<VkDeviceSize>(4ULL * hw, 64ULL * h_lat * w_lat) * 4ULL);
        const auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        b_a     = vk_->make_buf(sz_ab,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_b_act = vk_->make_buf(sz_ab,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_c     = vk_->make_buf(sz_cc,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_copy  = vk_->make_buf(sz_cc,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_q     = vk_->make_buf(sz_qkv, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_k     = vk_->make_buf(sz_qkv, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_v     = vk_->make_buf(sz_qkv, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb    = vk_->make_host_cached_buf(sz_rb, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        auto mk = [&](const VkBuf& in, const VkBuf& w, const VkBuf& b, const VkBuf& out, const VkBuf& aux) {
            return vk_->make_pipe_mem(vae_qwen21_spv, vae_qwen21_spv_len, {in, w, b, out, aux}, sizeof(PC), true);
        };
        // Standard pipes: (in, b_w, b_b, out, aux) — strictly distinct buffers!
        p_a_b_c  = mk(b_a,     b_w, b_b, b_b_act, b_c);
        p_b_c_a  = mk(b_b_act, b_w, b_b, b_c,     b_a);
        p_c_b_a  = mk(b_c,     b_w, b_b, b_b_act, b_a);
        p_a_c_b  = mk(b_a,     b_w, b_b, b_c,     b_b_act);
        p_b_a_c  = mk(b_b_act, b_w, b_b, b_a,     b_c);
        p_b_a_cp = mk(b_b_act, b_w, b_b, b_a,     b_copy);
        p_a_cp_b = mk(b_a,     b_w, b_b, b_b_act, b_copy);
        p_a_cp_c = mk(b_a,     b_w, b_b, b_c,     b_copy);
        // Attention QKV extraction (from b_c -> b_q/b_k/b_v) & Flash attention (b_q,b_k,b_v -> b_b_act)
        p_a_q          = mk(b_c,     b_w, b_b, b_q,     b_a);
        p_a_k          = mk(b_c,     b_w, b_b, b_k,     b_a);
        p_a_v          = mk(b_c,     b_w, b_b, b_v,     b_a);
        p_attn         = mk(b_q,     b_k, b_v, b_b_act, b_a);
        p_b_a_attn_out = mk(b_b_act, b_w, b_b, b_c,     b_a);
        max_h = H;
        max_w = W;
        return true;
    }

    // Load weights from safetensors (`qwen_image_2.1_vae_bf16.safetensors`) onto Vulkan device `vk`.
    // `load_encoder=true` loads encoder weights too (for `--ref` I2I); `false` loads decoder only to save VRAM.
    bool load(DenseVulkanEngine& vk, const std::string& vae_path, bool load_encoder = false) {
        destroy();
        if (!vk.dev) { fprintf(stderr, "[QWEN21-VAE ERR] Vulkan device not initialized\n"); return false; }
        if (!vk.has_shader_f16) {
            fprintf(stderr, "[QWEN21-VAE ERR] GPU '%s' lacks shaderFloat16 support required by vae_qwen21.comp\n",
                    vk.gpu_name.c_str());
            return false;
        }
        vk_ = &vk;

        std::unordered_map<std::string, vae_st::Entry> entries;
        uint64_t data_base = 0;
        if (!qwen21_st::parse_header_all(vae_path, entries, data_base, load_encoder)) {
            fprintf(stderr, "[QWEN21-VAE ERR] Failed parsing safetensors header in %s\n", vae_path.c_str());
            vk_ = nullptr;
            return false;
        }

        std::vector<std::pair<std::string, vae_st::Entry>> ordered(entries.begin(), entries.end());
        std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
            return a.second.begin < b.second.begin;
        });

        std::vector<uint32_t> host_w_u;
        std::vector<float> host_b;
        FILE* f = std::fopen(vae_path.c_str(), "rb");
        if (!f) { vk_ = nullptr; return false; }

        for (const auto& [name, e] : ordered) {
            size_t n_elem = 1;
            for (int64_t d : e.shape) n_elem *= (size_t)d;
            size_t n_bytes = e.end - e.begin;
            std::vector<uint8_t> raw(n_bytes);
            if (gguf::fseek64(f, data_base + e.begin) != 0 || std::fread(raw.data(), 1, n_bytes, f) != n_bytes) {
                std::fclose(f);
                fprintf(stderr, "[QWEN21-VAE ERR] Short read on tensor '%s'\n", name.c_str());
                vk_ = nullptr;
                return false;
            }
            const bool is_bg = (name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0) ||
                               (name.size() >= 6 && name.compare(name.size() - 6, 6, ".gamma") == 0);
            auto read_f32 = [&](size_t idx) -> float {
                if (e.dtype == "F32") {
                    float v = 0.0f;
                    std::memcpy(&v, raw.data() + idx * 4u, 4u);
                    return v;
                } else if (e.dtype == "BF16") {
                    uint16_t u = 0;
                    std::memcpy(&u, raw.data() + idx * 2u, 2u);
                    return bf16_to_f32(u);
                } else if (e.dtype == "F16") {
                    uint16_t u = 0;
                    std::memcpy(&u, raw.data() + idx * 2u, 2u);
                    return fp16_to_f32(u);
                }
                return 0.0f;
            };
            if (e.dtype != "F32" && e.dtype != "BF16" && e.dtype != "F16") {
                std::fclose(f);
                fprintf(stderr, "[QWEN21-VAE ERR] Unsupported dtype '%s' on '%s'\n", e.dtype.c_str(), name.c_str());
                vk_ = nullptr;
                return false;
            }
            if (is_bg) {
                uint32_t off = (uint32_t)host_b.size();
                host_b.resize(off + n_elem);
                for (size_t i = 0; i < n_elem; ++i) host_b[off + i] = read_f32(i);
                b_off[name] = off;
            } else {
                // Detect 3x3 Conv weights (shape [OC, IC, 3, 3] or [OC, IC, 1, 3, 3]) and pre-pack
                // into [OC_pair=ceil(OC/2), IC, 9] (2 adjacent OCs per uint32) for coalesced 16x8x32 LDS loads!
                const bool is_3x3 = (e.shape.size() == 5 && e.shape[2] == 1 && e.shape[3] == 3 && e.shape[4] == 3) ||
                                    (e.shape.size() == 4 && e.shape[2] == 3 && e.shape[3] == 3);
                uint32_t off_u = (uint32_t)host_w_u.size();
                if (is_3x3) {
                    const size_t OC = (size_t)e.shape[0];
                    const size_t IC = (size_t)e.shape[1];
                    const size_t oc_pairs = (OC + 1u) >> 1u;
                    const size_t stride = IC * 9u;
                    host_w_u.resize(off_u + oc_pairs * stride, 0u);
                    for (size_t op = 0; op < oc_pairs; ++op) {
                        const size_t oc0 = op * 2u;
                        const size_t oc1 = oc0 + 1u;
                        for (size_t ic = 0; ic < IC; ++ic) {
                            for (size_t k = 0; k < 9u; ++k) {
                                float v0 = std::max(-65504.0f, std::min(65504.0f, read_f32((oc0 * IC + ic) * 9u + k)));
                                float v1 = (oc1 < OC)
                                    ? std::max(-65504.0f, std::min(65504.0f, read_f32((oc1 * IC + ic) * 9u + k))) : 0.0f;
                                host_w_u[off_u + op * stride + ic * 9u + k] =
                                    (uint32_t)f32_to_fp16(v0) | ((uint32_t)f32_to_fp16(v1) << 16u);
                            }
                        }
                    }
                } else {
                    size_t n_u32 = (n_elem + 1u) >> 1u;
                    host_w_u.resize(off_u + n_u32, 0u);
                    for (size_t i = 0; i < n_u32; ++i) {
                        float v0 = std::max(-65504.0f, std::min(65504.0f, read_f32(i * 2u)));
                        float v1 = (i * 2u + 1u < n_elem) ? std::max(-65504.0f, std::min(65504.0f, read_f32(i * 2u + 1u))) : 0.0f;
                        host_w_u[off_u + i] = (uint32_t)f32_to_fp16(v0) | ((uint32_t)f32_to_fp16(v1) << 16u);
                    }
                }
                w_off[name] = off_u;
            }
        }
        std::fclose(f);

        const auto up_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_w = vk_->make_weight_buf(std::max<VkDeviceSize>(16ULL, host_w_u.size() * 4ULL), up_usage);
        b_b = vk_->make_weight_buf(std::max<VkDeviceSize>(16ULL, host_b.size() * 4ULL), up_usage);
        vk_->upload_chunked(b_w, host_w_u.data(), host_w_u.size() * 4ULL);
        vk_->upload_chunked(b_b, host_b.data(), host_b.size() * 4ULL);

        loaded = true;
        encoder_loaded = load_encoder;
        printf("[QWEN21-VAE] Loaded %zu tensors (enc=%s, %.1f MiB packed FP16 weights + %.2f MiB FP32 bias/gamma)\n",
               ordered.size(), load_encoder ? "ON" : "OFF",
               (double)host_w_u.size() * 4.0 / 1048576.0,
               (double)host_b.size() * 4.0 / 1048576.0);
        fflush(stdout);
        return true;
    }

    // Internal GPU dispatch helpers (must be called between vk_->begin_cmd() and vk_->submit_and_wait())
    void cmd_copy(const VkBuf& src, const VkBuf& dst, VkDeviceSize bytes) {
        vk_->transfer_barrier();
        VkBufferCopy cp{0, 0, bytes};
        vkCmdCopyBuffer(vk_->cmd, src.buf, dst.buf, 1, &cp);
        vk_->transfer_barrier();
    }

    void cmd_rmsnorm(const VkPipe& p, uint32_t C, uint32_t h, uint32_t w, const std::string& base, bool silu) {
        PC pc{0u, C, C, h, w, gb(base + ".gamma"), 0u, 0u, silu ? 1u : 0u, QWEN21_VAE_NORM_EPS, h, w, 0u, 0u};
        vk_->dispatch(p, &pc, sizeof(pc), (h * w + 127u) / 128u);
        vk_->barrier();
    }

    void cmd_conv3(const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
        PC pc{1u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w, 0u, 0u};
        vkCmdBindPipeline(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(vk_->cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(vk_->cmd, (w + 15u) / 16u, (h + 7u) / 8u, (Co + 31u) / 32u);
        vk_->barrier();
    }

    void cmd_conv1(const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
        PC pc{2u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w, 0u, 0u};
        vk_->dispatch2d(p, &pc, sizeof(pc), (h * w + 127u) / 128u, (Co + 15u) / 16u);
        vk_->barrier();
    }

    void cmd_up_conv3_dup(const VkPipe& p, uint32_t C, uint32_t C_copy, uint32_t ft, uint32_t h, uint32_t w, const std::string& base) {
        uint32_t ho = h * 2u, wo = w * 2u;
        uint32_t flags = 2u | ((ft & 3u) << 2u);
        PC pc{3u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, flags, 0.0f, ho, wo, C_copy, 0u};
        vkCmdBindPipeline(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(vk_->cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(vk_->cmd, (wo + 15u) / 16u, (ho + 7u) / 8u, (C + 31u) / 32u);
        vk_->barrier();
    }

    void cmd_down_conv3_avg(const VkPipe& p, uint32_t C, uint32_t C_copy, uint32_t ft, uint32_t h, uint32_t w, const std::string& base) {
        uint32_t ho = h / 2u, wo = w / 2u;
        uint32_t flags = 2u | ((ft & 3u) << 2u);
        PC pc{4u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, flags, 0.0f, ho, wo, C_copy, 0u};
        vkCmdBindPipeline(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(vk_->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(vk_->cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(vk_->cmd, (wo + 7u) / 8u, (ho + 7u) / 8u, (C + 31u) / 32u);
        vk_->barrier();
    }

    // Input & output in b_a. Safe across all decoder & encoder stages (including 288->144 @ 1024^2).
    void cmd_resblock(uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base) {
        cmd_rmsnorm(p_a_b_c, Ci, h, w, base + ".residual.0", true);          // b_a -> b_b_act
        cmd_conv3(p_b_c_a, Ci, Co, h, w, base + ".residual.2", false);         // b_b_act -> b_c
        cmd_rmsnorm(p_c_b_a, Co, h, w, base + ".residual.3", true);          // b_c -> b_b_act
        if (Ci != Co) {
            cmd_conv3(p_b_c_a, Co, Co, h, w, base + ".residual.6", false);     // b_b_act -> b_c
            cmd_conv1(p_a_b_c, Ci, Co, h, w, base + ".shortcut", true);        // b_a + aux(b_c) -> b_b_act
            cmd_copy(b_b_act, b_a, (VkDeviceSize)Co * h * w * 4ULL);
        } else {
            cmd_conv3(p_b_c_a, Co, Co, h, w, base + ".residual.6", true);      // b_b_act + aux(b_a) -> b_c
            cmd_copy(b_c, b_a, (VkDeviceSize)Co * h * w * 4ULL);
        }
    }

    // Input & output in b_a. Uses b_q, b_k, b_v for O(1)-memory single-head Flash self-attention.
    void cmd_attn_block(uint32_t C, uint32_t h, uint32_t w, const std::string& base) {
        const uint32_t hw = h * w;
        const VkDeviceSize bytes = (VkDeviceSize)C * hw * 4ULL;
        cmd_rmsnorm(p_a_b_c, C, h, w, base + ".norm", false);                  // b_a -> b_b_act
        // to_qkv: 1x1 conv C -> 3*C (b_b_act -> b_c). Check b_c size!
        // At latent resolution (h_lat, w_lat): 3*1152*hw <= 3456/256 * (h/16)*(w/16) << 144*H*W always!
        cmd_conv1(p_b_c_a, C, 3u * C, h, w, base + ".to_qkv", false);          // b_b_act -> b_c
        auto extract = [&](const VkPipe& pt, uint32_t src_off) {
            PC tpc{6u, C, C, h, w, 0u, 0u, src_off, 0u, 0.0f, h, w, 0u, 0u};
            vk_->dispatch(pt, &tpc, sizeof(tpc), (C * hw + 127u) / 128u);
            vk_->barrier();
        };
        extract(p_a_q, 0u);
        extract(p_a_k, C * hw);
        extract(p_a_v, 2u * C * hw);
        // Flash single-head attention: b_q, b_k, b_v -> b_b_act (HWC)
        {
            PC apc{5u, C, C, h, w, 0u, 0u, 0u, 0u, 1.0f / std::sqrt((float)C), h, w, 0u, 0u};
            vk_->dispatch(p_attn, &apc, sizeof(apc), (hw + 3u) / 4u);
            vk_->barrier();
        }
        // Transpose HWC -> NCHW: b_b_act -> b_c
        {
            PC tpc{6u, C, C, h, w, 0u, 0u, 0u, 1u, 0.0f, h, w, 0u, 0u};
            vk_->dispatch(p_b_a_attn_out, &tpc, sizeof(tpc), (C * hw + 127u) / 128u);
            vk_->barrier();
        }
        // proj(b_c) + residual(b_a) -> b_b_act, copy -> b_a
        cmd_conv1(p_c_b_a, C, C, h, w, base + ".proj", true);
        cmd_copy(b_b_act, b_a, bytes);
    }

    // Decode normalized latent `[64, H_lat, W_lat]` (NCHW float32) -> `out_rgba` `[H, W, 4]` uint8 (interleaved RGBA)
    bool decode(const std::vector<float>& latent_nchw, int lat_h, int lat_w,
                std::vector<uint8_t>& out_rgba, int& out_w, int& out_h, double* out_ms = nullptr) {
        if (!loaded || !vk_ || !vk_->dev || lat_h <= 0 || lat_w <= 0) return false;
        const size_t expected = (size_t)QWEN21_VAE_Z_DIM * (size_t)lat_h * (size_t)lat_w;
        if (latent_nchw.size() != expected) {
            fprintf(stderr, "[QWEN21-VAE ERR] decode expected %zu latent floats, got %zu\n", expected, latent_nchw.size());
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t H = (uint32_t)(lat_h * QWEN21_VAE_SPATIAL_FACTOR);
        const uint32_t W = (uint32_t)(lat_w * QWEN21_VAE_SPATIAL_FACTOR);
        if (!ensure_workspace(H, W)) return false;

        std::vector<float> z_vae(expected);
        qwen21_vae_ref::denorm_latents(latent_nchw.data(), lat_h, lat_w, z_vae.data());
        vk_->upload_chunked(b_a, z_vae.data(), expected * 4ULL);

        uint32_t ch = (uint32_t)lat_h, cw = (uint32_t)lat_w;
        vk_->begin_cmd();
        // conv2 (1x1, 64->64) + decoder.conv1 (3x3, 64->1152)
        cmd_conv1(p_a_b_c, 64u, 64u, ch, cw, "conv2", false);
        cmd_conv3(p_b_a_c, 64u, 1152u, ch, cw, "decoder.conv1", false);

        // middle
        cmd_resblock(1152u, 1152u, ch, cw, "decoder.middle.0");
        cmd_attn_block(1152u, ch, cw, "decoder.middle.1");
        cmd_resblock(1152u, 1152u, ch, cw, "decoder.middle.2");

        // upsamples.0..4 (exact WanVAE dim_mult={1,2,4,8,8}, dec_dim=144, temperal_upsample={true,true,true,false})
        static constexpr uint32_t UP_CIN[5]  = {1152u, 1152u, 1152u, 576u, 288u};
        static constexpr uint32_t UP_COUT[5] = {1152u, 1152u,  576u, 288u, 144u};
        static constexpr uint32_t UP_FT[5]   = {   2u,    2u,    2u,   1u,   1u};
        static constexpr bool     UP_FLAG[5] = { true,  true,  true, true, false};

        for (int s = 0; s < 5; ++s) {
            const std::string pfx = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
            if (UP_FLAG[s]) {
                cmd_copy(b_a, b_copy, (VkDeviceSize)UP_CIN[s] * ch * cw * 4ULL);
            }
            cmd_resblock(UP_CIN[s],  UP_COUT[s], ch, cw, pfx + "0");
            cmd_resblock(UP_COUT[s], UP_COUT[s], ch, cw, pfx + "1");
            cmd_resblock(UP_COUT[s], UP_COUT[s], ch, cw, pfx + "2");
            if (UP_FLAG[s]) {
                // Fused 2x nearest upsample + Conv2d 3x3 + DupUp3D(b_copy) -> b_b_act, then copy -> b_a
                cmd_up_conv3_dup(p_a_cp_b, UP_COUT[s], UP_CIN[s], UP_FT[s], ch, cw, pfx + "3.resample.1");
                ch *= 2u; cw *= 2u;
                cmd_copy(b_b_act, b_a, (VkDeviceSize)UP_COUT[s] * ch * cw * 4ULL);
            }
        }

        // head.0 (RMS_norm 144 + SiLU) + head.2 (Conv2d 3x3 144->4)
        cmd_rmsnorm(p_a_b_c, 144u, ch, cw, "decoder.head.0", true);
        cmd_conv3(p_b_c_a, 144u, 4u, ch, cw, "decoder.head.2", false);
        vk_->transfer_barrier();
        VkBufferCopy cp_out{0, 0, (VkDeviceSize)4u * ch * cw * 4ULL};
        vkCmdCopyBuffer(vk_->cmd, b_c.buf, b_rb.buf, 1, &cp_out);
        vk_->submit_and_wait();

        const float* p = (const float*)b_rb.mapped;
        const size_t hw = (size_t)H * (size_t)W;
        out_rgba.resize(hw * 4u);
        for (size_t i = 0; i < hw; ++i) {
            for (int c = 0; c < 4; ++c) {
                float v = (p[(size_t)c * hw + i] + 1.0f) * 0.5f;
                if (!(v >= 0.0f)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                out_rgba[i * 4u + c] = (uint8_t)std::lrintf(v * 255.0f);
            }
        }
        out_w = (int)W;
        out_h = (int)H;
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    // Encode input RGBA image `[H, W, 4]` uint8 ([-1, 1] normalized) -> normalized latent `[64, H_lat, W_lat]`
    bool encode(const uint8_t* rgba, int img_w, int img_h,
                std::vector<float>& out_latent_nchw, int& out_lat_h, int& out_lat_w, double* out_ms = nullptr) {
        if (!loaded || !encoder_loaded || !vk_ || !vk_->dev || !rgba) return false;
        if (img_w <= 0 || img_h <= 0 ||
            (img_w % QWEN21_VAE_SPATIAL_FACTOR) != 0 || (img_h % QWEN21_VAE_SPATIAL_FACTOR) != 0) {
            fprintf(stderr, "[QWEN21-VAE ERR] encode requires dimensions divisible by %d (got %dx%d)\n",
                    QWEN21_VAE_SPATIAL_FACTOR, img_w, img_h);
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t H = (uint32_t)img_h;
        const uint32_t W = (uint32_t)img_w;
        if (!ensure_workspace(H, W)) return false;

        // Pack interleaved RGBA8 -> NCHW FP32 in [-1, 1]
        const size_t hw = (size_t)H * (size_t)W;
        std::vector<float> img_nchw(4u * hw);
        for (size_t i = 0; i < hw; ++i) {
            for (int c = 0; c < 4; ++c) {
                img_nchw[(size_t)c * hw + i] = ((float)rgba[i * 4u + c] / 255.0f) * 2.0f - 1.0f;
            }
        }
        vk_->upload_chunked(b_a, img_nchw.data(), img_nchw.size() * 4ULL);

        uint32_t ch = H, cw = W;
        vk_->begin_cmd();
        // encoder.conv1 (3x3, 4->96)
        cmd_conv3(p_a_b_c, 4u, 96u, ch, cw, "encoder.conv1", false);
        cmd_copy(b_b_act, b_a, (VkDeviceSize)96u * ch * cw * 4ULL);

        // downsamples.0..4 (exact WanVAE dim=96, dim_mult={1,2,4,8,8}, temperal_downsample={false,true,true,true})
        // NOTE: In Down_ResidualBlock (wan_vae.hpp:478,518), avg_shortcut runs on ALL 5 stages INCLUDING stage 4!
        static constexpr uint32_t DN_CIN[5]  = { 96u,  96u, 192u, 384u, 768u};
        static constexpr uint32_t DN_COUT[5] = { 96u, 192u, 384u, 768u, 768u};
        static constexpr uint32_t DN_FT[5]   = {  1u,   2u,   2u,   2u,   1u};
        static constexpr bool     DN_FLAG[5] = {true, true, true, true, false};

        for (int s = 0; s < 5; ++s) {
            const std::string pfx = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
            cmd_copy(b_a, b_copy, (VkDeviceSize)DN_CIN[s] * ch * cw * 4ULL);
            cmd_resblock(DN_CIN[s],  DN_COUT[s], ch, cw, pfx + "0");
            cmd_resblock(DN_COUT[s], DN_COUT[s], ch, cw, pfx + "1");
            if (DN_FLAG[s]) {
                // Fused AsymPad(0,1,0,1) + Conv2d 3x3 s=2 + AvgDown3D(b_copy) -> b_b_act, copy -> b_a
                cmd_down_conv3_avg(p_a_cp_b, DN_COUT[s], DN_CIN[s], DN_FT[s], ch, cw, pfx + "2.resample.1");
                ch /= 2u; cw /= 2u;
                cmd_copy(b_b_act, b_a, (VkDeviceSize)DN_COUT[s] * ch * cw * 4ULL);
            } else {
                // Stage 4: AvgDown3D(768->768, ft=1, fs=1) is exact identity skip (x = x + x_copy)
                PC rpc{7u, DN_COUT[s], DN_COUT[s], ch, cw, 0u, 0u, 0u, 0u, 0.0f, ch, cw, 0u, 0u};
                vk_->dispatch(p_a_cp_b, &rpc, sizeof(rpc), (DN_COUT[s] * ch * cw + 127u) / 128u);
                vk_->barrier();
                cmd_copy(b_b_act, b_a, (VkDeviceSize)DN_COUT[s] * ch * cw * 4ULL);
            }
        }

        // middle
        cmd_resblock(768u, 768u, ch, cw, "encoder.middle.0");
        cmd_attn_block(768u, ch, cw, "encoder.middle.1");
        cmd_resblock(768u, 768u, ch, cw, "encoder.middle.2");

        // head.0 (RMS_norm 768 + SiLU) + head.2 (Conv2d 3x3 768->128) + conv1 (1x1 128->128)
        cmd_rmsnorm(p_a_b_c, 768u, ch, cw, "encoder.head.0", true);
        cmd_conv3(p_b_c_a, 768u, 128u, ch, cw, "encoder.head.2", false);
        cmd_conv1(p_c_b_a, 128u, 128u, ch, cw, "conv1", false);

        // Take first 64 channels (mu) and normalize
        const size_t mu_elems = (size_t)QWEN21_VAE_Z_DIM * (size_t)ch * (size_t)cw;
        vk_->transfer_barrier();
        VkBufferCopy cp_mu{0, 0, (VkDeviceSize)mu_elems * 4ULL};
        vkCmdCopyBuffer(vk_->cmd, b_b_act.buf, b_rb.buf, 1, &cp_mu);
        vk_->submit_and_wait();

        out_lat_h = (int)ch;
        out_lat_w = (int)cw;
        out_latent_nchw.resize(mu_elems);
        qwen21_vae_ref::norm_latents((const float*)b_rb.mapped, out_lat_h, out_lat_w, out_latent_nchw.data());
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    // Clean pure-C++ PNG writer supporting both RGB (3ch) and RGBA (4ch) (CRC32 + zlib-stored, zero external deps!)
    static bool write_png_rgba(const std::string& path, const uint8_t* rgba, int w, int h, bool keep_alpha = false) {
        auto png = encode_png_rgba_mem(rgba, w, h, keep_alpha);
        if (png.empty()) return false;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        bool ok = (std::fwrite(png.data(), 1, png.size(), f) == png.size());
        std::fclose(f);
        return ok;
    }
};

} // namespace orochi
