#pragma once
// dit_flux3_engine.hpp — BLACKADDER v2.2 Native Zero-ROCm Vulkan 1.2 FLUX.3-Image-Klein DiT Engine
// Ground-truth verified line-by-line against ComfyUI:
//   - comfy/ldm/flux3/model.py (43-block parallel Attn+SwiGLU DiT: 5 image + 5 image_cond + 5 txt + 28 single_blocks,
//     shared early_stream_modulations & single_stream_modulations, flow_map ref_time_in step-distilled support)
//   - comfy/ldm/flux/layers.py & math.py (EmbedND 4-axis interleaved RoPE axes=[32,32,32,32] theta=10000,
//     timestep_embedding time_factor=1000.0, Modulation shift/scale/gate, LastLayer)
//   - comfy/text_encoders/flux.py (Qwen3-VL-4B 8-layer concat [4,8,12,16,20,24,28,32], mult-of-80 right-pad 151643)
//   - comfy/model_sampling.py & samplers.py (ModelSamplingFlux shift=1.93586 + simple_scheduler + CONST Euler)
// Supports all 3 local Flux3 GGUFs (sd-Q4_K_M, sd-Q8_0, base Q8_0), FP32 JIT LoRA fusion (Diffusers & Comfy keys),
// and native --ref image_cond I2I conditioning via Flux2Vae encoder/decoder.
#include "lora_jit.hpp"
#include "vae_flux2_2d.hpp"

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
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {

// --- Ground-truth FLUX.3-Image-Klein math helpers (shared verbatim with tests/test_flux3_dit.cpp) ---

static constexpr float FLUX3_DEFAULT_SHIFT    = 1.93586f; // ln(6.93) per ComfyUI supported_models.py:853
static constexpr int   FLUX3_PAD_TOKEN_ID     = 151643;   // Qwen3-VL <|endoftext|>
static constexpr int   FLUX3_PAD_MULTIPLE     = 80;       // Flux3Tokenizer right-pads to multiple of 80
static constexpr int   FLUX3_TE_LAYERS[8]     = {3, 7, 11, 15, 19, 23, 27, 31}; // outputs before layers {4,8,12,16,20,24,28,32}

static inline std::string flux3_prompt_wrap(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

// Exact comfy/model_sampling.py:413-414 flux_time_shift(mu, sigma=1.0, t)
static inline float flux3_time_shift(float mu, float t) {
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    double em = std::exp((double)mu);
    return (float)(em / (em + (1.0 / (double)t - 1.0)));
}

// Exact ModelSamplingFlux(timesteps=10000, shift=1.93586) + simple_scheduler(steps)
static inline std::vector<float> flux3_build_sigmas(int steps, float shift = FLUX3_DEFAULT_SHIFT) {
    std::vector<float> sigmas;
    if (steps <= 0) {
        sigmas.push_back(1.0f);
        return sigmas;
    }
    constexpr int TIMESTEPS = 10000;
    sigmas.reserve((size_t)steps + 1u);
    double ss = (double)TIMESTEPS / (double)steps;
    for (int x = 0; x < steps; ++x) {
        int off = (int)((double)x * ss);
        int idx = TIMESTEPS - 1 - off;
        if (idx < 0) idx = 0;
        float t = (float)(idx + 1) / (float)TIMESTEPS;
        sigmas.push_back(flux3_time_shift(shift, t));
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

// Exact comfy/ldm/flux/layers.py:32-48 timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0)
static inline void flux3_timestep_embed(float sigma, int dim, float* out,
                                        int max_period = 10000, float time_factor = 1000.0f) {
    float t = sigma * time_factor;
    int half = dim / 2;
    float log_mp = std::log((float)max_period);
    for (int j = 0; j < half; ++j) {
        float freq = std::exp(-log_mp * (float)j / (float)half);
        float arg = t * freq;
        out[j]        = std::cos(arg);
        out[j + half] = std::sin(arg);
    }
    if ((dim & 1) != 0) out[2 * half] = 0.0f;
}

static inline float flux3_silu(float x) {
    return x / (1.0f + std::exp(-std::max(-80.0f, std::min(80.0f, x))));
}

// Exact Flux3 image_ids(h, w, index): (t=0, row*0.5, col*0.5, l=index)
static inline std::vector<std::array<float, 4>> flux3_image_ids(int h, int w, float index, float rope_scale = 0.5f) {
    std::vector<std::array<float, 4>> ids;
    ids.reserve((size_t)h * (size_t)w);
    for (int r = 0; r < h; ++r) {
        float pr = (float)r * rope_scale;
        for (int c = 0; c < w; ++c) {
            ids.push_back({0.0f, pr, (float)c * rope_scale, index});
        }
    }
    return ids;
}

// Exact Flux3 ref_ids(ref_shapes): reference i gets l = -1 - i
static inline std::vector<std::array<float, 4>> flux3_ref_ids(const std::vector<std::pair<int, int>>& ref_shapes,
                                                              float rope_scale = 0.5f) {
    std::vector<std::array<float, 4>> ids;
    for (size_t i = 0; i < ref_shapes.size(); ++i) {
        auto part = flux3_image_ids(ref_shapes[i].first, ref_shapes[i].second, -1.0f - (float)i, rope_scale);
        ids.insert(ids.end(), part.begin(), part.end());
    }
    return ids;
}

// Exact Flux3 text_ids(length): (0, 0, 0, 0..length-1)
static inline std::vector<std::array<float, 4>> flux3_text_ids(int length) {
    std::vector<std::array<float, 4>> ids((size_t)std::max(0, length));
    for (int i = 0; i < length; ++i) ids[(size_t)i] = {0.0f, 0.0f, 0.0f, (float)i};
    return ids;
}

// Exact 4-axis EmbedND interleaved RoPE table builder (axes_dim={32,32,32,32}, theta=10000.0, float64 omega)
// Output: [T, head_dim] laid out as (cos0, sin0, cos1, sin1, ...) per token.
static inline void flux3_build_rope_table(const std::vector<std::array<float, 4>>& ids,
                                          const int axes_dim[4], float theta,
                                          std::vector<float>& out_cs) {
    const int head_dim = axes_dim[0] + axes_dim[1] + axes_dim[2] + axes_dim[3];
    const size_t T = ids.size();
    out_cs.assign(T * (size_t)head_dim, 0.0f);

    std::vector<double> omega[4];
    for (int a = 0; a < 4; ++a) {
        int hd = axes_dim[a] / 2;
        omega[a].resize((size_t)hd);
        for (int j = 0; j < hd; ++j) {
            double sc = (2.0 * (double)j) / (double)axes_dim[a];
            omega[a][(size_t)j] = 1.0 / std::pow((double)theta, sc);
        }
    }
    for (size_t t = 0; t < T; ++t) {
        float* dst = out_cs.data() + t * (size_t)head_dim;
        int pair_off = 0;
        for (int a = 0; a < 4; ++a) {
            int hd = axes_dim[a] / 2;
            double p = (double)ids[t][(size_t)a];
            for (int j = 0; j < hd; ++j) {
                double ang = p * omega[a][(size_t)j];
                dst[(pair_off + j) * 2 + 0] = (float)std::cos(ang);
                dst[(pair_off + j) * 2 + 1] = (float)std::sin(ang);
            }
            pair_off += hd;
        }
    }
}

static inline void flux3_rope_apply_ref(const float* x, const float* cs, float* out, int head_dim) {
    int half = head_dim / 2;
    for (int k = 0; k < half; ++k) {
        float x0 = x[2 * k], x1 = x[2 * k + 1];
        float c = cs[2 * k], s = cs[2 * k + 1];
        out[2 * k]     = x0 * c - x1 * s;
        out[2 * k + 1] = x0 * s + x1 * c;
    }
}

// Exact FLUX.3 AdaLN-Zero modulated LayerNorm (no affine, eps=1e-6): LayerNorm(x) * (1 + scale) + shift
static inline void flux3_adaln_modulate_ref(const float* x, const float* shift, const float* scale,
                                            float* out, int H, float eps = 1e-6f) {
    double sum = 0.0;
    for (int i = 0; i < H; ++i) sum += (double)x[i];
    float mean = (float)(sum / (double)H);
    double var = 0.0;
    for (int i = 0; i < H; ++i) {
        double d = (double)x[i] - (double)mean;
        var += d * d;
    }
    float inv = 1.0f / std::sqrt((float)(var / (double)H) + eps);
    for (int i = 0; i < H; ++i) {
        out[i] = ((x[i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
    }
}

// Exact ComfyUI _swiglu_eager: gate, up = x.chunk(2, dim=-1); return silu(gate) * up
static inline void flux3_swiglu_packed_ref(const float* mlp_2f, float* out_f, int F) {
    for (int i = 0; i < F; ++i) {
        out_f[i] = flux3_silu(mlp_2f[i]) * mlp_2f[F + i];
    }
}

// Exact FLUX.3 parallel residual (RAW gate, NO tanh!): x + (attn_out + mlp_out) * gate
static inline void flux3_parallel_residual_ref(const float* x, const float* attn, const float* mlp,
                                               const float* gate, float* out, int H) {
    for (int i = 0; i < H; ++i) {
        out[i] = x[i] + (attn[i] + mlp[i]) * gate[i];
    }
}

// Exact 1x1 patchify: NCHW [C, H, W] -> token-major [H*W, C]
static inline void flux3_patchify_1x1(const float* nchw, int C, int H, int W, std::vector<float>& out_tok) {
    const int HW = H * W;
    out_tok.resize((size_t)HW * (size_t)C);
    for (int t = 0; t < HW; ++t) {
        float* dst = out_tok.data() + (size_t)t * (size_t)C;
        for (int c = 0; c < C; ++c) dst[c] = nchw[(size_t)c * (size_t)HW + (size_t)t];
    }
}

// Exact 1x1 unpatchify: token-major [H*W, C] -> NCHW [C, H, W]
static inline void flux3_unpatchify_1x1(const float* tok, int C, int H, int W, std::vector<float>& out_nchw) {
    const int HW = H * W;
    out_nchw.resize((size_t)C * (size_t)HW);
    for (int t = 0; t < HW; ++t) {
        const float* src = tok + (size_t)t * (size_t)C;
        for (int c = 0; c < C; ++c) out_nchw[(size_t)c * (size_t)HW + (size_t)t] = src[c];
    }
}

// Generate all LoRA lookup aliases for a FLUX.3 GGUF tensor name:
//   1. Exact GGUF name (e.g. "content_mode_blocks.image.0.q_proj.weight")
//   2. Comfy/ai-toolkit name ("diffusion_model." + GGUF name, e.g. flux3-klein-consistency.safetensors)
//   3. Diffusers PEFT name (e.g. "transformer.mode_blocks.image.0.attn.to_q.weight", flux3-klein-angles.safetensors)
static inline std::vector<std::string> flux3_lora_aliases(const std::string& gguf_name) {
    std::vector<std::string> out;
    out.push_back(gguf_name);
    out.push_back("diffusion_model." + gguf_name);

    auto map_op = [](const std::string& op) -> std::string {
        if (op == "q_proj.weight")   return "attn.to_q.weight";
        if (op == "k_proj.weight")   return "attn.to_k.weight";
        if (op == "v_proj.weight")   return "attn.to_v.weight";
        if (op == "attn_out.weight") return "attn.to_out.0.weight";
        if (op == "mlp_in.weight")   return "ff.linear_in.weight";
        if (op == "mlp_out.weight")  return "ff.linear_out.weight";
        return "";
    };

    auto try_pfx = [&](const char* src_pfx, const char* dst_pfx) {
        size_t plen = std::strlen(src_pfx);
        if (gguf_name.compare(0, plen, src_pfx) != 0) return;
        size_t dot = gguf_name.find('.', plen);
        if (dot == std::string::npos) return;
        std::string idx_s = gguf_name.substr(plen, dot - plen);
        std::string op_s  = gguf_name.substr(dot + 1);
        std::string mapped = map_op(op_s);
        if (!mapped.empty()) {
            out.push_back(std::string(dst_pfx) + idx_s + "." + mapped);
        }
    };

    try_pfx("content_mode_blocks.image.",      "transformer.mode_blocks.image.");
    try_pfx("content_mode_blocks.image_cond.", "transformer.mode_blocks.image_cond.");
    try_pfx("txt_mode_blocks.",                "transformer.txt_mode_blocks.");
    try_pfx("single_blocks.",                  "transformer.single_transformer_blocks.");
    return out;
}

// Fast (<1 ms) GGUF header auto-detection for FLUX.3-Image-Klein (Base & Step-Distilled Flow-Map)
static inline bool is_flux3_dit_gguf(const std::string& path) {
    if (path.empty() || !gguf::is_gguf_spec(path)) return false;
    gguf::GgufIndex idx;
    if (!gguf::parse_single_gguf_header(path, 0, false, idx)) return false;
    return idx.has_tensor("content_mode_blocks.image.0.attn_out.weight") &&
           idx.has_tensor("single_stream_modulations.txt.lin.weight");
}

// Bilinearly resize RGB24 buffer (sw, sh) -> (dst_w, dst_h)
static inline void flux3_resize_rgb_bilinear(const unsigned char* src, int sw, int sh,
                                             int dst_w, int dst_h, std::vector<uint8_t>& out_rgb) {
    out_rgb.resize((size_t)dst_w * (size_t)dst_h * 3u);
    if (sw == dst_w && sh == dst_h) {
        std::memcpy(out_rgb.data(), src, out_rgb.size());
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
            for (int c = 0; c < 3; ++c) {
                float v00 = (float)src[((size_t)y0 * (size_t)sw + (size_t)x0) * 3u + (size_t)c];
                float v01 = (float)src[((size_t)y0 * (size_t)sw + (size_t)x1) * 3u + (size_t)c];
                float v10 = (float)src[((size_t)y1 * (size_t)sw + (size_t)x0) * 3u + (size_t)c];
                float v11 = (float)src[((size_t)y1 * (size_t)sw + (size_t)x1) * 3u + (size_t)c];
                float v0 = v00 + (v01 - v00) * wx;
                float v1 = v10 + (v11 - v10) * wx;
                float v  = v0 + (v1 - v0) * wy;
                out_rgb[((size_t)y * (size_t)dst_w + (size_t)x) * 3u + (size_t)c] =
                    (uint8_t)std::max(0, std::min(255, (int)std::lround(v)));
            }
        }
    }
}

// Decode PNG/JPG/WEBP/GIF/BMP from in-memory bytes via stb_image.h and bilinearly resize to (dst_w, dst_h) RGB24
static inline bool flux3_load_image_rgb_mem(const uint8_t* data, size_t len, int dst_w, int dst_h,
                                            std::vector<uint8_t>& out_rgb, std::string& out_err) {
    if (!data || len == 0 || len > (size_t)INT32_MAX) {
        out_err = "Empty or oversized in-memory reference image";
        return false;
    }
    int sw = 0, sh = 0, comp = 0;
    unsigned char* src = stbi_load_from_memory(data, (int)len, &sw, &sh, &comp, 3);
    if (!src || sw <= 0 || sh <= 0) {
        out_err = "Failed decoding in-memory reference image";
        if (src) stbi_image_free(src);
        return false;
    }
    flux3_resize_rgb_bilinear(src, sw, sh, dst_w, dst_h, out_rgb);
    stbi_image_free(src);
    return true;
}

// Load PNG/JPG/BMP from CLI path via stb_image.h and bilinearly resize to exact (dst_w, dst_h) RGB24
static inline bool flux3_load_image_rgb(const std::string& path, int dst_w, int dst_h,
                                        std::vector<uint8_t>& out_rgb, std::string& out_err) {
    int sw = 0, sh = 0, comp = 0;
    unsigned char* src = stbi_load(path.c_str(), &sw, &sh, &comp, 3);
    if (!src || sw <= 0 || sh <= 0) {
        out_err = "Failed loading reference image: " + path;
        if (src) stbi_image_free(src);
        return false;
    }
    flux3_resize_rgb_bilinear(src, sw, sh, dst_w, dst_h, out_rgb);
    stbi_image_free(src);
    return true;
}

struct Flux3Config {
    int   in_channels         = 128;
    int   hidden_size         = 3072;
    int   head_dim            = 128;
    int   num_heads           = 24;
    int   mlp_hidden          = 9216;
    int   txt_in_dim          = 20480; // 8 * 2560 (Qwen3-VL-4B)
    int   depth               = 5;
    int   depth_single_blocks = 28;
    int   vae_scale_factor    = 16;
    bool  flow_map            = false; // true for flux3_image_klein_sd-* (ref_time_in present)
    bool  fused_qkv           = false;
    float norm_eps            = 1e-6f;
    float rope_theta          = 10000.0f;
    float image_rope_scale    = 0.5f;
    int   axes_dim[4]         = {32, 32, 32, 32};
};

struct Flux3Mat {
    S4Matrix m{};
    bool is_s8 = false;
};

struct Flux3BlockMats {
    Flux3Mat q_proj{}, k_proj{}, v_proj{}, attn_out{};
    Flux3Mat mlp_in{}, mlp_out{};
    uint32_t norm_q_v4 = 0, norm_k_v4 = 0;
};

class Flux3DiTEngine {
public:
    Flux3Config cfg{};
    bool loaded  = false;
    bool use_idp = false;
    std::string lora_summary;

    // Weight GPU buffers (2 slabs max 3.5 GiB each -> stays strictly < 4 GiB Vulkan maxStorageBufferRange even on 6.07 GB Q8_0!)
    static constexpr int      MAX_WEIGHT_SLABS = 2;
    static constexpr uint64_t MAX_SLAB_BYTES   = 3758096384ULL; // 3.5 GiB
    VkBuf b_s4[MAX_WEIGHT_SLABS]{}, b_s8[MAX_WEIGHT_SLABS]{}, b_f32{};
    // 6 global modulation matrices [3072 -> 9216]:
    //   0=early.image, 1=early.image_cond, 2=early.txt, 3=single.image, 4=single.image_cond, 5=single.txt
    Flux3Mat m_mods[6]{};
    std::vector<Flux3BlockMats> img_blocks;
    std::vector<Flux3BlockMats> ref_blocks;
    std::vector<Flux3BlockMats> txt_blocks;
    std::vector<Flux3BlockMats> single_blocks;

    // Small/once-per-step host FP32 weights (100% lossless)
    std::vector<float> h_emb_img_w;      // [3072, 128]
    std::vector<float> h_emb_ref_w;      // [3072, 128]
    std::vector<float> h_txt_in_w;       // [3072, 20480]
    std::vector<float> h_time_in0_w;     // [3072, 256]
    std::vector<float> h_time_in1_w;     // [3072, 3072]
    std::vector<float> h_reftime_in0_w;  // [3072, 256] (flow_map only)
    std::vector<float> h_reftime_in1_w;  // [3072, 3072] (flow_map only)
    std::vector<float> h_last_mod_w;     // [6144, 3072]
    std::vector<float> h_last_lin_w;     // [128, 3072]

    // Activation workspace GPU buffers
    uint32_t cap_T = 0, cap_N_img = 0, cap_T_txt = 0, cap_N_ref = 0, cap_rope_v4 = 0;
    VkBuf b_x{}, b_xn{}, b_q{}, b_k{}, b_v{}, b_aout{};
    VkBuf b_mlp{}, b_mlp_act{};
    VkBuf b_xq{}, b_xs{}, b_rope{};
    VkBuf b_temb{}, b_mod{}, b_last_mod{};
    VkBuf b_txt_in{}, b_txt_save{};
    VkBuf b_ref_in{}, b_ref_save{};
    VkBuf b_rb_final{};

    // Compute pipelines (strictly distinct bindings on every pipeline — zero aliasing!)
    VkPipe p_mod_ln{}, p_last_ln{}, p_par_res{};
    VkPipe p_rope_q{}, p_rope_k{}, p_attn{}, p_swiglu{};
    VkPipe p_copy_txt_in_x{}, p_copy_x_txt_save{}, p_copy_txt_save_x{};
    VkPipe p_copy_ref_in_x{}, p_copy_x_ref_save{}, p_copy_ref_save_x{};
    VkPipe p_qx_xn{}, p_qx_aout{}, p_qx_mlp{};
    VkPipe p_s4_q[MAX_WEIGHT_SLABS]{}, p_s4_k[MAX_WEIGHT_SLABS]{}, p_s4_v[MAX_WEIGHT_SLABS]{};
    VkPipe p_s4_mlp_in[MAX_WEIGHT_SLABS]{}, p_s4_attn_out[MAX_WEIGHT_SLABS]{}, p_s4_mlp_out[MAX_WEIGHT_SLABS]{}, p_s4_mod[MAX_WEIGHT_SLABS]{};
    VkPipe p_s8_q[MAX_WEIGHT_SLABS]{}, p_s8_k[MAX_WEIGHT_SLABS]{}, p_s8_v[MAX_WEIGHT_SLABS]{};
    VkPipe p_s8_mlp_in[MAX_WEIGHT_SLABS]{}, p_s8_attn_out[MAX_WEIGHT_SLABS]{}, p_s8_mlp_out[MAX_WEIGHT_SLABS]{}, p_s8_mod[MAX_WEIGHT_SLABS]{};

    struct DitPC {
        uint32_t mode, T, H, N, w_off, b_off, a_off, extra;
        float eps, alpha;
    };
    struct GemmPC  { uint32_t q, s, x_str, y_str, M, K, B; float sc; };
    struct GemvPC  { uint32_t q, s, xo, yo, M, K, add; float sc; };
    struct QuantPC { uint32_t x_str_v4, K, B, mode; };

    void free_workspace(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_mod_ln); eng.free_pipe(p_last_ln); eng.free_pipe(p_par_res);
        eng.free_pipe(p_rope_q); eng.free_pipe(p_rope_k); eng.free_pipe(p_attn); eng.free_pipe(p_swiglu);
        eng.free_pipe(p_copy_txt_in_x); eng.free_pipe(p_copy_x_txt_save); eng.free_pipe(p_copy_txt_save_x);
        eng.free_pipe(p_copy_ref_in_x); eng.free_pipe(p_copy_x_ref_save); eng.free_pipe(p_copy_ref_save_x);
        eng.free_pipe(p_qx_xn); eng.free_pipe(p_qx_aout); eng.free_pipe(p_qx_mlp);
        for (int s = 0; s < MAX_WEIGHT_SLABS; ++s) {
            eng.free_pipe(p_s4_q[s]); eng.free_pipe(p_s4_k[s]); eng.free_pipe(p_s4_v[s]);
            eng.free_pipe(p_s4_mlp_in[s]); eng.free_pipe(p_s4_attn_out[s]); eng.free_pipe(p_s4_mlp_out[s]); eng.free_pipe(p_s4_mod[s]);
            eng.free_pipe(p_s8_q[s]); eng.free_pipe(p_s8_k[s]); eng.free_pipe(p_s8_v[s]);
            eng.free_pipe(p_s8_mlp_in[s]); eng.free_pipe(p_s8_attn_out[s]); eng.free_pipe(p_s8_mlp_out[s]); eng.free_pipe(p_s8_mod[s]);
        }

        eng.free_buf(b_x); eng.free_buf(b_xn); eng.free_buf(b_q); eng.free_buf(b_k); eng.free_buf(b_v); eng.free_buf(b_aout);
        eng.free_buf(b_mlp); eng.free_buf(b_mlp_act);
        eng.free_buf(b_xq); eng.free_buf(b_xs); eng.free_buf(b_rope);
        eng.free_buf(b_temb); eng.free_buf(b_mod); eng.free_buf(b_last_mod);
        eng.free_buf(b_txt_in); eng.free_buf(b_txt_save);
        eng.free_buf(b_ref_in); eng.free_buf(b_ref_save);
        eng.free_buf(b_rb_final);
        cap_T = 0; cap_N_img = 0; cap_T_txt = 0; cap_N_ref = 0; cap_rope_v4 = 0;
    }

    void free_vulkan(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        free_workspace(eng);
        for (int s = 0; s < MAX_WEIGHT_SLABS; ++s) {
            eng.free_buf(b_s4[s]);
            eng.free_buf(b_s8[s]);
        }
        eng.free_buf(b_f32);
        img_blocks.clear(); ref_blocks.clear(); txt_blocks.clear(); single_blocks.clear();
        loaded = false;
    }

    static void cpu_linear_f32(const float* x, const float* w, float* y, int N, int M, int K, int threads = 8) {
        auto worker = [&](int t, int nw) {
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
            int r0 = (t * N) / nw, r1 = ((t + 1) * N) / nw;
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

    bool load(DenseVulkanEngine& eng, const std::string& gguf_path,
              const std::vector<std::string>& lora_specs, int threads = 8) {
        free_vulkan(eng);
        gguf::GgufIndex idx;
        if (!gguf::parse_single_gguf_header(gguf_path, 0, false, idx)) {
            fprintf(stderr, "[FLUX3 DIT ERR] Failed parsing GGUF header: %s\n", gguf_path.c_str());
            return false;
        }
        idx.files.push_back(gguf_path);

        // Auto-detect FLUX.3 dimensions from GGUF tensors (comfy/model_detection.py:263-272)
        cfg = Flux3Config{};
        if (auto it = idx.tensors.find("content_mode_blocks.image.0.attn_out.weight"); it != idx.tensors.end()) {
            cfg.hidden_size = (int)it->second.dims[0];
        }
        if (auto it = idx.tensors.find("content_mode_blocks.image.0.norm.query_norm.scale"); it != idx.tensors.end()) {
            cfg.head_dim = (int)it->second.dims[0];
        }
        if (auto it = idx.tensors.find("content_mode_blocks.image.0.mlp_out.weight"); it != idx.tensors.end()) {
            cfg.mlp_hidden = (int)it->second.dims[0];
        }
        if (auto it = idx.tensors.find("emb_in.image.weight"); it != idx.tensors.end()) {
            cfg.in_channels = (int)it->second.dims[0];
        }
        if (auto it = idx.tensors.find("txt_in.weight"); it != idx.tensors.end()) {
            cfg.txt_in_dim = (int)it->second.dims[0];
        }
        cfg.num_heads = cfg.hidden_size / cfg.head_dim;
        cfg.flow_map  = idx.has_tensor("ref_time_in.in_layer.weight");
        cfg.fused_qkv = idx.has_tensor("single_blocks.0.qkv.weight");

        auto count_pfx = [&](const std::string& pfx) -> int {
            int max_i = -1;
            for (const auto& kv : idx.tensors) {
                if (kv.first.compare(0, pfx.size(), pfx) == 0) {
                    max_i = std::max(max_i, std::atoi(kv.first.c_str() + pfx.size()));
                }
            }
            return max_i + 1;
        };
        int d_txt = count_pfx("txt_mode_blocks.");
        int d_sng = count_pfx("single_blocks.");
        if (d_txt > 0) cfg.depth = d_txt;
        if (d_sng > 0) cfg.depth_single_blocks = d_sng;

        if (cfg.head_dim != 128 || (cfg.hidden_size % 128) != 0 || (cfg.mlp_hidden % 128) != 0 ||
            cfg.depth <= 0 || cfg.depth_single_blocks <= 0) {
            fprintf(stderr, "[FLUX3 DIT ERR] Unsupported dims: H=%d F=%d D=%d depth=%d single=%d\n",
                    cfg.hidden_size, cfg.mlp_hidden, cfg.head_dim, cfg.depth, cfg.depth_single_blocks);
            return false;
        }

        lora::LoraSet loras;
        if (!lora_specs.empty()) {
            std::string lerr;
            if (!loras.load_all(lora_specs, lerr)) {
                fprintf(stderr, "[FLUX3 DIT ERR] LoRA load failed: %s\n", lerr.c_str());
                return false;
            }
            lora_summary = loras.summary_string();
        }

        auto find_t = [&](const std::string& n) -> const gguf::GgufTensor* {
            auto it = idx.tensors.find(n);
            return it == idx.tensors.end() ? nullptr : &it->second;
        };
        auto find_lora_idxs = [&](const std::string& tn, int M, int K) -> std::vector<size_t> {
            if (loras.empty()) return {};
            return loras.find_matches(flux3_lora_aliases(tn), M, K);
        };

        auto read_f32_tensor = [&](const std::string& n, std::vector<float>& dst) -> bool {
            const auto* gt = find_t(n);
            if (!gt) {
                fprintf(stderr, "[FLUX3 DIT ERR] Missing tensor '%s'\n", n.c_str());
                return false;
            }
            int K = (int)gt->dims[0];
            int M = (gt->ndims >= 2) ? (int)gt->dims[1] : 1;
            size_t rb = gguf::ggml_row_bytes(gt->type, K);
            FILE* f = std::fopen(gguf_path.c_str(), "rb");
            if (!f) { fprintf(stderr, "[FLUX3 DIT ERR] Cannot open %s\n", gguf_path.c_str()); return false; }
            std::vector<uint8_t> raw(rb);
            dst.resize((size_t)M * (size_t)K);
            auto lidxs = find_lora_idxs(gt->name, M, K);
            if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            gguf::fseek64(f, gt->abs_offset);
            for (int r = 0; r < M; ++r) {
                if (!gguf::read_exact(f, raw.data(), rb) ||
                    !gguf::dequant_ggml_row(raw.data(), gt->type, K, dst.data() + (size_t)r * (size_t)K)) {
                    std::fclose(f);
                    fprintf(stderr, "[FLUX3 DIT ERR] Dequant failed for '%s'\n", n.c_str());
                    return false;
                }
                if (!lidxs.empty()) loras.apply_row_matches(lidxs, gt->name, r, K, dst.data() + (size_t)r * (size_t)K);
            }
            std::fclose(f);
            return true;
        };

        if (!read_f32_tensor("emb_in.image.weight", h_emb_img_w) ||
            !read_f32_tensor("emb_in.image_cond.weight", h_emb_ref_w) ||
            !read_f32_tensor("txt_in.weight", h_txt_in_w) ||
            !read_f32_tensor("time_in.in_layer.weight", h_time_in0_w) ||
            !read_f32_tensor("time_in.out_layer.weight", h_time_in1_w) ||
            !read_f32_tensor("final_layer.image.adaLN_modulation.1.weight", h_last_mod_w) ||
            !read_f32_tensor("final_layer.image.linear.weight", h_last_lin_w)) {
            return false;
        }
        if (cfg.flow_map) {
            if (!read_f32_tensor("ref_time_in.in_layer.weight", h_reftime_in0_w) ||
                !read_f32_tensor("ref_time_in.out_layer.weight", h_reftime_in1_w)) {
                return false;
            }
        }

        std::vector<float> host_f32;
        auto push_f32_vec = [&](const std::vector<float>& v) -> uint32_t {
            while ((host_f32.size() & 3u) != 0u) host_f32.push_back(0.0f);
            uint32_t v4 = (uint32_t)(host_f32.size() >> 2u);
            host_f32.insert(host_f32.end(), v.begin(), v.end());
            return v4;
        };

        uint64_t s4_cur[MAX_WEIGHT_SLABS] = {0, 0};
        uint64_t s8_cur[MAX_WEIGHT_SLABS] = {0, 0};
        int s4_slab = 0, s8_slab = 0;
        bool slab_overflow = false;
        auto alloc_mat = [&](int M, int K, bool is_s8) -> Flux3Mat {
            Flux3Mat fm{};
            fm.is_s8 = is_s8;
            fm.m.M = M; fm.m.K = K;
            if (is_s8) {
                fm.m.fmt = FMT_S8;
                uint64_t qb = s8_q_bytes(M, K);
                uint64_t sb = s8_scale_bytes(M, K);
                if (s8_cur[s8_slab] + qb + sb > MAX_SLAB_BYTES && s8_slab + 1 < MAX_WEIGHT_SLABS) ++s8_slab;
                if (s8_cur[s8_slab] + qb + sb > MAX_SLAB_BYTES) slab_overflow = true;
                fm.m.slab_id = (uint8_t)s8_slab;
                fm.m.off_q = s8_cur[s8_slab]; s8_cur[s8_slab] += qb;
                fm.m.off_s = s8_cur[s8_slab]; s8_cur[s8_slab] += sb;
            } else {
                fm.m.fmt = FMT_S4;
                uint64_t qb = ((uint64_t)M * (uint64_t)(K / 2) + 15ULL) & ~15ULL;
                uint64_t sb = s4_scale_bytes(M, K);
                if (s4_cur[s4_slab] + qb + sb > MAX_SLAB_BYTES && s4_slab + 1 < MAX_WEIGHT_SLABS) ++s4_slab;
                if (s4_cur[s4_slab] + qb + sb > MAX_SLAB_BYTES) slab_overflow = true;
                fm.m.slab_id = (uint8_t)s4_slab;
                fm.m.off_q = s4_cur[s4_slab]; s4_cur[s4_slab] += qb;
                fm.m.off_s = s4_cur[s4_slab]; s4_cur[s4_slab] += sb;
            }
            return fm;
        };

        struct PackJob { std::string name; std::string lora_target; int row_off; Flux3Mat fm; };
        std::vector<PackJob> jobs;
        auto choose_s8 = [](uint32_t ggml_type) -> bool {
            // Keep Q4_K (12) in native 4-bit S4 magic; promote Q8_0 (8) / Q6_K (14) / BF16 (30) / F16 (1) / F32 (0) to crisp S8
            return ggml_type != 12u;
        };
        auto reg = [&](const std::string& tn, Flux3Mat& dst) -> bool {
            const auto* gt = find_t(tn);
            if (!gt) {
                fprintf(stderr, "[FLUX3 DIT ERR] Missing tensor '%s'\n", tn.c_str());
                return false;
            }
            int K = (int)gt->dims[0], M = (int)gt->dims[1];
            dst = alloc_mat(M, K, choose_s8(gt->type));
            jobs.push_back({tn, tn, 0, dst});
            return true;
        };

        // 6 global modulation matrices
        const char* mod_names[6] = {
            "early_stream_modulations.image.lin.weight",
            "early_stream_modulations.image_cond.lin.weight",
            "early_stream_modulations.txt.lin.weight",
            "single_stream_modulations.image.lin.weight",
            "single_stream_modulations.image_cond.lin.weight",
            "single_stream_modulations.txt.lin.weight"
        };
        for (int m = 0; m < 6; ++m) {
            if (!reg(mod_names[m], m_mods[m])) return false;
        }

        auto reg_block_group = [&](const std::string& prefix, int count, std::vector<Flux3BlockMats>& dst_vec) -> bool {
            dst_vec.resize((size_t)count);
            for (int i = 0; i < count; ++i) {
                std::string bp = prefix + std::to_string(i);
                auto& bm = dst_vec[(size_t)i];
                std::vector<float> nq, nk;
                if (!read_f32_tensor(bp + ".norm.query_norm.scale", nq) ||
                    !read_f32_tensor(bp + ".norm.key_norm.scale", nk)) {
                    return false;
                }
                bm.norm_q_v4 = push_f32_vec(nq);
                bm.norm_k_v4 = push_f32_vec(nk);

                if (cfg.fused_qkv && find_t(bp + ".qkv.weight")) {
                    const auto* gt = find_t(bp + ".qkv.weight");
                    int K = (int)gt->dims[0], H = (int)gt->dims[1] / 3;
                    bool is_s8 = choose_s8(gt->type);
                    bm.q_proj = alloc_mat(H, K, is_s8);
                    bm.k_proj = alloc_mat(H, K, is_s8);
                    bm.v_proj = alloc_mat(H, K, is_s8);
                    jobs.push_back({gt->name, bp + ".q_proj.weight", 0,     bm.q_proj});
                    jobs.push_back({gt->name, bp + ".k_proj.weight", H,     bm.k_proj});
                    jobs.push_back({gt->name, bp + ".v_proj.weight", 2 * H, bm.v_proj});
                } else {
                    if (!reg(bp + ".q_proj.weight", bm.q_proj) ||
                        !reg(bp + ".k_proj.weight", bm.k_proj) ||
                        !reg(bp + ".v_proj.weight", bm.v_proj)) {
                        return false;
                    }
                }
                if (!reg(bp + ".attn_out.weight", bm.attn_out) ||
                    !reg(bp + ".mlp_in.weight",   bm.mlp_in)   ||
                    !reg(bp + ".mlp_out.weight",  bm.mlp_out)) {
                    return false;
                }
            }
            return true;
        };

        if (!reg_block_group("content_mode_blocks.image.",      cfg.depth, img_blocks) ||
            !reg_block_group("content_mode_blocks.image_cond.", cfg.depth, ref_blocks) ||
            !reg_block_group("txt_mode_blocks.",                cfg.depth, txt_blocks) ||
            !reg_block_group("single_blocks.",                  cfg.depth_single_blocks, single_blocks)) {
            return false;
        }

        if (slab_overflow) {
            fprintf(stderr, "[FLUX3 DIT ERR] Weight slabs exceeded %d x 3.5 GiB limit\n", MAX_WEIGHT_SLABS);
            return false;
        }
        std::vector<uint8_t> host_s4[MAX_WEIGHT_SLABS], host_s8[MAX_WEIGHT_SLABS];
        for (int s = 0; s < MAX_WEIGHT_SLABS; ++s) {
            host_s4[s].assign(std::max<uint64_t>(16ULL, s4_cur[s]), 0);
            host_s8[s].assign(std::max<uint64_t>(16ULL, s8_cur[s]), 0);
        }
        int nt = std::max(1, std::min(threads, 16));
        std::atomic<bool> pack_err{false};

        for (const auto& j : jobs) {
            const auto* gt = find_t(j.name);
            int M = j.fm.m.M, K = j.fm.m.K;
            size_t rb = gguf::ggml_row_bytes(gt->type, K);
            auto lidxs = find_lora_idxs(j.lora_target, M, K);
            if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            uint8_t* slab = j.fm.is_s8 ? host_s8[j.fm.m.slab_id].data() : host_s4[j.fm.m.slab_id].data();
            int workers = (M >= 64) ? nt : 1;
            auto worker = [&](int t) {
                FILE* f = std::fopen(gguf_path.c_str(), "rb");
                if (!f) { pack_err.store(true); return; }
                std::vector<uint8_t> raw(rb);
                std::vector<float> row_f((size_t)K);
                int r0 = (t * M) / workers, r1 = ((t + 1) * M) / workers;
                gguf::fseek64(f, gt->abs_offset + (uint64_t)(j.row_off + r0) * rb);
                if (j.fm.is_s8) {
                    size_t s_str = s8_row_s16_stride(K);
                    int ng32 = K >> 5;
                    int8_t* qd = (int8_t*)(slab + j.fm.m.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.fm.m.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) ||
                            !gguf::dequant_ggml_row(raw.data(), gt->type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (!lidxs.empty()) loras.apply_row_matches(lidxs, j.lora_target, r, K, row_f.data());
                        for (int g = 0; g < ng32; ++g) {
                            quant32_s8(row_f.data() + (g << 5),
                                       qd + (size_t)r * (size_t)K + (g << 5),
                                       sd + (size_t)r * s_str + g);
                        }
                    }
                } else {
                    size_t s_str = s4_row_s16_stride(K);
                    int ng128 = K >> 7;
                    uint32_t* qd = (uint32_t*)(slab + j.fm.m.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.fm.m.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) ||
                            !gguf::dequant_ggml_row(raw.data(), gt->type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (!lidxs.empty()) loras.apply_row_matches(lidxs, j.lora_target, r, K, row_f.data());
                        for (int g = 0; g < ng128; ++g) {
                            quant128_s4_magic(row_f.data() + (g << 7),
                                              qd + (size_t)r * (size_t)(K / 8) + (g << 4),
                                              sd + (size_t)r * s_str + g);
                        }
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
                fprintf(stderr, "[FLUX3 DIT ERR] Failed packing weight '%s'\n", j.name.c_str());
                return false;
            }
        }

        auto w_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        uint64_t s4_tot = 0, s8_tot = 0;
        for (int s = 0; s < MAX_WEIGHT_SLABS; ++s) {
            s4_tot += s4_cur[s];
            s8_tot += s8_cur[s];
            b_s4[s] = eng.make_weight_buf(host_s4[s].size(), w_usage);
            b_s8[s] = eng.make_weight_buf(host_s8[s].size(), w_usage);
            eng.upload_chunked(b_s4[s], host_s4[s].data(), host_s4[s].size());
            eng.upload_chunked(b_s8[s], host_s8[s].data(), host_s8[s].size());
        }
        b_f32 = eng.make_weight_buf(std::max<VkDeviceSize>(16ULL, (VkDeviceSize)host_f32.size() * 4ULL), w_usage);
        if (!host_f32.empty()) eng.upload_chunked(b_f32, host_f32.data(), (VkDeviceSize)host_f32.size() * 4ULL);

        use_idp = eng.has_int_dot_4x8_signed;
        loaded  = true;
        printf("[FLUX3 DIT] Loaded %s (%d early x3 + %d single, H=%d F=%d %dH, S4=%.2f GiB, S8=%.2f GiB [%d slabs], IDP=%s%s)\n",
               cfg.flow_map ? "FLUX.3-Klein-SD (flow-map)" : "FLUX.3-Klein (base)",
               cfg.depth, cfg.depth_single_blocks, cfg.hidden_size, cfg.mlp_hidden, cfg.num_heads,
               (double)s4_tot / 1073741824.0, (double)s8_tot / 1073741824.0,
               (s8_cur[1] > 0 ? 2 : 1),
               use_idp ? "ON" : "OFF",
               loras.empty() ? "" : (", LoRA fused=" + std::to_string(loras.fused_tensors.load()) + "t").c_str());
        if (!loras.empty()) {
            loras.report_fusion_telemetry("FLUX3 DIT");
        }
        fflush(stdout);
        return true;
    }

    bool ensure_workspace(DenseVulkanEngine& eng, uint32_t T_max, uint32_t N_img_max,
                          uint32_t T_txt_max, uint32_t N_ref_max, uint32_t rope_v4_max) {
        if (cap_T >= T_max && cap_N_img >= N_img_max && cap_T_txt >= T_txt_max &&
            cap_N_ref >= N_ref_max && cap_rope_v4 >= rope_v4_max && b_x.buf) {
            return true;
        }
        free_workspace(eng);

        const uint64_t H = (uint64_t)cfg.hidden_size;
        const uint64_t F = (uint64_t)cfg.mlp_hidden;
        auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        b_x       = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xn      = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_q       = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_k       = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_v       = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_aout    = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_mlp     = eng.make_buf((VkDeviceSize)T_max * (2ULL * F) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_mlp_act = eng.make_buf((VkDeviceSize)T_max * F * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        const uint64_t K_max = std::max(H, F);
        b_xq       = eng.make_buf(std::max<VkDeviceSize>(256ULL, (VkDeviceSize)T_max * K_max), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xs       = eng.make_buf(std::max<VkDeviceSize>(256ULL, (VkDeviceSize)T_max * (K_max / 32ULL) * 4ULL), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rope     = eng.make_buf(std::max<VkDeviceSize>(256ULL, (VkDeviceSize)rope_v4_max * 16ULL), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_temb     = eng.make_buf((VkDeviceSize)(2ULL * H * 4ULL), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_mod      = eng.make_buf((VkDeviceSize)(6ULL * 3ULL * H * 4ULL), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_last_mod = eng.make_buf((VkDeviceSize)(2ULL * H * 4ULL), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // 2 slots in b_txt_in / b_txt_save (slot 0 = cond, slot 1 = uncond for CFG)
        VkDeviceSize txt_sz = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)2ULL * (VkDeviceSize)T_txt_max * H * 4ULL);
        VkDeviceSize ref_sz = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)std::max(1u, N_ref_max) * H * 4ULL);
        b_txt_in   = eng.make_buf(txt_sz, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_txt_save = eng.make_buf(txt_sz, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_ref_in   = eng.make_buf(ref_sz, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_ref_save = eng.make_buf(ref_sz, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb_final = eng.make_host_cached_buf((VkDeviceSize)N_img_max * H * 4ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        auto mk_f3 = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d, const VkBuf& e) {
            return eng.make_pipe_mem(flux3_dit_ops_spv, flux3_dit_ops_spv_len, {a, b, c, d, e}, sizeof(DitPC), true);
        };
        // Strictly distinct bindings across every read/write role (0 aliasing!)
        p_mod_ln          = mk_f3(b_x, b_xn, b_mod, b_rope, b_aout);
        p_last_ln         = mk_f3(b_x, b_xn, b_last_mod, b_rope, b_aout);
        p_par_res         = mk_f3(b_x, b_xn, b_aout, b_mod, b_mlp);
        p_rope_q          = mk_f3(b_x, b_q, b_f32, b_rope, b_aout);
        p_rope_k          = mk_f3(b_x, b_k, b_f32, b_rope, b_aout);
        p_attn            = mk_f3(b_x, b_q, b_k, b_v, b_aout);
        p_swiglu          = mk_f3(b_x, b_xn, b_mlp, b_rope, b_mlp_act);
        p_copy_txt_in_x   = mk_f3(b_txt_in,   b_xn, b_mod, b_rope, b_x);
        p_copy_x_txt_save = mk_f3(b_x,        b_xn, b_mod, b_rope, b_txt_save);
        p_copy_txt_save_x = mk_f3(b_txt_save, b_xn, b_mod, b_rope, b_x);
        p_copy_ref_in_x   = mk_f3(b_ref_in,   b_xn, b_mod, b_rope, b_x);
        p_copy_x_ref_save = mk_f3(b_x,        b_xn, b_mod, b_rope, b_ref_save);
        p_copy_ref_save_x = mk_f3(b_ref_save, b_xn, b_mod, b_rope, b_x);

        if (use_idp) {
            p_qx_xn   = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_xn,      b_xq, b_xs}, sizeof(QuantPC), false);
            p_qx_aout = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_aout,    b_xq, b_xs}, sizeof(QuantPC), false);
            p_qx_mlp  = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_mlp_act, b_xq, b_xs}, sizeof(QuantPC), false);
        }

        auto mk_gemm = [&](const unsigned char* spv, unsigned int len, const VkBuf& w, const VkBuf& x, const VkBuf& y) {
            if (use_idp) return eng.make_pipe_mem(spv, len, {w, w, b_xq, b_xs, y}, sizeof(GemmPC), false);
            return eng.make_pipe_mem(spv, len, {w, w, x, y}, sizeof(GemmPC), false);
        };
        const unsigned char* s4_spv = use_idp ? gemm_s4_idp_spv : gemm_s4_batch_spv;
        unsigned int         s4_len = use_idp ? gemm_s4_idp_spv_len : gemm_s4_batch_spv_len;
        const unsigned char* s8_spv = use_idp ? gemm_s8_idp_spv : gemm_s8_batch_spv;
        unsigned int         s8_len = use_idp ? gemm_s8_idp_spv_len : gemm_s8_batch_spv_len;

        for (int s = 0; s < MAX_WEIGHT_SLABS; ++s) {
            p_s4_q[s]        = mk_gemm(s4_spv, s4_len, b_s4[s], b_xn,      b_q);
            p_s4_k[s]        = mk_gemm(s4_spv, s4_len, b_s4[s], b_xn,      b_k);
            p_s4_v[s]        = mk_gemm(s4_spv, s4_len, b_s4[s], b_xn,      b_v);
            p_s4_mlp_in[s]   = mk_gemm(s4_spv, s4_len, b_s4[s], b_xn,      b_mlp);
            p_s4_attn_out[s] = mk_gemm(s4_spv, s4_len, b_s4[s], b_aout,    b_xn);
            p_s4_mlp_out[s]  = mk_gemm(s4_spv, s4_len, b_s4[s], b_mlp_act, b_aout);
            p_s4_mod[s]      = eng.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_s4[s], b_s4[s], b_temb, b_mod}, sizeof(GemvPC), true);

            p_s8_q[s]        = mk_gemm(s8_spv, s8_len, b_s8[s], b_xn,      b_q);
            p_s8_k[s]        = mk_gemm(s8_spv, s8_len, b_s8[s], b_xn,      b_k);
            p_s8_v[s]        = mk_gemm(s8_spv, s8_len, b_s8[s], b_xn,      b_v);
            p_s8_mlp_in[s]   = mk_gemm(s8_spv, s8_len, b_s8[s], b_xn,      b_mlp);
            p_s8_attn_out[s] = mk_gemm(s8_spv, s8_len, b_s8[s], b_aout,    b_xn);
            p_s8_mlp_out[s]  = mk_gemm(s8_spv, s8_len, b_s8[s], b_mlp_act, b_aout);
            p_s8_mod[s]      = eng.make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_s8[s], b_s8[s], b_temb, b_mod}, sizeof(GemvPC), true);
        }

        cap_T = T_max; cap_N_img = N_img_max; cap_T_txt = T_txt_max;
        cap_N_ref = N_ref_max; cap_rope_v4 = rope_v4_max;
        return true;
    }

    // Emit one parallel FLUX.3 block on b_x[0..T) in the active command buffer
    void emit_block(DenseVulkanEngine& eng, const Flux3BlockMats& bm,
                    uint32_t T, uint32_t span1_start, uint32_t span2_start,
                    uint32_t mod_base_v4, uint32_t rope_off_v4) {
        const uint32_t H = (uint32_t)cfg.hidden_size;
        const uint32_t F = (uint32_t)cfg.mlp_hidden;
        const uint32_t NH = (uint32_t)cfg.num_heads;
        const float attn_sc = 1.0f / std::sqrt((float)cfg.head_dim);

        auto emit_gemm = [&](const VkPipe* ps4, const VkPipe* ps8, const Flux3Mat& fm) {
            uint32_t x_str = (uint32_t)fm.m.K >> 2u;
            GemmPC pc{(uint32_t)(fm.m.off_q >> 4), (uint32_t)(fm.m.off_s >> 2),
                      x_str, (uint32_t)fm.m.M, (uint32_t)fm.m.M, (uint32_t)fm.m.K, T, 1.0f};
            const VkPipe& p = fm.is_s8 ? ps8[fm.m.slab_id] : ps4[fm.m.slab_id];
            if (use_idp) eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)fm.m.M + 63u) / 64u, (T + 63u) / 64u);
            else         eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)fm.m.M + 15u) / 16u, (T + 15u) / 16u);
        };
        auto emit_quant = [&](const VkPipe& qp, uint32_t K) {
            if (!use_idp) return;
            QuantPC qpc{K >> 2u, K, T, 0u};
            eng.dispatch(qp, &qpc, sizeof(qpc), ((T * (K >> 5u)) + 255u) / 256u);
            eng.barrier();
        };

        // 1. 3-span modulated LayerNorm (no affine): b_x -> b_xn
        {
            DitPC pc{0u, T, H, 0u, mod_base_v4, span2_start, span1_start, 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_mod_ln, &pc, sizeof(pc), T);
            eng.barrier();
        }
        // 2. ONE input quantization shared by all 4 parallel projections (q, k, v, mlp_in)!
        emit_quant(p_qx_xn, H);
        emit_gemm(p_s4_q,      p_s8_q,      bm.q_proj);
        emit_gemm(p_s4_k,      p_s8_k,      bm.k_proj);
        emit_gemm(p_s4_v,      p_s8_v,      bm.v_proj);
        emit_gemm(p_s4_mlp_in, p_s8_mlp_in, bm.mlp_in);
        eng.barrier();

        // 3. QK-RMSNorm + 4-axis interleaved RoPE (in parallel with SwiGLU!)
        {
            DitPC pq{2u, T, (uint32_t)cfg.head_dim, NH, bm.norm_q_v4, 0u, 0u, rope_off_v4, cfg.norm_eps, 0.0f};
            eng.dispatch2d(p_rope_q, &pq, sizeof(pq), T, (NH + 3u) / 4u);
            DitPC pk{2u, T, (uint32_t)cfg.head_dim, NH, bm.norm_k_v4, 0u, 0u, rope_off_v4, cfg.norm_eps, 0.0f};
            eng.dispatch2d(p_rope_k, &pk, sizeof(pk), T, (NH + 3u) / 4u);
            uint32_t fv4 = F >> 2u;
            DitPC ps{4u, T, F, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_swiglu, &ps, sizeof(ps), (T * fv4 + 127u) / 128u);
            eng.barrier();
        }

        // 4. Wave32 Flash-Attention 2 Bidirectional: (b_q, b_k, b_v) -> b_aout
        {
            DitPC pa{3u, T, (uint32_t)cfg.head_dim, NH, 0u, 0u, 0u, 0u, 0.0f, attn_sc};
            eng.dispatch2d(p_attn, &pa, sizeof(pa), (T + 15u) / 16u, NH);
            eng.barrier();
        }

        // 5. attn_out(b_aout) -> b_xn
        emit_quant(p_qx_aout, H);
        emit_gemm(p_s4_attn_out, p_s8_attn_out, bm.attn_out);
        eng.barrier();

        // 6. mlp_out(b_mlp_act) -> b_aout
        emit_quant(p_qx_mlp, F);
        emit_gemm(p_s4_mlp_out, p_s8_mlp_out, bm.mlp_out);
        eng.barrier();

        // 7. Fused 3-span parallel residual (RAW gate, NO tanh): b_x += (b_xn + b_aout) * gate
        {
            DitPC pr{1u, T, H, 0u, mod_base_v4, span2_start, span1_start, 0u, 0.0f, 0.0f};
            eng.dispatch(p_par_res, &pr, sizeof(pr), T);
            eng.barrier();
        }
    }

    // One DiT forward pass -> out_v_nchw [128, h_lat, w_lat]
    bool forward_once(DenseVulkanEngine& eng,
                      const std::vector<float>& x_nchw, int h_lat, int w_lat,
                      float sigma, float sigma_next,
                      uint32_t txt_slot, uint32_t n_txt, uint32_t n_ref,
                      uint32_t rope_joint_v4, uint32_t rope_txt_v4, uint32_t rope_ref_v4,
                      bool run_txt_early, bool run_ref_early,
                      std::vector<float>& out_v_nchw) {
        const int H = cfg.hidden_size;
        const int C = cfg.in_channels;
        const uint32_t hv4 = (uint32_t)(H >> 2);
        const uint32_t n_img = (uint32_t)(h_lat * w_lat);
        const uint32_t T_joint = n_img + n_ref + n_txt;
        const uint32_t txt_slot_v4 = txt_slot * cap_T_txt * hv4;

        // 1. Timestep embeddings on CPU (100% FP32 lossless, < 0.5 ms)
        std::vector<float> tf(256), tm(H), vec_img(H), vec_zero(H), vec_tgt(H, 0.0f);
        auto eval_mlp = [&](float sig, const std::vector<float>& w0, const std::vector<float>& w1, std::vector<float>& dst) {
            flux3_timestep_embed(sig, 256, tf.data());
            cpu_linear_f32(tf.data(), w0.data(), tm.data(), 1, H, 256);
            for (int i = 0; i < H; ++i) tm[(size_t)i] = flux3_silu(tm[(size_t)i]);
            cpu_linear_f32(tm.data(), w1.data(), dst.data(), 1, H, H);
        };
        eval_mlp(sigma, h_time_in0_w, h_time_in1_w, vec_img);
        eval_mlp(0.0f,  h_time_in0_w, h_time_in1_w, vec_zero);
        if (cfg.flow_map) {
            eval_mlp(sigma_next, h_reftime_in0_w, h_reftime_in1_w, vec_tgt);
            for (int i = 0; i < H; ++i) {
                vec_img[(size_t)i]  += vec_tgt[(size_t)i];
                vec_zero[(size_t)i] += vec_tgt[(size_t)i];
            }
        }
        std::vector<float> temb((size_t)(2 * H));
        for (int i = 0; i < H; ++i) {
            temb[(size_t)i]     = flux3_silu(vec_img[(size_t)i]);
            temb[(size_t)(H+i)] = flux3_silu(vec_zero[(size_t)i]);
        }
        std::vector<float> last_mod((size_t)(2 * H));
        cpu_linear_f32(temb.data(), h_last_mod_w.data(), last_mod.data(), 1, 2 * H, H);

        // 2. Patchify 1x1 + emb_in.image for target latent
        std::vector<float> img_tok, img_emb((size_t)n_img * (size_t)H);
        flux3_patchify_1x1(x_nchw.data(), C, h_lat, w_lat, img_tok);
        cpu_linear_f32(img_tok.data(), h_emb_img_w.data(), img_emb.data(), (int)n_img, H, C);

        eng.upload_chunked(b_temb, temb.data(), (VkDeviceSize)temb.size() * 4ULL);
        eng.upload_chunked(b_last_mod, last_mod.data(), (VkDeviceSize)last_mod.size() * 4ULL);

        // Helper to emit GPU modulation GEMV: slot s in [0..5]
        auto emit_mod = [&](int slot, bool use_zero) {
            const Flux3Mat& fm = m_mods[slot];
            const VkPipe& mp = fm.is_s8 ? p_s8_mod[fm.m.slab_id] : p_s4_mod[fm.m.slab_id];
            uint32_t xo_v4 = use_zero ? hv4 : 0u;
            uint32_t yo_f  = (uint32_t)slot * (uint32_t)(3 * H);
            GemvPC g{(uint32_t)(fm.m.off_q >> 4), (uint32_t)(fm.m.off_s >> 2),
                     xo_v4, yo_f, (uint32_t)fm.m.M, (uint32_t)fm.m.K, 0u, 1.0f};
            eng.dispatch(mp, &g, sizeof(g), ((uint32_t)fm.m.M + 7u) / 8u);
        };

        // 3. Run early txt / ref blocks (if needed this step) BEFORE uploading img_emb into b_x
        if (run_txt_early || run_ref_early) {
            eng.begin_cmd();
            emit_mod(0, false); // early.image(vec_img)
            emit_mod(1, true);  // early.image_cond(vec_zero)
            emit_mod(2, true);  // early.txt(vec_zero)
            emit_mod(3, false); // single.image(vec_img)
            emit_mod(4, true);  // single.image_cond(vec_zero)
            emit_mod(5, true);  // single.txt(vec_zero)
            eng.barrier();

            if (run_txt_early) {
                uint32_t txt_v4 = n_txt * hv4;
                DitPC c_in{5u, txt_v4, 0u, 0u, 0u, 0u, txt_slot_v4, 0u, 0.0f, 0.0f};
                eng.dispatch(p_copy_txt_in_x, &c_in, sizeof(c_in), (txt_v4 + 127u) / 128u);
                eng.barrier();
                for (int i = 0; i < cfg.depth; ++i) {
                    emit_block(eng, txt_blocks[(size_t)i], n_txt, n_txt, n_txt, 2u * 3u * hv4, rope_txt_v4);
                }
                DitPC c_sv{5u, txt_v4, 0u, 0u, txt_slot_v4, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_copy_x_txt_save, &c_sv, sizeof(c_sv), (txt_v4 + 127u) / 128u);
                eng.barrier();
            }
            if (run_ref_early && n_ref > 0) {
                uint32_t ref_v4 = n_ref * hv4;
                DitPC c_in{5u, ref_v4, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_copy_ref_in_x, &c_in, sizeof(c_in), (ref_v4 + 127u) / 128u);
                eng.barrier();
                for (int i = 0; i < cfg.depth; ++i) {
                    emit_block(eng, ref_blocks[(size_t)i], n_ref, n_ref, n_ref, 1u * 3u * hv4, rope_ref_v4);
                }
                DitPC c_sv{5u, ref_v4, 0u, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_copy_x_ref_save, &c_sv, sizeof(c_sv), (ref_v4 + 127u) / 128u);
                eng.barrier();
            }
            eng.submit_and_wait();
        }

        // 4. Upload img_emb into b_x[0..n_img), run 5 early image blocks -> concat [img, ref, txt] -> 28 single_blocks -> LastLayer
        eng.upload_chunked(b_x, img_emb.data(), (VkDeviceSize)img_emb.size() * 4ULL);
        eng.begin_cmd();
        if (!run_txt_early && !run_ref_early) {
            emit_mod(0, false);
            emit_mod(3, false);
            emit_mod(4, true);
            emit_mod(5, true);
            eng.barrier();
        }

        // 5 early image blocks on [0..n_img)
        for (int i = 0; i < cfg.depth; ++i) {
            emit_block(eng, img_blocks[(size_t)i], n_img, n_img, n_img, 0u, rope_joint_v4);
        }

        // Concatenate cached ref_states & txt_states directly into b_x[n_img..] on GPU!
        if (n_ref > 0) {
            uint32_t ref_v4 = n_ref * hv4;
            DitPC cr{5u, ref_v4, 0u, 0u, n_img * hv4, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_copy_ref_save_x, &cr, sizeof(cr), (ref_v4 + 127u) / 128u);
        }
        {
            uint32_t txt_v4 = n_txt * hv4;
            DitPC ct{5u, txt_v4, 0u, 0u, (n_img + n_ref) * hv4, 0u, txt_slot_v4, 0u, 0.0f, 0.0f};
            eng.dispatch(p_copy_txt_save_x, &ct, sizeof(ct), (txt_v4 + 127u) / 128u);
        }
        eng.barrier();

        // 28 joint single_blocks on [image (0..n_img), image_cond (n_img..n_img+n_ref), txt (n_img+n_ref..T_joint)]
        for (int i = 0; i < cfg.depth_single_blocks; ++i) {
            emit_block(eng, single_blocks[(size_t)i], T_joint, n_img, n_img + n_ref, 3u * 3u * hv4, rope_joint_v4);
        }

        // LastLayer modulated LayerNorm on [0..n_img) -> b_xn -> readback
        {
            DitPC fpc{0u, n_img, (uint32_t)H, 0u, 0u, n_img, n_img, 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_last_ln, &fpc, sizeof(fpc), n_img);
            eng.transfer_barrier();
            VkBufferCopy crb{0, 0, (VkDeviceSize)n_img * (VkDeviceSize)H * 4ULL};
            vkCmdCopyBuffer(eng.cmd, b_xn.buf, b_rb_final.buf, 1, &crb);
        }
        eng.submit_and_wait();

        // Final linear [3072 -> 128] on CPU + 1x1 unpatchify -> [128, h_lat, w_lat]
        std::vector<float> out_tok((size_t)n_img * (size_t)C);
        cpu_linear_f32((const float*)b_rb_final.mapped, h_last_lin_w.data(), out_tok.data(), (int)n_img, C, H);
        flux3_unpatchify_1x1(out_tok.data(), C, h_lat, w_lat, out_v_nchw);
        return true;
    }

    // Full FLUX.3-Image-Klein generation loop (SD flow-map OR Base CFG, T2I OR native image_cond I2I)
    bool generate_latent(DenseVulkanEngine& eng,
                         const float* cond_hidden_20480, int n_cond_txt,
                         const float* uncond_hidden_20480, int n_uncond_txt,
                         const std::vector<std::vector<float>>& ref_latents_nchw,
                         const std::vector<std::pair<int, int>>& ref_shapes,
                         const float* init_img_latent, float strength,
                         int width, int height, int steps, float cfg_scale, float shift,
                         uint64_t seed, int threads,
                         std::vector<float>& out_latent, double& out_dit_ms, bool& out_cond_cached) {
        out_cond_cached = false;
        if (!loaded || !cond_hidden_20480 || n_cond_txt <= 0 || (width % 16) != 0 || (height % 16) != 0) {
            fprintf(stderr, "[FLUX3 DIT ERR] Invalid input dims (%dx%d, n_cond=%d; must be multiples of 16)\n",
                    width, height, n_cond_txt);
            return false;
        }
        const bool do_cfg = (uncond_hidden_20480 != nullptr && n_uncond_txt > 0 && std::fabs(cfg_scale - 1.0f) > 1e-4f);
        auto t0 = std::chrono::steady_clock::now();

        const int h_lat = height / cfg.vae_scale_factor;
        const int w_lat = width  / cfg.vae_scale_factor;
        const int n_img = h_lat * w_lat;
        const int H = cfg.hidden_size;
        const int C = cfg.in_channels;

        int n_ref = 0;
        for (const auto& rs : ref_shapes) n_ref += rs.first * rs.second;

        // Build RoPE tables: [img_ids, ref_ids, cond_txt_ids] (+ [img_ids, ref_ids, uncond_txt_ids] if do_cfg)
        auto ids_img = flux3_image_ids(h_lat, w_lat, 0.0f, cfg.image_rope_scale);
        auto ids_ref = flux3_ref_ids(ref_shapes, cfg.image_rope_scale);
        auto ids_ct  = flux3_text_ids(n_cond_txt);

        std::vector<std::array<float, 4>> ids_all;
        ids_all.reserve((size_t)(n_img + n_ref + n_cond_txt) + (do_cfg ? (size_t)(n_img + n_ref + n_uncond_txt) : 0u));
        const uint32_t rope_joint_cond_v4 = 0u;
        const uint32_t rope_ref_v4        = (uint32_t)n_img * 32u;
        const uint32_t rope_cond_txt_v4   = (uint32_t)(n_img + n_ref) * 32u;
        ids_all.insert(ids_all.end(), ids_img.begin(), ids_img.end());
        ids_all.insert(ids_all.end(), ids_ref.begin(), ids_ref.end());
        ids_all.insert(ids_all.end(), ids_ct.begin(),  ids_ct.end());

        uint32_t rope_joint_uncond_v4 = 0u, rope_uncond_txt_v4 = 0u;
        if (do_cfg) {
            rope_joint_uncond_v4 = (uint32_t)ids_all.size() * 32u;
            rope_uncond_txt_v4   = (uint32_t)(ids_all.size() + (size_t)(n_img + n_ref)) * 32u;
            auto ids_ut = flux3_text_ids(n_uncond_txt);
            ids_all.insert(ids_all.end(), ids_img.begin(), ids_img.end());
            ids_all.insert(ids_all.end(), ids_ref.begin(), ids_ref.end());
            ids_all.insert(ids_all.end(), ids_ut.begin(),  ids_ut.end());
        }

        std::vector<float> rope_tbl;
        flux3_build_rope_table(ids_all, cfg.axes_dim, cfg.rope_theta, rope_tbl);
        const uint32_t rope_v4_tot = (uint32_t)(rope_tbl.size() >> 2u);

        const uint32_t T_txt_max = (uint32_t)std::max(n_cond_txt, do_cfg ? n_uncond_txt : 0);
        const uint32_t T_max = (uint32_t)n_img + (uint32_t)n_ref + T_txt_max;
        if (!ensure_workspace(eng, T_max, (uint32_t)n_img, T_txt_max, (uint32_t)n_ref, rope_v4_tot)) {
            return false;
        }
        eng.upload_chunked(b_rope, rope_tbl.data(), (VkDeviceSize)rope_tbl.size() * 4ULL);

        // Project text embeddings once via txt_in [20480 -> 3072] and upload to b_txt_in (slot 0 = cond, slot 1 = uncond)
        {
            std::vector<float> txt_in_all((size_t)(2u * cap_T_txt) * (size_t)H, 0.0f);
            cpu_linear_f32(cond_hidden_20480, h_txt_in_w.data(), txt_in_all.data(), n_cond_txt, H, cfg.txt_in_dim, threads);
            if (do_cfg) {
                cpu_linear_f32(uncond_hidden_20480, h_txt_in_w.data(),
                               txt_in_all.data() + (size_t)cap_T_txt * (size_t)H,
                               n_uncond_txt, H, cfg.txt_in_dim, threads);
            }
            eng.upload_chunked(b_txt_in, txt_in_all.data(), (VkDeviceSize)txt_in_all.size() * 4ULL);
        }

        // Project reference image latents once via emb_in.image_cond [128 -> 3072] and upload to b_ref_in
        if (n_ref > 0) {
            std::vector<float> ref_emb_all((size_t)n_ref * (size_t)H);
            size_t tok_off = 0;
            std::vector<float> rtok;
            for (size_t i = 0; i < ref_latents_nchw.size(); ++i) {
                int rh = ref_shapes[i].first, rw = ref_shapes[i].second;
                int rn = rh * rw;
                flux3_patchify_1x1(ref_latents_nchw[i].data(), C, rh, rw, rtok);
                cpu_linear_f32(rtok.data(), h_emb_ref_w.data(),
                               ref_emb_all.data() + tok_off * (size_t)H, rn, H, C, threads);
                tok_off += (size_t)rn;
            }
            eng.upload_chunked(b_ref_in, ref_emb_all.data(), (VkDeviceSize)ref_emb_all.size() * 4ULL);
        }

        // Build exact ModelSamplingFlux + simple_scheduler sigmas
        std::vector<float> sigmas = flux3_build_sigmas(steps, shift);
        int start_step = 0;
        const size_t lat_n = (size_t)C * (size_t)n_img;
        std::vector<float> x(lat_n);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < lat_n; ++i) x[i] = nd(rng);
        if (init_img_latent != nullptr && strength < 0.999f) {
            float st = std::max(0.01f, std::min(1.0f, strength));
            start_step = std::max(0, std::min(steps - 1, (int)std::floor((float)steps * (1.0f - st))));
            float s0 = sigmas[(size_t)start_step];
            for (size_t i = 0; i < lat_n; ++i) x[i] = (1.0f - s0) * init_img_latent[i] + s0 * x[i];
        }

        // Base models (flow_map=false) cache early txt_mode_blocks & image_cond blocks across all steps!
        const bool can_cache_conds = !cfg.flow_map;
        out_cond_cached = can_cache_conds;
        std::vector<float> v_cond, v_uncond, v_guided(lat_n);

        for (int s = start_step; s < steps; ++s) {
            float sigma      = sigmas[(size_t)s];
            float sigma_next = sigmas[(size_t)(s + 1)];
            bool first_step  = (s == start_step);
            bool run_txt_c   = (!can_cache_conds || first_step);
            bool run_ref_c   = (n_ref > 0) && (!can_cache_conds || first_step);

            if (!forward_once(eng, x, h_lat, w_lat, sigma, sigma_next,
                              0u, (uint32_t)n_cond_txt, (uint32_t)n_ref,
                              rope_joint_cond_v4, rope_cond_txt_v4, rope_ref_v4,
                              run_txt_c, run_ref_c, v_cond)) {
                return false;
            }
            if (do_cfg) {
                bool run_txt_u = (!can_cache_conds || first_step);
                // ref_states already computed for this step in cond pass (identical vec_zero)!
                if (!forward_once(eng, x, h_lat, w_lat, sigma, sigma_next,
                                  1u, (uint32_t)n_uncond_txt, (uint32_t)n_ref,
                                  rope_joint_uncond_v4, rope_uncond_txt_v4, rope_ref_v4,
                                  run_txt_u, false, v_uncond)) {
                    return false;
                }
                for (size_t i = 0; i < lat_n; ++i) {
                    v_guided[i] = v_uncond[i] + cfg_scale * (v_cond[i] - v_uncond[i]);
                }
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

// End-to-end staged FLUX.3-Image-Klein pipeline (Qwen3-VL-4B 8-layer TE -> optional Flux2Vae Encode -> Flux3 DiT -> Flux2Vae Decode)
// Template Req/Res/TeardownFn allows clean zero-coupling reuse with ZImageRequest/ZImageResult/teardown_vulkan_engine in main.cpp!
template <typename ReqT, typename ResT, typename TeardownFn>
static inline ResT run_flux3_pipeline_impl(const ReqT& req, bool strength_explicit, TeardownFn teardown_fn) {
    ResT res{};
    auto wall0 = std::chrono::steady_clock::now();
    res.arch = "flux3-klein";
    if (req.dit_path.empty() || req.vae_path.empty() || req.te_path.empty()) {
        res.error = "Missing required --dit, --vae, or --te path";
        return res;
    }
    if (req.width < 64 || req.height < 64 || req.width > 2048 || req.height > 2048 ||
        (req.width % 16) != 0 || (req.height % 16) != 0) {
        res.error = "FLUX.3 width and height must be multiples of 16 in [64, 2048]";
        return res;
    }

    // Peek DiT GGUF header (<1 ms) to detect flow_map (SD vs Base) for smart defaults
    bool is_flow_map = false;
    {
        gguf::GgufIndex hdr_idx;
        if (!gguf::parse_single_gguf_header(req.dit_path, 0, false, hdr_idx)) {
            res.error = "Failed parsing FLUX.3 DiT GGUF header: " + req.dit_path;
            return res;
        }
        is_flow_map = hdr_idx.has_tensor("ref_time_in.in_layer.weight");
        res.arch = is_flow_map ? "flux3-klein-sd" : "flux3-klein";
    }

    int steps = req.steps_explicit ? std::max(1, std::min(100, req.steps)) : (is_flow_map ? 16 : 20);
    float cfg_scale = (req.cfg >= 0.0f) ? req.cfg : (is_flow_map ? 1.0f : 4.0f);
    float shift = req.shift_explicit ? req.shift : FLUX3_DEFAULT_SHIFT;
    bool do_cfg = (std::fabs(cfg_scale - 1.0f) > 1e-4f);
    res.cfg_used = cfg_scale;

    // Preload any --ref images (HTTP in-memory data:image/* bytes OR CLI paths) to RGB24 before touching GPU VRAM
    std::vector<std::vector<uint8_t>> ref_rgb_list;
    std::vector<std::pair<int, int>> ref_pixel_shapes;
    for (const auto& bytes : req.ref_encoded_mem) {
        std::vector<uint8_t> rgb;
        std::string rerr;
        if (!flux3_load_image_rgb_mem(bytes.data(), bytes.size(), req.width, req.height, rgb, rerr)) {
            res.error = rerr;
            return res;
        }
        ref_rgb_list.push_back(std::move(rgb));
        ref_pixel_shapes.emplace_back(req.height, req.width);
    }
    for (const auto& rp : req.ref_paths) {
        std::vector<uint8_t> rgb;
        std::string rerr;
        if (!flux3_load_image_rgb(rp, req.width, req.height, rgb, rerr)) {
            res.error = rerr;
            return res;
        }
        ref_rgb_list.push_back(std::move(rgb));
        ref_pixel_shapes.emplace_back(req.height, req.width);
    }

    // Stage 1: Qwen3-VL-4B 8-layer text encoder (outputs of 0-based layers {3,7,11,15,19,23,27,31} concatenated -> 20480 dims)
    // Uses existing DenseVulkanEngine::capture_layer_idx across 8 short passes (zero edits to forward_batch.inc / attn_gqa_*.comp!).
    // Real tokens [0..L-1] are 100% bit-exact; right-padding to multiple of 80 replicates 1 real-prefix-conditioned pad token.
    std::vector<float> cond_hidden, uncond_hidden;
    int n_cond_txt = 0, n_uncond_txt = 0;
    {
        auto te_tok = std::make_unique<BpeTokenizer>();
        if (!gguf::is_gguf_spec(req.te_path) || !gguf::load_tokenizer_from_gguf(req.te_path, *te_tok)) {
            res.error = "Failed loading Qwen3-VL-4B TE GGUF tokenizer: " + req.te_path;
            return res;
        }
        std::vector<int> cond_ids = te_tok->encode(flux3_prompt_wrap(req.prompt));
        if (cond_ids.empty()) {
            res.error = "Empty tokenized positive prompt";
            return res;
        }
        std::vector<int> uncond_ids;
        if (do_cfg) {
            uncond_ids = te_tok->encode(flux3_prompt_wrap(req.neg_prompt));
            if (uncond_ids.empty()) uncond_ids = te_tok->encode(flux3_prompt_wrap(""));
        }
        int max_real = (int)std::max(cond_ids.size(), uncond_ids.size());

        auto te_eng = std::make_unique<DenseVulkanEngine>();
        te_eng->requested_gpu_idx = req.gpu_idx;
        te_eng->mtp_disabled = true;
        int te_ctx = std::max(512, max_real + 96);
        if (!te_eng->load_model(req.te_path, "", te_ctx, req.threads, req.use_cache)) {
            teardown_fn(*te_eng);
            res.error = "Failed loading Qwen3-VL-4B TE model: " + req.te_path;
            return res;
        }
        int H_te = te_eng->model.cfg.hidden_size;
        if (H_te != 2560 || te_eng->model.cfg.num_hidden_layers < 32) {
            teardown_fn(*te_eng);
            res.error = "FLUX.3-Klein requires Qwen3-VL-4B TE (hidden_size=2560, >=32L; got H=" +
                        std::to_string(H_te) + ", L=" + std::to_string(te_eng->model.cfg.num_hidden_layers) + ")";
            return res;
        }

        auto encode_8layers = [&](const std::vector<int>& real_ids, std::vector<float>& out_20480, int& out_n_pad) -> bool {
            const int L = (int)real_ids.size();
            const int n_pad = (FLUX3_PAD_MULTIPLE - (L % FLUX3_PAD_MULTIPLE)) % FLUX3_PAD_MULTIPLE;
            out_n_pad = L + n_pad;
            // Feed [real_ids..., 1 pad token] when padding is needed so all n_pad slots get identical real-prefix-conditioned states
            std::vector<int> run_ids = real_ids;
            if (n_pad > 0) run_ids.push_back(FLUX3_PAD_TOKEN_ID);
            const int R = (int)run_ids.size();
            const int te_bmax = te_eng->all_gpu_batch_active ? DenseVulkanEngine::MAX_PREFILL_B : DenseVulkanEngine::MAX_SPEC_B;
            int dummy[DenseVulkanEngine::MAX_PREFILL_B]{};

            out_20480.assign((size_t)out_n_pad * (size_t)(8 * H_te), 0.0f);
            for (int li_slot = 0; li_slot < 8; ++li_slot) {
                te_eng->reset();
                te_eng->capture_layer_idx = FLUX3_TE_LAYERS[li_slot];
                std::vector<float> layer_h;
                layer_h.reserve((size_t)R * (size_t)H_te);
                for (int off = 0; off < R; off += te_bmax) {
                    int bc = std::min(te_bmax, R - off);
                    te_eng->captured_hidden.clear();
                    te_eng->verify_batch(run_ids.data() + off, bc, off, true, dummy);
                    if ((int)te_eng->captured_hidden.size() != bc * H_te) return false;
                    layer_h.insert(layer_h.end(), te_eng->captured_hidden.begin(), te_eng->captured_hidden.end());
                }
                // Scatter [R, 2560] into [out_n_pad, 8*2560] at offset li_slot*2560 (matches out.movedim(1,2).flatten(2))
                for (int t = 0; t < L; ++t) {
                    std::memcpy(out_20480.data() + ((size_t)t * 8u + (size_t)li_slot) * (size_t)H_te,
                                layer_h.data() + (size_t)t * (size_t)H_te,
                                (size_t)H_te * 4ULL);
                }
                if (n_pad > 0) {
                    const float* pad_vec = layer_h.data() + (size_t)L * (size_t)H_te;
                    for (int t = L; t < out_n_pad; ++t) {
                        std::memcpy(out_20480.data() + ((size_t)t * 8u + (size_t)li_slot) * (size_t)H_te,
                                    pad_vec, (size_t)H_te * 4ULL);
                    }
                }
            }
            return true;
        };

        auto t_te0 = std::chrono::steady_clock::now();
        bool ok_te = encode_8layers(cond_ids, cond_hidden, n_cond_txt);
        if (ok_te && do_cfg) ok_te = encode_8layers(uncond_ids, uncond_hidden, n_uncond_txt);
        res.te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_te0).count();
        res.peak_vram_gib = std::max(res.peak_vram_gib, te_eng->vram_used_gib);
        teardown_fn(*te_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(te_eng->vram_used_gib));
        if (!ok_te) {
            res.error = "Qwen3-VL-4B 8-layer hidden-state capture failed";
            return res;
        }
    }

    // Stage 2: Sequential (optional Flux2Vae Encode -> Flux3DiT -> Flux2Vae Decode) sharing 1 VkDevice
    {
        auto img_eng = std::make_unique<DenseVulkanEngine>();
        img_eng->requested_gpu_idx = req.gpu_idx;
        if (!img_eng->init_vulkan()) {
            teardown_fn(*img_eng);
            res.error = "Failed initializing Vulkan 1.2 device for FLUX.3";
            return res;
        }

        std::vector<std::vector<float>> ref_latents;
        std::vector<std::pair<int, int>> ref_lat_shapes;
        if (!ref_rgb_list.empty()) {
            Flux2Vae enc_vae;
            if (!enc_vae.load(*img_eng, req.vae_path, true, (uint32_t)req.height, (uint32_t)req.width)) {
                enc_vae.free_vulkan(*img_eng);
                teardown_fn(*img_eng);
                res.error = "Failed loading Flux2Vae encoder: " + req.vae_path;
                return res;
            }
            for (size_t i = 0; i < ref_rgb_list.size(); ++i) {
                std::vector<float> rlat;
                double ems = 0.0;
                uint32_t rh_px = (uint32_t)ref_pixel_shapes[i].first;
                uint32_t rw_px = (uint32_t)ref_pixel_shapes[i].second;
                bool ok_enc = enc_vae.encode(*img_eng, ref_rgb_list[i].data(), rh_px, rw_px, rlat, &ems);
                res.vae_ms += ems;
                res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
                if (!ok_enc || rlat.empty()) {
                    enc_vae.free_vulkan(*img_eng);
                    teardown_fn(*img_eng);
                    res.error = "Flux2Vae encode failed for reference image";
                    return res;
                }
                ref_latents.push_back(std::move(rlat));
                ref_lat_shapes.emplace_back((int)(rh_px / 16u), (int)(rw_px / 16u));
            }
            enc_vae.free_vulkan(*img_eng);
        }

        Flux3DiTEngine dit;
        if (!dit.load(*img_eng, req.dit_path, req.lora_specs, req.threads)) {
            dit.free_vulkan(*img_eng);
            teardown_fn(*img_eng);
            res.error = "Failed loading FLUX.3 DiT: " + req.dit_path;
            return res;
        }
        // Native Flux3 --ref uses image_cond from pure noise (strength=1.0) unless --strength was explicitly set < 1.0
        const float eff_strength = strength_explicit ? req.strength : 1.0f;
        const float* init_lat_ptr = (!ref_latents.empty() && eff_strength < 0.999f) ? ref_latents[0].data() : nullptr;

        std::vector<float> latent;
        bool ok_dit = dit.generate_latent(
            *img_eng,
            cond_hidden.data(), n_cond_txt,
            do_cfg ? uncond_hidden.data() : nullptr, n_uncond_txt,
            ref_latents, ref_lat_shapes,
            init_lat_ptr, eff_strength,
            req.width, req.height, steps, cfg_scale, shift,
            req.seed, req.threads,
            latent, res.dit_ms, res.prefix_cache_used);
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        dit.free_vulkan(*img_eng);
        if (!ok_dit) {
            teardown_fn(*img_eng);
            res.error = "FLUX.3 DiT latent generation failed";
            return res;
        }

        Flux2Vae dec_vae;
        if (!dec_vae.load(*img_eng, req.vae_path, false, (uint32_t)req.height, (uint32_t)req.width)) {
            dec_vae.free_vulkan(*img_eng);
            teardown_fn(*img_eng);
            res.error = "Failed loading Flux2Vae decoder: " + req.vae_path;
            return res;
        }
        std::vector<uint8_t> rgb;
        double dms = 0.0;
        bool ok_vae = dec_vae.decode(*img_eng, latent.data(), (uint32_t)req.height, (uint32_t)req.width, rgb, &dms);
        res.vae_ms += dms;
        res.peak_vram_gib = std::max(res.peak_vram_gib, img_eng->vram_used_gib);
        dec_vae.free_vulkan(*img_eng);
        teardown_fn(*img_eng);
        res.leak_gib = std::max(res.leak_gib, std::fabs(img_eng->vram_used_gib));
        if (!ok_vae) {
            res.error = "Flux2Vae decode failed";
            return res;
        }
        res.png_bytes = encode_png_rgb24(req.width, req.height, rgb.data());
        if (res.png_bytes.empty()) {
            res.error = "PNG encoding failed";
            return res;
        }
    }

    res.n_txt = n_cond_txt;
    res.n_uncond_txt = n_uncond_txt;
    res.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    res.ok = true;
    return res;
}

} // namespace orochi
