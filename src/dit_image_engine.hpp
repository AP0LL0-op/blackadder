#pragma once
// dit_image_engine.hpp — BLACKADDER v2.0 Native Zero-ROCm Vulkan 1.2 Z-Image-Turbo S3-DiT Engine
// Ground-truth verified against stable-diffusion.cpp z_image.hpp, rope.hpp, dit.hpp, denoiser.hpp, conditioner.hpp.
// Uses DP4A gemm_s4_idp (30 main Q4_K layers) + gemm_s8_idp (4 Q8_0 refiner layers) + Wave32 Flash dit_ops.comp.
// Supports zero-overhead FP32 JIT-fused --lora adapters via lora_jit.hpp.
#include "lora_jit.hpp"
#include "vae_flux_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace orochi {

// --- Ground-truth Z-Image-Turbo math helpers (shared verbatim with tests/test_image_dit.cpp) ---

static inline std::string z_image_prompt_wrap(const std::string& prompt) {
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

static inline float z_image_time_snr_shift(float shift, float t) {
    if (shift == 1.0f) return t;
    return (shift * t) / (1.0f + (shift - 1.0f) * t);
}

// Exact DiscreteFlowDenoiser + SimpleScheduler (TIMESTEPS = 1000)
static inline std::vector<float> z_image_build_sigmas(int steps, float shift = 3.0f) {
    std::vector<float> sigmas;
    if (steps <= 0) return sigmas;
    constexpr int TIMESTEPS = 1000;
    sigmas.reserve((size_t)steps + 1u);
    float step_factor = (float)TIMESTEPS / (float)steps;
    for (int i = 0; i < steps; ++i) {
        int off = (int)((float)i * step_factor);
        int idx = TIMESTEPS - 1 - off;
        if (idx < 0) idx = 0;
        sigmas.push_back(z_image_time_snr_shift(shift, ((float)idx + 1.0f) / 1000.0f));
    }
    sigmas.push_back(0.0f);
    return sigmas;
}

// Exact ggml_compute_forward_timestep_embedding_f32 (cos first, sin second, max_period=10000)
static inline void z_image_timestep_embed(float t_input, int dim, float* out, int max_period = 10000) {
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

// Exact Z-Image AdaLN modulation (no shift!): y = x * (1 + scale)
static inline void z_image_adaln_modulate_ref(const float* x, const float* scale, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = x[i] * (1.0f + scale[i]);
}

// Exact Z-Image AdaLN gate residual: out = x + tanh(gate) * y
static inline void z_image_adaln_gate_ref(const float* x, const float* y, const float* gate, float* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = x[i] + std::tanh(gate[i]) * y[i];
}

// Exact Z-Image 2x2 patchify (patch_last = false: token = hy*w_len + wx, feat = (py*pw + px)*C + c)
static inline void z_image_patchify_2x2(const float* nchw, int C, int H, int W, std::vector<float>& out) {
    int ph = 2, pw = 2;
    int h_len = H / ph, w_len = W / pw;
    int feat = ph * pw * C;
    out.assign((size_t)h_len * w_len * feat, 0.0f);
    for (int hy = 0; hy < h_len; ++hy) {
        for (int wx = 0; wx < w_len; ++wx) {
            float* tok = out.data() + (size_t)(hy * w_len + wx) * feat;
            for (int py = 0; py < ph; ++py) {
                for (int px = 0; px < pw; ++px) {
                    int iy = hy * ph + py;
                    int ix = wx * pw + px;
                    int fbase = (py * pw + px) * C;
                    for (int c = 0; c < C; ++c) {
                        tok[fbase + c] = nchw[((size_t)c * H + iy) * W + ix];
                    }
                }
            }
        }
    }
}

// Exact inverse of z_image_patchify_2x2
static inline void z_image_unpatchify_2x2(const float* tokens, int C, int H, int W, std::vector<float>& out_nchw) {
    int ph = 2, pw = 2;
    int h_len = H / ph, w_len = W / pw;
    int feat = ph * pw * C;
    out_nchw.assign((size_t)C * H * W, 0.0f);
    for (int hy = 0; hy < h_len; ++hy) {
        for (int wx = 0; wx < w_len; ++wx) {
            const float* tok = tokens + (size_t)(hy * w_len + wx) * feat;
            for (int py = 0; py < ph; ++py) {
                for (int px = 0; px < pw; ++px) {
                    int iy = hy * ph + py;
                    int ix = wx * pw + px;
                    int fbase = (py * pw + px) * C;
                    for (int c = 0; c < C; ++c) {
                        out_nchw[((size_t)c * H + iy) * W + ix] = tok[fbase + c];
                    }
                }
            }
        }
    }
}

static inline int z_image_bound_mod(int a, int m) {
    return (m - (a % m)) % m;
}

// Exact Z-Image 3-axis M-RoPE table builder (theta=256, axes_dim={32, 48, 48}, SEQ_MULTI_OF=32)
// Returns [L_txt + L_img, head_dim] floats laid out as (cos0, sin0, cos1, sin1, ...) per token.
static inline void z_image_mrope_build_table(int h_lat, int w_lat, int n_txt, int seq_multi_of,
                                             float theta, const int axes_dim[3],
                                             std::vector<float>& out_cs, int& out_L_txt, int& out_L_img) {
    const int patch = 2;
    int h_len = h_lat / patch;
    int w_len = w_lat / patch;
    int n_img = h_len * w_len;
    out_L_txt = n_txt + z_image_bound_mod(n_txt, seq_multi_of);
    out_L_img = n_img + z_image_bound_mod(n_img, seq_multi_of);
    int T = out_L_txt + out_L_img;
    int half_total = (axes_dim[0] + axes_dim[1] + axes_dim[2]) / 2;
    out_cs.assign((size_t)T * half_total * 2u, 0.0f);

    // Precompute omegas for each axis: rope.hpp:64-68 -> scale = 2*j/dim, omega = theta^(-scale)
    std::vector<float> omega[3];
    for (int a = 0; a < 3; ++a) {
        int hd = axes_dim[a] / 2;
        omega[a].resize((size_t)hd);
        for (int j = 0; j < hd; ++j) {
            float sc = (2.0f * (float)j) / (float)axes_dim[a];
            omega[a][j] = 1.0f / std::pow(theta, sc);
        }
    }

    auto fill_tok = [&](int t_idx, float p0, float p1, float p2) {
        float pos[3] = {p0, p1, p2};
        float* dst = out_cs.data() + (size_t)t_idx * half_total * 2u;
        int pair_off = 0;
        for (int a = 0; a < 3; ++a) {
            int hd = axes_dim[a] / 2;
            for (int j = 0; j < hd; ++j) {
                float ang = pos[a] * omega[a][j];
                dst[(pair_off + j) * 2 + 0] = std::cos(ang);
                dst[(pair_off + j) * 2 + 1] = std::sin(ang);
            }
            pair_off += hd;
        }
    };

    // Text tokens (including pad tokens): (p + 1, 0, 0) per rope.hpp:912-914
    for (int i = 0; i < out_L_txt; ++i) fill_tok(i, (float)(i + 1), 0.0f, 0.0f);
    // Real image tokens: (out_L_txt + 1, row, col) per rope.hpp:917-918
    float t_img = (float)(out_L_txt + 1);
    for (int r = 0; r < h_len; ++r)
        for (int c = 0; c < w_len; ++c)
            fill_tok(out_L_txt + r * w_len + c, t_img, (float)r, (float)c);
    // Image pad tokens: (0, 0, 0) per rope.hpp:922
    for (int i = n_img; i < out_L_img; ++i) fill_tok(out_L_txt + i, 0.0f, 0.0f, 0.0f);
}

static inline void z_image_mrope_apply_ref(const float* x, const float* cs, float* out, int head_dim) {
    int half = head_dim / 2;
    for (int k = 0; k < half; ++k) {
        float x0 = x[2 * k], x1 = x[2 * k + 1];
        float c = cs[2 * k], s = cs[2 * k + 1];
        out[2 * k]     = x0 * c - x1 * s;
        out[2 * k + 1] = x0 * s + x1 * c;
    }
}

struct ZImageConfig {
    int patch_size = 2;
    int hidden_size = 3840;
    int ffn_hidden = 10240;
    int in_channels = 16;
    int out_channels = 16;
    int num_layers = 30;
    int num_refiner_layers = 2;
    int num_heads = 30;
    int head_dim = 128;
    int cap_feat_dim = 2560;
    int adaln_dim = 256;
    int seq_multi_of = 32;
    float norm_eps = 1e-5f;
    float qk_norm_eps = 1e-6f;
    float rope_theta = 256.0f;
    int axes_dim[3] = {32, 48, 48};
};

struct ZImageBlockMats {
    S4Matrix qkv{}, out{}, w1{}, w2{}, w3{}, adaln{};
    uint32_t norm1_v4 = 0, norm2_v4 = 0, ffn_norm1_v4 = 0, ffn_norm2_v4 = 0;
    uint32_t qk_norm_v4 = 0; // [q_norm (128), k_norm (128)] packed contiguously in b_f32
    uint32_t adaln_bias_v4 = 0;
    bool has_mod = false;
    bool is_s8 = false;
};

class ZImageDiTEngine {
public:
    ZImageConfig cfg;
    bool loaded = false;
    uint32_t cap_T = 0;
    std::string lora_summary;

    // Weight GPU buffers
    VkBuf b_s4{}, b_s8{}, b_f32{};
    // Host FP32 weights for tiny input/output projections (100% lossless, zero GPU overhead!)
    std::vector<float> h_cap_w, h_cap_b, h_x_w, h_x_b;
    std::vector<float> h_t0_w, h_t0_b, h_t2_w, h_t2_b;
    std::vector<float> h_fl_m_w, h_fl_m_b, h_fl_l_w, h_fl_l_b;
    std::vector<float> h_cap_norm; // [2560]
    uint32_t off_cap_pad_v4 = 0, off_x_pad_v4 = 0;

    std::vector<ZImageBlockMats> ctx_ref, noise_ref, main_layers;

    // Activation GPU buffers (O(1) Flash attention memory!)
    VkBuf b_x{}, b_xn{}, b_qkv{}, b_up{}, b_aout{};
    VkBuf b_xq{}, b_xs{}, b_rope{}, b_mod{}, b_temb{}, b_txt_save{};
    VkBuf b_rb_final{}, b_rb_mod{};

    // Compute pipelines (strictly distinct bindings for every read/write role!)
    VkPipe p_dit_mod{};      // a4=b_x, b4=b_xn, c4=b_f32, d4=b_mod, e4=b_aout (mode 0)
    VkPipe p_dit_post{};     // a4=b_x, b4=b_aout, c4=b_f32, d4=b_mod, e4=b_xn (mode 1)
    VkPipe p_dit_rope{};     // a4=b_x, b4=b_qkv, c4=b_f32, d4=b_rope, e4=b_aout (mode 2 & 3)
    VkPipe p_dit_swiglu{};   // a4=b_x, b4=b_qkv, c4=b_up, d4=b_mod, e4=b_aout (mode 4)
    VkPipe p_dit_final{};    // a4=b_aout, b4=b_xn, c4=b_f32, d4=b_mod, e4=b_up (mode 5)
    VkPipe p_dit_bias_mod{}; // a4=b_mod, b4=b_xn, c4=b_f32, d4=b_rope, e4=b_aout (mode 6)
    VkPipe p_dit_fill_x{};   // a4=b_x, b4=b_xn, c4=b_f32, d4=b_mod, e4=b_aout (mode 7)
    VkPipe p_dit_copy_x_txt{};  // a4=b_x -> e4=b_txt_save (mode 10)
    VkPipe p_dit_copy_txt_x{};  // a4=b_txt_save -> e4=b_x (mode 10)
    VkPipe p_dit_copy_x_aout{}; // a4=b_x -> e4=b_aout (mode 10)
    VkPipe p_dit_copy_aout_x{}; // a4=b_aout -> e4=b_x (mode 10)

    VkPipe p_qx_xn{}, p_qx_aout{}, p_qx_qkv{};
    VkPipe p_s4_qkv{}, p_s4_out{}, p_s4_w1{}, p_s4_w3{}, p_s4_w2{}, p_s4_adaln{};
    VkPipe p_s8_qkv{}, p_s8_out{}, p_s8_w1{}, p_s8_w3{}, p_s8_w2{}, p_s8_adaln{};
    bool use_idp = false;

    struct DitPC {
        uint32_t mode, T, H, N, w_off, b_off, a_off, extra;
        float    eps, alpha;
    };
    struct GemmPC { uint32_t q, s, x_str, y_str, M, K, B; float sc; };
    struct GemvPC { uint32_t q, s, xo, yo, M, K, add; float sc; };
    struct QuantPC { uint32_t x_str_v4, K, B, mode; };

    void free_workspace(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_dit_mod); eng.free_pipe(p_dit_post); eng.free_pipe(p_dit_rope);
        eng.free_pipe(p_dit_swiglu); eng.free_pipe(p_dit_final); eng.free_pipe(p_dit_bias_mod);
        eng.free_pipe(p_dit_fill_x);
        eng.free_pipe(p_dit_copy_x_txt); eng.free_pipe(p_dit_copy_txt_x);
        eng.free_pipe(p_dit_copy_x_aout); eng.free_pipe(p_dit_copy_aout_x);
        eng.free_pipe(p_qx_xn); eng.free_pipe(p_qx_aout); eng.free_pipe(p_qx_qkv);
        eng.free_pipe(p_s4_qkv); eng.free_pipe(p_s4_out); eng.free_pipe(p_s4_w1);
        eng.free_pipe(p_s4_w3); eng.free_pipe(p_s4_w2); eng.free_pipe(p_s4_adaln);
        eng.free_pipe(p_s8_qkv); eng.free_pipe(p_s8_out); eng.free_pipe(p_s8_w1);
        eng.free_pipe(p_s8_w3); eng.free_pipe(p_s8_w2); eng.free_pipe(p_s8_adaln);
        eng.free_buf(b_x); eng.free_buf(b_xn); eng.free_buf(b_qkv); eng.free_buf(b_up); eng.free_buf(b_aout);
        eng.free_buf(b_xq); eng.free_buf(b_xs); eng.free_buf(b_rope); eng.free_buf(b_mod);
        eng.free_buf(b_temb); eng.free_buf(b_txt_save); eng.free_buf(b_rb_final); eng.free_buf(b_rb_mod);
        cap_T = 0;
    }

    void free_vulkan(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        free_workspace(eng);
        eng.free_buf(b_s4); eng.free_buf(b_s8); eng.free_buf(b_f32);
        loaded = false;
    }

    bool load(DenseVulkanEngine& eng, const std::string& gguf_path, const std::vector<std::string>& lora_specs, int threads = 8) {
        free_vulkan(eng);
        gguf::GgufIndex idx;
        if (!gguf::parse_single_gguf_header(gguf_path, 0, false, idx)) {
            fprintf(stderr, "[DIT ERR] Failed parsing GGUF header: %s\n", gguf_path.c_str());
            return false;
        }
        idx.files.push_back(gguf_path);
        lora::LoraSet loras;
        if (!lora_specs.empty()) {
            std::string lerr;
            if (!loras.load_all(lora_specs, lerr)) {
                fprintf(stderr, "[DIT ERR] LoRA load failed: %s\n", lerr.c_str());
                return false;
            }
            lora_summary = loras.summary_string();
        }

        auto need_t = [&](const std::string& n) -> const gguf::GgufTensor& {
            auto it = idx.tensors.find(n);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[DIT ERR] Missing tensor '%s' in %s\n", n.c_str(), gguf_path.c_str());
                std::exit(1);
            }
            return it->second;
        };
        auto read_f32_tensor = [&](const std::string& n, std::vector<float>& dst) {
            const auto& gt = need_t(n);
            int K = (int)gt.dims[0];
            int M = (gt.ndims >= 2) ? (int)gt.dims[1] : 1;
            size_t rb = gguf::ggml_row_bytes(gt.type, K);
            FILE* f = std::fopen(gguf_path.c_str(), "rb");
            if (!f) { fprintf(stderr, "[DIT ERR] Cannot open %s\n", gguf_path.c_str()); std::exit(1); }
            std::vector<uint8_t> raw(rb);
            dst.resize((size_t)M * K);
            auto lidxs = loras.find_matches(gt.name, M, K);
            if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            gguf::fseek64(f, gt.abs_offset);
            for (int r = 0; r < M; ++r) {
                if (!gguf::read_exact(f, raw.data(), rb) || !gguf::dequant_ggml_row(raw.data(), gt.type, K, dst.data() + (size_t)r * K)) {
                    std::fclose(f);
                    fprintf(stderr, "[DIT ERR] Dequant failed for '%s'\n", n.c_str());
                    std::exit(1);
                }
                if (!lidxs.empty()) loras.apply_row_matches(lidxs, gt.name, r, K, dst.data() + (size_t)r * K);
            }
            std::fclose(f);
        };

        // Load tiny F32 input/output projections to host RAM (lossless!)
        read_f32_tensor("cap_embedder.0.weight", h_cap_norm);
        read_f32_tensor("cap_embedder.1.weight", h_cap_w);
        read_f32_tensor("cap_embedder.1.bias",   h_cap_b);
        read_f32_tensor("x_embedder.weight",     h_x_w);
        read_f32_tensor("x_embedder.bias",       h_x_b);
        read_f32_tensor("t_embedder.mlp.0.weight", h_t0_w);
        read_f32_tensor("t_embedder.mlp.0.bias",   h_t0_b);
        read_f32_tensor("t_embedder.mlp.2.weight", h_t2_w);
        read_f32_tensor("t_embedder.mlp.2.bias",   h_t2_b);
        read_f32_tensor("final_layer.adaLN_modulation.1.weight", h_fl_m_w);
        read_f32_tensor("final_layer.adaLN_modulation.1.bias",   h_fl_m_b);
        read_f32_tensor("final_layer.linear.weight", h_fl_l_w);
        read_f32_tensor("final_layer.linear.bias",   h_fl_l_b);

        // Pack all F32 norms, biases, and pad tokens into b_f32 (vec4 aligned)
        std::vector<float> host_f32;
        auto push_f32_vec = [&](const std::vector<float>& v) -> uint32_t {
            while ((host_f32.size() & 3u) != 0u) host_f32.push_back(0.0f);
            uint32_t v4 = (uint32_t)(host_f32.size() >> 2u);
            host_f32.insert(host_f32.end(), v.begin(), v.end());
            return v4;
        };
        auto push_f32_t = [&](const std::string& n) -> uint32_t {
            std::vector<float> tmp;
            read_f32_tensor(n, tmp);
            return push_f32_vec(tmp);
        };
        off_cap_pad_v4 = push_f32_t("cap_pad_token");
        off_x_pad_v4   = push_f32_t("x_pad_token");

        // Compute exact slab sizes for S4 (main layers) and S8 (refiners)
        uint64_t s4_cur = 0, s8_cur = 0;
        auto alloc_s4 = [&](int M, int K) -> S4Matrix {
            S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S4;
            uint64_t qb = ((uint64_t)M * (uint64_t)(K / 2) + 15ULL) & ~15ULL;
            uint64_t sb = s4_scale_bytes(M, K);
            m.off_q = s4_cur; s4_cur += qb;
            m.off_s = s4_cur; s4_cur += sb;
            return m;
        };
        auto alloc_s8 = [&](int M, int K) -> S4Matrix {
            S4Matrix m{}; m.M = M; m.K = K; m.fmt = FMT_S8;
            uint64_t qb = s8_q_bytes(M, K);
            uint64_t sb = s8_scale_bytes(M, K);
            m.off_q = s8_cur; s8_cur += qb;
            m.off_s = s8_cur; s8_cur += sb;
            return m;
        };

        struct PackJob { std::string name; S4Matrix mat; bool is_s8; };
        std::vector<PackJob> jobs;
        auto prep_block = [&](const std::string& pfx, bool has_mod, bool is_s8, ZImageBlockMats& bm) {
            bm.has_mod = has_mod;
            bm.is_s8   = is_s8;
            bm.norm1_v4     = push_f32_t(pfx + ".attention_norm1.weight");
            bm.norm2_v4     = push_f32_t(pfx + ".attention_norm2.weight");
            bm.ffn_norm1_v4 = push_f32_t(pfx + ".ffn_norm1.weight");
            bm.ffn_norm2_v4 = push_f32_t(pfx + ".ffn_norm2.weight");
            std::vector<float> qn, kn;
            read_f32_tensor(pfx + ".attention.q_norm.weight", qn);
            read_f32_tensor(pfx + ".attention.k_norm.weight", kn);
            qn.insert(qn.end(), kn.begin(), kn.end());
            bm.qk_norm_v4 = push_f32_vec(qn);

            auto reg = [&](const std::string& tn, S4Matrix& dst) {
                const auto& gt = need_t(tn);
                int K = (int)gt.dims[0], M = (int)gt.dims[1];
                dst = is_s8 ? alloc_s8(M, K) : alloc_s4(M, K);
                jobs.push_back({tn, dst, is_s8});
            };
            reg(pfx + ".attention.qkv.weight", bm.qkv);
            reg(pfx + ".attention.out.weight", bm.out);
            reg(pfx + ".feed_forward.w1.weight", bm.w1);
            reg(pfx + ".feed_forward.w2.weight", bm.w2);
            reg(pfx + ".feed_forward.w3.weight", bm.w3);
            if (has_mod) {
                reg(pfx + ".adaLN_modulation.0.weight", bm.adaln);
                bm.adaln_bias_v4 = push_f32_t(pfx + ".adaLN_modulation.0.bias");
            }
        };

        ctx_ref.resize((size_t)cfg.num_refiner_layers);
        for (int i = 0; i < cfg.num_refiner_layers; ++i)
            prep_block("context_refiner." + std::to_string(i), false, true, ctx_ref[i]);
        noise_ref.resize((size_t)cfg.num_refiner_layers);
        for (int i = 0; i < cfg.num_refiner_layers; ++i)
            prep_block("noise_refiner." + std::to_string(i), true, true, noise_ref[i]);
        main_layers.resize((size_t)cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i)
            prep_block("layers." + std::to_string(i), true, false, main_layers[i]);

        // Pack S4 and S8 slabs in parallel with CPU workers
        std::vector<uint8_t> host_s4(std::max<uint64_t>(16, s4_cur), 0);
        std::vector<uint8_t> host_s8(std::max<uint64_t>(16, s8_cur), 0);
        int nt = std::max(1, std::min(threads, 16));
        std::atomic<bool> pack_err{false};
        for (const auto& j : jobs) {
            const auto& gt = need_t(j.name);
            int M = j.mat.M, K = j.mat.K;
            size_t rb = gguf::ggml_row_bytes(gt.type, K);
            // Universal LoRA matching: supports both fused attention.qkv AND unfused Diffusers/Kohya to_q/to_k/to_v!
            lora::LoraSet::FusedSlicePlan fplan{};
            std::vector<size_t> lidxs;
            bool is_fused_qkv = (gt.name.size() > 21 &&
                                 gt.name.compare(gt.name.size() - 21, 21, ".attention.qkv.weight") == 0 &&
                                 (M % 3) == 0);
            if (is_fused_qkv) {
                std::string bp = gt.name.substr(0, gt.name.size() - 21);
                fplan = loras.prepare_fused_slices(
                    {gt.name},
                    {{bp + ".attention.to_q.weight"}, {bp + ".attention.to_k.weight"}, {bp + ".attention.to_v.weight"}},
                    M / 3, K);
                if (fplan.any()) loras.mark_fused_plan(fplan);
            } else {
                lidxs = loras.find_matches(gt.name, M, K);
                if (!lidxs.empty()) loras.mark_matches_fused(lidxs);
            }
            const bool hl = is_fused_qkv ? fplan.any() : !lidxs.empty();
            uint8_t* slab = j.is_s8 ? host_s8.data() : host_s4.data();
            int workers = (M >= 64) ? nt : 1;
            auto worker = [&](int t) {
                FILE* f = std::fopen(gguf_path.c_str(), "rb");
                if (!f) { pack_err.store(true); return; }
                std::vector<uint8_t> raw(rb);
                std::vector<float> row_f(K);
                int r0 = (t * M) / workers, r1 = ((t + 1) * M) / workers;
                gguf::fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
                if (j.is_s8) {
                    size_t s_str = s8_row_s16_stride(K);
                    int ng32 = K >> 5;
                    int8_t* qd = (int8_t*)(slab + j.mat.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.mat.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) || !gguf::dequant_ggml_row(raw.data(), gt.type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (hl) {
                            if (is_fused_qkv) loras.apply_row_fused_plan(fplan, gt.name, r, K, row_f.data());
                            else              loras.apply_row_matches(lidxs, gt.name, r, K, row_f.data());
                        }
                        for (int g = 0; g < ng32; ++g)
                            quant32_s8(row_f.data() + (g << 5), qd + (size_t)r * K + (g << 5), sd + (size_t)r * s_str + g);
                    }
                } else {
                    size_t s_str = s4_row_s16_stride(K);
                    int ng128 = K >> 7;
                    uint32_t* qd = (uint32_t*)(slab + j.mat.off_q);
                    uint16_t* sd = (uint16_t*)(slab + j.mat.off_s);
                    for (int r = r0; r < r1; ++r) {
                        if (!gguf::read_exact(f, raw.data(), rb) || !gguf::dequant_ggml_row(raw.data(), gt.type, K, row_f.data())) {
                            pack_err.store(true); break;
                        }
                        if (hl) {
                            if (is_fused_qkv) loras.apply_row_fused_plan(fplan, gt.name, r, K, row_f.data());
                            else              loras.apply_row_matches(lidxs, gt.name, r, K, row_f.data());
                        }
                        for (int g = 0; g < ng128; ++g)
                            quant128_s4_magic(row_f.data() + (g << 7), qd + (size_t)r * (K / 8) + (g << 4), sd + (size_t)r * s_str + g);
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
                fprintf(stderr, "[DIT ERR] Failed packing '%s'\n", j.name.c_str());
                return false;
            }
        }

        auto u_dst = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_s4  = eng.make_weight_buf(host_s4.size(), u_dst);
        b_s8  = eng.make_weight_buf(host_s8.size(), u_dst);
        b_f32 = eng.make_weight_buf(std::max<VkDeviceSize>(16, host_f32.size() * 4ULL), u_dst);
        eng.upload_chunked(b_s4,  host_s4.data(), host_s4.size());
        eng.upload_chunked(b_s8,  host_s8.data(), host_s8.size());
        eng.upload_chunked(b_f32, host_f32.data(), host_f32.size() * 4ULL);
        use_idp = eng.has_int_dot_4x8_signed;
        loaded = true;
        printf("[DIT] Loaded Z-Image-Turbo (S4=%.2f GiB, S8=%.1f MiB, F32=%.1f MiB, DP4A=%s%s%s)\n",
               (double)host_s4.size() / 1073741824.0,
               (double)host_s8.size() / 1048576.0,
               (double)host_f32.size() * 4.0 / 1048576.0,
               use_idp ? "ON" : "FALLBACK",
               lora_summary.empty() ? "" : ", LoRA=", lora_summary.c_str());
        if (!loras.empty()) loras.report_fusion_telemetry("Z-IMAGE DIT");
        fflush(stdout);
        return true;
    }

    bool ensure_workspace(DenseVulkanEngine& eng, uint32_t T_max, uint32_t L_txt_max) {
        if (cap_T >= T_max && b_x.buf) return true;
        free_workspace(eng);
        uint32_t H = (uint32_t)cfg.hidden_size;      // 3840
        uint32_t F = (uint32_t)cfg.ffn_hidden;       // 10240
        uint32_t QKV = (uint32_t)(3 * cfg.num_heads * cfg.head_dim); // 11520
        auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        b_x        = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xn       = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_qkv      = eng.make_buf((VkDeviceSize)T_max * QKV * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_up       = eng.make_buf((VkDeviceSize)T_max * F * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_aout     = eng.make_buf((VkDeviceSize)T_max * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xq       = eng.make_buf((VkDeviceSize)T_max * F, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_xs       = eng.make_buf((VkDeviceSize)T_max * (F / 32u) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rope     = eng.make_buf((VkDeviceSize)T_max * (uint32_t)cfg.head_dim * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_mod      = eng.make_buf((VkDeviceSize)(4u * H) * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_temb     = eng.make_buf((VkDeviceSize)cfg.adaln_dim * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_txt_save = eng.make_buf((VkDeviceSize)std::max<uint32_t>(32u, L_txt_max) * H * 4ULL, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb_final = eng.make_host_cached_buf((VkDeviceSize)T_max * H * 4ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        b_rb_mod   = eng.make_host_cached_buf((VkDeviceSize)H * 4ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        auto mk_dit = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d, const VkBuf& e) {
            return eng.make_pipe_mem(dit_ops_spv, dit_ops_spv_len, {a, b, c, d, e}, sizeof(DitPC), true);
        };
        p_dit_mod         = mk_dit(b_x, b_xn, b_f32, b_mod, b_aout);
        p_dit_post        = mk_dit(b_x, b_aout, b_f32, b_mod, b_xn);
        p_dit_rope        = mk_dit(b_x, b_qkv, b_f32, b_rope, b_aout);
        p_dit_swiglu      = mk_dit(b_x, b_qkv, b_up, b_mod, b_aout);
        p_dit_final       = mk_dit(b_aout, b_xn, b_f32, b_mod, b_up);
        p_dit_bias_mod    = mk_dit(b_mod, b_xn, b_f32, b_rope, b_aout);
        p_dit_fill_x      = mk_dit(b_x, b_xn, b_f32, b_mod, b_aout);
        p_dit_copy_x_txt  = mk_dit(b_x, b_xn, b_f32, b_mod, b_txt_save);
        p_dit_copy_txt_x  = mk_dit(b_txt_save, b_xn, b_f32, b_mod, b_x);
        p_dit_copy_x_aout = mk_dit(b_x, b_xn, b_f32, b_mod, b_aout);
        p_dit_copy_aout_x = mk_dit(b_aout, b_xn, b_f32, b_mod, b_x);

        p_qx_xn   = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_xn, b_xq, b_xs}, sizeof(QuantPC), false);
        p_qx_aout = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_aout, b_xq, b_xs}, sizeof(QuantPC), false);
        p_qx_qkv  = eng.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {b_qkv, b_xq, b_xs}, sizeof(QuantPC), false);

        const unsigned char* s4_spv = use_idp ? gemm_s4_idp_spv : gemm_s4_batch_spv;
        unsigned int s4_len         = use_idp ? gemm_s4_idp_spv_len : gemm_s4_batch_spv_len;
        const unsigned char* s8_spv = use_idp ? gemm_s8_idp_spv : gemm_s8_batch_spv;
        unsigned int s8_len         = use_idp ? gemm_s8_idp_spv_len : gemm_s8_batch_spv_len;

        auto mk_gemm = [&](const unsigned char* spv, unsigned int len, const VkBuf& slab, const VkBuf& x, const VkBuf& y) {
            if (use_idp) return eng.make_pipe_mem(spv, len, {slab, slab, b_xq, b_xs, y}, sizeof(GemmPC), false);
            return eng.make_pipe_mem(spv, len, {slab, slab, x, y}, sizeof(GemmPC), false);
        };
        p_s4_qkv = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_qkv);
        p_s4_out = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_aout);
        p_s4_w1  = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_qkv);
        p_s4_w3  = mk_gemm(s4_spv, s4_len, b_s4, b_xn, b_up);
        p_s4_w2  = mk_gemm(s4_spv, s4_len, b_s4, b_qkv, b_aout);
        p_s4_adaln = eng.make_pipe_mem(gemv_s4_off_spv, gemv_s4_off_spv_len, {b_s4, b_s4, b_temb, b_mod}, sizeof(GemvPC), true);

        p_s8_qkv = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_qkv);
        p_s8_out = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_aout);
        p_s8_w1  = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_qkv);
        p_s8_w3  = mk_gemm(s8_spv, s8_len, b_s8, b_xn, b_up);
        p_s8_w2  = mk_gemm(s8_spv, s8_len, b_s8, b_qkv, b_aout);
        p_s8_adaln = eng.make_pipe_mem(gemv_s8_off_spv, gemv_s8_off_spv_len, {b_s8, b_s8, b_temb, b_mod}, sizeof(GemvPC), true);

        cap_T = T_max;
        return true;
    }

    // Small lossless CPU matmul: y[N, M] = x[N, K] @ W[M, K]^T + bias[M]
    static void cpu_linear_f32(const float* x, const float* w, const float* b, float* y, int N, int M, int K) {
        for (int n = 0; n < N; ++n) {
            const float* xr = x + (size_t)n * K;
            float* yr = y + (size_t)n * M;
            for (int m = 0; m < M; ++m) {
                const float* wr = w + (size_t)m * K;
                float acc = b ? b[m] : 0.0f;
                for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                yr[m] = acc;
            }
        }
    }

    void record_block(DenseVulkanEngine& eng, const ZImageBlockMats& bm, uint32_t T, uint32_t rope_off_v4) {
        uint32_t H = (uint32_t)cfg.hidden_size;
        uint32_t F = (uint32_t)cfg.ffn_hidden;
        uint32_t NH = (uint32_t)cfg.num_heads;
        uint32_t QKV_V4 = (3u * NH * 32u);
        auto emit_gemm = [&](const VkPipe& p, const S4Matrix& m) {
            uint32_t x_str = use_idp ? ((uint32_t)m.K >> 2u) : ((uint32_t)m.K >> 2u);
            GemmPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), x_str, (uint32_t)m.M, (uint32_t)m.M, (uint32_t)m.K, T, 1.0f};
            if (use_idp) eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)m.M + 63u) / 64u, (T + 63u) / 64u);
            else         eng.dispatch2d(p, &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, (T + 15u) / 16u);
        };
        auto emit_quant = [&](const VkPipe& qp, uint32_t K) {
            if (!use_idp) return;
            QuantPC qpc{K >> 2u, K, T, 0u};
            eng.dispatch(qp, &qpc, sizeof(qpc), ((T * (K >> 5u)) + 255u) / 256u);
            eng.barrier();
        };

        // 0. Optional AdaLN modulation vector: b_mod = adaln(b_temb) + bias
        if (bm.has_mod) {
            GemvPC gpc{(uint32_t)(bm.adaln.off_q >> 4), (uint32_t)(bm.adaln.off_s >> 2), 0u, 0u,
                       (uint32_t)bm.adaln.M, (uint32_t)bm.adaln.K, 0u, 1.0f};
            eng.dispatch(bm.is_s8 ? p_s8_adaln : p_s4_adaln, &gpc, sizeof(gpc), ((uint32_t)bm.adaln.M + 7u) / 8u);
            eng.barrier();
            DitPC bpc{6u, 1u, 4u * H, 0u, bm.adaln_bias_v4, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_dit_bias_mod, &bpc, sizeof(bpc), (H + 127u) / 128u);
            eng.barrier();
        }
        uint32_t h_v4 = H >> 2u;

        // 1. Pre-attn RMSNorm (+ scale_msa) -> b_xn
        {
            DitPC pc{0u, T, H, 0u, bm.norm1_v4, 0u, 0u, bm.has_mod ? 1u : 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_dit_mod, &pc, sizeof(pc), T);
            eng.barrier();
        }
        // 2. QKV projection -> b_qkv
        emit_quant(p_qx_xn, H);
        emit_gemm(bm.is_s8 ? p_s8_qkv : p_s4_qkv, bm.qkv);
        eng.barrier();
        // 3. QK-RMSNorm (eps=1e-6) + 3-axis interleaved M-RoPE
        {
            DitPC pc{2u, T, 128u, NH, bm.qk_norm_v4, 0u, 0u, rope_off_v4, cfg.qk_norm_eps, 0.0f};
            eng.dispatch2d(p_dit_rope, &pc, sizeof(pc), T, (NH + 3u) / 4u);
            eng.barrier();
        }
        // 4. O(1)-memory Flash-Attention 2 bidirectional self-attention (BQ=16, BK=32) -> b_aout
        {
            DitPC pc{3u, T, 128u, NH, 0u, 0u, 0u, QKV_V4, 0.0f, 1.0f / std::sqrt(128.0f)};
            eng.dispatch2d(p_dit_rope, &pc, sizeof(pc), (T + 15u) / 16u, NH);
            eng.barrier();
        }
        // 5. Out projection -> b_aout (quantize b_aout -> b_xq/b_xs first; note non-IDP fallback reads b_aout in-place so swap!)
        if (use_idp) {
            emit_quant(p_qx_aout, H);
            emit_gemm(bm.is_s8 ? p_s8_out : p_s4_out, bm.out);
        } else {
            // Non-IDP fallback: copy b_aout -> b_xn first so input and output buffers are strictly distinct
            eng.transfer_barrier();
            VkBufferCopy cp{0, 0, (VkDeviceSize)T * H * 4ULL};
            vkCmdCopyBuffer(eng.cmd, b_aout.buf, b_xn.buf, 1, &cp);
            eng.transfer_barrier();
            emit_gemm(bm.is_s8 ? p_s8_out : p_s4_out, bm.out);
        }
        eng.barrier();
        // 6. Post-attn RMSNorm (+ tanh(gate_msa)) + residual -> b_x
        {
            DitPC pc{1u, T, H, 0u, bm.norm2_v4, h_v4, 0u, bm.has_mod ? 1u : 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_dit_post, &pc, sizeof(pc), T);
            eng.barrier();
        }
        // 7. Pre-FFN RMSNorm (+ scale_mlp) -> b_xn
        {
            DitPC pc{0u, T, H, 0u, bm.ffn_norm1_v4, 2u * h_v4, 0u, bm.has_mod ? 1u : 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_dit_mod, &pc, sizeof(pc), T);
            eng.barrier();
        }
        // 8. w1 -> b_qkv, w3 -> b_up, SwiGLU -> b_qkv
        emit_quant(p_qx_xn, H);
        emit_gemm(bm.is_s8 ? p_s8_w1 : p_s4_w1, bm.w1);
        emit_gemm(bm.is_s8 ? p_s8_w3 : p_s4_w3, bm.w3);
        eng.barrier();
        {
            uint32_t f_tot_v4 = (T * F) >> 2u;
            DitPC pc{4u, T, f_tot_v4, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_dit_swiglu, &pc, sizeof(pc), (f_tot_v4 + 127u) / 128u);
            eng.barrier();
        }
        // 9. w2 -> b_aout
        emit_quant(p_qx_qkv, F);
        emit_gemm(bm.is_s8 ? p_s8_w2 : p_s4_w2, bm.w2);
        eng.barrier();
        // 10. Post-FFN RMSNorm (+ tanh(gate_mlp)) + residual -> b_x
        {
            DitPC pc{1u, T, H, 0u, bm.ffn_norm2_v4, 3u * h_v4, 0u, bm.has_mod ? 1u : 0u, cfg.norm_eps, 0.0f};
            eng.dispatch(p_dit_post, &pc, sizeof(pc), T);
            eng.barrier();
        }
    }

    // Generate [16, height/8, width/8] NCHW denoised latent from Qwen3-4B penultimate hidden states [n_txt, 2560]
    bool generate_latent(DenseVulkanEngine& eng,
                         const float* txt_hidden, int n_txt,
                         int width, int height, int steps, float shift, uint64_t seed,
                         std::vector<float>& out_latent, double& out_dit_ms) {
        if (!loaded || n_txt <= 0 || (width % 16) != 0 || (height % 16) != 0) {
            fprintf(stderr, "[DIT ERR] Invalid input dims (%dx%d, n_txt=%d)\n", width, height, n_txt);
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        int h_lat = height / 8, w_lat = width / 8;
        int n_img = (h_lat / 2) * (w_lat / 2);
        std::vector<float> rope_cs;
        int L_txt = 0, L_img = 0;
        z_image_mrope_build_table(h_lat, w_lat, n_txt, cfg.seq_multi_of, cfg.rope_theta, cfg.axes_dim,
                                  rope_cs, L_txt, L_img);
        int T = L_txt + L_img;
        if (!ensure_workspace(eng, (uint32_t)T, (uint32_t)L_txt)) return false;

        int H = cfg.hidden_size;
        int C_in = cfg.in_channels;
        int patch_feat = cfg.patch_size * cfg.patch_size * C_in; // 64
        eng.upload_chunked(b_rope, rope_cs.data(), rope_cs.size() * 4ULL);

        // 1. Caption embedding on CPU: RMSNorm(cap_feat, cap_embedder.0, 1e-5) -> cap_embedder.1
        std::vector<float> txt_norm((size_t)n_txt * cfg.cap_feat_dim);
        for (int t = 0; t < n_txt; ++t) {
            const float* src = txt_hidden + (size_t)t * cfg.cap_feat_dim;
            float* dst = txt_norm.data() + (size_t)t * cfg.cap_feat_dim;
            double ss = 0.0;
            for (int i = 0; i < cfg.cap_feat_dim; ++i) ss += (double)src[i] * src[i];
            float inv = 1.0f / std::sqrt((float)(ss / (double)cfg.cap_feat_dim) + cfg.norm_eps);
            for (int i = 0; i < cfg.cap_feat_dim; ++i) dst[i] = src[i] * inv * h_cap_norm[i];
        }
        std::vector<float> txt_emb((size_t)n_txt * H);
        cpu_linear_f32(txt_norm.data(), h_cap_w.data(), h_cap_b.data(), txt_emb.data(), n_txt, H, cfg.cap_feat_dim);
        eng.upload_chunked(b_x, txt_emb.data(), txt_emb.size() * 4ULL);

        // 2. Pad caption tokens with cap_pad_token + run context_refiner.0..1 ONCE -> save into b_txt_save!
        eng.begin_cmd();
        if (L_txt > n_txt) {
            DitPC pc{7u, (uint32_t)(L_txt - n_txt), (uint32_t)H, 0u, off_cap_pad_v4, 0u,
                     (uint32_t)((size_t)n_txt * (H >> 2)), 0u, 0.0f, 0.0f};
            eng.dispatch(p_dit_fill_x, &pc, sizeof(pc), (((uint32_t)(L_txt - n_txt) * ((uint32_t)H >> 2)) + 127u) / 128u);
            eng.barrier();
        }
        for (int i = 0; i < cfg.num_refiner_layers; ++i)
            record_block(eng, ctx_ref[i], (uint32_t)L_txt, 0u);
        {
            uint32_t n_v4 = ((uint32_t)L_txt * (uint32_t)H) >> 2u;
            DitPC pc{10u, 1u, n_v4, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
            eng.dispatch(p_dit_copy_x_txt, &pc, sizeof(pc), (n_v4 + 127u) / 128u);
            eng.barrier();
        }
        eng.submit_and_wait();

        // 3. Initialize Gaussian noise latent x ~ N(0, 1) deterministically from seed
        size_t lat_n = (size_t)C_in * h_lat * w_lat;
        std::vector<float> x(lat_n);
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < lat_n; ++i) x[i] = nd(rng);

        // 4. Exact Z-Image Flow-Matching Euler loop
        std::vector<float> sigmas = z_image_build_sigmas(steps, shift);
        std::vector<float> x_tok, img_emb((size_t)n_img * H);
        std::vector<float> t_freq(256), t_mid(1024), t_emb(256), t_silu(256), fl_scale(H);
        std::vector<float> fl_norm_img((size_t)n_img * H), fl_out((size_t)n_img * patch_feat), v_nchw;
        uint32_t img_rope_off_v4 = (uint32_t)L_txt * 32u;

        for (int s = 0; s < steps; ++s) {
            float sigma = sigmas[s];
            float sigma_next = sigmas[s + 1];
            // Ground-truth sd.cpp diffusion_engine.cpp:2148: t_input = 1000.0f - sigma * 1000.0f
            float t_input = 1000.0f - sigma * 1000.0f;
            z_image_timestep_embed(t_input, 256, t_freq.data());
            cpu_linear_f32(t_freq.data(), h_t0_w.data(), h_t0_b.data(), t_mid.data(), 1, 1024, 256);
            for (int i = 0; i < 1024; ++i) t_mid[i] = t_mid[i] / (1.0f + std::exp(-std::max(-80.0f, std::min(80.0f, t_mid[i]))));
            cpu_linear_f32(t_mid.data(), h_t2_w.data(), h_t2_b.data(), t_emb.data(), 1, 256, 1024);
            for (int i = 0; i < 256; ++i) t_silu[i] = t_emb[i] / (1.0f + std::exp(-std::max(-80.0f, std::min(80.0f, t_emb[i]))));
            cpu_linear_f32(t_silu.data(), h_fl_m_w.data(), h_fl_m_b.data(), fl_scale.data(), 1, H, 256);

            // Patchify & x_embedder on CPU (< 2 ms)
            z_image_patchify_2x2(x.data(), C_in, h_lat, w_lat, x_tok);
            cpu_linear_f32(x_tok.data(), h_x_w.data(), h_x_b.data(), img_emb.data(), n_img, H, patch_feat);

            eng.upload_chunked(b_temb, t_emb.data(), 256ULL * 4ULL);
            eng.upload_chunked(b_x, img_emb.data(), img_emb.size() * 4ULL);

            eng.begin_cmd();
            // Pad image tokens with x_pad_token
            if (L_img > n_img) {
                DitPC pc{7u, (uint32_t)(L_img - n_img), (uint32_t)H, 0u, off_x_pad_v4, 0u,
                         (uint32_t)((size_t)n_img * (H >> 2)), 0u, 0.0f, 0.0f};
                eng.dispatch(p_dit_fill_x, &pc, sizeof(pc), (((uint32_t)(L_img - n_img) * ((uint32_t)H >> 2)) + 127u) / 128u);
                eng.barrier();
            }
            // noise_refiner.0..1 on image tokens
            for (int i = 0; i < cfg.num_refiner_layers; ++i)
                record_block(eng, noise_ref[i], (uint32_t)L_img, img_rope_off_v4);
            // Concatenate [b_txt_save; refined_img] -> b_x using b_aout as staging (zero overlap!)
            {
                uint32_t img_v4 = ((uint32_t)L_img * (uint32_t)H) >> 2u;
                uint32_t txt_v4 = ((uint32_t)L_txt * (uint32_t)H) >> 2u;
                DitPC c1{10u, 1u, img_v4, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_dit_copy_x_aout, &c1, sizeof(c1), (img_v4 + 127u) / 128u);
                eng.barrier();
                DitPC c2{10u, 1u, txt_v4, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_dit_copy_txt_x, &c2, sizeof(c2), (txt_v4 + 127u) / 128u);
                DitPC c3{10u, 1u, img_v4, 0u, txt_v4, 0u, 0u, 0u, 0.0f, 0.0f};
                eng.dispatch(p_dit_copy_aout_x, &c3, sizeof(c3), (img_v4 + 127u) / 128u);
                eng.barrier();
            }
            // 30 main single-stream DiT blocks
            for (int i = 0; i < cfg.num_layers; ++i)
                record_block(eng, main_layers[i], (uint32_t)T, 0u);

            // Slice real image tokens [L_txt .. L_txt + n_img) -> b_aout
            {
                uint32_t img_real_v4 = ((uint32_t)n_img * (uint32_t)H) >> 2u;
                uint32_t txt_v4 = ((uint32_t)L_txt * (uint32_t)H) >> 2u;
                DitPC c4{10u, 1u, img_real_v4, 0u, 0u, 0u, txt_v4, 0u, 0.0f, 0.0f};
                eng.dispatch(p_dit_copy_x_aout, &c4, sizeof(c4), (img_real_v4 + 127u) / 128u);
                eng.transfer_barrier();
            }
            eng.submit_and_wait();

            // FinalLayer LayerNorm (no affine, 1e-6) * (1 + fl_scale) -> upload fl_scale into b_mod
            eng.upload_chunked(b_mod, fl_scale.data(), (size_t)H * 4ULL);
            eng.begin_cmd();
            {
                DitPC fpc{5u, (uint32_t)n_img, (uint32_t)H, 0u, 0u, 0u, 0u, 0u, 1e-6f, 0.0f};
                eng.dispatch(p_dit_final, &fpc, sizeof(fpc), (uint32_t)n_img);
                eng.transfer_barrier();
                VkBufferCopy crb{0, 0, (VkDeviceSize)n_img * (size_t)H * 4ULL};
                vkCmdCopyBuffer(eng.cmd, b_xn.buf, b_rb_final.buf, 1, &crb);
            }
            eng.submit_and_wait();

            // final_layer.linear (3840 -> 64) + unpatchify + negate (v_pred = -out) + Euler step!
            cpu_linear_f32((const float*)b_rb_final.mapped, h_fl_l_w.data(), h_fl_l_b.data(), fl_out.data(), n_img, patch_feat, H);
            z_image_unpatchify_2x2(fl_out.data(), C_in, h_lat, w_lat, v_nchw);
            float dt = sigma_next - sigma; // negative step from 1.0 -> 0.0
            for (size_t i = 0; i < lat_n; ++i) x[i] += dt * (-v_nchw[i]);
        }

        out_latent = std::move(x);
        out_dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
};

} // namespace orochi
