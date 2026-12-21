#pragma once
// dit_audio_engine.hpp — [v2.0-audio] Pure Vulkan 1.2 ACE-Step v1.5 Turbo Music/Audio DiT Engine
// Built-in Qwen3-Embedding-0.6B Text Encoder + Condition Encoder (Lyric 8L + Timbre 4L + TextProj)
// + 24L ACE-Step v1.5 Turbo DiT (AdaLN + Alternating Sliding-128/Full GQA + Cross-Attn + SwiGLU)
// + 8-step Flow-Matching Euler Sampler (exact Philox4x32-10 noise!) + Vulkan Oobleck 1D 48 kHz VAE.
// ALL Q8_0 linear projections packed losslessly into planar FMT_S8 -> gemm_s8_idp DP4A (~29.5 TF RDNA2!).
// Supports repeatable --lora path[:scale] JIT-fused in FP32 via src/lora_jit.hpp (0% runtime overhead!).
// ZERO CUDA, ZERO PyTorch, ZERO Python, ZERO edits to src/engine/, 100% deterministic Vulkan teardown.
#include "lora_jit.hpp"
#include "vae_oobleck_1d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <thread>
#include <vector>

namespace orochi {
namespace audio_dit {

// ---------- Exact ACE-Step / cuRAND Philox4x32-10 PRNG (matching acestep.cpp/src/philox.h) ----------
static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;
static constexpr float CURAND_2POW32_INV     = 2.3283064365386963e-10f;
static constexpr float CURAND_2POW32_INV_2PI = 1.4629180792671596e-09f;

struct Philox4 { uint32_t x, y, z, w; };

static inline void mulhilo32(uint32_t a, uint32_t b, uint32_t* hi, uint32_t* lo) {
    uint64_t p = (uint64_t)a * (uint64_t)b;
    *lo = (uint32_t)p;
    *hi = (uint32_t)(p >> 32);
}

static inline Philox4 philox_round(Philox4 c, uint32_t k0, uint32_t k1) {
    uint32_t hi0, lo0, hi1, lo1;
    mulhilo32(PHILOX_M0, c.x, &hi0, &lo0);
    mulhilo32(PHILOX_M1, c.z, &hi1, &lo1);
    return {hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0};
}

static inline Philox4 philox4x32_10(Philox4 c, uint32_t slo, uint32_t shi) {
    uint32_t k0 = slo, k1 = shi;
    for (int r = 0; r < 10; ++r) {
        c = philox_round(c, k0, k1);
        if (r < 9) { k0 += PHILOX_W0; k1 += PHILOX_W1; }
    }
    return c;
}

static inline void box_muller(uint32_t u0, uint32_t u1, float* n0, float* n1) {
    float u = (float)u0 * CURAND_2POW32_INV + (CURAND_2POW32_INV * 0.5f);
    float v = (float)u1 * CURAND_2POW32_INV_2PI + (CURAND_2POW32_INV_2PI * 0.5f);
    float s = std::sqrt(-2.0f * std::log(u));
    *n0 = s * std::sin(v);
    *n1 = s * std::cos(v);
}

static inline float f32_bf16_roundtrip(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    float y = 0.0f;
    std::memcpy(&y, &bits, 4);
    return y;
}

static inline void philox_randn(int64_t seed, float* out, int n, bool bf16_round = true) {
    uint32_t slo = (uint32_t)(uint64_t)seed;
    uint32_t shi = (uint32_t)((uint64_t)seed >> 32);
    for (int k = 0; k < n; ++k) {
        uint64_t sub = (uint64_t)(int64_t)k;
        Philox4 ctr{0u, 0u, (uint32_t)sub, (uint32_t)(sub >> 32)};
        Philox4 r = philox4x32_10(ctr, slo, shi);
        float n0 = 0.0f, n1 = 0.0f;
        box_muller(r.x, r.y, &n0, &n1);
        out[k] = bf16_round ? f32_bf16_roundtrip(n0) : n0;
    }
}

// ---------- Exact Flow-Matching Schedule & Timestep Embedding ----------
// Matches acestep.cpp/src/pipeline-synth-ops.cpp:259-263
static inline std::vector<float> build_turbo_schedule(int steps, float shift = 3.0f) {
    if (steps <= 0) steps = 8;
    std::vector<float> sched(steps);
    for (int i = 0; i < steps; ++i) {
        float t = 1.0f - (float)i / (float)steps;
        sched[i] = shift * t / (1.0f + (shift - 1.0f) * t);
    }
    return sched;
}

// Matches ggml_compute_forward_timestep_embedding_f32 (ops.cpp:8114-8121): cos first, sin second!
static inline void compute_timestep_embed(float t_scaled, int dim, float max_period, float* out) {
    int half = dim / 2;
    float log_mp = std::log(max_period);
    for (int j = 0; j < half; ++j) {
        float freq = std::exp(-log_mp * (float)j / (float)half);
        float arg = t_scaled * freq;
        out[j] = std::cos(arg);
        out[j + half] = std::sin(arg);
    }
    if (dim & 1) out[dim - 1] = 0.0f;
}

// Matches acestep.cpp/src/pipeline-synth-ops.cpp:361-379 + task-types.h
static inline void build_acestep_prompt_strings(const std::string& caption,
                                                const std::string& lyrics,
                                                float duration,
                                                int bpm,
                                                const std::string& keyscale,
                                                const std::string& timesignature,
                                                const std::string& vocal_language,
                                                std::string& text_out,
                                                std::string& lyric_out) {
    const char* instr = "Fill the audio semantic mask based on the given conditions:";
    std::string bpm_s = (bpm > 0) ? std::to_string(bpm) : "N/A";
    const char* ks_s = keyscale.empty() ? "N/A" : keyscale.c_str();
    const char* ts_s = timesignature.empty() ? "N/A" : timesignature.c_str();
    const char* lang_s = vocal_language.empty() ? "unknown" : vocal_language.c_str();
    char metas_b[512];
    std::snprintf(metas_b, sizeof(metas_b),
                  "- bpm: %s\n- timesignature: %s\n- keyscale: %s\n- duration: %d seconds\n",
                  bpm_s.c_str(), ts_s, ks_s, (int)duration);
    text_out = std::string("# Instruction\n") + instr + "\n\n# Caption\n" + caption +
               "\n\n# Metas\n" + metas_b + "<|endoftext|>\n";
    lyric_out = std::string("# Languages\n") + lang_s + "\n\n# Lyric\n" + lyrics + "<|endoftext|>";
}

// Matches acestep.cpp/src/bpe.h:514-543 (explicit <|endoftext|> = 151643 + trailing EOS)
static inline std::vector<int> encode_qwen3_emb(const BpeTokenizer& tok,
                                                const std::string& text,
                                                bool add_eos = true,
                                                int eos_id = 151643) {
    std::vector<int> ids;
    const std::string special = "<|endoftext|>";
    size_t pos = 0;
    while (pos < text.size()) {
        size_t found = text.find(special, pos);
        std::string seg = (found == std::string::npos) ? text.substr(pos) : text.substr(pos, found - pos);
        if (!seg.empty()) tok.encode_plain(seg, ids);
        if (found == std::string::npos) break;
        ids.push_back(eos_id);
        pos = found + special.size();
    }
    if (add_eos) ids.push_back(eos_id);
    return ids;
}

// Exact attention mask window logic (matches dit-sampler.h:269-271 & cond-enc.h:295-305)
// window == 0 -> full bidir; window == 0xFFFFFFFFu -> causal; else sliding |qi - ki| <= window
static inline bool audio_attn_visible(uint32_t qi, uint32_t ki, uint32_t S_kv, uint32_t window) {
    if (ki >= S_kv) return false;
    if (window == 0xFFFFFFFFu) return ki <= qi;
    if (window == 0u) return true;
    int d = (int)qi - (int)ki;
    if (d < 0) d = -d;
    return (uint32_t)d <= window;
}

struct ComposeParams {
    std::string dit_path;
    std::string vae_path;
    std::string te_path;
    std::string caption;
    std::string lyrics = "[Instrumental]";
    std::string keyscale;
    std::string timesignature;
    std::string vocal_language = "unknown";
    std::string out_wav = "out.wav";
    std::vector<std::string> lora_specs;
    float duration = 15.0f;
    float shift = 3.0f;
    int steps = 8;
    int bpm = 0;
    int64_t seed = 42;
    int vae_chunk = 1024;            // matches acestep.cpp default (20.1x RT single-tile; auto-clamps to 256 on <4 GiB)
    bool vae_chunk_explicit = false;
    int vae_overlap = 64;
};

struct ComposeStats {
    double te_load_ms = 0.0;
    double te_ms = 0.0;
    double cond_load_ms = 0.0;
    double cond_ms = 0.0;
    double dit_load_ms = 0.0;
    double dit_ms = 0.0;
    double vae_load_ms = 0.0;
    double vae_ms = 0.0;
    double total_s = 0.0;
    double peak_vram_gib = 0.0;
    float peak = 0.0f;
    float rms = 0.0f;
    int n_nan = 0;
    int T_lat = 0;
    int T_audio = 0;
};

} // namespace audio_dit

class AudioDitEngine {
public:
    struct S8Mat {
        uint64_t off_q = 0, off_s = 0;
        uint32_t M = 0, K = 0; // K padded to multiple of 128 when needed
    };
    struct QwenLayerS8 {
        uint32_t in_norm_off = 0, post_norm_off = 0, q_norm_off = 0, k_norm_off = 0;
        S8Mat q, k, v, o, gate, up, down;
    };
    struct DitLayerS8 {
        uint32_t sa_norm_off = 0, sa_q_norm_off = 0, sa_k_norm_off = 0;
        uint32_t ca_norm_off = 0, ca_q_norm_off = 0, ca_k_norm_off = 0;
        uint32_t mlp_norm_off = 0, ss_off = 0;
        S8Mat sa_q, sa_k, sa_v, sa_o;
        S8Mat ca_q, ca_k, ca_v, ca_o;
        S8Mat gate, up, down;
        bool sliding = false;
    };
    struct TembS8 {
        S8Mat l1, l2, tp;
        uint32_t b1_off = 0, b2_off = 0, bp_off = 0;
    };

    struct QuantPC { uint32_t x_str_v4, K, B, mode; };
    struct GemmPC  { uint32_t q_off_u4, s_off_f32, x_str_q, y_str_f32, M, K, B; float scale_out; };
    struct OpPC {
        uint32_t op, S, S_kv, H, n_q, n_kv, head_dim, window;
        float eps, scale;
        uint32_t w_off, b_off;
    };

    static inline void destroy_vk_engine_base(DenseVulkanEngine& vk) {
        if (vk.sync_fence) { vkDestroyFence(vk.dev, vk.sync_fence, nullptr); vk.sync_fence = VK_NULL_HANDLE; }
        if (vk.cmd_pool)   { vkDestroyCommandPool(vk.dev, vk.cmd_pool, nullptr); vk.cmd_pool = VK_NULL_HANDLE; }
        if (vk.dev)        { vkDestroyDevice(vk.dev, nullptr); vk.dev = VK_NULL_HANDLE; }
        if (vk.instance)   { vkDestroyInstance(vk.instance, nullptr); vk.instance = VK_NULL_HANDLE; }
    }

    static bool read_f32_tensor(const gguf::GgufIndex& idx, const std::string& name, std::vector<float>& dst) {
        auto it = idx.tensors.find(name);
        if (it == idx.tensors.end()) {
            fprintf(stderr, "[AUDIO-DIT ERR] Missing tensor '%s'\n", name.c_str());
            return false;
        }
        const auto& gt = it->second;
        size_t nel = 1;
        for (int d = 0; d < gt.ndims; ++d) nel *= (size_t)gt.dims[d];
        size_t nb = gguf::ggml_row_bytes(gt.type, (int)nel);
        if (nb == 0) return false;
        FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
        if (!f) return false;
        gguf::fseek64(f, gt.abs_offset);
        std::vector<uint8_t> raw(nb);
        bool ok = gguf::read_exact(f, raw.data(), nb);
        std::fclose(f);
        if (!ok) return false;
        dst.resize(nel);
        return gguf::dequant_ggml_row(raw.data(), gt.type, (int)nel, dst.data());
    }

    static bool read_embed_rows_f32(const gguf::GgufIndex& idx, const std::string& name,
                                    const std::vector<int>& ids, int H, std::vector<float>& out) {
        auto it = idx.tensors.find(name);
        if (it == idx.tensors.end()) return false;
        const auto& gt = it->second;
        int V = (int)gt.dims[1];
        size_t rb = gguf::ggml_row_bytes(gt.type, H);
        if (rb == 0) return false;
        FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
        if (!f) return false;
        out.assign((size_t)ids.size() * H, 0.0f);
        std::vector<uint8_t> raw(rb);
        bool ok = true;
        for (size_t i = 0; i < ids.size(); ++i) {
            int id = ids[i];
            if (id < 0 || id >= V) { id = 0; }
            gguf::fseek64(f, gt.abs_offset + (uint64_t)id * rb);
            if (!gguf::read_exact(f, raw.data(), rb) ||
                !gguf::dequant_ggml_row(raw.data(), gt.type, H, out.data() + i * H)) {
                ok = false; break;
            }
        }
        std::fclose(f);
        return ok;
    }

    // Pack any linear tensor [K_src, M] into planar FMT_S8 (K padded up to multiple of 128 if needed),
    // JIT-fusing matching LoRA adapters in FP32 prior to S8 quantization.
    static bool pack_tensor_s8(const gguf::GgufIndex& idx, const std::string& name,
                               const lora::LoraSet& loras, std::vector<uint8_t>& slab,
                               S8Mat& out_m, uint32_t pad_k_to = 0u) {
        auto it = idx.tensors.find(name);
        if (it == idx.tensors.end()) {
            fprintf(stderr, "[AUDIO-DIT ERR] Missing linear tensor '%s'\n", name.c_str());
            return false;
        }
        const auto& gt = it->second;
        if (gt.ndims != 2) {
            fprintf(stderr, "[AUDIO-DIT ERR] Tensor '%s' expected 2D, got %dD\n", name.c_str(), gt.ndims);
            return false;
        }
        uint32_t K_src = (uint32_t)gt.dims[0];
        uint32_t M     = (uint32_t)gt.dims[1];
        uint32_t K_pad = (pad_k_to > 0u) ? pad_k_to : ((K_src + 127u) & ~127u);
        if (K_pad < K_src || (K_pad & 127u) != 0u) return false;

        uint64_t qb = s8_q_bytes((int)M, (int)K_pad);
        uint64_t sb = s8_scale_bytes((int)M, (int)K_pad);
        uint64_t off = slab.size();
        slab.resize((size_t)(off + qb + sb), 0u);
        out_m = {off, off + qb, M, K_pad};

        auto lidxs = loras.find_matches(name, (int)M, (int)K_src);
        const bool has_lora = !lidxs.empty();
        if (has_lora) loras.mark_matches_fused(lidxs);
        size_t rb = gguf::ggml_row_bytes(gt.type, (int)K_src);
        if (rb == 0) return false;
        int nt = std::min(8, std::max(1, (int)std::thread::hardware_concurrency()));
        if (M < 256u) nt = 1;
        size_t s_str = s8_row_s16_stride((int)K_pad);
        int ng32 = (int)(K_pad >> 5);
        std::atomic<bool> failed{false};

        auto worker = [&](int t) {
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) { failed.store(true); return; }
            uint32_t r0 = (M * (uint32_t)t) / (uint32_t)nt;
            uint32_t r1 = (M * (uint32_t)(t + 1)) / (uint32_t)nt;
            std::vector<uint8_t> raw(rb);
            std::vector<float> row_f(K_pad, 0.0f);
            gguf::fseek64(f, gt.abs_offset + (uint64_t)r0 * rb);
            int8_t* q_base = (int8_t*)(slab.data() + out_m.off_q);
            uint16_t* s_base = (uint16_t*)(slab.data() + out_m.off_s);
            for (uint32_t r = r0; r < r1; ++r) {
                if (!gguf::read_exact(f, raw.data(), rb) ||
                    !gguf::dequant_ggml_row(raw.data(), gt.type, (int)K_src, row_f.data())) {
                    failed.store(true); break;
                }
                if (has_lora) loras.apply_row_matches(lidxs, name, r, (int)K_src, row_f.data());
                for (uint32_t c = K_src; c < K_pad; ++c) row_f[c] = 0.0f;
                int8_t* rq = q_base + (size_t)r * K_pad;
                uint16_t* rs = s_base + (size_t)r * s_str;
                for (int g = 0; g < ng32; ++g) quant32_s8(row_f.data() + (g << 5), rq + (g << 5), rs + g);
            }
            std::fclose(f);
        };
        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
            for (auto& th : ths) th.join();
        }
        return !failed.load();
    }

    // Pack ACE-Step proj_in [P, in_ch, H] -> [H, in_ch*P] into FMT_S8 (matching dit.h:154-169)
    static bool pack_proj_in_s8(const gguf::GgufIndex& idx, const std::string& name,
                                int H, int in_ch, int P, const lora::LoraSet& loras,
                                std::vector<uint8_t>& slab, S8Mat& out_m) {
        std::vector<float> raw;
        if (!read_f32_tensor(idx, name, raw) || raw.size() != (size_t)H * in_ch * P) return false;
        int K = in_ch * P; // 192 * 2 = 384 (multiple of 128!)
        if ((K & 127) != 0) return false;
        uint64_t qb = s8_q_bytes(H, K), sb = s8_scale_bytes(H, K), off = slab.size();
        slab.resize((size_t)(off + qb + sb), 0u);
        out_m = {off, off + qb, (uint32_t)H, (uint32_t)K};
        auto lidxs = loras.find_matches(name, H, K);
        const bool has_lora = !lidxs.empty();
        if (has_lora) loras.mark_matches_fused(lidxs);
        std::vector<float> row_f(K);
        int8_t* q_base = (int8_t*)(slab.data() + out_m.off_q);
        uint16_t* s_base = (uint16_t*)(slab.data() + out_m.off_s);
        size_t s_str = s8_row_s16_stride(K);
        for (int h = 0; h < H; ++h) {
            for (int ic = 0; ic < in_ch; ++ic)
                for (int p = 0; p < P; ++p)
                    row_f[p * in_ch + ic] = raw[((size_t)h * in_ch + ic) * P + p];
            if (has_lora) loras.apply_row_matches(lidxs, name, h, K, row_f.data());
            int8_t* rq = q_base + (size_t)h * K;
            uint16_t* rs = s_base + (size_t)h * s_str;
            for (int g = 0; g < (K >> 5); ++g) quant32_s8(row_f.data() + (g << 5), rq + (g << 5), rs + g);
        }
        return true;
    }

    // Pack ACE-Step proj_out [P, out_ch, H] -> [out_ch*P, H] into FMT_S8 (matching dit.h:227-230)
    static bool pack_proj_out_s8(const gguf::GgufIndex& idx, const std::string& name,
                                 int H, int out_ch, int P, const lora::LoraSet& loras,
                                 std::vector<uint8_t>& slab, S8Mat& out_m) {
        std::vector<float> raw;
        if (!read_f32_tensor(idx, name, raw) || raw.size() != (size_t)H * out_ch * P) return false;
        int M = out_ch * P; // 64 * 2 = 128
        if ((H & 127) != 0) return false;
        uint64_t qb = s8_q_bytes(M, H), sb = s8_scale_bytes(M, H), off = slab.size();
        slab.resize((size_t)(off + qb + sb), 0u);
        out_m = {off, off + qb, (uint32_t)M, (uint32_t)H};
        auto lidxs = loras.find_matches(name, M, H);
        const bool has_lora = !lidxs.empty();
        if (has_lora) loras.mark_matches_fused(lidxs);
        std::vector<float> row_f(H);
        int8_t* q_base = (int8_t*)(slab.data() + out_m.off_q);
        uint16_t* s_base = (uint16_t*)(slab.data() + out_m.off_s);
        size_t s_str = s8_row_s16_stride(H);
        for (int p = 0; p < P; ++p) {
            for (int oc = 0; oc < out_ch; ++oc) {
                int r = p * out_ch + oc;
                for (int h = 0; h < H; ++h)
                    row_f[h] = raw[((size_t)h * out_ch + oc) * P + p];
                if (has_lora) loras.apply_row_matches(lidxs, name, r, H, row_f.data());
                int8_t* rq = q_base + (size_t)r * H;
                uint16_t* rs = s_base + (size_t)r * s_str;
                for (int g = 0; g < (H >> 5); ++g) quant32_s8(row_f.data() + (g << 5), rq + (g << 5), rs + g);
            }
        }
        return true;
    }

    static inline uint32_t append_misc(std::vector<float>& misc, const std::vector<float>& v) {
        uint32_t off = (uint32_t)misc.size();
        misc.insert(misc.end(), v.begin(), v.end());
        return off;
    }

    static inline std::vector<float> make_inv_freq(int head_dim, float theta) {
        int half = head_dim / 2;
        std::vector<float> inv(half);
        for (int i = 0; i < half; ++i)
            inv[i] = (float)(1.0 / std::pow((double)theta, (double)(2 * i) / (double)head_dim));
        return inv;
    }

    // Small helper scope for deterministic cleanup of temporary Vulkan buffers & pipelines per stage
    // Uses std::deque so VkBuf& / VkPipe& references remain 100% stable across unlimited push_back()s!
    struct StageRes {
        DenseVulkanEngine* vk = nullptr;
        std::deque<VkBuf> bufs;
        std::deque<VkPipe> pipes;
        explicit StageRes(DenseVulkanEngine& e) : vk(&e) {}
        ~StageRes() { cleanup(); }
        StageRes(const StageRes&) = delete;
        StageRes& operator=(const StageRes&) = delete;
        void cleanup() {
            if (!vk || !vk->dev) return;
            for (auto& p : pipes) if (p.pipe) vk->free_pipe(p);
            for (auto& b : bufs)  if (b.buf)  vk->free_buf(b);
            pipes.clear(); bufs.clear();
        }
        VkBuf& add_buf(VkBuf b) { bufs.push_back(b); return bufs.back(); }
        VkPipe& add_pipe(VkPipe p) { pipes.push_back(p); return pipes.back(); }
    };

    static inline void rec_quant(DenseVulkanEngine& vk, const VkPipe& pq, uint32_t K, uint32_t B) {
        QuantPC qpc{K >> 2u, K, B, 0u};
        vk.dispatch(pq, &qpc, sizeof(qpc), (B * (K >> 5u) + 255u) / 256u);
        vk.barrier();
    }

    static inline void rec_gemm(DenseVulkanEngine& vk, const VkPipe& pg, const S8Mat& m, uint32_t B) {
        GemmPC gpc{(uint32_t)(m.off_q >> 4u), (uint32_t)(m.off_s >> 2u), m.K >> 2u, m.M, m.M, m.K, B, 1.0f};
        vk.dispatch2d(pg, &gpc, sizeof(gpc), (m.M + 63u) / 64u, (B + 63u) / 64u);
        vk.barrier();
    }

    static inline void rec_op(DenseVulkanEngine& vk, const VkPipe& p, const OpPC& pc,
                              uint32_t gx, uint32_t gy = 1u) {
        vk.dispatch2d(p, &pc, sizeof(pc), gx, gy);
        vk.barrier();
    }

    // ---------- Shared Qwen3 Transformer Forward (TextEnc 28L causal, Lyric 8L bidir/sw, Timbre 4L bidir/sw) ----------
    static bool run_qwen3_stage(DenseVulkanEngine& vk, double& peak_vram,
                                const std::vector<uint8_t>& slab, const std::vector<float>& misc,
                                const std::vector<QwenLayerS8>& layers, uint32_t final_norm_off,
                                const S8Mat* opt_embed_w, uint32_t opt_embed_b_off,
                                const float* input_f32, uint32_t S, uint32_t K_in,
                                uint32_t H, uint32_t FFN, uint32_t n_q, uint32_t n_kv, uint32_t hd,
                                float rope_theta, float eps, bool is_causal, bool alt_sliding_128,
                                std::vector<float>& out_f32) {
        StageRes sr(vk);
        const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t x_in_K = opt_embed_w ? opt_embed_w->K : H;
        uint32_t max_K = std::max({H, FFN, K_in, x_in_K});
        uint32_t q_dim = n_q * hd, kv_dim = n_kv * hd;

        VkBuf& b_s8   = sr.add_buf(vk.make_weight_buf(slab.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
        VkBuf& b_misc = sr.add_buf(vk.make_weight_buf(std::max<size_t>(16, misc.size()) * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
        vk.upload_chunked(b_s8, slab.data(), slab.size());
        vk.upload_chunked(b_misc, misc.data(), misc.size() * 4ULL);

        auto inv_f = make_inv_freq((int)hd, rope_theta);
        VkBuf& b_freq = sr.add_buf(vk.make_buf(inv_f.size() * 4ULL, U, DL));
        vk.upload_chunked(b_freq, inv_f.data(), inv_f.size() * 4ULL);

        VkBuf& b_xin  = sr.add_buf(vk.make_buf((size_t)S * std::max(x_in_K, H) * 4ULL, U, DL));
        VkBuf& b_x    = sr.add_buf(vk.make_buf((size_t)S * H * 4ULL, U, DL));
        VkBuf& b_xn   = sr.add_buf(vk.make_buf((size_t)S * H * 4ULL, U, DL));
        VkBuf& b_q    = sr.add_buf(vk.make_buf((size_t)S * q_dim * 4ULL, U, DL));
        VkBuf& b_k    = sr.add_buf(vk.make_buf((size_t)S * kv_dim * 4ULL, U, DL));
        VkBuf& b_v    = sr.add_buf(vk.make_buf((size_t)S * kv_dim * 4ULL, U, DL));
        VkBuf& b_ao   = sr.add_buf(vk.make_buf((size_t)S * q_dim * 4ULL, U, DL));
        VkBuf& b_sub  = sr.add_buf(vk.make_buf((size_t)S * H * 4ULL, U, DL));
        VkBuf& b_g    = sr.add_buf(vk.make_buf((size_t)S * FFN * 4ULL, U, DL));
        VkBuf& b_u    = sr.add_buf(vk.make_buf((size_t)S * FFN * 4ULL, U, DL));
        VkBuf& b_h    = sr.add_buf(vk.make_buf((size_t)S * FFN * 4ULL, U, DL));
        VkBuf& b_xq   = sr.add_buf(vk.make_buf((size_t)S * (max_K / 4u) * 4ULL, U, DL));
        VkBuf& b_xs   = sr.add_buf(vk.make_buf((size_t)S * (max_K / 32u) * 4ULL, U, DL));
        VkBuf& b_stg  = sr.add_buf(vk.make_host_cached_buf((size_t)S * std::max(x_in_K, H) * 4ULL, U));

        peak_vram = std::max(peak_vram, vk.vram_used_gib);

        auto m_q = [&](const VkBuf& bx) { return sr.add_pipe(vk.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {bx, b_xq, b_xs}, sizeof(QuantPC), false)); };
        auto m_g = [&](const VkBuf& by) { return sr.add_pipe(vk.make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_s8, b_s8, b_xq, b_xs, by}, sizeof(GemmPC), true)); };
        auto m_o = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d, const VkBuf& e) {
            return sr.add_pipe(vk.make_pipe_mem(audio_dit_ops_spv, audio_dit_ops_spv_len, {a, b, c, d, e, b_misc}, sizeof(OpPC), true));
        };

        VkPipe pq_xin = m_q(b_xin), pq_xn = m_q(b_xn), pq_ao = m_q(b_ao), pq_h = m_q(b_h);
        VkPipe pg_x = m_g(b_x), pg_q = m_g(b_q), pg_k = m_g(b_k), pg_v = m_g(b_v);
        VkPipe pg_sub = m_g(b_sub), pg_g = m_g(b_g), pg_u = m_g(b_u);
        VkPipe po_rms = m_o(b_x, b_k, b_freq, b_xn, b_misc);
        VkPipe po_qkr = m_o(b_q, b_k, b_freq, b_q, b_misc);
        VkPipe po_att = m_o(b_q, b_k, b_v, b_ao, b_misc);
        VkPipe po_swi = m_o(b_g, b_u, b_freq, b_h, b_misc);
        VkPipe po_add = m_o(b_sub, b_k, b_freq, b_x, b_misc);
        VkPipe po_bx  = m_o(b_x, b_k, b_freq, b_x, b_misc);

        // Prepare input (pad K_in -> x_in_K if needed, e.g. timbre 64 -> 128)
        float* sp = (float*)b_stg.mapped;
        std::memset(sp, 0, (size_t)S * std::max(x_in_K, H) * 4ULL);
        for (uint32_t t = 0; t < S; ++t) {
            std::memcpy(sp + (size_t)t * (opt_embed_w ? x_in_K : H), input_f32 + (size_t)t * K_in, (size_t)K_in * 4ULL);
        }

        vk.begin_cmd();
        VkBufferCopy cp_in{0, 0, (VkDeviceSize)S * (opt_embed_w ? x_in_K : H) * 4ULL};
        vkCmdCopyBuffer(vk.cmd, b_stg.buf, (opt_embed_w ? b_xin : b_x).buf, 1, &cp_in);
        vk.transfer_barrier();

        if (opt_embed_w) {
            rec_quant(vk, pq_xin, opt_embed_w->K, S);
            rec_gemm(vk, pg_x, *opt_embed_w, S);
            if (opt_embed_b_off != 0xFFFFFFFFu) {
                OpPC bp{5u, S, 0u, H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, opt_embed_b_off, H};
                rec_op(vk, po_bx, bp, (S * H + 127u) / 128u);
            }
        }

        const float attn_scale = 1.0f / std::sqrt((float)hd);
        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& L = layers[li];
            OpPC rn{0u, S, 0u, H, 0u, 0u, 0u, 0u, eps, 0.0f, L.in_norm_off, 0xFFFFFFFFu};
            rec_op(vk, po_rms, rn, S);

            rec_quant(vk, pq_xn, H, S);
            rec_gemm(vk, pg_q, L.q, S);
            rec_gemm(vk, pg_k, L.k, S);
            rec_gemm(vk, pg_v, L.v, S);

            OpPC qk{1u, S, S, H, n_q, n_kv, hd, 1u, eps, 0.0f, L.q_norm_off, L.k_norm_off};
            rec_op(vk, po_qkr, qk, S, n_q + n_kv);

            uint32_t win = is_causal ? 0xFFFFFFFFu : ((alt_sliding_128 && (li % 2u == 0u)) ? 128u : 0u);
            OpPC at{2u, S, S, H, n_q, n_kv, hd, win, eps, attn_scale, 0u, 0u};
            rec_op(vk, po_att, at, S, n_q);

            rec_quant(vk, pq_ao, q_dim, S);
            rec_gemm(vk, pg_sub, L.o, S);

            OpPC ad{4u, S, 0u, H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0xFFFFFFFFu};
            rec_op(vk, po_add, ad, (S * H + 127u) / 128u);

            rn.w_off = L.post_norm_off;
            rec_op(vk, po_rms, rn, S);
            rec_quant(vk, pq_xn, H, S);
            rec_gemm(vk, pg_g, L.gate, S);
            rec_gemm(vk, pg_u, L.up, S);

            OpPC sw{3u, S, 0u, FFN, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0u};
            rec_op(vk, po_swi, sw, (S * FFN + 127u) / 128u);

            rec_quant(vk, pq_h, FFN, S);
            rec_gemm(vk, pg_sub, L.down, S);
            rec_op(vk, po_add, ad, (S * H + 127u) / 128u);
        }

        OpPC fn{0u, S, 0u, H, 0u, 0u, 0u, 0u, eps, 0.0f, final_norm_off, 0xFFFFFFFFu};
        rec_op(vk, po_rms, fn, S);
        vk.transfer_barrier();
        VkBufferCopy cp_out{0, 0, (VkDeviceSize)S * H * 4ULL};
        vkCmdCopyBuffer(vk.cmd, b_xn.buf, b_stg.buf, 1, &cp_out);
        vk.submit_and_wait();

        out_f32.resize((size_t)S * H);
        std::memcpy(out_f32.data(), b_stg.mapped, (size_t)S * H * 4ULL);
        return true;
    }

    // ---------- End-to-End Zero-ROCm Composition Pipeline ----------
    static bool compose(DenseVulkanEngine& vk, const audio_dit::ComposeParams& p, audio_dit::ComposeStats& st) {
        auto t_wall0 = std::chrono::steady_clock::now();
        st = audio_dit::ComposeStats{};
        if (!vk.has_int_dot_4x8_signed) {
            fprintf(stderr, "[AUDIO-DIT ERR] GPU '%s' lacks VK_KHR_shader_integer_dot_product signed 4x8 support.\n",
                    vk.gpu_name.c_str());
            return false;
        }

        // Load optional LoRAs (JIT-fused into FMT_S8 at pack time -> 0% runtime overhead!)
        lora::LoraSet loras;
        if (!p.lora_specs.empty()) {
            std::string lerr;
            if (!loras.load_all(p.lora_specs, lerr)) {
                fprintf(stderr, "[AUDIO-DIT LORA ERR] %s\n", lerr.c_str());
                return false;
            }
        }

        // Load tokenizer from Qwen3-Embedding-0.6B-Q8_0.gguf
        BpeTokenizer tok;
        if (!gguf::load_tokenizer_from_gguf(p.te_path, tok)) {
            fprintf(stderr, "[AUDIO-DIT ERR] Failed loading tokenizer from %s\n", p.te_path.c_str());
            return false;
        }
        std::string text_str, lyric_str;
        audio_dit::build_acestep_prompt_strings(p.caption, p.lyrics, p.duration, p.bpm,
                                                p.keyscale, p.timesignature, p.vocal_language,
                                                text_str, lyric_str);
        auto text_ids  = audio_dit::encode_qwen3_emb(tok, text_str, true, 151643);
        auto lyric_ids = audio_dit::encode_qwen3_emb(tok, lyric_str, true, 151643);
        const uint32_t S_text  = (uint32_t)text_ids.size();
        const uint32_t S_lyric = (uint32_t)lyric_ids.size();

        // Compute T_lat and S_dit (matching pipeline-synth-ops.cpp:277-285)
        int T_lat = std::max(2, (int)(p.duration * 25.0f));
        T_lat = ((T_lat + 1) / 2) * 2;
        if (T_lat > 15000) {
            fprintf(stderr, "[AUDIO-DIT ERR] Duration too long: T_lat=%d > 15000\n", T_lat);
            return false;
        }
        st.T_lat = T_lat;

        // ---------- STAGE 1: Qwen3-Embedding-0.6B Text Encoder ----------
        std::vector<float> text_hidden, lyric_embed;
        {
            auto t0 = std::chrono::steady_clock::now();
            gguf::GgufIndex te_idx;
            if (!gguf::open_gguf_index(p.te_path, false, te_idx)) return false;
            const uint32_t TE_L = (uint32_t)te_idx.get_i("acestep-text-enc.block_count", 28);
            const uint32_t TE_H = (uint32_t)te_idx.get_i("acestep-text-enc.embedding_length", 1024);
            const uint32_t TE_F = (uint32_t)te_idx.get_i("acestep-text-enc.feed_forward_length", 3072);
            const uint32_t TE_Q = (uint32_t)te_idx.get_i("acestep-text-enc.attention.head_count", 16);
            const uint32_t TE_K = (uint32_t)te_idx.get_i("acestep-text-enc.attention.head_count_kv", 8);
            const uint32_t TE_D = (uint32_t)te_idx.get_i("acestep-text-enc.attention.key_length", 128);
            const float te_theta = (float)te_idx.get_f("acestep-text-enc.rope.freq_base", 1000000.0);
            const float te_eps   = (float)te_idx.get_f("acestep-text-enc.attention.layer_norm_rms_epsilon", 1e-6);

            std::vector<float> text_emb;
            if (!read_embed_rows_f32(te_idx, "embed_tokens.weight", text_ids, (int)TE_H, text_emb) ||
                !read_embed_rows_f32(te_idx, "embed_tokens.weight", lyric_ids, (int)TE_H, lyric_embed)) {
                fprintf(stderr, "[AUDIO-DIT ERR] Failed reading Qwen3-0.6B token embeddings\n");
                return false;
            }

            std::vector<uint8_t> te_slab;
            std::vector<float> te_misc, tmp;
            te_slab.reserve(512ULL << 20);
            std::vector<QwenLayerS8> te_layers(TE_L);
            for (uint32_t i = 0; i < TE_L; ++i) {
                std::string px = "layers." + std::to_string(i);
                auto& L = te_layers[i];
                if (!read_f32_tensor(te_idx, px + ".input_layernorm.weight", tmp)) return false;
                L.in_norm_off = append_misc(te_misc, tmp);
                if (!read_f32_tensor(te_idx, px + ".post_attention_layernorm.weight", tmp)) return false;
                L.post_norm_off = append_misc(te_misc, tmp);
                if (!read_f32_tensor(te_idx, px + ".self_attn.q_norm.weight", tmp)) return false;
                L.q_norm_off = append_misc(te_misc, tmp);
                if (!read_f32_tensor(te_idx, px + ".self_attn.k_norm.weight", tmp)) return false;
                L.k_norm_off = append_misc(te_misc, tmp);
                if (!pack_tensor_s8(te_idx, px + ".self_attn.q_proj.weight", loras, te_slab, L.q) ||
                    !pack_tensor_s8(te_idx, px + ".self_attn.k_proj.weight", loras, te_slab, L.k) ||
                    !pack_tensor_s8(te_idx, px + ".self_attn.v_proj.weight", loras, te_slab, L.v) ||
                    !pack_tensor_s8(te_idx, px + ".self_attn.o_proj.weight", loras, te_slab, L.o) ||
                    !pack_tensor_s8(te_idx, px + ".mlp.gate_proj.weight", loras, te_slab, L.gate) ||
                    !pack_tensor_s8(te_idx, px + ".mlp.up_proj.weight", loras, te_slab, L.up) ||
                    !pack_tensor_s8(te_idx, px + ".mlp.down_proj.weight", loras, te_slab, L.down)) return false;
            }
            if (!read_f32_tensor(te_idx, "norm.weight", tmp)) return false;
            uint32_t te_fn_off = append_misc(te_misc, tmp);

            if (!run_qwen3_stage(vk, st.peak_vram_gib, te_slab, te_misc, te_layers, te_fn_off,
                                 nullptr, 0xFFFFFFFFu, text_emb.data(), S_text, TE_H,
                                 TE_H, TE_F, TE_Q, TE_K, TE_D, te_theta, te_eps, true, false, text_hidden))
                return false;
            double te_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            st.te_load_ms = te_tot;
            st.te_ms = te_tot;
        }

        // Open DiT GGUF once for Stage 2 (Condition Encoder) and Stage 3 (DiT Decoder)
        gguf::GgufIndex dit_idx;
        if (!gguf::open_gguf_index(p.dit_path, false, dit_idx)) return false;
        const uint32_t D_L    = (uint32_t)dit_idx.get_i("acestep-dit.block_count", 24);
        const uint32_t D_H    = (uint32_t)dit_idx.get_i("acestep-dit.embedding_length", 2048);
        const uint32_t D_F    = (uint32_t)dit_idx.get_i("acestep-dit.feed_forward_length", 6144);
        const uint32_t D_Q    = (uint32_t)dit_idx.get_i("acestep-dit.attention.head_count", 16);
        const uint32_t D_K    = (uint32_t)dit_idx.get_i("acestep-dit.attention.head_count_kv", 8);
        const uint32_t D_D    = (uint32_t)dit_idx.get_i("acestep-dit.attention.key_length", 128);
        const uint32_t IN_CH  = (uint32_t)dit_idx.get_i("acestep.in_channels", 192);
        const uint32_t OUT_CH = (uint32_t)dit_idx.get_i("acestep.audio_acoustic_hidden_dim", 64);
        const uint32_t PATCH  = (uint32_t)dit_idx.get_i("acestep.patch_size", 2);
        const uint32_t WIN    = (uint32_t)dit_idx.get_i("acestep.sliding_window", 128);
        const float d_theta   = (float)dit_idx.get_f("acestep-dit.rope.freq_base", 1000000.0);
        const float d_eps     = (float)dit_idx.get_f("acestep-dit.attention.layer_norm_rms_epsilon", 1e-6);
        const uint32_t CTX_CH = IN_CH - OUT_CH;
        const bool use_timbre_cls = dit_idx.get_i("acestep.encoder_hidden_size", 0) > 0;

        std::vector<float> silence_full;
        if (!read_f32_tensor(dit_idx, "silence_latent", silence_full) ||
            silence_full.size() < (size_t)T_lat * OUT_CH) {
            fprintf(stderr, "[AUDIO-DIT ERR] Missing or short silence_latent in %s\n", p.dit_path.c_str());
            return false;
        }

        // ---------- STAGE 2: Condition Encoder (Lyric 8L + Timbre 4L + TextProj) ----------
        std::vector<float> enc_hidden;
        uint32_t enc_S = 0;
        {
            auto t0 = std::chrono::steady_clock::now();
            auto load_cond_layers = [&](const char* pfx_base, uint32_t n_l,
                                        std::vector<uint8_t>& slab, std::vector<float>& misc,
                                        std::vector<QwenLayerS8>& out_l) -> bool {
                out_l.resize(n_l);
                std::vector<float> tmp;
                for (uint32_t i = 0; i < n_l; ++i) {
                    std::string px = std::string(pfx_base) + ".layers." + std::to_string(i);
                    auto& L = out_l[i];
                    if (!read_f32_tensor(dit_idx, px + ".input_layernorm.weight", tmp)) return false;
                    L.in_norm_off = append_misc(misc, tmp);
                    if (!read_f32_tensor(dit_idx, px + ".post_attention_layernorm.weight", tmp)) return false;
                    L.post_norm_off = append_misc(misc, tmp);
                    if (!read_f32_tensor(dit_idx, px + ".self_attn.q_norm.weight", tmp)) return false;
                    L.q_norm_off = append_misc(misc, tmp);
                    if (!read_f32_tensor(dit_idx, px + ".self_attn.k_norm.weight", tmp)) return false;
                    L.k_norm_off = append_misc(misc, tmp);
                    if (!pack_tensor_s8(dit_idx, px + ".self_attn.q_proj.weight", loras, slab, L.q) ||
                        !pack_tensor_s8(dit_idx, px + ".self_attn.k_proj.weight", loras, slab, L.k) ||
                        !pack_tensor_s8(dit_idx, px + ".self_attn.v_proj.weight", loras, slab, L.v) ||
                        !pack_tensor_s8(dit_idx, px + ".self_attn.o_proj.weight", loras, slab, L.o) ||
                        !pack_tensor_s8(dit_idx, px + ".mlp.gate_proj.weight", loras, slab, L.gate) ||
                        !pack_tensor_s8(dit_idx, px + ".mlp.up_proj.weight", loras, slab, L.up) ||
                        !pack_tensor_s8(dit_idx, px + ".mlp.down_proj.weight", loras, slab, L.down)) return false;
                }
                return true;
            };

            // Lyric 8L
            std::vector<float> lyric_out, tmp;
            {
                std::vector<uint8_t> slab;
                std::vector<float> misc;
                slab.reserve(450ULL << 20);
                S8Mat ew;
                if (!pack_tensor_s8(dit_idx, "encoder.lyric_encoder.embed_tokens.weight", loras, slab, ew)) return false;
                if (!read_f32_tensor(dit_idx, "encoder.lyric_encoder.embed_tokens.bias", tmp)) return false;
                uint32_t eb = append_misc(misc, tmp);
                std::vector<QwenLayerS8> ll;
                if (!load_cond_layers("encoder.lyric_encoder", 8, slab, misc, ll)) return false;
                if (!read_f32_tensor(dit_idx, "encoder.lyric_encoder.norm.weight", tmp)) return false;
                uint32_t ln = append_misc(misc, tmp);
                if (!run_qwen3_stage(vk, st.peak_vram_gib, slab, misc, ll, ln,
                                     &ew, eb, lyric_embed.data(), S_lyric, 1024u,
                                     2048u, 6144u, 16u, 8u, 128u, 1000000.0f, 1e-6f, false, true, lyric_out))
                    return false;
            }

            // Timbre 4L (single silence frame [1, 64] or [CLS, frame] for XL models)
            std::vector<float> timbre_out;
            {
                std::vector<uint8_t> slab;
                std::vector<float> misc;
                slab.reserve(256ULL << 20);
                S8Mat ew;
                if (!pack_tensor_s8(dit_idx, "encoder.timbre_encoder.embed_tokens.weight", loras, slab, ew, 128u)) return false;
                if (!read_f32_tensor(dit_idx, "encoder.timbre_encoder.embed_tokens.bias", tmp)) return false;
                uint32_t eb = append_misc(misc, tmp);
                std::vector<QwenLayerS8> tl;
                if (!load_cond_layers("encoder.timbre_encoder", 4, slab, misc, tl)) return false;
                if (!read_f32_tensor(dit_idx, "encoder.timbre_encoder.norm.weight", tmp)) return false;
                uint32_t tn = append_misc(misc, tmp);
                if (!use_timbre_cls) {
                    if (!run_qwen3_stage(vk, st.peak_vram_gib, slab, misc, tl, tn,
                                         &ew, eb, silence_full.data(), 1u, 64u,
                                         2048u, 6144u, 16u, 8u, 128u, 1000000.0f, 1e-6f, false, true, timbre_out))
                        return false;
                } else {
                    // XL model: embed 1 frame -> prepend special_token -> 4L
                    std::vector<float> emb1;
                    if (!read_f32_tensor(dit_idx, "encoder.timbre_encoder.special_token", emb1)) return false;
                    // Run 1-frame linear embed on CPU (exact tiny 64->2048)
                    std::vector<float> w_t, b_t;
                    if (!read_f32_tensor(dit_idx, "encoder.timbre_encoder.embed_tokens.weight", w_t) ||
                        !read_f32_tensor(dit_idx, "encoder.timbre_encoder.embed_tokens.bias", b_t)) return false;
                    emb1.resize(2u * 2048u);
                    for (uint32_t r = 0; r < 2048u; ++r) {
                        float acc = b_t[r];
                        for (uint32_t c = 0; c < 64u; ++c) acc += w_t[(size_t)r * 64u + c] * silence_full[c];
                        emb1[2048u + r] = acc;
                    }
                    if (!run_qwen3_stage(vk, st.peak_vram_gib, slab, misc, tl, tn,
                                         nullptr, 0xFFFFFFFFu, emb1.data(), 2u, 2048u,
                                         2048u, 6144u, 16u, 8u, 128u, 1000000.0f, 1e-6f, false, true, timbre_out))
                        return false;
                    timbre_out.resize(2048u); // frame 0 (CLS)
                }
            }

            // Text projector: Linear(1024 -> 2048) no bias (exact GPU gemm_s8_idp or tiny CPU)
            std::vector<float> text_proj((size_t)S_text * 2048u, 0.0f);
            {
                std::vector<uint8_t> tp_slab;
                S8Mat tp_w;
                if (!pack_tensor_s8(dit_idx, "encoder.text_projector.weight", loras, tp_slab, tp_w)) return false;
                StageRes sr(vk);
                const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                VkBuf& bs  = sr.add_buf(vk.make_weight_buf(tp_slab.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
                vk.upload_chunked(bs, tp_slab.data(), tp_slab.size());
                VkBuf& bx  = sr.add_buf(vk.make_buf((size_t)S_text * 1024u * 4ULL, U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
                VkBuf& by  = sr.add_buf(vk.make_buf((size_t)S_text * 2048u * 4ULL, U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
                VkBuf& bxq = sr.add_buf(vk.make_buf((size_t)S_text * 256u * 4ULL, U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
                VkBuf& bxs = sr.add_buf(vk.make_buf((size_t)S_text * 32u * 4ULL, U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
                VkBuf& bst = sr.add_buf(vk.make_host_cached_buf((size_t)S_text * 2048u * 4ULL, U));
                std::memcpy(bst.mapped, text_hidden.data(), (size_t)S_text * 1024u * 4ULL);
                VkPipe& pq = sr.add_pipe(vk.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {bx, bxq, bxs}, sizeof(QuantPC), false));
                VkPipe& pg = sr.add_pipe(vk.make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {bs, bs, bxq, bxs, by}, sizeof(GemmPC), true));
                vk.begin_cmd();
                VkBufferCopy cpi{0, 0, (VkDeviceSize)S_text * 1024u * 4ULL};
                vkCmdCopyBuffer(vk.cmd, bst.buf, bx.buf, 1, &cpi);
                vk.transfer_barrier();
                rec_quant(vk, pq, 1024u, S_text);
                rec_gemm(vk, pg, tp_w, S_text);
                vk.transfer_barrier();
                VkBufferCopy cpo{0, 0, (VkDeviceSize)S_text * 2048u * 4ULL};
                vkCmdCopyBuffer(vk.cmd, by.buf, bst.buf, 1, &cpo);
                vk.submit_and_wait();
                std::memcpy(text_proj.data(), bst.mapped, (size_t)S_text * 2048u * 4ULL);
            }

            // Pack order matching cond-enc.h:358-380: cat(lyric, timbre[0:1], text_proj)
            enc_S = S_lyric + 1u + S_text;
            enc_hidden.resize((size_t)enc_S * 2048u);
            std::memcpy(enc_hidden.data(), lyric_out.data(), (size_t)S_lyric * 2048u * 4ULL);
            std::memcpy(enc_hidden.data() + (size_t)S_lyric * 2048u, timbre_out.data(), 2048u * 4ULL);
            std::memcpy(enc_hidden.data() + (size_t)(S_lyric + 1u) * 2048u, text_proj.data(), (size_t)S_text * 2048u * 4ULL);
            double cond_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            st.cond_load_ms = cond_tot;
            st.cond_ms = cond_tot;
        }

        // ---------- STAGE 3: ACE-Step v1.5 Turbo 24L DiT Flow-Matching Sampler ----------
        std::vector<float> x0_latents((size_t)T_lat * OUT_CH, 0.0f);
        {
            auto t0 = std::chrono::steady_clock::now();
            const uint32_t S = (uint32_t)T_lat / PATCH;
            const uint32_t q_dim = D_Q * D_D, kv_dim = D_K * D_D;
            const uint32_t max_K = std::max({D_H, D_F, IN_CH * PATCH, 256u});

            std::vector<uint8_t> slab;
            std::vector<float> misc, tmp;
            slab.reserve(1700ULL << 20);
            auto load_temb = [&](const char* pfx, TembS8& te) -> bool {
                std::string sp(pfx);
                if (!pack_tensor_s8(dit_idx, sp + ".linear_1.weight", loras, slab, te.l1) ||
                    !pack_tensor_s8(dit_idx, sp + ".linear_2.weight", loras, slab, te.l2) ||
                    !pack_tensor_s8(dit_idx, sp + ".time_proj.weight", loras, slab, te.tp)) return false;
                if (!read_f32_tensor(dit_idx, sp + ".linear_1.bias", tmp)) return false;
                te.b1_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, sp + ".linear_2.bias", tmp)) return false;
                te.b2_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, sp + ".time_proj.bias", tmp)) return false;
                te.bp_off = append_misc(misc, tmp);
                return true;
            };
            TembS8 te_t, te_r;
            if (!load_temb("decoder.time_embed", te_t) || !load_temb("decoder.time_embed_r", te_r)) return false;

            S8Mat proj_in_w, proj_out_w, cond_emb_w;
            if (!pack_proj_in_s8(dit_idx, "decoder.proj_in.1.weight", (int)D_H, (int)IN_CH, (int)PATCH, loras, slab, proj_in_w)) return false;
            if (!read_f32_tensor(dit_idx, "decoder.proj_in.1.bias", tmp)) return false;
            uint32_t proj_in_b_off = append_misc(misc, tmp);

            if (!pack_tensor_s8(dit_idx, "decoder.condition_embedder.weight", loras, slab, cond_emb_w)) return false;
            if (!read_f32_tensor(dit_idx, "decoder.condition_embedder.bias", tmp)) return false;
            uint32_t cond_emb_b_off = append_misc(misc, tmp);

            std::vector<DitLayerS8> layers(D_L);
            for (uint32_t i = 0; i < D_L; ++i) {
                std::string px = "decoder.layers." + std::to_string(i);
                auto& L = layers[i];
                L.sliding = (i % 2u == 0u);
                if (!read_f32_tensor(dit_idx, px + ".self_attn_norm.weight", tmp)) return false;
                L.sa_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".self_attn.q_norm.weight", tmp)) return false;
                L.sa_q_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".self_attn.k_norm.weight", tmp)) return false;
                L.sa_k_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".cross_attn_norm.weight", tmp)) return false;
                L.ca_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".cross_attn.q_norm.weight", tmp)) return false;
                L.ca_q_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".cross_attn.k_norm.weight", tmp)) return false;
                L.ca_k_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".mlp_norm.weight", tmp)) return false;
                L.mlp_norm_off = append_misc(misc, tmp);
                if (!read_f32_tensor(dit_idx, px + ".scale_shift_table", tmp)) return false;
                L.ss_off = append_misc(misc, tmp);
                if (!pack_tensor_s8(dit_idx, px + ".self_attn.q_proj.weight", loras, slab, L.sa_q) ||
                    !pack_tensor_s8(dit_idx, px + ".self_attn.k_proj.weight", loras, slab, L.sa_k) ||
                    !pack_tensor_s8(dit_idx, px + ".self_attn.v_proj.weight", loras, slab, L.sa_v) ||
                    !pack_tensor_s8(dit_idx, px + ".self_attn.o_proj.weight", loras, slab, L.sa_o) ||
                    !pack_tensor_s8(dit_idx, px + ".cross_attn.q_proj.weight", loras, slab, L.ca_q) ||
                    !pack_tensor_s8(dit_idx, px + ".cross_attn.k_proj.weight", loras, slab, L.ca_k) ||
                    !pack_tensor_s8(dit_idx, px + ".cross_attn.v_proj.weight", loras, slab, L.ca_v) ||
                    !pack_tensor_s8(dit_idx, px + ".cross_attn.o_proj.weight", loras, slab, L.ca_o) ||
                    !pack_tensor_s8(dit_idx, px + ".mlp.gate_proj.weight", loras, slab, L.gate) ||
                    !pack_tensor_s8(dit_idx, px + ".mlp.up_proj.weight", loras, slab, L.up) ||
                    !pack_tensor_s8(dit_idx, px + ".mlp.down_proj.weight", loras, slab, L.down)) return false;
            }
            if (!read_f32_tensor(dit_idx, "decoder.norm_out.weight", tmp)) return false;
            uint32_t norm_out_off = append_misc(misc, tmp);
            if (!read_f32_tensor(dit_idx, "decoder.scale_shift_table", tmp)) return false;
            uint32_t out_ss_off = append_misc(misc, tmp);
            if (!pack_proj_out_s8(dit_idx, "decoder.proj_out.1.weight", (int)D_H, (int)OUT_CH, (int)PATCH, loras, slab, proj_out_w)) return false;
            if (!read_f32_tensor(dit_idx, "decoder.proj_out.1.bias", tmp)) return false;
            uint32_t proj_out_b_off = append_misc(misc, tmp);

            if (!loras.empty()) {
                loras.report_fusion_telemetry("AUDIO-DIT");
            }
            if (loras.fused_tensors.load() > 0) {
                printf("[AUDIO-DIT LORA ACTIVE] %zu tensor(s) JIT-fused in FP32 (0%% runtime overhead, 0 MiB extra VRAM)\n",
                       (size_t)loras.fused_tensors.load());
                fflush(stdout);
            }

            // Build context_latents [T_lat, 128] = [silence_latent[0..63], 1.0 * 64] & Philox noise xt [T_lat, 64]
            std::vector<float> ctx_host((size_t)T_lat * CTX_CH, 1.0f);
            for (int t = 0; t < T_lat; ++t) {
                std::memcpy(ctx_host.data() + (size_t)t * CTX_CH, silence_full.data() + (size_t)t * OUT_CH, OUT_CH * 4ULL);
            }
            std::vector<float> xt_host((size_t)T_lat * OUT_CH, 0.0f);
            audio_dit::philox_randn(p.seed, xt_host.data(), T_lat * (int)OUT_CH, true);
            auto schedule = audio_dit::build_turbo_schedule(p.steps, p.shift);

            StageRes sr(vk);
            const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            uint32_t max_toks = std::max(S, enc_S);

            VkBuf& b_s8    = sr.add_buf(vk.make_weight_buf(slab.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT));
            VkBuf& b_misc  = sr.add_buf(vk.make_weight_buf(misc.size() * 4ULL, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT));
            vk.upload_chunked(b_s8, slab.data(), slab.size());
            vk.upload_chunked(b_misc, misc.data(), misc.size() * 4ULL);
            st.dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            auto inv_f = make_inv_freq((int)D_D, d_theta);
            VkBuf& b_freq  = sr.add_buf(vk.make_buf(inv_f.size() * 4ULL, U, DL));
            vk.upload_chunked(b_freq, inv_f.data(), inv_f.size() * 4ULL);

            VkBuf& b_ctx   = sr.add_buf(vk.make_buf(ctx_host.size() * 4ULL, U, DL));
            VkBuf& b_xt    = sr.add_buf(vk.make_buf(xt_host.size() * 4ULL, U, DL));
            VkBuf& b_vt    = sr.add_buf(vk.make_buf(xt_host.size() * 4ULL, U, DL));
            VkBuf& b_inlat = sr.add_buf(vk.make_buf((size_t)T_lat * IN_CH * 4ULL, U, DL));
            vk.upload_chunked(b_ctx, ctx_host.data(), ctx_host.size() * 4ULL);
            vk.upload_chunked(b_xt, xt_host.data(), xt_host.size() * 4ULL);

            VkBuf& b_enc_in = sr.add_buf(vk.make_buf((size_t)enc_S * D_H * 4ULL, U, DL));
            VkBuf& b_enc    = sr.add_buf(vk.make_buf((size_t)enc_S * D_H * 4ULL, U, DL));
            vk.upload_chunked(b_enc_in, enc_hidden.data(), enc_hidden.size() * 4ULL);

            // Cache cross-attention K/V across all denoising steps (24L * enc_S * 1024 * 4 * 2)
            const size_t ca_kv_one = (size_t)enc_S * kv_dim;
            VkBuf& b_ca_k_all = sr.add_buf(vk.make_buf((size_t)D_L * ca_kv_one * 4ULL, U, DL));
            VkBuf& b_ca_v_all = sr.add_buf(vk.make_buf((size_t)D_L * ca_kv_one * 4ULL, U, DL));
            VkBuf& b_ca_k_cur = sr.add_buf(vk.make_buf(ca_kv_one * 4ULL, U, DL));
            VkBuf& b_ca_v_cur = sr.add_buf(vk.make_buf(ca_kv_one * 4ULL, U, DL));

            VkBuf& b_sin    = sr.add_buf(vk.make_buf(256u * 4ULL, U, DL));
            VkBuf& b_th1    = sr.add_buf(vk.make_buf(D_H * 4ULL, U, DL));
            VkBuf& b_temb_t = sr.add_buf(vk.make_buf(D_H * 4ULL, U, DL));
            VkBuf& b_temb_r = sr.add_buf(vk.make_buf(D_H * 4ULL, U, DL));
            VkBuf& b_temb   = sr.add_buf(vk.make_buf(D_H * 4ULL, U, DL));
            VkBuf& b_tproj_t= sr.add_buf(vk.make_buf(6u * D_H * 4ULL, U, DL));
            VkBuf& b_tproj_r= sr.add_buf(vk.make_buf(6u * D_H * 4ULL, U, DL));
            VkBuf& b_tproj  = sr.add_buf(vk.make_buf(6u * D_H * 4ULL, U, DL));
            VkBuf& b_adaln  = sr.add_buf(vk.make_buf(6u * D_H * 4ULL, U, DL));
            VkBuf& b_oss    = sr.add_buf(vk.make_buf(2u * D_H * 4ULL, U, DL));

            VkBuf& b_x      = sr.add_buf(vk.make_buf((size_t)S * D_H * 4ULL, U, DL));
            VkBuf& b_xn     = sr.add_buf(vk.make_buf((size_t)S * D_H * 4ULL, U, DL));
            VkBuf& b_q      = sr.add_buf(vk.make_buf((size_t)S * q_dim * 4ULL, U, DL));
            VkBuf& b_k      = sr.add_buf(vk.make_buf((size_t)S * kv_dim * 4ULL, U, DL));
            VkBuf& b_v      = sr.add_buf(vk.make_buf((size_t)S * kv_dim * 4ULL, U, DL));
            VkBuf& b_ao     = sr.add_buf(vk.make_buf((size_t)S * q_dim * 4ULL, U, DL));
            VkBuf& b_sub    = sr.add_buf(vk.make_buf((size_t)S * D_H * 4ULL, U, DL));
            VkBuf& b_g      = sr.add_buf(vk.make_buf((size_t)S * D_F * 4ULL, U, DL));
            VkBuf& b_u      = sr.add_buf(vk.make_buf((size_t)S * D_F * 4ULL, U, DL));
            VkBuf& b_h      = sr.add_buf(vk.make_buf((size_t)S * D_F * 4ULL, U, DL));
            VkBuf& b_xq     = sr.add_buf(vk.make_buf((size_t)max_toks * (max_K / 4u) * 4ULL, U, DL));
            VkBuf& b_xs     = sr.add_buf(vk.make_buf((size_t)max_toks * (max_K / 32u) * 4ULL, U, DL));
            VkBuf& b_stg_s  = sr.add_buf(vk.make_host_cached_buf(512u * 4ULL, U));
            VkBuf& b_stg_x0 = sr.add_buf(vk.make_host_cached_buf(xt_host.size() * 4ULL, U));

            st.peak_vram_gib = std::max(st.peak_vram_gib, vk.vram_used_gib);

            auto m_q = [&](const VkBuf& bx) { return sr.add_pipe(vk.make_pipe_mem(quant_x_i8_spv, quant_x_i8_spv_len, {bx, b_xq, b_xs}, sizeof(QuantPC), false)); };
            auto m_g = [&](const VkBuf& by) { return sr.add_pipe(vk.make_pipe_mem(gemm_s8_idp_spv, gemm_s8_idp_spv_len, {b_s8, b_s8, b_xq, b_xs, by}, sizeof(GemmPC), true)); };
            auto m_o = [&](const VkBuf& a, const VkBuf& b, const VkBuf& c, const VkBuf& d, const VkBuf& e) {
                return sr.add_pipe(vk.make_pipe_mem(audio_dit_ops_spv, audio_dit_ops_spv_len, {a, b, c, d, e, b_misc}, sizeof(OpPC), true));
            };

            VkPipe pq_encin = m_q(b_enc_in), pq_enc = m_q(b_enc), pq_inlat = m_q(b_inlat);
            VkPipe pq_sin = m_q(b_sin), pq_th1 = m_q(b_th1);
            VkPipe pq_xn = m_q(b_xn), pq_ao = m_q(b_ao), pq_h = m_q(b_h);

            VkPipe pg_enc = m_g(b_enc), pg_cak = m_g(b_ca_k_cur), pg_cav = m_g(b_ca_v_cur);
            VkPipe pg_th1 = m_g(b_th1), pg_tembt = m_g(b_temb_t), pg_tembr = m_g(b_temb_r);
            VkPipe pg_tpt = m_g(b_tproj_t), pg_tpr = m_g(b_tproj_r);
            VkPipe pg_x = m_g(b_x), pg_q = m_g(b_q), pg_k = m_g(b_k), pg_v = m_g(b_v);
            VkPipe pg_sub = m_g(b_sub), pg_g = m_g(b_g), pg_u = m_g(b_u), pg_vt = m_g(b_vt);

            VkPipe po_pack = m_o(b_ctx, b_k, b_xt, b_inlat, b_misc);
            VkPipe po_b_enc = m_o(b_enc, b_k, b_freq, b_enc, b_misc);
            VkPipe po_cakn = m_o(b_q, b_ca_k_cur, b_freq, b_q, b_misc);
            VkPipe po_b_th1 = m_o(b_th1, b_k, b_freq, b_th1, b_misc);
            VkPipe po_si_th1 = m_o(b_th1, b_k, b_freq, b_th1, b_misc);
            VkPipe po_b_tembt = m_o(b_temb_t, b_k, b_freq, b_temb_t, b_misc);
            VkPipe po_b_tembr = m_o(b_temb_r, b_k, b_freq, b_temb_r, b_misc);
            VkPipe po_si_tt = m_o(b_temb_t, b_k, b_freq, b_th1, b_misc);
            VkPipe po_si_tr = m_o(b_temb_r, b_k, b_freq, b_th1, b_misc);
            VkPipe po_b_tpt = m_o(b_tproj_t, b_k, b_freq, b_tproj_t, b_misc);
            VkPipe po_b_tpr = m_o(b_tproj_r, b_k, b_freq, b_tproj_r, b_misc);
            VkPipe po_sum_t = m_o(b_temb_t, b_k, b_freq, b_temb, b_misc);
            VkPipe po_sum_tr = m_o(b_temb_r, b_k, b_freq, b_temb, b_misc);
            VkPipe po_sum_p = m_o(b_tproj_t, b_k, b_freq, b_tproj, b_misc);
            VkPipe po_sum_pr = m_o(b_tproj_r, b_k, b_freq, b_tproj, b_misc);
            VkPipe po_add_ad = m_o(b_tproj, b_k, b_freq, b_adaln, b_misc);
            VkPipe po_b_x = m_o(b_x, b_k, b_freq, b_x, b_misc);
            VkPipe po_rms = m_o(b_x, b_adaln, b_freq, b_xn, b_misc);
            VkPipe po_sa_qkr = m_o(b_q, b_k, b_freq, b_q, b_misc);
            VkPipe po_sa_att = m_o(b_q, b_k, b_v, b_ao, b_misc);
            VkPipe po_ca_qn = m_o(b_q, b_k, b_freq, b_q, b_misc);
            VkPipe po_ca_att = m_o(b_q, b_ca_k_cur, b_ca_v_cur, b_ao, b_misc);
            VkPipe po_swi = m_o(b_g, b_u, b_freq, b_h, b_misc);
            VkPipe po_add_g = m_o(b_sub, b_adaln, b_freq, b_x, b_misc);
            VkPipe po_fin_ad = m_o(b_x, b_temb, b_oss, b_xn, b_misc);
            VkPipe po_b_vt = m_o(b_vt, b_k, b_freq, b_vt, b_misc);
            VkPipe po_euler = m_o(b_vt, b_k, b_freq, b_xt, b_misc);

            // Precompute enc = cond_emb(enc_hidden) + b AND cache all 24 layers' cross-attn K/V!
            {
                vk.begin_cmd();
                rec_quant(vk, pq_encin, D_H, enc_S);
                rec_gemm(vk, pg_enc, cond_emb_w, enc_S);
                OpPC be{5u, enc_S, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, cond_emb_b_off, D_H};
                rec_op(vk, po_b_enc, be, (enc_S * D_H + 127u) / 128u);
                rec_quant(vk, pq_enc, D_H, enc_S);
                for (uint32_t li = 0; li < D_L; ++li) {
                    const auto& L = layers[li];
                    rec_gemm(vk, pg_cak, L.ca_k, enc_S);
                    rec_gemm(vk, pg_cav, L.ca_v, enc_S);
                    OpPC kn{1u, 0u, enc_S, D_H, D_Q, D_K, D_D, 3u, d_eps, 0.0f, L.ca_q_norm_off, L.ca_k_norm_off};
                    rec_op(vk, po_cakn, kn, enc_S, D_Q + D_K);
                    vk.transfer_barrier();
                    VkBufferCopy cpk{0, (VkDeviceSize)li * ca_kv_one * 4ULL, (VkDeviceSize)ca_kv_one * 4ULL};
                    vkCmdCopyBuffer(vk.cmd, b_ca_k_cur.buf, b_ca_k_all.buf, 1, &cpk);
                    vkCmdCopyBuffer(vk.cmd, b_ca_v_cur.buf, b_ca_v_all.buf, 1, &cpk);
                    vk.transfer_barrier();
                }
                // Pre-copy decoder.scale_shift_table [2*D_H] into b_oss
                VkBufferCopy cpo{(VkDeviceSize)out_ss_off * 4ULL, 0, (VkDeviceSize)2u * D_H * 4ULL};
                vkCmdCopyBuffer(vk.cmd, b_misc.buf, b_oss.buf, 1, &cpo);
                vk.submit_and_wait();
            }

            const float attn_scale = 1.0f / std::sqrt((float)D_D);
            auto run_temb_gpu = [&](const TembS8& te, const VkPipe& pg_te, const VkPipe& po_bte,
                                    const VkPipe& po_sitt, const VkPipe& pg_tp, const VkPipe& po_btp,
                                    uint32_t sin_byte_off) {
                vk.transfer_barrier();
                VkBufferCopy cps{sin_byte_off, 0, 256u * 4ULL};
                vkCmdCopyBuffer(vk.cmd, b_stg_s.buf, b_sin.buf, 1, &cps);
                vk.transfer_barrier();
                rec_quant(vk, pq_sin, 256u, 1u);
                rec_gemm(vk, pg_th1, te.l1, 1u);
                OpPC b1{5u, 1u, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, te.b1_off, D_H};
                rec_op(vk, po_b_th1, b1, (D_H + 127u) / 128u);
                OpPC si1{8u, 1u, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0u};
                rec_op(vk, po_si_th1, si1, (D_H + 127u) / 128u);
                rec_quant(vk, pq_th1, D_H, 1u);
                rec_gemm(vk, pg_te, te.l2, 1u);
                OpPC b2{5u, 1u, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, te.b2_off, D_H};
                rec_op(vk, po_bte, b2, (D_H + 127u) / 128u);
                rec_op(vk, po_sitt, si1, (D_H + 127u) / 128u);
                rec_quant(vk, pq_th1, D_H, 1u);
                rec_gemm(vk, pg_tp, te.tp, 1u);
                OpPC bp{5u, 1u, 0u, 6u * D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, te.bp_off, 6u * D_H};
                rec_op(vk, po_btp, bp, (6u * D_H + 127u) / 128u);
            };

            // Denoising loop (100% GPU-resident! Zero host readbacks between steps!)
            float* sp = (float*)b_stg_s.mapped;
            auto td0 = std::chrono::steady_clock::now();
            for (int step = 0; step < (int)schedule.size(); ++step) {
                float t_curr = schedule[step];
                float t_next = (step + 1 < (int)schedule.size()) ? schedule[step + 1] : 0.0f;
                float dt = (step + 1 == (int)schedule.size()) ? t_curr : (t_curr - t_next);

                audio_dit::compute_timestep_embed(t_curr * 1000.0f, 256, 10000.0f, sp);
                audio_dit::compute_timestep_embed(0.0f, 256, 10000.0f, sp + 256);

                vk.begin_cmd();
                // 1) Timestep embeddings (t and t - t_r = 0)
                run_temb_gpu(te_t, pg_tembt, po_b_tembt, po_si_tt, pg_tpt, po_b_tpt, 0u);
                run_temb_gpu(te_r, pg_tembr, po_b_tembr, po_si_tr, pg_tpr, po_b_tpr, 256u * 4u);
                vkCmdFillBuffer(vk.cmd, b_temb.buf, 0, D_H * 4ULL, 0u);
                vkCmdFillBuffer(vk.cmd, b_tproj.buf, 0, 6u * D_H * 4ULL, 0u);
                vk.transfer_barrier();
                OpPC at1{4u, 1u, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0xFFFFFFFFu};
                rec_op(vk, po_sum_t, at1, (D_H + 127u) / 128u);
                rec_op(vk, po_sum_tr, at1, (D_H + 127u) / 128u);
                OpPC ap1{4u, 1u, 0u, 6u * D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0xFFFFFFFFu};
                rec_op(vk, po_sum_p, ap1, (6u * D_H + 127u) / 128u);
                rec_op(vk, po_sum_pr, ap1, (6u * D_H + 127u) / 128u);

                // 2) Pack [ctx, xt] -> inlat [T, 192] -> patchify [S, 384] -> proj_in [S, H]
                OpPC pk{7u, (uint32_t)T_lat, 0u, IN_CH, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, CTX_CH};
                rec_op(vk, po_pack, pk, ((uint32_t)T_lat * IN_CH + 127u) / 128u);
                rec_quant(vk, pq_inlat, IN_CH * PATCH, S);
                rec_gemm(vk, pg_x, proj_in_w, S);
                OpPC bi{5u, S, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, proj_in_b_off, D_H};
                rec_op(vk, po_b_x, bi, (S * D_H + 127u) / 128u);

                // 3) 24 DiT Transformer layers
                for (uint32_t li = 0; li < D_L; ++li) {
                    const auto& L = layers[li];
                    vk.transfer_barrier();
                    VkBufferCopy cpss{(VkDeviceSize)L.ss_off * 4ULL, 0, (VkDeviceSize)6u * D_H * 4ULL};
                    vkCmdCopyBuffer(vk.cmd, b_misc.buf, b_adaln.buf, 1, &cpss);
                    vk.transfer_barrier();
                    rec_op(vk, po_add_ad, ap1, (6u * D_H + 127u) / 128u);

                    // Self-attention (AdaLN + QK-Norm + NEOX RoPE + alternating sliding/full + gated add)
                    OpPC rn_sa{0u, S, 0u, D_H, 0u, 0u, 0u, 0u, d_eps, 0.0f, L.sa_norm_off, 0u};
                    rec_op(vk, po_rms, rn_sa, S);
                    rec_quant(vk, pq_xn, D_H, S);
                    rec_gemm(vk, pg_q, L.sa_q, S);
                    rec_gemm(vk, pg_k, L.sa_k, S);
                    rec_gemm(vk, pg_v, L.sa_v, S);
                    OpPC qkr{1u, S, S, D_H, D_Q, D_K, D_D, 1u, d_eps, 0.0f, L.sa_q_norm_off, L.sa_k_norm_off};
                    rec_op(vk, po_sa_qkr, qkr, S, D_Q + D_K);
                    OpPC sat{2u, S, S, D_H, D_Q, D_K, D_D, L.sliding ? WIN : 0u, d_eps, attn_scale, 0u, 0u};
                    rec_op(vk, po_sa_att, sat, S, D_Q);
                    rec_quant(vk, pq_ao, q_dim, S);
                    rec_gemm(vk, pg_sub, L.sa_o, S);
                    OpPC ga_sa{4u, S, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 2u * D_H};
                    rec_op(vk, po_add_g, ga_sa, (S * D_H + 127u) / 128u);

                    // Cross-attention (no AdaLN, cached K/V, no RoPE, ungated residual)
                    OpPC rn_ca{0u, S, 0u, D_H, 0u, 0u, 0u, 0u, d_eps, 0.0f, L.ca_norm_off, 0xFFFFFFFFu};
                    rec_op(vk, po_rms, rn_ca, S);
                    rec_quant(vk, pq_xn, D_H, S);
                    rec_gemm(vk, pg_q, L.ca_q, S);
                    OpPC qn_ca{1u, S, 0u, D_H, D_Q, D_K, D_D, 2u, d_eps, 0.0f, L.ca_q_norm_off, L.ca_k_norm_off};
                    rec_op(vk, po_ca_qn, qn_ca, S, D_Q + D_K);
                    vk.transfer_barrier();
                    VkBufferCopy cpk{(VkDeviceSize)li * ca_kv_one * 4ULL, 0, (VkDeviceSize)ca_kv_one * 4ULL};
                    vkCmdCopyBuffer(vk.cmd, b_ca_k_all.buf, b_ca_k_cur.buf, 1, &cpk);
                    vkCmdCopyBuffer(vk.cmd, b_ca_v_all.buf, b_ca_v_cur.buf, 1, &cpk);
                    vk.transfer_barrier();
                    OpPC cat{2u, S, enc_S, D_H, D_Q, D_K, D_D, 0u, d_eps, attn_scale, 0u, 0u};
                    rec_op(vk, po_ca_att, cat, S, D_Q);
                    rec_quant(vk, pq_ao, q_dim, S);
                    rec_gemm(vk, pg_sub, L.ca_o, S);
                    OpPC ad_ca{4u, S, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0xFFFFFFFFu};
                    rec_op(vk, po_add_g, ad_ca, (S * D_H + 127u) / 128u);

                    // FFN (AdaLN + SwiGLU + gated add)
                    OpPC rn_ff{0u, S, 0u, D_H, 0u, 0u, 0u, 0u, d_eps, 0.0f, L.mlp_norm_off, 3u * D_H};
                    rec_op(vk, po_rms, rn_ff, S);
                    rec_quant(vk, pq_xn, D_H, S);
                    rec_gemm(vk, pg_g, L.gate, S);
                    rec_gemm(vk, pg_u, L.up, S);
                    OpPC sw{3u, S, 0u, D_F, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 0u};
                    rec_op(vk, po_swi, sw, (S * D_F + 127u) / 128u);
                    rec_quant(vk, pq_h, D_F, S);
                    rec_gemm(vk, pg_sub, L.down, S);
                    OpPC ga_ff{4u, S, 0u, D_H, 0u, 0u, 0u, 0u, 0.0f, 0.0f, 0u, 5u * D_H};
                    rec_op(vk, po_add_g, ga_ff, (S * D_H + 127u) / 128u);
                }

                // 4) Final Output AdaLN + proj_out + bias (modulo 64!) + Euler step
                OpPC fad{9u, S, 0u, D_H, 0u, 0u, 0u, 0u, d_eps, 0.0f, norm_out_off, 0u};
                rec_op(vk, po_fin_ad, fad, S);
                rec_quant(vk, pq_xn, D_H, S);
                rec_gemm(vk, pg_vt, proj_out_w, S);
                OpPC bo{5u, S, 0u, OUT_CH * PATCH, 0u, 0u, 0u, 0u, 0.0f, 0.0f, proj_out_b_off, OUT_CH};
                rec_op(vk, po_b_vt, bo, (S * OUT_CH * PATCH + 127u) / 128u);
                OpPC eu{6u, (uint32_t)T_lat, 0u, OUT_CH, 0u, 0u, 0u, 0u, 0.0f, dt, 0u, 0u};
                rec_op(vk, po_euler, eu, ((uint32_t)T_lat * OUT_CH + 127u) / 128u);

                if (step + 1 == (int)schedule.size()) {
                    vk.transfer_barrier();
                    VkBufferCopy cpx{0, 0, (VkDeviceSize)xt_host.size() * 4ULL};
                    vkCmdCopyBuffer(vk.cmd, b_xt.buf, b_stg_x0.buf, 1, &cpx);
                }
                vk.submit_and_wait();
            }
            std::memcpy(x0_latents.data(), b_stg_x0.mapped, xt_host.size() * 4ULL);
            st.dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            (void)t0;
        }

        // ---------- STAGE 4: Vulkan 1D Oobleck Stereo 48 kHz VAE + WAV Write ----------
        {
            OobleckVae1D vae;
            auto tvl0 = std::chrono::steady_clock::now();
            if (!vae.load(vk, p.vae_path)) return false;
            st.vae_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tvl0).count();
            auto tv0 = std::chrono::steady_clock::now();
            std::vector<float> audio_planar;
            int eff_vae_chunk = p.vae_chunk;
            if (!p.vae_chunk_explicit) {
                uint64_t avail = vk.is_igpu ? vk.calc_igpu_safe_budget(vk.total_vram_bytes) : vk.total_vram_bytes;
                if (avail > 0 && avail < (4ULL << 30)) eff_vae_chunk = std::min(eff_vae_chunk, 256);
            }
            if (!vae.decode_tiled(x0_latents.data(), T_lat, audio_planar, eff_vae_chunk, p.vae_overlap)) {
                fprintf(stderr, "[AUDIO-DIT ERR] Oobleck VAE decode failed\n");
                return false;
            }
            st.peak_vram_gib = std::max(st.peak_vram_gib, vk.vram_used_gib);
            st.vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            int T_audio = (int)(audio_planar.size() / 2);
            st.T_audio = T_audio;
            double sum_sq = 0.0;
            float peak = 0.0f;
            int n_nan = 0;
            for (float s : audio_planar) {
                if (!std::isfinite(s)) { ++n_nan; continue; }
                float a = std::fabs(s);
                if (a > peak) peak = a;
                sum_sq += (double)s * (double)s;
            }
            st.peak = peak;
            st.rms = (audio_planar.size() > 0) ? (float)std::sqrt(sum_sq / (double)audio_planar.size()) : 0.0f;
            st.n_nan = n_nan;

            if (!audio_vae::write_wav_pcm16_stereo(p.out_wav, audio_planar.data(), (size_t)T_audio, 48000u)) {
                fprintf(stderr, "[AUDIO-DIT ERR] Failed writing WAV to %s\n", p.out_wav.c_str());
                return false;
            }
            vae.destroy();
        }

        st.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
        double comp_ms = st.dit_ms + st.vae_ms;
        printf("[BLACKADDER COMPOSE] TE=%.1fms | Cond=%.1fms | DiT=%.1fms (%.1f ms/step, load=%.0fms) | VAE=%.1fms (load=%.0fms) | DiT+VAE=%.1fms | Total=%.2fs | Peak=%.3f RMS=%.3f NaN=%d | PeakVRAM=%.2f GiB | Out=%s (%.2fs @ 48kHz)\n",
               st.te_ms, st.cond_ms, st.dit_ms, st.dit_ms / std::max(1, p.steps), st.dit_load_ms,
               st.vae_ms, st.vae_load_ms, comp_ms, st.total_s, st.peak, st.rms, st.n_nan, st.peak_vram_gib,
               p.out_wav.c_str(), (double)st.T_audio / 48000.0);
        fflush(stdout);
        return true;
    }
};

} // namespace orochi
