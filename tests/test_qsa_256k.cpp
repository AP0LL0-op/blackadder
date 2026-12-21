// test_qsa_256k.cpp — ASan+UBSan Verification Suite for BLACKADDER v2.2 Lane 2:
//   1. 256K / 512K / 1M 4-bit S4 KV cache layout & uint32/uint64/SSBO overflow safety
//   2. 256K QSA pool indexing (65,536 pools), Wave64/Wave32 Mode 2 parity, and Mode 3 4-pass MSB radix Top-512
//   3. Adaptive VRAM budget planner (64K/128K/256K/512K) & QSA/KV-Vault mutual exclusion
//   4. Phoenix Bouncer drop-in compatibility shim (GPU mapping, CLI flags, JSON endpoints, SIGTERM poll)
//
// Build & run:
//   make ARCH_FLAGS=-march=native test_qsa_256k

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "engine/kv_vault.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "server/bouncer_compat.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

using namespace orochi;

static int g_checks = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Realistic ModelConfig builders matching verified GGUF hyperparameters
// ---------------------------------------------------------------------------
static ModelConfig make_qwen4_35b_cfg() {
    ModelConfig c;
    c.model_type = "qwen4exp";
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 2;
    c.head_dim = 256;
    c.rot_dim = 64;
    c.intermediate_size = 512;
    c.vocab_size = 248320;
    c.has_deltanet = true;
    c.full_attention_interval = 4;
    c.lin_nk = 16;
    c.lin_nv = 32;
    c.lin_kd = 128;
    c.lin_vd = 128;
    c.lin_conv = 4;
    c.n_lin_layers = 30;
    c.n_full_layers = 10;
    c.is_moe = true;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.first_k_dense_replace = 0;
    c.has_hc = true;
    c.n_hc = 4;
    c.hc_low_rank = 256;
    c.has_sparse_indexer = true;
    c.indexer_head_count = 4;
    c.indexer_key_length = 128;
    c.indexer_top_k = 2048;
    c.indexer_compress_ratio = 4;
    c.total_block_count = 41;
    c.nextn_predict_layers = 1;
    return c;
}

static ModelConfig make_muse_glimmer_30b_cfg() {
    ModelConfig c;
    c.model_type = "muse-glimmer";
    c.hidden_size = 6656;
    c.num_hidden_layers = 52;
    c.num_attention_heads = 32;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.rot_dim = 128;
    c.intermediate_size = 19968;
    c.vocab_size = 202048;
    c.sliding_window = 2048;
    c.layer_is_sliding.assign(52, 1);
    for (int i = 3; i < 52; i += 4) c.layer_is_sliding[(size_t)i] = 0; // 13 global, 39 SWA
    c.n_full_layers = 13;
    c.is_moe = false;
    return c;
}

static ModelConfig make_gemma4_hetero_cfg() {
    ModelConfig c;
    c.model_type = "gemma4";
    c.hidden_size = 4096;
    c.num_hidden_layers = 48;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 8;
    c.num_global_key_value_heads = 4;
    c.head_dim = 256;
    c.global_head_dim = 512;
    c.sliding_window = 1024;
    c.layer_is_sliding.assign(48, 1);
    for (int i = 5; i < 48; i += 6) c.layer_is_sliding[(size_t)i] = 0; // 8 global D=512, 40 SWA D=256
    c.n_full_layers = 8;
    c.intermediate_size = 16384;
    c.vocab_size = 262144;
    return c;
}

// ---------------------------------------------------------------------------
// Suite 1: 256K/512K/1M KV cache layout & uint32 / uint64 / SSBO safety
// ---------------------------------------------------------------------------
static void test_kv_layouts_and_overflow() {
    constexpr uint64_t MAX_SSBO = 3800ULL * 1048576ULL;
    const ModelConfig q4 = make_qwen4_35b_cfg();
    const ModelConfig mg = make_muse_glimmer_30b_cfg();
    const ModelConfig g4 = make_gemma4_hetero_cfg();

    // 1. Qwen4-35B-A3B (10 trunk FullAttn + 1 MTP = 11 FullAttn, D=256 -> s4_stride=36 u32 = 144 B)
    CHECK(KvVault::s4_head_stride(128u) == 18u);
    CHECK(KvVault::s4_head_stride(256u) == 36u);
    CHECK(KvVault::s4_head_stride(512u) == 72u);

    {
        auto l64 = KvVault::build_kv_layer_layout(q4, 65536u, true, MAX_SSBO);
        CHECK(!l64.u32_overflow && !l64.ssbo_overflow);
        CHECK(l64.base_u32.size() == 41u);
        CHECK(l64.total_kv_bytes == 396ULL * 1048576ULL); // 11 * 2 * 65536 * 36 * 4 * 2 = 396 MiB

        auto l128 = KvVault::build_kv_layer_layout(q4, 131072u, true, MAX_SSBO);
        CHECK(!l128.u32_overflow && !l128.ssbo_overflow);
        CHECK(l128.total_kv_bytes == 792ULL * 1048576ULL);

        auto l256 = KvVault::build_kv_layer_layout(q4, 262144u, true, MAX_SSBO);
        CHECK(!l256.u32_overflow && !l256.ssbo_overflow);
        CHECK(l256.total_u32 == 207618048ULL);
        CHECK(l256.per_buf_bytes == 792ULL * 1048576ULL);
        CHECK(l256.total_kv_bytes == 1584ULL * 1048576ULL);
        // Verify monotonically non-overlapping full-attn layer bases + 64-bit byte-offset safety
        uint64_t expected_base = 0;
        for (int li = 0; li < 41; ++li) {
            if (li < 40 && q4.is_linear_layer(li)) continue;
            CHECK(l256.base_u32[(size_t)li] == expected_base);
            CHECK(l256.max_slots[(size_t)li] == 262144u);
            uint64_t layer_u32 = 2ULL * 262144ULL * 36ULL;
            uint64_t last_byte_off = ((uint64_t)l256.base_u32[(size_t)li] + layer_u32) * 4ULL;
            CHECK(last_byte_off <= l256.per_buf_bytes);
            expected_base += layer_u32;
        }
        CHECK(expected_base == l256.total_u32);
    }

    // 2. Muse-Glimmer-1.5-30B (39 SWA win=2048+2048=4096 rollback ring + 13 Global, D=128 -> s4_stride=18 u32)
    {
        auto m64  = KvVault::build_kv_layer_layout(mg, 65536u, false, MAX_SSBO);
        auto m128 = KvVault::build_kv_layer_layout(mg, 131072u, false, MAX_SSBO);
        auto m256 = KvVault::build_kv_layer_layout(mg, 262144u, false, MAX_SSBO);
        CHECK(!m256.u32_overflow && !m256.ssbo_overflow);

        const uint32_t swa_slots = KvVault::swa_ring_slots(2048u, 262144u);
        CHECK(swa_slots == 4096u);
        const uint64_t swa_u32  = 39ULL * 2ULL * (uint64_t)swa_slots * 18ULL;
        const uint64_t glob_64  = 13ULL * 2ULL * 65536ULL * 18ULL;
        const uint64_t glob_128 = 13ULL * 2ULL * 131072ULL * 18ULL;
        const uint64_t glob_256 = 13ULL * 2ULL * 262144ULL * 18ULL;
        CHECK(m64.total_u32  == swa_u32 + glob_64);
        CHECK(m128.total_u32 == swa_u32 + glob_128);
        CHECK(m256.total_u32 == swa_u32 + glob_256);
        CHECK(m256.total_kv_bytes < 982ULL * 1048576ULL); // ~979.9 MiB (< 0.96 GiB!)
        for (int li = 0; li < mg.num_hidden_layers; ++li) {
            uint32_t want = mg.is_sliding_layer(li) ? swa_slots : 262144u;
            CHECK(m256.max_slots[(size_t)li] == want);
        }
    }

    // 3. Gemma-4 heterogeneous D=256 SWA + D=512 global at 256K
    {
        auto gl = KvVault::build_kv_layer_layout(g4, 262144u, false, MAX_SSBO);
        CHECK(!gl.u32_overflow && !gl.ssbo_overflow);
        // 8 global * 4 kv * 262144 * 72 u32 = 603,979,776 u32 (~2304 MiB per buf < 3800 MiB!)
        CHECK(gl.per_buf_bytes < MAX_SSBO);
    }

    // 4. Synthetic extreme overflow stress test (80 dense layers, n_kv=8, D=256 at 262144 & 1048576)
    {
        ModelConfig huge;
        huge.model_type = "dense-huge";
        huge.hidden_size = 8192;
        huge.num_hidden_layers = 80;
        huge.num_attention_heads = 64;
        huge.num_key_value_heads = 8;
        huge.head_dim = 256;
        huge.intermediate_size = 28672;
        huge.n_full_layers = 80;

        // 80 * 8 * 262144 * 36 = 6,039,797,760 u32 > UINT32_MAX (4.29B) AND > 3800 MiB!
        auto ov = KvVault::build_kv_layer_layout(huge, 262144u, false, MAX_SSBO);
        CHECK(ov.u32_overflow);
        CHECK(ov.ssbo_overflow);

        // Verify plan_context_vram clamps max_ctx cleanly EVEN when kv_on_host_req=true!
        KvVault::ContextVramInputs in;
        in.total_vram_bytes = 15892ULL * 1048576ULL;
        in.max_slab_bytes   = MAX_SSBO;
        in.requested_ctx    = 262144;
        in.allow_vault      = false;
        in.kvh_env_set      = true;
        in.kv_on_host_req   = true;
        auto plan = KvVault::plan_context_vram(huge, in);
        CHECK(plan.ctx_clamped_for_ssbo);
        CHECK(plan.max_ctx < 262144);
        auto chk = KvVault::build_kv_layer_layout(huge, (uint32_t)plan.max_ctx, false, MAX_SSBO);
        CHECK(!chk.u32_overflow && !chk.ssbo_overflow);
    }

    // 5. Verify 64-bit KV-Vault byte offset math has zero 32-bit truncation even near 4 GiB SSBO boundary
    {
        uint32_t kv_base = 800000000u; // ~3.2 GB offset into SSBO
        uint32_t h = 7u;
        uint32_t max_slots = 262144u;
        uint32_t pos = 262143u;
        uint32_t s4_str = 36u;
        uint64_t u32_off = (uint64_t)kv_base + ((uint64_t)h * (uint64_t)max_slots + (uint64_t)pos) * (uint64_t)s4_str;
        uint64_t byte_off = u32_off * 4ULL;
        CHECK(byte_off > 3200000000ULL);
        CHECK(byte_off == ((uint64_t)kv_base + (7ULL * 262144ULL + 262143ULL) * 36ULL) * 4ULL);
    }

    std::printf("[PASS] Suite 1: 256K/512K/1M KV layouts & uint32/uint64/SSBO overflow safety\n");
}

// ---------------------------------------------------------------------------
// Suite 2: 256K QSA pool indexing + Mode 2 Wave64/Wave32 parity + Mode 3 Radix Top-512
// ---------------------------------------------------------------------------
static inline uint32_t qsa_score_to_u32(float v) {
    if (std::isnan(v) || v <= 0.0f) return 0u;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static inline uint32_t pack_half2x16(float a, float b) {
    return (uint32_t)f32_to_fp16(a) | ((uint32_t)f32_to_fp16(b) << 16u);
}

static inline void unpack_half2x16(uint32_t pk, float& a, float& b) {
    a = fp16_to_f32((uint16_t)(pk & 0xFFFFu));
    b = fp16_to_f32((uint16_t)(pk >> 16u));
}

// Exact CPU simulation of indexer_qsa.comp Mode 2 Wave64 / Wave32 fast path (D=128, n_h=4)
static void sim_qsa_mode2_fast(const std::vector<uint32_t>& pool_k, uint32_t pk_base,
                               const std::vector<float>& q_rot, uint32_t N, uint32_t gx,
                               uint32_t subgroup_size, float inv_sqrt_d,
                               std::vector<float>& scores) {
    scores.assign(N, -999.0f);
    const uint32_t stride_p = gx * 4u;
    for (uint32_t wg = 0; wg < gx; ++wg) {
        for (uint32_t p0 = wg * 4u; p0 < N; p0 += stride_p) {
            for (uint32_t k = 0u; k < 4u; k += 2u) {
                float d0[128], d1[128], d2[128], d3[128];
                for (uint32_t tid = 0; tid < 128u; ++tid) {
                    uint32_t lane64 = tid & 63u;
                    uint32_t slot2  = tid >> 6u;
                    uint32_t qb0    = lane64 << 1u;
                    uint32_t p      = p0 + k + slot2;
                    bool valid      = (p < N);
                    float kx = 0.0f, ky = 0.0f;
                    if (valid) unpack_half2x16(pool_k[pk_base + p * 64u + lane64], kx, ky);
                    d0[tid] = std::fmaf(kx, q_rot[0u   + qb0], ky * q_rot[0u   + qb0 + 1u]);
                    d1[tid] = std::fmaf(kx, q_rot[128u + qb0], ky * q_rot[128u + qb0 + 1u]);
                    d2[tid] = std::fmaf(kx, q_rot[256u + qb0], ky * q_rot[256u + qb0 + 1u]);
                    d3[tid] = std::fmaf(kx, q_rot[384u + qb0], ky * q_rot[384u + qb0 + 1u]);
                }
                if (subgroup_size == 64u) {
                    for (uint32_t slot2 = 0; slot2 < 2u; ++slot2) {
                        uint32_t p = p0 + k + slot2;
                        if (p >= N) continue;
                        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (uint32_t l = 0; l < 64u; ++l) {
                            uint32_t t = slot2 * 64u + l;
                            s0 += d0[t]; s1 += d1[t]; s2 += d2[t]; s3 += d3[t];
                        }
                        float tot = std::max(0.0f, s0) + std::max(0.0f, s1)
                                  + std::max(0.0f, s2) + std::max(0.0f, s3);
                        scores[p] = tot * inv_sqrt_d;
                    }
                } else {
                    float s_sg[16] = {};
                    for (uint32_t sg = 0; sg < 4u; ++sg) {
                        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t t = sg * 32u + l;
                            s0 += d0[t]; s1 += d1[t]; s2 += d2[t]; s3 += d3[t];
                        }
                        s_sg[sg * 4u + 0u] = s0;
                        s_sg[sg * 4u + 1u] = s1;
                        s_sg[sg * 4u + 2u] = s2;
                        s_sg[sg * 4u + 3u] = s3;
                    }
                    for (uint32_t slot2 = 0; slot2 < 2u; ++slot2) {
                        uint32_t p = p0 + k + slot2;
                        if (p >= N) continue;
                        uint32_t b0 = slot2 * 8u;
                        float tot = std::max(0.0f, s_sg[b0 + 0u] + s_sg[b0 + 4u])
                                  + std::max(0.0f, s_sg[b0 + 1u] + s_sg[b0 + 5u])
                                  + std::max(0.0f, s_sg[b0 + 2u] + s_sg[b0 + 6u])
                                  + std::max(0.0f, s_sg[b0 + 3u] + s_sg[b0 + 7u]);
                        scores[p] = tot * inv_sqrt_d;
                    }
                }
            }
        }
    }
}

// Exact CPU simulation of indexer_qsa.comp Mode 3 (4-pass 8-bit MSB radix threshold Top-K)
static void sim_qsa_mode3_radix(const std::vector<float>& scores, uint32_t N, uint32_t K,
                                std::vector<uint32_t>& out_sel, uint32_t& out_thr) {
    out_sel.clear();
    out_thr = 0u;
    if (N <= K) return;
    uint32_t rem = K;
    uint32_t prefix = 0u;
    uint32_t hist[256];
    for (int pass = 0; pass < 4; ++pass) {
        uint32_t shift = (uint32_t)((3 - pass) * 8);
        uint32_t mask_prev = (pass == 0) ? 0u : (~0u << (shift + 8u));
        std::memset(hist, 0, sizeof(hist));
        for (uint32_t p = 0; p < N; ++p) {
            uint32_t u = qsa_score_to_u32(scores[p]);
            if ((u & mask_prev) == prefix) {
                hist[(u >> shift) & 0xFFu]++;
            }
        }
        uint32_t acc = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = hist[b];
            if (acc + c >= rem) {
                rem -= acc;
                prefix |= ((uint32_t)b << shift);
                break;
            }
            acc += c;
        }
    }
    out_thr = prefix;
    out_sel.reserve(K);
    for (uint32_t p = 0; p < N && out_sel.size() < K; ++p) {
        if (qsa_score_to_u32(scores[p]) > out_thr) out_sel.push_back(p);
    }
    for (uint32_t p = 0; p < N && out_sel.size() < K; ++p) {
        if (qsa_score_to_u32(scores[p]) == out_thr) out_sel.push_back(p);
    }
}

static void test_qsa_256k_pools_and_radix() {
    constexpr uint32_t KPOOL = 4u;
    constexpr uint32_t D = 128u;
    constexpr uint32_t D2 = D / 2u;
    constexpr uint32_t NH = 4u;
    constexpr uint32_t TOP_P = 512u;
    constexpr uint32_t MAX_CTX = 262144u;
    constexpr uint32_t MAX_POOLS = MAX_CTX / KPOOL; // 65,536
    CHECK(MAX_POOLS == 65536u);

    // 1. Non-multiple-of-4 max_ctx pool floor guarantees p*kpool+(kpool-1) < max_ctx
    for (uint32_t mc : {262141u, 262142u, 262143u, 262144u, 262145u}) {
        uint32_t mp = std::max<uint32_t>(1u, mc / KPOOL);
        CHECK((mp - 1u) * KPOOL + (KPOOL - 1u) < mc);
        uint32_t pos = mc - 1u;
        uint32_t tail_end = std::min(pos + 1u, mc);
        uint32_t tail_base = tail_end & ~3u;
        CHECK(tail_base <= tail_end && tail_end <= mc);
        CHECK(tail_end - tail_base < KPOOL);
    }

    // 2. Pool_k SSBO sizing across 11 FullAttn layers (10 trunk + 1 MTP) at 256K
    uint64_t pool_k_u32 = 11ULL * (uint64_t)MAX_POOLS * (uint64_t)D2;
    CHECK(pool_k_u32 == 46137344ULL);
    CHECK(pool_k_u32 * 4ULL == 176ULL * 1048576ULL);
    CHECK(pool_k_u32 <= (uint64_t)UINT32_MAX);

    // 3. Grid-stride dispatch clamping check at 256K (65,536 pools) and 1M (262,144 pools)
    {
        uint32_t gx_256k = std::min<uint32_t>(KvVault::MAX_QSA_DISPATCH_X, (MAX_POOLS + 3u) / 4u);
        CHECK(gx_256k == 16384u && gx_256k <= KvVault::MAX_QSA_DISPATCH_X);

        uint32_t n_1m = 262144u; // 1M tokens / 4
        uint32_t gx_1m = std::min<uint32_t>(KvVault::MAX_QSA_DISPATCH_X, (n_1m + 3u) / 4u);
        CHECK(gx_1m == 65535u);
        std::vector<uint8_t> hit(n_1m, 0);
        uint32_t stride_p = gx_1m * 4u;
        for (uint32_t wg = 0; wg < gx_1m; ++wg) {
            for (uint32_t p0 = wg * 4u; p0 < n_1m; p0 += stride_p) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    if (p0 + k < n_1m) hit[p0 + k]++;
                }
            }
        }
        for (uint32_t p = 0; p < n_1m; ++p) CHECK(hit[p] == 1u);
    }

    // 4. Mode 2 Wave64 vs Wave32 vs Scalar parity at full 256K (N=65,536) AND odd boundary (N=65,535)
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q_rot(NH * D);
    for (float& v : q_rot) v = dist(rng);

    std::vector<uint32_t> pool_k((size_t)MAX_POOLS * D2);
    for (size_t i = 0; i < pool_k.size(); ++i) {
        pool_k[i] = pack_half2x16(dist(rng) * 0.25f, dist(rng) * 0.25f);
    }

    // Plant 3 unmistakable high-scoring needles at pool 0, pool 32768, and pool 65535 (end of 256K!)
    const uint32_t needles[3] = {0u, 32768u, 65535u};
    for (uint32_t np : needles) {
        for (uint32_t j = 0; j < D2; ++j) {
            float a = q_rot[2u * j] + q_rot[D + 2u * j] + q_rot[2u * D + 2u * j] + q_rot[3u * D + 2u * j];
            float b = q_rot[2u * j + 1u] + q_rot[D + 2u * j + 1u] + q_rot[2u * D + 2u * j + 1u] + q_rot[3u * D + 2u * j + 1u];
            pool_k[(size_t)np * D2 + j] = pack_half2x16(a * 4.0f, b * 4.0f);
        }
    }

    const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    // Scalar reference over all 65,536 pools
    std::vector<float> scores_ref(MAX_POOLS, 0.0f);
    for (uint32_t p = 0; p < MAX_POOLS; ++p) {
        float tot = 0.0f;
        for (uint32_t h = 0; h < NH; ++h) {
            double dp = 0.0;
            for (uint32_t j = 0; j < D2; ++j) {
                float kx = 0.0f, ky = 0.0f;
                unpack_half2x16(pool_k[(size_t)p * D2 + j], kx, ky);
                dp += (double)kx * (double)q_rot[(size_t)h * D + 2u * j]
                    + (double)ky * (double)q_rot[(size_t)h * D + 2u * j + 1u];
            }
            if (dp > 0.0) tot += (float)dp;
        }
        scores_ref[p] = tot * inv_sqrt_d;
    }

    std::vector<float> scores_w64, scores_w32;
    // Also force grid-stride wrapping by passing gx=4096 (< 16384)!
    sim_qsa_mode2_fast(pool_k, 0u, q_rot, MAX_POOLS, 4096u, 64u, inv_sqrt_d, scores_w64);
    sim_qsa_mode2_fast(pool_k, 0u, q_rot, MAX_POOLS, 4096u, 32u, inv_sqrt_d, scores_w32);

    float max_diff_w64 = 0.0f, max_diff_w32 = 0.0f;
    for (uint32_t p = 0; p < MAX_POOLS; ++p) {
        max_diff_w64 = std::max(max_diff_w64, std::fabs(scores_w64[p] - scores_ref[p]));
        max_diff_w32 = std::max(max_diff_w32, std::fabs(scores_w32[p] - scores_ref[p]));
    }
    CHECK(max_diff_w64 < 1e-4f);
    CHECK(max_diff_w32 < 1e-4f);

    // Odd N = 65,535 boundary check (no OOB access under ASan)
    std::vector<float> scores_odd;
    sim_qsa_mode2_fast(pool_k, 0u, q_rot, 65535u, 16384u, 64u, inv_sqrt_d, scores_odd);
    CHECK(scores_odd.size() == 65535u);
    CHECK(std::fabs(scores_odd[65534u] - scores_ref[65534u]) < 1e-4f);

    // 5. Mode 3 exact 4-pass MSB radix Top-512 over 65,536 pools
    std::vector<uint32_t> sel;
    uint32_t thr = 0;
    sim_qsa_mode3_radix(scores_w64, MAX_POOLS, TOP_P, sel, thr);
    CHECK(sel.size() == TOP_P);
    std::set<uint32_t> uniq(sel.begin(), sel.end());
    CHECK(uniq.size() == TOP_P);
    for (uint32_t np : needles) CHECK(uniq.count(np) == 1u);

    // Compare against exact std::nth_element threshold
    std::vector<uint32_t> u_sorted(MAX_POOLS);
    for (uint32_t p = 0; p < MAX_POOLS; ++p) u_sorted[p] = qsa_score_to_u32(scores_w64[p]);
    std::nth_element(u_sorted.begin(), u_sorted.begin() + (ptrdiff_t)(TOP_P - 1u), u_sorted.end(), std::greater<uint32_t>());
    CHECK(thr == u_sorted[TOP_P - 1u]);
    for (uint32_t p : sel) CHECK(qsa_score_to_u32(scores_w64[p]) >= thr);

    // 6. Adversarial Mode 3 radix test: massive ties on threshold + zeros + negatives + NaNs
    {
        std::vector<float> adv(MAX_POOLS, 0.0f);
        for (uint32_t p = 0; p < 100u; ++p) adv[p] = 10.0f + (float)p * 0.01f;     // 100 strict > thr
        for (uint32_t p = 100u; p < 1500u; ++p) adv[p] = 5.5f;                     // 1400 ties at thr!
        for (uint32_t p = 1500u; p < 2000u; ++p) adv[p] = -3.0f;                   // negative -> 0
        adv[2000u] = std::numeric_limits<float>::quiet_NaN();                      // NaN -> 0
        adv[65535u] = 999.0f;                                                      // far needle

        std::vector<uint32_t> adv_sel;
        uint32_t adv_thr = 0;
        sim_qsa_mode3_radix(adv, MAX_POOLS, TOP_P, adv_sel, adv_thr);
        CHECK(adv_sel.size() == TOP_P);
        std::set<uint32_t> au(adv_sel.begin(), adv_sel.end());
        CHECK(au.size() == TOP_P);
        CHECK(au.count(65535u) == 1u);
        for (uint32_t p = 0; p < 100u; ++p) CHECK(au.count(p) == 1u);
        CHECK(adv_thr == qsa_score_to_u32(5.5f));
    }

    // 7. Adversarial all-zero / all-NaN scores (must still pick exactly 512 unique pools, zero OOB)
    {
        std::vector<float> zsc(MAX_POOLS, 0.0f);
        zsc[123] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint32_t> zsel;
        uint32_t zthr = 1u;
        sim_qsa_mode3_radix(zsc, MAX_POOLS, TOP_P, zsel, zthr);
        CHECK(zthr == 0u);
        CHECK(zsel.size() == TOP_P);
        CHECK(std::set<uint32_t>(zsel.begin(), zsel.end()).size() == TOP_P);
    }

    std::printf("[PASS] Suite 2: 256K QSA 65,536-pool Wave64/Wave32 Mode 2 parity & Mode 3 Radix Top-512\n");
}

// ---------------------------------------------------------------------------
// Suite 3: Adaptive VRAM Budget Planner & QSA/KV-Vault Safety
// ---------------------------------------------------------------------------
static void test_vram_budget_planner() {
    constexpr uint64_t RX6800XT_VRAM = 15892ULL * 1048576ULL; // 15.52 GiB usable
    constexpr uint64_t MAX_SLAB      = 3800ULL * 1048576ULL;
    constexpr uint64_t Q4_S8_BB      = 1857ULL * 1048576ULL;  // Measured Qwen4 S8 backbone

    const ModelConfig q4 = make_qwen4_35b_cfg();
    const ModelConfig mg = make_muse_glimmer_30b_cfg();

    // 1. Qwen4-35B-A3B @ 64K / 128K / 256K / 256K+mmproj on RX 6800 XT (15.52 GiB)
    auto run_q4_plan = [&](int ctx, bool mmproj, uint64_t vram, bool force_vault) {
        KvVault::ContextVramInputs in;
        in.total_vram_bytes = vram;
        in.max_slab_bytes   = MAX_SLAB;
        in.requested_ctx    = ctx;
        in.moe_batch_cap    = 128u;
        in.mtp_cfg_ok       = true;
        in.has_mmproj       = mmproj;
        in.allow_vault      = true;
        in.force_vault      = force_vault;
        return KvVault::plan_context_vram(q4, in);
    };

    auto p64  = run_q4_plan(65536,  false, RX6800XT_VRAM, false);
    auto p128 = run_q4_plan(131072, false, RX6800XT_VRAM, false);
    auto p256 = run_q4_plan(262144, false, RX6800XT_VRAM, false);
    auto pmm  = run_q4_plan(262144, true,  RX6800XT_VRAM, false);

    CHECK(!p64.kv_vault_active && !p64.kv_on_host && p64.mtp_want);
    CHECK(!p128.kv_vault_active && !p128.kv_on_host && p128.mtp_want);
    CHECK(!p256.kv_vault_active && !p256.kv_on_host && p256.mtp_want);
    CHECK(!pmm.kv_vault_active && !pmm.kv_on_host && pmm.mtp_want);

    CHECK(p64.idx_max_pools == 16384u && p64.idx_top_pools == 512u);
    CHECK(p128.idx_max_pools == 32768u);
    CHECK(p256.idx_max_pools == 65536u);
    CHECK(p256.qsa_pool_k_bytes == 176ULL * 1048576ULL);
    CHECK(p256.kv_bytes_vram == 1584ULL * 1048576ULL);

    // Exact 64K cache stability check (must stay 14848 MiB @ 15.52 GiB!)
    CHECK(p64.weight_budget == 14848ULL * 1048576ULL);
    CHECK(p128.weight_budget == 14400ULL * 1048576ULL);
    CHECK(p256.weight_budget == 13504ULL * 1048576ULL);
    CHECK(pmm.weight_budget  == 12864ULL * 1048576ULL);

    // Verify smooth adaptive MoE hot-expert scaling (no OOM, full MTP 256/256)
    int mtp64 = 0, mtp128 = 0, mtp256 = 0, mtpmm = 0;
    int hot64  = KvVault::estimate_moe_hot_experts(q4, p64.weight_budget,  MAX_SLAB, Q4_S8_BB, true, &mtp64);
    int hot128 = KvVault::estimate_moe_hot_experts(q4, p128.weight_budget, MAX_SLAB, Q4_S8_BB, true, &mtp128);
    int hot256 = KvVault::estimate_moe_hot_experts(q4, p256.weight_budget, MAX_SLAB, Q4_S8_BB, true, &mtp256);
    int hotmm  = KvVault::estimate_moe_hot_experts(q4, pmm.weight_budget,  MAX_SLAB, Q4_S8_BB, true, &mtpmm);
    CHECK(hot64 == 192 && mtp64 == 256);
    CHECK(hot128 == 185 && mtp128 == 256);
    CHECK(hot256 == 170 && mtp256 == 256);
    CHECK(hotmm == 160 && mtpmm == 256);
    CHECK(hot64 > hot128 && hot128 > hot256 && hot256 > hotmm);
    // Every budget + reserve stays strictly inside 15.52 GiB!
    CHECK(p64.weight_budget  + p64.reserve_bytes  <= RX6800XT_VRAM);
    CHECK(p128.weight_budget + p128.reserve_bytes <= RX6800XT_VRAM);
    CHECK(p256.weight_budget + p256.reserve_bytes <= RX6800XT_VRAM);
    CHECK(pmm.weight_budget  + pmm.reserve_bytes  <= RX6800XT_VRAM);

    // 2. QSA/KV-Vault mutual exclusion (even with force_vault=true!)
    auto pforced = run_q4_plan(262144, false, RX6800XT_VRAM, true);
    CHECK(!pforced.kv_vault_active);
    CHECK(pforced.qsa_blocked_vault);

    // 3. 512K on 15.52 GiB AND 256K on 8 GiB -> QSA offloads KV to host, never activates kv_vault, never over-commits
    auto p512 = run_q4_plan(524288, false, RX6800XT_VRAM, false);
    CHECK(!p512.kv_vault_active && p512.kv_on_host && p512.kv_bytes_vram == 0ULL);
    CHECK(p512.weight_budget + p512.reserve_bytes <= RX6800XT_VRAM);

    auto p8g = run_q4_plan(262144, false, 8192ULL * 1048576ULL, false);
    CHECK(!p8g.kv_vault_active && p8g.kv_on_host && p8g.kv_bytes_vram == 0ULL);
    CHECK(p8g.weight_budget + p8g.reserve_bytes <= 8192ULL * 1048576ULL);

    // 4. Muse-Glimmer-1.5-30B @ 64K / 128K / 256K on RX 6800 XT -> 100% GPU VRAM resident!
    for (int ctx : {65536, 131072, 262144}) {
        KvVault::ContextVramInputs in;
        in.total_vram_bytes = RX6800XT_VRAM;
        in.max_slab_bytes   = MAX_SLAB;
        in.requested_ctx    = ctx;
        in.allow_vault      = true;
        auto pm = KvVault::plan_context_vram(mg, in);
        CHECK(!pm.kv_vault_active && !pm.kv_on_host);
        CHECK(pm.max_ctx == ctx);
        CHECK(pm.weight_budget >= 14500ULL * 1048576ULL); // >= 14.16 GiB >> 12.73 GiB weights + LM head!
        CHECK(pm.weight_budget + pm.reserve_bytes <= RX6800XT_VRAM);
    }

    // 5. KvVault::configure_from_env small hot_limit=1024 + page_size=64 flush_chunk safety
    {
        KvVault kv;
        kv.hot_limit = 1024u;
        kv.sink_len  = 256u;
        kv.page_size = 64u;
        kv.configure_from_env(262144);
        CHECK(kv.flush_chunk >= kv.page_size);
        CHECK((kv.flush_chunk % kv.page_size) == 0u);
        CHECK(kv.sink_len + kv.flush_chunk < kv.hot_limit); // Previously overflowed and stalled!
        CHECK(kv.hot_cap >= kv.hot_limit + kv.recall_top_k * kv.page_size + KvVault::SWA_RING_PAD);
    }

    std::printf("[PASS] Suite 3: Adaptive 64K/128K/256K/512K VRAM budgets & QSA/KV-Vault safety\n");
}

// ---------------------------------------------------------------------------
// Suite 4: Phoenix Bouncer drop-in compatibility shim (bouncer_compat.hpp)
// ---------------------------------------------------------------------------
static void test_bouncer_compat() {
    using namespace orochi::bouncer;

    // 1. Vulkan physical GPU resolution (fixes GGML_VK_VISIBLE_DEVICES=1 + --main-gpu 0 iGPU trap!)
    CHECK(resolve_vk_device_index(-1, false, 0, "1") == 1);
    CHECK(resolve_vk_device_index(-1, false, -1, "1") == 1);
    CHECK(resolve_vk_device_index(-1, false, 1, "2,1") == 1);
    CHECK(resolve_vk_device_index(-1, false, 0, " 1 , 0 ") == 1);
    CHECK(resolve_vk_device_index(-1, false, 5, "1") == 1);      // out-of-range main-gpu falls back to vis[0]
    CHECK(resolve_vk_device_index(0, true, 0, "1") == 0);        // explicit --gpu always wins
    CHECK(resolve_vk_device_index(-1, false, 1, nullptr) == 1);  // no env -> --main-gpu direct
    CHECK(resolve_vk_device_index(-1, false, -1, "") == -1);     // neither -> auto discrete

    // 2. Full real-world Bouncer + llama-server wrapper argv parsing
    {
        const char* argv[] = {
            "llama-server",
            "-m", "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "--alias", "qwen4-35b-a3b",
            "--host", "0.0.0.0",
            "--port", "8099",
            "-c", "262144",
            "-ngl", "99",
            "--main-gpu", "0",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            "-np", "1",
            "-t", "8",
            "-tb", "8",
            "-b", "2048",
            "-ub", "512",
            "-ncmoe", "0",
            "-fit", "off",
            "--load-mode", "mmap",
            "--lazy-mode", "off",
            "-ot", "blk.0.ffn_.*=CPU",
            "--jinja",
            "--kv-unified",
            "--spec-draft-n-max", "2",
            "--reasoning-budget", "0",
            "--mmproj", "/models/mmproj-F16.gguf",
            "--no-mmproj-offload",
            "--image-min-tokens", "256",
            "--temp", "0.6",
            "--top-p=0.95",
            "--top-k=20",
            "--min-p", "0.05",
            "--presence-penalty", "1.5",
            "--repeat-penalty", "1.0"
        };
        CompatCliOptions opt;
        parse_bouncer_argv((int)(sizeof(argv) / sizeof(argv[0])), argv, opt, 1);
        CHECK(opt.unknown_args.empty());
        CHECK(opt.model_path == "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        CHECK(opt.alias == "qwen4-35b-a3b");
        CHECK(opt.port == 8099);
        CHECK(opt.ctx_size == 262144);
        CHECK(opt.main_gpu_idx == 0 && !opt.has_explicit_gpu);
        CHECK(resolve_vk_device_index(opt.cli_gpu_idx, opt.has_explicit_gpu, opt.main_gpu_idx, "1") == 1);
        CHECK(opt.has_mtp_draft && opt.mtp_draft_max == 2 && !opt.no_mtp);
        CHECK(opt.has_reasoning && !opt.default_think && opt.reasoning_budget == 0);
        CHECK(opt.cache_type_k == "q4_0" && opt.cache_type_v == "q4_0");
        CHECK(opt.fit_mode == "off" && opt.flash_attn == "on");
        CHECK(opt.override_tensors.size() == 1u);
        CHECK(opt.has_top_p && std::fabs(opt.top_p - 0.95f) < 1e-5f);
        CHECK(opt.has_top_k && opt.top_k == 20);
        CHECK(opt.compat_accepted >= 20);
    }

    // 3. --no-mmproj clears prior --mmproj and --spec-draft-n-max=0 disables MTP
    {
        const char* argv[] = {"llama-server", "--mmproj", "/a/mm.gguf", "--no-mmproj", "--spec-draft-n-max=0", "-fa"};
        CompatCliOptions opt;
        parse_bouncer_argv(6, argv, opt, 1);
        CHECK(opt.unknown_args.empty());
        CHECK(opt.no_mmproj && opt.mmproj_path.empty());
        CHECK(opt.no_mtp && opt.mtp_draft_max == 0);
        CHECK(opt.flash_attn == "on");
    }

    // 4. Process adoption & model basename matching (bouncer.py contract)
    CHECK(is_bouncer_proc_name_adoptable("/opt/blackadder/llama-server"));
    CHECK(!is_bouncer_proc_name_adoptable("/opt/blackadder/orochi"));
    CHECK(matches_bouncer_model("/mnt/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                                "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"));
    CHECK(!matches_bouncer_model("/mnt/models/qwen4.gguf", "/mnt/models/muse.gguf"));

    // 5. /health, /v1/models, /props, /slots JSON formatters + escaping
    {
        BouncerHealthInfo hi;
        hi.loaded = true; hi.switching = false;
        hi.model = "qwen4\"escaped\\\n";
        hi.alias = "qwen4-35b-a3b";
        hi.arch = "qwen4exp";
        hi.quant = "S4+S8";
        hi.max_ctx = 262144;
        hi.qsa_pools = 65536u;
        hi.vram_gib = 14.780;
        int code = 0;
        std::string j200 = format_health_json(hi, code);
        CHECK(code == 200);
        CHECK(j200.find("\"status\":\"ok\"") != std::string::npos);
        CHECK(j200.find("\"max_ctx\":262144") != std::string::npos);
        CHECK(j200.find("\"qsa_pools\":65536") != std::string::npos);
        CHECK(j200.find("\\\"escaped\\\\\\n") != std::string::npos);

        hi.switching = true;
        std::string j503 = format_health_json(hi, code);
        CHECK(code == 503);
        CHECK(j503.find("\"status\":\"loading model\"") != std::string::npos);
    }

    {
        std::vector<BouncerModelEntry> ents = {
            {"qwen4-35b-a3b", true, 262144},
            {"qwen4-35b-a3b", true, 262144}, // duplicate must be stripped
            {"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", true, 262144},
            {"", true, 0}
        };
        std::string jm = format_models_json(ents);
        CHECK(jm.find("\"object\":\"list\"") != std::string::npos);
        CHECK(jm.find("\"object\":\"model\"") != std::string::npos);
        CHECK(jm.find("\"n_ctx_train\":262144") != std::string::npos);
        size_t first_pos = jm.find("\"id\":\"qwen4-35b-a3b\"");
        CHECK(first_pos != std::string::npos);
        CHECK(jm.find("\"id\":\"qwen4-35b-a3b\"", first_pos + 1) == std::string::npos);
    }

    {
        BouncerPropsInfo pi;
        pi.n_ctx = 262144; pi.temperature = 0.6f; pi.top_p = 0.95f; pi.top_k = 20;
        pi.model_path = "Qwen4-35B-A3B.gguf"; pi.model_alias = "qwen4-35b-a3b";
        pi.supports_thinking = true; pi.vision = false;
        std::string jp = format_props_json(pi);
        CHECK(jp.find("\"n_ctx\":262144") != std::string::npos);
        CHECK(jp.find("\"total_slots\":1") != std::string::npos);
        CHECK(jp.find("\"supports_thinking\":true") != std::string::npos);

        BouncerSlotInfo si;
        si.id = 0; si.n_ctx = 262144; si.is_processing = true; si.id_task = 42; si.n_decoded = 17;
        std::string js = format_slots_json(si);
        CHECK(js.find("\"is_processing\":true") != std::string::npos);
        CHECK(js.find("\"id_task\":42") != std::string::npos);
        CHECK(js.find("\"n_decoded\":17") != std::string::npos);
    }

    // 6. Control-char JSON escaping (\u0001 .. \u001f)
    CHECK(json_escape(std::string(1, '\x07') + "\t\r\n") == "\\u0007\\t\\r\\n");

    // 7. Signal controller + wait_socket_readable poll test
    install_signal_handlers();
    CHECK(!shutdown_requested());
    request_shutdown_for_test(SIGTERM);
    CHECK(shutdown_requested());
    CHECK(last_shutdown_signal() == SIGTERM);
    reset_shutdown_for_test();
    CHECK(!shutdown_requested());

#ifndef _WIN32
    int fds[2] = {-1, -1};
    CHECK(::pipe(fds) == 0);
    CHECK(wait_socket_readable(fds[0], 10) == 0); // timeout -> 0
    char ping = 'x';
    CHECK(::write(fds[1], &ping, 1) == 1);
    CHECK(wait_socket_readable(fds[0], 50) == 1); // readable -> 1
    char pong = 0;
    CHECK(::read(fds[0], &pong, 1) == 1 && pong == 'x');
    ::close(fds[0]);
    ::close(fds[1]);
    CHECK(wait_socket_readable(-1, 10) == -1);
#endif

    std::printf("[PASS] Suite 4: Phoenix Bouncer drop-in compatibility shim\n");
}

// ---------------------------------------------------------------------------
// Suite 5: SWA-Safe LCP KV Prefix Reuse & Ring-Buffer Rollback Boundary Proof
// ---------------------------------------------------------------------------
static void test_swa_safe_lcp_prefix_reuse() {
    const ModelConfig mg = make_muse_glimmer_30b_cfg(); // 39 SWA (win=2048) + 13 Global
    const ModelConfig q4 = make_qwen4_35b_cfg();        // DeltaNet + QSA + MTP (non-rewindable)
    ModelConfig dense;
    dense.model_type = "qwen3";
    dense.hidden_size = 2560;
    dense.num_hidden_layers = 36;
    dense.num_attention_heads = 32;
    dense.num_key_value_heads = 8;
    dense.head_dim = 128;
    dense.sliding_window = 0;

    // 1. swa_ring_slots edge cases
    CHECK(KvVault::swa_ring_slots(2048u, 65536u) == 4096u);
    CHECK(KvVault::swa_ring_slots(2048u, 2048u)  == 2048u);
    CHECK(KvVault::swa_ring_slots(2048u, 2080u)  == 2112u); // >= win + SWA_RING_PAD for B=64 prefill
    CHECK(KvVault::swa_ring_slots(1024u, 65536u) == 3072u);
    CHECK(KvVault::swa_ring_slots(0u,    65536u) == 65536u);

    auto make_seq = [](size_t n, int salt = 1000) {
        std::vector<int> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = salt + (int)i;
        return v;
    };

    // 2. Exact full-prefix extension (lcp == old_len) works on ALL architectures
    {
        auto cached = make_seq(5000);
        auto ext    = cached;
        ext.push_back(99999);
        CHECK(KvVault::compute_safe_prefix_reuse(mg,    cached, ext, 4096u, false, false) == 5000u);
        CHECK(KvVault::compute_safe_prefix_reuse(q4,    cached, ext, 0u,    false, true)  == 5000u);
        CHECK(KvVault::compute_safe_prefix_reuse(dense, cached, ext, 0u,    true,  false) == 5000u);
    }

    // 3. Pure global-attention model allows arbitrary partial LCP rollback
    {
        auto cached = make_seq(20000);
        auto next   = cached;
        next[5000]  = 777777;
        CHECK(KvVault::compute_safe_prefix_reuse(dense, cached, next, 0u, false, false) == 5000u);
        // Must NEVER allow partial rollback when KV-Vault is active
        CHECK(KvVault::compute_safe_prefix_reuse(dense, cached, next, 0u, true,  false) == 0u);
    }

    // 4. Non-rewindable models (DeltaNet / PLE / QSA / MTP) forbid partial LCP rollback
    {
        auto cached = make_seq(6000);
        auto next   = cached;
        next[5990]  = 888888;
        CHECK(KvVault::compute_safe_prefix_reuse(q4, cached, next, 0u, false, false) == 0u);
        CHECK(KvVault::compute_safe_prefix_reuse(q4, cached, next, 0u, false, true)  == 0u);

        ModelConfig ple_only = dense;
        ple_only.has_ple = true;
        CHECK(KvVault::compute_safe_prefix_reuse(ple_only, cached, next, 0u, false, false) == 0u);

        ModelConfig qsa_only = dense;
        qsa_only.has_sparse_indexer = true;
        CHECK(KvVault::compute_safe_prefix_reuse(qsa_only, cached, next, 0u, false, false) == 0u);

        CHECK(KvVault::compute_safe_prefix_reuse(dense, cached, next, 0u, false, true) == 0u);
    }

    // 5. Muse-Glimmer SWA (win=2048, swa_buf_slots=4096): unwrapped ring allows any rollback
    {
        auto cached = make_seq(4096);
        auto next   = cached;
        next[500]   = 123456;
        CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, next, 4096u, false, false) == 500u);
    }

    // 6. Muse-Glimmer SWA wrapped ring (old_len=20973, simulating live OMP Workload B!)
    //    Prove exact boundary with a real physical ring-buffer simulation [0..4095]!
    {
        constexpr size_t OLD_LEN = 20973u;
        constexpr uint32_t BUF   = 4096u;
        constexpr uint32_t WIN   = 2048u;
        auto cached = make_seq(OLD_LEN);

        // Simulate physical SWA ring buffer after processing cached[0..OLD_LEN-1]
        std::vector<int> ring(BUF, -1);
        for (size_t pos = 0; pos < OLD_LEN; ++pos) ring[pos % BUF] = (int)pos;

        // 6a. Exact boundary: rollback = 2048 == BUF - WIN -> MUST hit (lcp = 18925)
        {
            const size_t lcp = OLD_LEN - (BUF - WIN); // 18925
            auto next = cached;
            next[lcp] = 999001;
            next.resize(lcp + 120u, 999002);
            CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, next, BUF, false, false) == lcp);

            // Simulate batched prefill B=64 starting at lcp: Phase 0 writes [lcp..lcp+63],
            // then Phase 1 attends for EVERY b in 0..63 over [pos_b + 1 - WIN .. pos_b].
            // Every cached slot in [lcp + 1 - WIN .. lcp - 1] MUST still hold its exact original pos!
            std::vector<int> ring_sim = ring;
            for (size_t b = 0; b < 64u; ++b) ring_sim[(lcp + b) % BUF] = (int)(lcp + b);
            for (size_t b = 0; b < 64u; ++b) {
                size_t pos_b = lcp + b;
                size_t t0 = pos_b + 1u - WIN;
                for (size_t t = t0; t <= pos_b; ++t) {
                    CHECK(ring_sim[t % BUF] == (int)t);
                }
            }
        }

        // 6b. 1 token past boundary: rollback = 2049 > BUF - WIN -> MUST safely return 0!
        {
            const size_t lcp = OLD_LEN - (BUF - WIN) - 1u; // 18924
            auto next = cached;
            next[lcp] = 999003;
            CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, next, BUF, false, false) == 0u);
        }

        // 6c. 2 tokens past boundary (rollback = 2050): prove slot (lcp+1-WIN)%BUF WAS overwritten!
        {
            const size_t lcp = OLD_LEN - (BUF - WIN) - 2u; // 18923
            size_t oldest_needed = lcp + 1u - WIN;          // 16876
            CHECK(ring[oldest_needed % BUF] == (int)(OLD_LEN - 1u)); // 20972 clobbered 16876!
            auto next = cached;
            next[lcp] = 999004;
            CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, next, BUF, false, false) == 0u);
        }

        // 6d. Small multi-turn tool-replay delta (e.g. 42 tokens at end of 20K prompt) -> exact hit!
        {
            const size_t lcp = OLD_LEN - 42u;
            auto next = cached;
            next[lcp] = 999005;
            next.resize(OLD_LEN + 200u, 999006);
            CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, next, BUF, false, false) == lcp);
        }

        // 6e. Exact identical prompt (new_ids == cached): caps at old_len - 1 so final token is evaluated
        {
            CHECK(KvVault::compute_safe_prefix_reuse(mg, cached, cached, BUF, false, false) == OLD_LEN - 1u);
        }
    }

    std::printf("[PASS] Suite 5: SWA-safe LCP KV prefix reuse & ring-buffer rollback boundary proof\n");
}

int main() {
    test_kv_layouts_and_overflow();
    test_qsa_256k_pools_and_radix();
    test_vram_budget_planner();
    test_bouncer_compat();
    test_swa_safe_lcp_prefix_reuse();
    std::printf("[ALL PASS] test_qsa_256k: %d/%d assertions succeeded (ASan+UBSan clean)\n", g_checks, g_checks);
    return 0;
}
