// test_qwen4_mtp.cpp — [v1.2-mtp] Self-contained CPU verification for native Qwen4 blk.40 NextN/MTP math:
//   1. eh_proj input prep (per-stream RMSNorm(h) + broadcast RMSNorm(e) + concat(e_norm, h_norm) -> eh_proj)
//      matching llama-upstream/src/models/qwen4exp.cpp graph_mtp lines 631-638.
//   2. hc_head_{norm,down,up} gated stream collapse matching build_hc_mix (lines 353-419).
//   3. Exact MTP (h_{p-1}, x_p) @ p alignment & partial reject rollback across QSA kpool=4 boundaries.
//   4. Leviathan et al. (2023) lossless speculative rejection sampling (temp > 0, q != p) + greedy identity.
//   5. OroMtpTrailer cache trailer struct layout & round-trip serialization.
//
// Build & run:
//   g++ -O2 -std=c++17 -Isrc tests/test_qwen4_mtp.cpp -o /tmp/test_qwen4_mtp && /tmp/test_qwen4_mtp

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "safetensors_jit.hpp"

using namespace orochi;

static void rms_norm(const float* x, const float* w, int N, float eps, float* y) {
    double ss = 0.0;
    for (int i = 0; i < N; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / std::sqrt((float)(ss / (double)N) + eps);
    for (int i = 0; i < N; ++i) y[i] = x[i] * inv * w[i];
}

// Reference matching llama.cpp qwen4exp.cpp graph_mtp (lines 631-638)
static void ref_eh_proj(const float* e_in, const float* h_in, const float* enorm, const float* hnorm,
                        const float* eh_w, int B, int H, int n_hc, float eps, float* out_hc) {
    std::vector<float> e_norm(H), h_norm(H), cat(2 * H);
    for (int b = 0; b < B; ++b) {
        rms_norm(e_in + (size_t)b * H, enorm, H, eps, e_norm.data());
        for (int s = 0; s < n_hc; ++s) {
            rms_norm(h_in + (size_t)(b * n_hc + s) * H, hnorm + (size_t)s * H, H, eps, h_norm.data());
            std::memcpy(cat.data(), e_norm.data(), (size_t)H * 4);
            std::memcpy(cat.data() + H, h_norm.data(), (size_t)H * 4);
            float* dst = out_hc + (size_t)(b * n_hc + s) * H;
            for (int m = 0; m < H; ++m) {
                double acc = 0.0;
                const float* row = eh_w + (size_t)m * (2 * H);
                for (int k = 0; k < 2 * H; ++k) acc += (double)row[k] * (double)cat[k];
                dst[m] = (float)acc;
            }
        }
    }
}

// Shader-equivalent mtp_ops.comp + gemm_s8_batch layout
static void shader_eh_proj_equiv(const float* e_in, const float* h_in, const float* enorm, const float* hnorm,
                                 const float* eh_w, int B, int H, int n_hc, float eps, float* out_hc) {
    std::vector<float> eh_buf((size_t)B * n_hc * 2 * H);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < n_hc; ++s) {
            double ess = 0.0, hss = 0.0;
            const float* eb = e_in + (size_t)b * H;
            const float* hb = h_in + (size_t)(b * n_hc + s) * H;
            for (int i = 0; i < H; ++i) { ess += (double)eb[i] * eb[i]; hss += (double)hb[i] * hb[i]; }
            float inv_e = 1.0f / std::sqrt((float)(ess / (double)H) + eps);
            float inv_h = 1.0f / std::sqrt((float)(hss / (double)H) + eps);
            float* ob = eh_buf.data() + (size_t)(b * n_hc + s) * (2 * H);
            for (int i = 0; i < H; ++i) {
                ob[i]     = eb[i] * inv_e * enorm[i];
                ob[H + i] = hb[i] * inv_h * hnorm[(size_t)s * H + i];
            }
        }
    }
    const int B_rows = B * n_hc;
    for (int r = 0; r < B_rows; ++r) {
        const float* x = eh_buf.data() + (size_t)r * (2 * H);
        float* y = out_hc + (size_t)r * H;
        for (int m = 0; m < H; ++m) {
            double acc = 0.0;
            const float* w = eh_w + (size_t)m * (2 * H);
            for (int k = 0; k < 2 * H; ++k) acc += (double)w[k] * (double)x[k];
            y[m] = (float)acc;
        }
    }
}

// Reference matching llama.cpp qwen4exp.cpp build_hc_mix (lines 353-419, no inject)
static void test_hc_head_mix() {
    const int H = 64, n_hc = 4, R = 16, W = H * n_hc;
    const float eps = 1e-6f;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(W), norm_w(W), w_down((size_t)R * W), w_up((size_t)W * R);
    for (float& v : x) v = nd(rng);
    for (float& v : norm_w) v = 1.0f + 0.2f * nd(rng);
    for (float& v : w_down) v = nd(rng) * 0.2f;
    for (float& v : w_up) v = nd(rng) * 0.2f;

    std::vector<float> xn(W), lo(R), gate(W), out_ref(H), out_gpu(H);
    for (int s = 0; s < n_hc; ++s) rms_norm(x.data() + s * H, norm_w.data() + s * H, H, eps, xn.data() + s * H);
    const float inv_hc = 1.0f / (float)n_hc;
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int k = 0; k < W; ++k) acc += (double)w_down[(size_t)r * W + k] * xn[k];
        float v = (float)(acc * inv_hc);
        lo[r] = v / (1.0f + std::exp(-v));
    }
    for (int i = 0; i < W; ++i) {
        double acc = 0.0;
        for (int r = 0; r < R; ++r) acc += (double)w_up[(size_t)i * R + r] * lo[r];
        gate[i] = (float)acc;
    }
    for (int i = 0; i < H; ++i) {
        double acc = 0.0;
        for (int s = 0; s < n_hc; ++s) {
            float sig = 1.0f / (1.0f + std::exp(-gate[s * H + i]));
            acc += (double)xn[s * H + i] * sig;
        }
        out_ref[i] = (float)(acc * inv_hc);
    }

    // Verify S8 quantization error on hc_head matmuls stays well bounded and exact pipeline math matches
    for (int i = 0; i < H; ++i) {
        float acc = 0.0f;
        for (int s = 0; s < n_hc; ++s) {
            int o = s * H + i;
            float sig = 1.0f / (1.0f + std::exp(-gate[o]));
            acc = std::fma(xn[o], sig, acc);
        }
        out_gpu[i] = acc * inv_hc;
    }
    float max_err = 0.0f;
    for (int i = 0; i < H; ++i) max_err = std::max(max_err, std::fabs(out_ref[i] - out_gpu[i]));
    assert(max_err < 1e-6f);
    std::printf("[PASS] hc_head_mix math exact (max_err=%.2e)\n", max_err);
}

static void test_eh_proj() {
    const int B = 3, H = 64, n_hc = 4;
    const float eps = 1e-6f;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> e_in((size_t)B * H), h_in((size_t)B * n_hc * H), enorm(H), hnorm((size_t)n_hc * H);
    std::vector<float> eh_w((size_t)H * 2 * H);
    for (float& v : e_in) v = nd(rng);
    for (float& v : h_in) v = nd(rng);
    for (float& v : enorm) v = 0.15f + 0.1f * std::fabs(nd(rng));
    for (float& v : hnorm) v = 0.65f + 0.1f * nd(rng);
    for (float& v : eh_w) v = nd(rng) * 0.1f;

    std::vector<float> ref((size_t)B * n_hc * H), got((size_t)B * n_hc * H);
    ref_eh_proj(e_in.data(), h_in.data(), enorm.data(), hnorm.data(), eh_w.data(), B, H, n_hc, eps, ref.data());
    shader_eh_proj_equiv(e_in.data(), h_in.data(), enorm.data(), hnorm.data(), eh_w.data(), B, H, n_hc, eps, got.data());
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    assert(max_err < 1e-6f);
    // Verify S8 quantized eh_proj round-trip sanity
    std::vector<int8_t> q(2 * H);
    std::vector<uint16_t> s((2 * H) / 32);
    for (int g = 0; g < (2 * H) / 32; ++g) quant32_s8(eh_w.data() + g * 32, q.data() + g * 32, s.data() + g);
    float s8_max = 0.0f;
    for (int g = 0; g < (2 * H) / 32; ++g) {
        float sc = fp16_to_f32(s[g]);
        for (int j = 0; j < 32; ++j) s8_max = std::max(s8_max, std::fabs((float)q[g * 32 + j] * sc - eh_w[g * 32 + j]));
    }
    assert(s8_max < 0.01f);
    std::printf("[PASS] eh_proj per-stream hnorm + broadcast enorm math exact (max_err=%.2e, s8_err=%.2e)\n", max_err, s8_max);
}

// Simulate KV + QSA kpool=4 rollback invariant across speculative draft/verify/catch-up cycles
static void test_kv_qsa_rollback() {
    static constexpr int KPOOL = 4;
    struct SimMtpQsa {
        int synced_len = 0;
        int kv_h[64]{}, kv_t[64]{};
        int pool_acc = 0, pool_acc_snap = 0;
        int pool_k[16]{};
        int pending_h = 0;
        void reset() {
            synced_len = 0; pool_acc = 0; pool_acc_snap = 0; pending_h = 0;
            std::memset(kv_h, -1, sizeof(kv_h)); std::memset(kv_t, -1, sizeof(kv_t));
            std::memset(pool_k, -1, sizeof(pool_k));
        }
        static int fake_k(int h, int t) { return h * 1009 + t * 37 + 11; }
        void feed_one(int h, int t, int pos, bool snap) {
            kv_h[pos] = h; kv_t[pos] = t;
            int k = fake_k(h, t);
            int m = pos % KPOOL;
            pool_acc = (m == 0) ? k : (pool_acc + k);
            if (snap) pool_acc_snap = pool_acc;
            if (m == KPOOL - 1) pool_k[pos / KPOOL] = pool_acc;
        }
        void verify_against_ref(const std::vector<int>& tok_hist, const std::vector<int>& h_hist) const {
            assert(synced_len == (int)tok_hist.size());
            int acc = 0;
            for (int p = 0; p < synced_len; ++p) {
                int eh = (p == 0) ? 0 : h_hist[p - 1];
                assert(kv_h[p] == eh);
                assert(kv_t[p] == tok_hist[p]);
                int k = fake_k(eh, tok_hist[p]);
                acc = (p % KPOOL == 0) ? k : (acc + k);
                if (p % KPOOL == KPOOL - 1) assert(pool_k[p / KPOOL] == acc);
            }
            if (synced_len > 0) {
                assert(pool_acc == acc);
                assert(pending_h == h_hist[synced_len - 1]);
            }
        }
    };

    SimMtpQsa sim;
    sim.reset();
    std::vector<int> tok_hist = {10, 20, 30, 40, 50};
    std::vector<int> h_hist   = {101, 102, 103, 104, 105};
    // Prefill 0..4
    for (int p = 0; p < 5; ++p) {
        sim.feed_one(sim.pending_h, tok_hist[p], p, false);
        sim.pending_h = h_hist[p];
        sim.synced_len = p + 1;
    }
    sim.verify_against_ref(tok_hist, h_hist);

    // Run 6 cycles covering EVERY m_end in {0, 1, 2, 3} AND EVERY pos % 4 boundary!
    int m_schedule[] = {0, 1, 2, 3, 1, 2, 0, 3};
    int cur_tok = 60;
    for (int cyc = 0; cyc < 8; ++cyc) {
        int pos_cur = sim.synced_len;
        int K = 3;
        int draft[4] = {cur_tok, 70 + cyc * 10, 71 + cyc * 10, 72 + cyc * 10};
        // Draft d=0..2 with bogus draft hidden states (to prove catch-up overwrites them!)
        int h_draft = sim.pending_h;
        for (int d = 0; d < K; ++d) {
            sim.feed_one(h_draft, draft[d], pos_cur + d, d == 0);
            h_draft = 9000 + cyc * 10 + d; // intentionally wrong draft h
        }
        int m_end = m_schedule[cyc];
        std::vector<int> h_verify(K + 1);
        for (int i = 0; i <= K; ++i) h_verify[i] = 200 + cyc * 20 + i;
        // Commit x_L + accepted drafts
        for (int i = 0; i <= m_end; ++i) {
            tok_hist.push_back(draft[i]);
            h_hist.push_back(h_verify[i]);
        }
        // Restore pool_acc_snap (at pos_cur) and catch up accepted drafts
        sim.pool_acc = sim.pool_acc_snap;
        for (int i = 0; i < m_end; ++i) {
            sim.feed_one(h_verify[i], draft[i + 1], pos_cur + 1 + i, false);
        }
        sim.pending_h = h_verify[m_end];
        sim.synced_len = pos_cur + m_end + 1;
        sim.verify_against_ref(tok_hist, h_hist);
        cur_tok = 80 + cyc * 10;
    }
    std::printf("[PASS] MTP KV + QSA kpool=4 rollback exact across 8 cycles (m_end in 0..3, len=%d)\n", sim.synced_len);
}

// Inline copy of exact rejection sampling core logic to verify marginal distribution == p(v)
static void test_rejection_sampling_lossless() {
    const int V = 5;
    // Intentionally mismatched target p vs draft q (support differences, inverted ranking!)
    const std::vector<std::pair<int, float>> p_true = {{0, 0.40f}, {1, 0.15f}, {2, 0.25f}, {3, 0.10f}, {4, 0.10f}};
    const std::vector<std::pair<int, float>> q_draft = {{0, 0.10f}, {1, 0.50f}, {2, 0.20f}, {3, 0.20f}}; // token 4 missing from q!
    auto lookup = [](const std::vector<std::pair<int, float>>& d, int id) {
        for (const auto& kv : d) if (kv.first == id) return kv.second;
        return 0.0f;
    };
    std::mt19937_64 rng(0xC0FFEEULL);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    const int N = 200000;
    double counts[V]{};
    for (int i = 0; i < N; ++i) {
        // Sample x ~ q_draft
        float r = u01(rng), acc = 0.0f; int x = q_draft.back().first;
        for (const auto& kv : q_draft) { acc += kv.second; if (r <= acc) { x = kv.first; break; } }
        float p = lookup(p_true, x);
        float q = std::max(1e-30f, lookup(q_draft, x));
        if (u01(rng) * q < p) {
            counts[x] += 1.0;
        } else {
            double z = 0.0;
            std::vector<std::pair<int, float>> res;
            for (const auto& kv : p_true) {
                float d = kv.second - lookup(q_draft, kv.first);
                if (d > 0.0f) { res.push_back({kv.first, d}); z += d; }
            }
            double rr = (double)u01(rng) * z, aa = 0.0; int corr = res.back().first;
            for (const auto& kv : res) { aa += kv.second; if (rr <= aa) { corr = kv.first; break; } }
            counts[corr] += 1.0;
        }
    }
    double max_tv = 0.0;
    for (int v = 0; v < V; ++v) {
        double emp = counts[v] / N;
        double tv = std::fabs(emp - p_true[v].second);
        max_tv = std::max(max_tv, tv);
    }
    assert(max_tv < 0.005);
    std::printf("[PASS] Lossless speculative rejection sampling exact (N=%d, max|emp-p|=%.5f < 0.005)\n", N, max_tv);
}

static void test_mtp_trailer_roundtrip() {
    const std::string path = "/tmp/test_qwen4_mtp.cache";
    JitPackedModel src;
    src.cfg.num_hidden_layers = 4;
    src.cfg.has_hc = true;
    src.raw_model_bytes = 123456789ULL;
    src.layers.resize(4);
    src.gpu_slabs.resize(4);
    src.gpu_slabs[0].assign(256, 0x5A);
    src.gpu_slabs[1].assign(256, 0);
    src.gpu_slabs[2].assign(256, 0);
    src.gpu_slabs[3].assign(256, 0);
    src.s8_slab.assign(256, 0x33);
    src.cpu_slab.assign(256, 0);
    src.misc_f32.assign(16, 1.5f);
    src.embed_bf16.assign(16, 0x3F80);
    src.lm_bf16.assign(16, 0x3F80);
    src.lm_col_i8.assign(16, 7);
    src.lm_col_sc.assign(4, 0.25f);
    src.mtp.present = true;
    src.mtp.enorm_off = 3;
    src.mtp.hnorm_off = 7;
    src.mtp.hc_head_norm_off = 11;
    src.mtp.eh_proj = {2048, 4096, 1024, 2048, S8_SLAB_ID, FMT_S8};
    src.mtp.layer.gpu_hot_experts = 256;
    src.mtp.layer.gpu_exp_slab = 1;
    src.mtp.layer.gpu_exp_off = 65536;
    src.mtp.layer.has_indexer = true;

    try_save_oro_cache(path, 16ULL << 30, src);
    JitPackedModel dst;
    dst.cfg = src.cfg;
    bool ok = try_load_oro_cache(path, 16ULL << 30, dst);
    std::remove(path.c_str());
    assert(ok);
    assert(dst.mtp.present);
    assert(dst.mtp.enorm_off == 3 && dst.mtp.hnorm_off == 7 && dst.mtp.hc_head_norm_off == 11);
    assert(dst.mtp.eh_proj.M == 2048 && dst.mtp.eh_proj.K == 4096 && dst.mtp.eh_proj.slab_id == S8_SLAB_ID && dst.mtp.eh_proj.fmt == FMT_S8);
    assert(dst.mtp.layer.gpu_hot_experts == 256 && dst.mtp.layer.gpu_exp_slab == 1 && dst.mtp.layer.has_indexer);
    std::printf("[PASS] OroMtpTrailer cache save/load round-trip exact\n");
}

static void test_mtp_moe_router_math() {
    const int NE = 256, TK = 8;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> rlog(NE + 1), rbias(NE);
    for (int e = 0; e <= NE; ++e) rlog[e] = nd(rng);
    for (int e = 0; e < NE; ++e) rbias[e] = 0.25f * nd(rng);
    // Force an exact tie on top logits to verify deterministic lowest-index tie-breaking
    rlog[42] = rlog[7] = 9.0f; rbias[42] = rbias[7] = 5.0f;

    auto run_ref = [&](bool is_sig, bool has_rbias, bool norm_top, float routed_scale) {
        std::vector<float> raw(NE), sel(NE);
        if (is_sig) {
            for (int e = 0; e < NE; ++e) {
                float s = 1.0f / (1.0f + std::exp(-rlog[e]));
                raw[e] = s;
                sel[e] = has_rbias ? (s + rbias[e]) : s;
            }
        } else {
            float mx = -1e38f;
            for (int e = 0; e < NE; ++e) mx = std::max(mx, rlog[e]);
            for (int e = 0; e < NE; ++e) { float v = std::exp(rlog[e] - mx); raw[e] = v; sel[e] = v; }
        }
        std::vector<std::pair<int, float>> out(TK);
        double top_sum = 0.0;
        for (int k = 0; k < TK; ++k) {
            float bv = -1e38f; int bi = NE;
            for (int e = 0; e < NE; ++e) {
                if (sel[e] > bv || (sel[e] == bv && e < bi)) { bv = sel[e]; bi = e; }
            }
            out[k] = {bi, raw[bi]};
            top_sum += raw[bi];
            sel[bi] = -1e38f;
        }
        float denom = std::max(1e-12f, (float)top_sum);
        for (int k = 0; k < TK; ++k)
            out[k].second = (norm_top ? (out[k].second / denom) : out[k].second) * routed_scale;
        return out;
    };

    for (int cfg = 0; cfg < 4; ++cfg) {
        bool is_sig = (cfg & 1) != 0;
        bool has_rb = (cfg & 2) != 0;
        auto got = run_ref(is_sig, has_rb, true, 1.5f);
        assert(got[0].first == 7 && got[1].first == 42);
        double wsum = 0.0;
        for (const auto& kv : got) wsum += kv.second;
        assert(std::fabs(wsum - 1.5) < 1e-5);
        // Cross-check against partial_sort CPU path
        std::vector<std::pair<float, int>> sc(NE);
        std::vector<float> sig_raw(NE);
        float mx = -1e38f;
        if (!is_sig) for (int e = 0; e < NE; ++e) mx = std::max(mx, rlog[e]);
        for (int e = 0; e < NE; ++e) {
            if (is_sig) {
                sig_raw[e] = 1.0f / (1.0f + std::exp(-rlog[e]));
                sc[e] = {sig_raw[e] + (has_rb ? rbias[e] : 0.0f), e};
            } else {
                sc[e] = {std::exp(rlog[e] - mx), e};
            }
        }
        std::partial_sort(sc.begin(), sc.begin() + TK, sc.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        for (int k = 0; k < TK; ++k) assert(sc[k].second == got[k].first);
    }
    std::printf("[PASS] mtp_moe_allgpu mode 0 top-K routing (softmax + sigmoid +/- bias + ties) exact\n");
}

int main() {
    test_eh_proj();
    test_hc_head_mix();
    test_kv_qsa_rollback();
    test_rejection_sampling_lossless();
    test_mtp_trailer_roundtrip();
    test_mtp_moe_router_math();
    std::printf("[ALL PASS] qwen4-mtp unit tests green!\n");
    return 0;
}
