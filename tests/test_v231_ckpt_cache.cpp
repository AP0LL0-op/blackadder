// test_v231_ckpt_cache.cpp — CPU-only ASan+UBSan unit tests for BLACKADDER v2.3.1:
//   1. Deterministic VRAM cache bucketing & stale sibling auto-pruning
//   2. Host-RAM Recurrent Checkpoint Ring (LRU, pinning, SWA safety, divergence invalidation, QSA tail math)
//   3. Full 6-param sampler fallback precedence & range clamping
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gguf_jit.hpp"
#include "engine/kv_vault.hpp"
#include "server/http_server.hpp"

namespace fs = std::filesystem;
using namespace orochi;

static int g_tests = 0;

static void check(bool cond, const char* msg) {
    ++g_tests;
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static void touch_file(const fs::path& p) {
    std::ofstream f(p, std::ios::binary);
    f << "x";
}

static void test_cache_bucketing() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // Below 256 MiB: unchanged
    check(gguf::bucket_vram_budget(128 * MiB) == 128 * MiB, "bucket <256M unchanged");

    // 256 MiB .. <4 GiB: snap down to 256 MiB
    check(gguf::bucket_vram_budget(3000 * MiB) == 2816 * MiB, "bucket 3000M -> 2816M (256M step)");
    check(gguf::bucket_vram_budget(4 * GiB - 1) == 3840 * MiB, "bucket 4G-1 -> 3840M");

    // >= 4 GiB: snap down to 512 MiB
    check(gguf::bucket_vram_budget(4 * GiB) == 4 * GiB, "bucket 4G exact");
    check(gguf::bucket_vram_budget(14976 * MiB) == 14848 * MiB, "bucket 14976M -> 14848M");
    check(gguf::bucket_vram_budget(15100 * MiB) == 14848 * MiB, "bucket 15100M -> 14848M");
    check(gguf::bucket_vram_budget(15359 * MiB) == 14848 * MiB, "bucket 15359M -> 14848M");
    // Minor 100-300 MiB fluctuations collapse to the exact same bucket
    check(gguf::bucket_vram_budget(15050 * MiB) == gguf::bucket_vram_budget(15320 * MiB),
          "bucket collapses 270 MiB fluctuation");
    check(gguf::bucket_vram_budget(15360 * MiB) == 15360 * MiB, "bucket 15360M exact");
}

static void test_cache_prune_matching() {
    const std::string base = "Nemotron-Cascade-3.gguf";
    const std::string active_nh = base + ".orochi_s4.v11.14848M.nhv2.cache";

    // Matching stale siblings with same mode suffix
    check(gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.nhv2.cache", base, ".nhv2", active_nh),
          "stale v11 nhv2 sibling should prune");
    check(gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v10.14976M.nhv2.cache", base, ".nhv2", active_nh),
          "stale v10 nhv2 sibling should prune");
    check(!gguf::is_stale_oro_cache_sibling(active_nh, base, ".nhv2", active_nh),
          "active cache must never prune");

    // Different mode suffixes MUST be preserved
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.s4bb.nhv2.cache", base, ".nhv2", active_nh),
          "different s4bb mode must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.s8sel.nhv2.cache", base, ".nhv2", active_nh),
          "different s8sel mode must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.mtp.nhv2.cache", base, ".nhv2", active_nh),
          "different mtp mode must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.cache", base, ".nhv2", active_nh),
          "no-nhv2 cache must not prune when nhv2 active");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.nhv2.lora1234.cache", base, ".nhv2", active_nh),
          "lora cache must not prune when non-lora active");

    // Different model / malformed filenames MUST be preserved
    check(!gguf::is_stale_oro_cache_sibling("Other-Model.gguf.orochi_s4.v11.14336M.nhv2.cache", base, ".nhv2", active_nh),
          "different model must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.M.nhv2.cache", base, ".nhv2", active_nh),
          "missing digits must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v11.14336M.nhv2.cache.part", base, ".nhv2", active_nh),
          ".part file must not prune");
    check(!gguf::is_stale_oro_cache_sibling(base + ".orochi_s4.v12.14336M.nhv2.cache", base, ".nhv2", active_nh),
          "v12 cache must not match v1[01]");

    // Real filesystem prune test in isolated temp dir
    fs::path tmp = fs::temp_directory_path() / "orochi_v231_prune_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    check(fs::exists(tmp), "temp dir created");

    const std::string active_def = base + ".orochi_s4.v11.14848M.cache";
    const fs::path p_active = tmp / active_def;
    const fs::path p_stale1 = tmp / (base + ".orochi_s4.v11.14976M.cache");
    const fs::path p_stale2 = tmp / (base + ".orochi_s4.v10.14336M.cache");
    const fs::path p_keep_s4bb = tmp / (base + ".orochi_s4.v11.14848M.s4bb.cache");
    const fs::path p_keep_mtp  = tmp / (base + ".orochi_s4.v11.14848M.mtp.cache");
    const fs::path p_keep_oth  = tmp / "Muse-Glimmer.gguf.orochi_s4.v11.14976M.cache";
    const fs::path p_keep_part = tmp / (base + ".orochi_s4.v11.14976M.cache.part");

    for (const auto& p : {p_active, p_stale1, p_stale2, p_keep_s4bb, p_keep_mtp, p_keep_oth, p_keep_part}) {
        touch_file(p);
    }

    size_t n_pruned = gguf::prune_stale_oro_cache_siblings(p_active.string(), base, "");
    check(n_pruned == 2u, "exact 2 stale siblings pruned");
    check(fs::exists(p_active), "active cache survived");
    check(!fs::exists(p_stale1), "stale v11 deleted");
    check(!fs::exists(p_stale2), "stale v10 deleted");
    check(fs::exists(p_keep_s4bb), "s4bb sibling survived");
    check(fs::exists(p_keep_mtp), "mtp sibling survived");
    check(fs::exists(p_keep_oth), "other model cache survived");
    check(fs::exists(p_keep_part), ".part file survived");

    fs::remove_all(tmp, ec);
}

static RecurrentCheckpoint make_ckpt(std::vector<int> ids, bool pinned = false, uint8_t tag = 0) {
    RecurrentCheckpoint ck;
    ck.tok_ids = std::move(ids);
    ck.state_bytes = {tag, (uint8_t)(tag + 1)};
    ck.conv_bytes  = {(uint8_t)(tag + 2)};
    ck.pinned = pinned;
    return ck;
}

static std::vector<int> make_seq(int n, int offset = 0) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = offset + i;
    return v;
}

static void test_checkpoint_ring() {
    std::vector<RecurrentCheckpoint> ring;
    uint64_t clock = 0;
    uint64_t hwm = 0;

    // 1. Slot 0 auto-pinned when >= 2048 tokens
    check(ckpt_ring_insert(ring, make_ckpt(make_seq(2048), false, 1), clock), "insert slot 0");
    check(ring.size() == 1u && ring[0].pinned, "slot 0 auto-pinned at >= 2048 tokens");

    // 2. Duplicate insert refreshes LRU & upgrades pinned, returns false
    uint64_t prev_lru = ring[0].last_used;
    check(!ckpt_ring_insert(ring, make_ckpt(make_seq(2048), false, 99), clock), "duplicate skipped");
    check(ring.size() == 1u && ring[0].last_used > prev_lru && ring[0].state_bytes[0] == 1,
          "duplicate refreshed LRU without overwriting");

    // 3. Fill remaining 5 slots (unpinned) and insert 7th -> oldest unpinned evicted, pinned slot 0 kept!
    for (int k = 1; k <= 5; ++k) {
        check(ckpt_ring_insert(ring, make_ckpt(make_seq(2048 + k * 10), false, (uint8_t)(k + 1)), clock),
              "insert unpinned slot");
    }
    check(ring.size() == MAX_CKPT_SLOTS, "ring at max 6 slots");
    check(ckpt_ring_insert(ring, make_ckpt(make_seq(2200), false, 42), clock), "insert 7th triggers eviction");
    check(ring.size() == MAX_CKPT_SLOTS, "ring stayed capped at 6");
    check(ring[0].tok_ids.size() == 2048u && ring[0].pinned, "pinned slot 0 protected during eviction");
    bool has_2058 = false, has_2200 = false;
    for (const auto& c : ring) {
        if (c.tok_ids.size() == 2058u) has_2058 = true;
        if (c.tok_ids.size() == 2200u) has_2200 = true;
    }
    check(!has_2058, "oldest unpinned (2058) evicted");
    check(has_2200, "new entry (2200) inserted");

    // 4. Deepest strict prefix match
    std::vector<int> q_exact = make_seq(2200);
    int idx_exact = ckpt_ring_find_deepest(ring, q_exact, false, 0, 0, hwm);
    check(idx_exact >= 0 && ring[(size_t)idx_exact].tok_ids.size() == 2098u,
          "strict prefix match skips equal-length entry and picks deepest smaller (2098)");

    std::vector<int> q_longer = make_seq(2250);
    int idx_long = ckpt_ring_find_deepest(ring, q_longer, false, 0, 0, hwm);
    check(idx_long >= 0 && ring[(size_t)idx_long].tok_ids.size() == 2200u,
          "deepest prefix match picks 2200");

    std::vector<int> q_div = make_seq(2250);
    q_div[100] = 999999;
    check(ckpt_ring_find_deepest(ring, q_div, false, 0, 0, hwm) == -1,
          "diverged prefix returns -1");

    // 5. SWA safety checks
    // swa_window=2048, swa_slots=4096 -> safe if (hwm - clen) <= 2048
    check(ckpt_ring_find_deepest(ring, q_longer, true, 2048, 4096, 4240) >= 0,
          "SWA safe when hwm-clen <= swa_slots-swa_window");
    check(ckpt_ring_find_deepest(ring, q_longer, true, 2048, 4096, 5000) == -1,
          "SWA unsafe when hwm-clen > swa_slots-swa_window");
    check(ckpt_ring_find_deepest(ring, q_longer, true, 2048, 0, 100) == -1,
          "SWA unsafe when swa_slots == 0");

    // 6. All-pinned fallback protects slot 0 (>= 2048)
    std::vector<RecurrentCheckpoint> pring;
    uint64_t pclk = 0;
    for (int k = 0; k < 6; ++k) {
        ckpt_ring_insert(pring, make_ckpt(make_seq(2048 + k), true, (uint8_t)k), pclk);
    }
    ckpt_ring_insert(pring, make_ckpt(make_seq(3000), true, 77), pclk);
    check(pring.size() == MAX_CKPT_SLOTS, "all-pinned ring capped");
    check(pring[0].tok_ids.size() == 2048u, "all-pinned fallback protected slot 0");
    bool has_2049 = false;
    for (const auto& c : pring) if (c.tok_ids.size() == 2049u) has_2049 = true;
    check(!has_2049, "all-pinned fallback evicted slot 1 (oldest non-slot0)");

    // 7. Divergence invalidation keeps matching checkpoints, drops clobbered ones
    std::vector<RecurrentCheckpoint> iring;
    uint64_t iclk = 0, ihwm = 0;
    ckpt_ring_insert(iring, make_ckpt(make_seq(100), false, 1), iclk);
    ckpt_ring_insert(iring, make_ckpt(make_seq(200), false, 2), iclk);
    // Write matching tokens [100..149] -> both survive!
    std::vector<int> match_chunk = make_seq(50, 100);
    ckpt_ring_invalidate_diverged(iring, 100, match_chunk.data(), 50, ihwm);
    check(iring.size() == 2u && ihwm == 150u, "matching write preserves both checkpoints");
    // Write diverging token at 150 -> 100 survives, 200 evicted!
    std::vector<int> div_chunk = {77777, 88888};
    ckpt_ring_invalidate_diverged(iring, 150, div_chunk.data(), 2, ihwm);
    check(iring.size() == 1u && iring[0].tok_ids.size() == 100u,
          "diverging write evicts overlapping 200, keeps non-overlapping 100");
    // Write diverging token at 0 -> 100 evicted, hwm reset to write_end
    int bad0 = 55555;
    ckpt_ring_invalidate_diverged(iring, 0, &bad0, 1, ihwm);
    check(iring.empty() && ihwm == 1u, "diverging write at 0 clears ring and resets hwm");
}

static void test_sampler_precedence_and_clamping() {
    HttpServerConfig scfg;
    ModelConfig mcfg;
    SamplerInputs req;

    // 1. Bare defaults (NEVER temp=0.2!)
    ResolvedSampler r0 = resolve_sampler_params(req, scfg, mcfg);
    check(std::fabs(r0.temp - 0.6f) < 1e-6f, "default temp == 0.6 (never 0.2!)");
    check(std::fabs(r0.top_p - 0.95f) < 1e-6f, "default top_p == 0.95");
    check(r0.top_k == 40, "default top_k == 40");
    check(std::fabs(r0.min_p - 0.05f) < 1e-6f, "default min_p == 0.05");
    check(std::fabs(r0.rep_pen - 1.0f) < 1e-6f, "default rep_pen == 1.0");
    check(std::fabs(r0.pres_pen - 0.0f) < 1e-6f, "default pres_pen == 0.0");

    // 2. GGUF overrides bare defaults
    mcfg.default_temp = 1.0f;
    mcfg.default_top_p = 0.92f;
    mcfg.default_top_k = 64;
    ResolvedSampler r1 = resolve_sampler_params(req, scfg, mcfg);
    check(std::fabs(r1.temp - 1.0f) < 1e-6f, "GGUF overrides default temp");
    check(std::fabs(r1.top_p - 0.92f) < 1e-6f, "GGUF overrides default top_p");
    check(r1.top_k == 64, "GGUF overrides default top_k");

    // 3. CLI ServerConfig overrides GGUF defaults
    scfg.has_default_temp = true;     scfg.default_temp = 0.7f;
    scfg.has_default_top_p = true;    scfg.default_top_p = 0.88f;
    scfg.has_default_top_k = true;    scfg.default_top_k = 32;
    scfg.has_default_min_p = true;    scfg.default_min_p = 0.08f;
    scfg.has_default_rep_pen = true;  scfg.default_rep_pen = 1.1f;
    scfg.has_default_pres_pen = true; scfg.default_pres_pen = 0.25f;
    ResolvedSampler r2 = resolve_sampler_params(req, scfg, mcfg);
    check(std::fabs(r2.temp - 0.7f) < 1e-6f, "CLI overrides GGUF temp");
    check(std::fabs(r2.top_p - 0.88f) < 1e-6f, "CLI overrides GGUF top_p");
    check(r2.top_k == 32, "CLI overrides GGUF top_k");
    check(std::fabs(r2.min_p - 0.08f) < 1e-6f, "CLI overrides default min_p");
    check(std::fabs(r2.rep_pen - 1.1f) < 1e-6f, "CLI overrides default rep_pen");
    check(std::fabs(r2.pres_pen - 0.25f) < 1e-6f, "CLI overrides default pres_pen");

    // 4. Per-request JSON overrides CLI + GGUF (incl. explicit temp=0.0 greedy!)
    req.has_req_temp = true;     req.req_temp = 0.0;
    req.has_req_top_p = true;    req.req_top_p = 0.80;
    req.has_req_top_k = true;    req.req_top_k = 12;
    req.has_req_min_p = true;    req.req_min_p = 0.02;
    req.has_req_rep_pen = true;  req.req_rep_pen = 1.15;
    req.has_req_pres_pen = true; req.req_pres_pen = 0.4;
    ResolvedSampler r3 = resolve_sampler_params(req, scfg, mcfg);
    check(std::fabs(r3.temp - 0.0f) < 1e-6f, "req temp=0.0 honored");
    check(std::fabs(r3.top_p - 0.80f) < 1e-6f, "req overrides CLI top_p");
    check(r3.top_k == 12, "req overrides CLI top_k");
    check(std::fabs(r3.min_p - 0.02f) < 1e-6f, "req overrides CLI min_p");
    check(std::fabs(r3.rep_pen - 1.15f) < 1e-6f, "req overrides CLI rep_pen");
    check(std::fabs(r3.pres_pen - 0.4f) < 1e-6f, "req overrides CLI pres_pen");

    // 5. Clamping bounds
    SamplerInputs bad;
    bad.has_req_temp = true;     bad.req_temp = 9.9;
    bad.has_req_top_p = true;    bad.req_top_p = -0.5;
    bad.has_req_top_k = true;    bad.req_top_k = 99999;
    bad.has_req_min_p = true;    bad.req_min_p = 2.0;
    bad.has_req_rep_pen = true;  bad.req_rep_pen = 0.2;
    bad.has_req_pres_pen = true; bad.req_pres_pen = -3.0;
    ResolvedSampler rhi = resolve_sampler_params(bad, scfg, mcfg);
    check(std::fabs(rhi.temp - 2.5f) < 1e-6f, "temp clamped high 2.5");
    check(std::fabs(rhi.top_p - 0.01f) < 1e-6f, "top_p clamped low 0.01");
    check(rhi.top_k == 2048, "top_k clamped high 2048");
    check(std::fabs(rhi.min_p - 1.0f) < 1e-6f, "min_p clamped high 1.0");
    check(std::fabs(rhi.rep_pen - 1.0f) < 1e-6f, "rep_pen clamped low 1.0");
    check(std::fabs(rhi.pres_pen - 0.0f) < 1e-6f, "pres_pen clamped low 0.0");

    SamplerInputs bad2;
    bad2.has_req_temp = true;     bad2.req_temp = -1.0;
    bad2.has_req_top_p = true;    bad2.req_top_p = 5.0;
    bad2.has_req_top_k = true;    bad2.req_top_k = 0;
    bad2.has_req_min_p = true;    bad2.req_min_p = -0.5;
    bad2.has_req_rep_pen = true;  bad2.req_rep_pen = 9.0;
    bad2.has_req_pres_pen = true; bad2.req_pres_pen = 9.0;
    ResolvedSampler rlo = resolve_sampler_params(bad2, scfg, mcfg);
    check(std::fabs(rlo.temp - 0.0f) < 1e-6f, "temp clamped low 0.0");
    check(std::fabs(rlo.top_p - 1.0f) < 1e-6f, "top_p clamped high 1.0");
    check(rlo.top_k == 1, "top_k clamped low 1");
    check(std::fabs(rlo.min_p - 0.0f) < 1e-6f, "min_p clamped low 0.0");
    check(std::fabs(rlo.rep_pen - 2.0f) < 1e-6f, "rep_pen clamped high 2.0");
    check(std::fabs(rlo.pres_pen - 2.0f) < 1e-6f, "pres_pen clamped high 2.0");
}

static void test_dense_cancel_swa_safety() {
    ModelConfig dense;
    dense.num_hidden_layers = 4;
    dense.sliding_window = 2048;
    dense.layer_is_sliding = {1, 1, 1, 0};
    std::vector<uint32_t> slots = {4096u, 4096u, 4096u, 262144u};
    check(!KvVault::is_dense_cancel_swa_safe(dense, slots, 0u, 1000u), "cancel at start_pos=0 unsafe");
    check(KvVault::is_dense_cancel_swa_safe(dense, slots, 25000u, 25000u), "cancel before writing tokens safe");
    check(KvVault::is_dense_cancel_swa_safe(dense, slots, 25000u, 25512u), "cancel within SWA slack (512 <= 2048) safe");
    check(!KvVault::is_dense_cancel_swa_safe(dense, slots, 25000u, 27100u), "cancel exceeding SWA slack (2100 > 2048) unsafe");

    ModelConfig mamba = dense;
    mamba.has_mamba2 = true;
    check(!KvVault::is_dense_cancel_swa_safe(mamba, slots, 25000u, 25000u), "mamba2 uses checkpoint ring, not dense cancel");
}

int main() {
    test_cache_bucketing();
    test_cache_prune_matching();
    test_checkpoint_ring();
    test_sampler_precedence_and_clamping();
    test_dense_cancel_swa_safety();
    printf("[PASS] test_v231_ckpt_cache: %d/%d assertions passed!\n", g_tests, g_tests);
    return 0;
}
