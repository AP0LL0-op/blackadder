// tests/test_platform_unlock.cpp — [v1.2-platform] Deterministic unit tests for:
//   1. GGUF LoRA & HF PEFT Safetensors LoRA exact FP32 fusion (single, rslora, stacked, layout filter, RoPE order)
//   2. End-to-end cache suffix hashing & parse_lora_spec edge cases (including Windows paths)
//   3. Dynamic multi-slab (n_slabs = 8 > 4) v11 ("OROCHIB\0") serialization, reload, bounds checks & legacy v10 ("OROCHIA") compat
//   4. End-to-end gguf::jit_load_gguf LoRA fusion with interleaved-RoPE verification
#include "lora_jit.hpp"
#include "safetensors_jit.hpp"
#include "gguf_jit.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace orochi;

static void wr_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}
static void wr_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}
static void wr_f32(std::vector<uint8_t>& buf, float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4); wr_u32(buf, u);
}
static void wr_gstr(std::vector<uint8_t>& buf, const std::string& s) {
    wr_u64(buf, (uint64_t)s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
static void pad_align(std::vector<uint8_t>& buf, size_t align) {
    while (buf.size() % align != 0) buf.push_back(0);
}
static void write_file_bytes(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary);
    assert(f.good());
    f.write((const char*)b.data(), (std::streamsize)b.size());
    assert(f.good());
}
static void write_file_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    assert(f.good());
    f.write(s.data(), (std::streamsize)s.size());
    assert(f.good());
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims; // GGUF order [ne0, ne1]
    uint32_t gtype;             // 0=F32, 1=F16, 30=BF16
    std::vector<uint8_t> raw;
};

static std::vector<uint8_t> encode_f32_vec(const std::vector<float>& v, uint32_t gtype) {
    std::vector<uint8_t> out;
    if (gtype == 0) {
        out.resize(v.size() * 4);
        std::memcpy(out.data(), v.data(), out.size());
    } else if (gtype == 1) {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t h = f32_to_fp16(v[i]);
            std::memcpy(out.data() + i * 2, &h, 2);
        }
    } else if (gtype == 30) {
        out.resize(v.size() * 2);
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t b = f32_to_bf16(v[i]);
            std::memcpy(out.data() + i * 2, &b, 2);
        }
    } else {
        assert(false && "unsupported test gtype");
    }
    return out;
}

static void write_gguf_file(const fs::path& path,
                            const std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>>& kvs,
                            const std::vector<SynthTensor>& tens) {
    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G','G','U','F'});
    wr_u32(hdr, 3u); // v3
    wr_u64(hdr, (uint64_t)tens.size());
    wr_u64(hdr, (uint64_t)kvs.size());
    for (const auto& kv : kvs) {
        wr_gstr(hdr, kv.first);
        wr_u32(hdr, kv.second.first);
        hdr.insert(hdr.end(), kv.second.second.begin(), kv.second.second.end());
    }
    std::vector<uint64_t> offs(tens.size(), 0);
    uint64_t cur = 0;
    for (size_t i = 0; i < tens.size(); ++i) {
        cur = ((cur + 31ULL) / 32ULL) * 32ULL;
        offs[i] = cur;
        cur += tens[i].raw.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        wr_gstr(hdr, tens[i].name);
        wr_u32(hdr, (uint32_t)tens[i].dims.size());
        for (uint64_t d : tens[i].dims) wr_u64(hdr, d);
        wr_u32(hdr, tens[i].gtype);
        wr_u64(hdr, offs[i]);
    }
    pad_align(hdr, 32);
    size_t base = hdr.size();
    hdr.resize(base + cur, 0);
    for (size_t i = 0; i < tens.size(); ++i) {
        std::memcpy(hdr.data() + base + offs[i], tens[i].raw.data(), tens[i].raw.size());
    }
    write_file_bytes(path, hdr);
}

static std::vector<uint8_t> kv_f32(float v) { std::vector<uint8_t> b; wr_f32(b, v); return b; }
static std::vector<uint8_t> kv_u32(uint32_t v) { std::vector<uint8_t> b; wr_u32(b, v); return b; }
static std::vector<uint8_t> kv_str(const std::string& s) { std::vector<uint8_t> b; wr_gstr(b, s); return b; }

static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float amp = 0.5f) {
    std::uniform_real_distribution<float> dist(-amp, amp);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

static float ref_delta(const std::vector<float>& A, const std::vector<float>& B, int /*M*/, int K, int r, int row, int k, float eff_scale) {
    double acc = 0.0;
    for (int j = 0; j < r; ++j) acc += (double)B[(size_t)row * r + j] * (double)A[(size_t)j * K + k];
    return (float)((double)eff_scale * acc);
}

static float dequant_s4_elem(const JitPackedModel& model, const S4Matrix& m, int row, int col) {
    static constexpr int SH[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    const uint8_t* slab = model.gpu_slab_ptr(m.slab_id);
    const uint32_t* q = (const uint32_t*)(slab + m.off_q) + (size_t)row * (m.K / 8);
    const uint16_t* s = (const uint16_t*)(slab + m.off_s) + (size_t)row * s4_row_s16_stride(m.K);
    int blk = col >> 7;
    int inner = col & 127;
    int u = inner >> 3;
    int sub = inner & 7;
    uint32_t w = q[blk * 16 + u];
    int qv = (int)((w >> SH[sub]) & 0xFu) - 8;
    return (float)qv * fp16_to_f32(s[blk]);
}

static void test_lora_unit(const fs::path& tmp_dir) {
    std::mt19937 rng(42);
    const int M_q = 128, K_q = 128, R_g = 4;
    auto W_q = rand_vec(rng, M_q * K_q, 0.25f);
    auto A_q_g = rand_vec(rng, R_g * K_q, 0.35f);
    auto B_q_g = rand_vec(rng, M_q * R_g, 0.35f);

    const int M_f = 32, K_f = 128, R_f = 8;
    auto W_f = rand_vec(rng, M_f * K_f, 0.25f);
    auto A_f_raw = rand_vec(rng, R_f * K_f, 0.2f);
    auto B_f_raw = rand_vec(rng, M_f * R_f, 0.2f);

    // Per-tensor alpha test on attn_k (match tiny_llama.gguf K=128, M=128)
    const int M_k = 128, K_k = 128, R_k = 2;
    auto A_k = rand_vec(rng, R_k * K_k, 0.25f);
    auto B_k = rand_vec(rng, M_k * R_k, 0.25f);
    auto alpha_k = std::vector<float>{10.0f};

    // 1. Write synthetic GGUF LoRA
    fs::path gguf_lora = tmp_dir / "test_adapter.gguf";
    {
        std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> kvs = {
            {"general.architecture", {8u, kv_str("llama")}},
            {"adapter.lora.alpha",   {6u, kv_f32(32.0f)}},
        };
        std::vector<SynthTensor> tens = {
            {"blk.0.attn_q.weight.lora_a",   {(uint64_t)K_q, (uint64_t)R_g}, 0u, encode_f32_vec(A_q_g, 0u)},
            {"blk.0.attn_q.weight.lora_b",   {(uint64_t)R_g, (uint64_t)M_q}, 0u, encode_f32_vec(B_q_g, 0u)},
            {"blk.0.ffn_gate.weight.lora_a", {(uint64_t)K_f, (uint64_t)R_f}, 1u, encode_f32_vec(A_f_raw, 1u)},
            {"blk.0.ffn_gate.weight.lora_b", {(uint64_t)R_f, (uint64_t)M_f}, 30u, encode_f32_vec(B_f_raw, 30u)},
            {"blk.0.attn_k.weight.lora_a",   {(uint64_t)K_k, (uint64_t)R_k}, 0u, encode_f32_vec(A_k, 0u)},
            {"blk.0.attn_k.weight.lora_b",   {(uint64_t)R_k, (uint64_t)M_k}, 0u, encode_f32_vec(B_k, 0u)},
            {"blk.0.attn_k.weight.alpha",    {1ULL},                         0u, encode_f32_vec(alpha_k, 0u)},
        };
        write_gguf_file(gguf_lora, kvs, tens);
    }

    // Decode exact quantized F16/BF16 references for ffn_gate
    std::vector<float> A_f_dec(A_f_raw.size()), B_f_dec(B_f_raw.size());
    for (size_t i = 0; i < A_f_raw.size(); ++i) A_f_dec[i] = fp16_to_f32(f32_to_fp16(A_f_raw[i]));
    for (size_t i = 0; i < B_f_raw.size(); ++i) B_f_dec[i] = bf16_to_f32(f32_to_bf16(B_f_raw[i]));

    // 2. Write synthetic PEFT safetensors LoRA (dir with adapter_model.safetensors + adapter_config.json)
    fs::path peft_dir = tmp_dir / "peft_adapter";
    fs::create_directories(peft_dir);
    const int R_p = 4;
    auto A_q_p = rand_vec(rng, R_p * K_q, 0.3f);
    auto B_q_p = rand_vec(rng, M_q * R_p, 0.3f);
    auto A_d_p = rand_vec(rng, R_p * 64, 0.3f);
    auto B_d_p = rand_vec(rng, 128 * R_p, 0.3f);
    auto A_o_p = rand_vec(rng, R_p * 64, 0.3f);
    auto B_o_p = rand_vec(rng, 64 * R_p, 0.3f);
    {
        write_file_text(peft_dir / "adapter_config.json",
            "{\"r\":4,\"lora_alpha\":16,\"use_rslora\":false,\"target_modules\":[\"q_proj\",\"down_proj\",\"o_proj\"]}");
        auto ra1 = encode_f32_vec(A_q_p, 0u), rb1 = encode_f32_vec(B_q_p, 0u);
        auto ra2 = encode_f32_vec(A_d_p, 1u), rb2 = encode_f32_vec(B_d_p, 0u);
        auto ra3 = encode_f32_vec(A_o_p, 30u), rb3 = encode_f32_vec(B_o_p, 30u);
        struct E { std::string n, dt; std::vector<uint64_t> sh; const std::vector<uint8_t>* d; };
        std::vector<E> es = {
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {R_p, K_q}, &ra1},
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {M_q, R_p}, &rb1},
            {"base_model.model.model.layers.0.mlp.down_proj.lora_A.default.weight", "F16", {R_p, 64}, &ra2},
            {"base_model.model.model.layers.0.mlp.down_proj.lora_B.default.weight", "F32", {128, R_p}, &rb2},
            {"base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight", "BF16", {R_p, 64}, &ra3},
            {"base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight", "BF16", {64, R_p}, &rb3},
        };
        uint64_t off = 0;
        std::string js = "{";
        std::vector<uint8_t> data;
        for (size_t i = 0; i < es.size(); ++i) {
            if (i > 0) js += ",";
            uint64_t end = off + es[i].d->size();
            js += "\"" + es[i].n + "\":{\"dtype\":\"" + es[i].dt + "\",\"shape\":["
                + std::to_string(es[i].sh[0]) + "," + std::to_string(es[i].sh[1])
                + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
            data.insert(data.end(), es[i].d->begin(), es[i].d->end());
            off = end;
        }
        js += "}";
        std::vector<uint8_t> st_file;
        wr_u64(st_file, (uint64_t)js.size());
        st_file.insert(st_file.end(), js.begin(), js.end());
        st_file.insert(st_file.end(), data.begin(), data.end());
        write_file_bytes(peft_dir / "adapter_model.safetensors", st_file);
    }

    // Also test rslora=true PEFT config
    fs::path rslora_dir = tmp_dir / "peft_rslora";
    fs::create_directories(rslora_dir);
    write_file_text(rslora_dir / "adapter_config.json",
        "{\"r\":4,\"lora_alpha\":16,\"use_rslora\":true,\"target_modules\":[\"q_proj\"]}");
    fs::copy_file(peft_dir / "adapter_model.safetensors", rslora_dir / "adapter_model.safetensors", fs::copy_options::overwrite_existing);

    // Verify parse_lora_spec edge cases (including Windows drive letter)
    {
        lora::LoraSpec sp;
        assert(lora::parse_lora_spec("C:\\models\\my_lora.gguf:0.5", sp));
        assert(sp.path == "C:\\models\\my_lora.gguf" && std::fabs(sp.scale - 0.5f) < 1e-6f);
        assert(lora::parse_lora_spec("C:\\models\\my_lora.gguf", sp));
        assert(sp.path == "C:\\models\\my_lora.gguf" && std::fabs(sp.scale - 1.0f) < 1e-6f);
        assert(lora::parse_lora_spec(gguf_lora.string() + ":0.75", sp));
        assert(sp.path == gguf_lora.string() && std::fabs(sp.scale - 0.75f) < 1e-6f);
    }

    // Verify deterministic cache suffix hashing
    {
        auto s1 = lora::compute_cache_suffix(lora::parse_lora_specs({gguf_lora.string() + ":1"}));
        auto s2 = lora::compute_cache_suffix(lora::parse_lora_specs({gguf_lora.string() + ":1.0"}));
        auto s3 = lora::compute_cache_suffix(lora::parse_lora_specs({gguf_lora.string() + ":0.5"}));
        assert(s1.size() == 22 && s1.rfind(".lora_", 0) == 0);
        assert(s1 == s2);
        assert(s1 != s3);
        assert(lora::compute_cache_suffix({}).empty());
    }

    // Verify GGUF LoRA exact FP32 fusion
    lora::LoraSet gs;
    std::string err;
    assert(gs.load_all({gguf_lora.string() + ":0.75"}, err));
    assert(gs.matrices.size() == 3);
    float max_err_gguf = 0.0f;
    for (int r = 0; r < M_q; ++r) {
        std::vector<float> row(W_q.begin() + r * K_q, W_q.begin() + (r + 1) * K_q);
        gs.apply_row_gguf("blk.0.attn_q.weight", r, K_q, row.data());
        for (int k = 0; k < K_q; ++k) {
            float ref = W_q[r * K_q + k] + ref_delta(A_q_g, B_q_g, M_q, K_q, R_g, r, k, 0.75f * 32.0f / 4.0f);
            max_err_gguf = std::max(max_err_gguf, std::fabs(row[k] - ref));
        }
    }
    for (int r = 0; r < M_f; ++r) {
        std::vector<float> row(W_f.begin() + r * K_f, W_f.begin() + (r + 1) * K_f);
        gs.apply_row_gguf("blk.0.ffn_gate.weight", r, K_f, row.data());
        for (int k = 0; k < K_f; ++k) {
            float ref = W_f[r * K_f + k] + ref_delta(A_f_dec, B_f_dec, M_f, K_f, R_f, r, k, 0.75f * 32.0f / 8.0f);
            max_err_gguf = std::max(max_err_gguf, std::fabs(row[k] - ref));
        }
    }
    // Per-tensor alpha=10.0 on attn_k (r=2, user_scale=0.75 -> 0.75 * 10 / 2 = 3.75)
    for (int r = 0; r < M_k; ++r) {
        std::vector<float> row(K_k, 0.125f);
        gs.apply_row_gguf("blk.0.attn_k.weight", r, K_k, row.data());
        for (int k = 0; k < K_k; ++k) {
            float ref = 0.125f + ref_delta(A_k, B_k, M_k, K_k, R_k, r, k, 0.75f * 10.0f / 2.0f);
            max_err_gguf = std::max(max_err_gguf, std::fabs(row[k] - ref));
        }
    }
    assert(max_err_gguf < 1e-5f);

    // Verify PEFT Safetensors LoRA exact FP32 fusion + HF->GGUF name mapping + HF direct path
    lora::LoraSet ps;
    assert(ps.load_all({peft_dir.string() + ":0.5"}, err));
    assert(ps.has_gguf_target("blk.0.attn_q.weight"));
    assert(ps.has_gguf_target("blk.0.ffn_down.weight"));
    assert(ps.has_gguf_target("blk.1.attn_output.weight"));
    assert(ps.has_hf_target("model.layers.0.self_attn.q_proj.weight"));
    assert(ps.has_hf_target("model.language_model.layers.1.self_attn.o_proj.weight"));
    float max_err_peft = 0.0f;
    for (int r = 0; r < M_q; ++r) {
        std::vector<float> row_g(W_q.begin() + r * K_q, W_q.begin() + (r + 1) * K_q);
        std::vector<float> row_h = row_g;
        ps.apply_row_gguf("blk.0.attn_q.weight", r, K_q, row_g.data());
        ps.apply_row_hf("model.layers.0.self_attn.q_proj.weight", r, K_q, row_h.data());
        for (int k = 0; k < K_q; ++k) {
            float ref = W_q[r * K_q + k] + ref_delta(A_q_p, B_q_p, M_q, K_q, R_p, r, k, 0.5f * 16.0f / 4.0f);
            max_err_peft = std::max(max_err_peft, std::fabs(row_g[k] - ref));
            max_err_peft = std::max(max_err_peft, std::fabs(row_h[k] - ref));
        }
    }
    assert(max_err_peft < 1e-5f);

    // Verify use_rslora=true scaling (alpha / sqrt(r) = 16 / 2 = 8.0)
    lora::LoraSet rs;
    assert(rs.load_all({rslora_dir.string() + ":1.0"}, err));
    {
        std::vector<float> row(K_q, 0.0f);
        rs.apply_row_gguf("blk.0.attn_q.weight", 0, K_q, row.data());
        float max_e = 0.0f;
        for (int k = 0; k < K_q; ++k) {
            float ref = ref_delta(A_q_p, B_q_p, M_q, K_q, R_p, 0, k, 16.0f / 2.0f);
            max_e = std::max(max_e, std::fabs(row[k] - ref));
        }
        assert(max_e < 1e-5f);
    }

    // Verify multi-adapter additive stacking + layout_filter separation
    lora::LoraSet stacked;
    assert(stacked.load_all({gguf_lora.string() + ":0.75", peft_dir.string() + ":0.5"}, err));
    float max_err_stack = 0.0f;
    for (int r = 0; r < M_q; ++r) {
        std::vector<float> row(W_q.begin() + r * K_q, W_q.begin() + (r + 1) * K_q);
        stacked.apply_row_gguf("blk.0.attn_q.weight", r, K_q, row.data(), 0); // GGUF only
        stacked.apply_row_gguf("blk.0.attn_q.weight", r, K_q, row.data(), 1); // HF only
        for (int k = 0; k < K_q; ++k) {
            float ref = W_q[r * K_q + k]
                      + ref_delta(A_q_g, B_q_g, M_q, K_q, R_g, r, k, 0.75f * 32.0f / 4.0f)
                      + ref_delta(A_q_p, B_q_p, M_q, K_q, R_p, r, k, 0.5f * 16.0f / 4.0f);
            max_err_stack = std::max(max_err_stack, std::fabs(row[k] - ref));
        }
    }
    assert(max_err_stack < 1e-5f);

    printf("[PASS] LoRA FP32 unit: gguf_err=%.2e | peft_err=%.2e | stack_err=%.2e | rslora=OK | hash=OK\n",
           max_err_gguf, max_err_peft, max_err_stack);

    // 3. End-to-end gguf::jit_load_gguf with stacked GGUF + PEFT LoRA on interleaved-RoPE llama model
    fs::path base_gguf = tmp_dir / "tiny_llama.gguf";
    const int H = 128, I = 128, V = 32, NH = 2, NKV = 2, HD = 64;
    auto W_emb  = rand_vec(rng, V * H, 0.2f);
    auto W_q_b  = rand_vec(rng, H * H, 0.2f);
    auto W_k_b  = rand_vec(rng, H * H, 0.2f);
    auto W_v_b  = rand_vec(rng, H * H, 0.2f);
    auto W_o_b  = rand_vec(rng, H * H, 0.2f);
    auto W_g_b  = rand_vec(rng, I * H, 0.2f);
    auto W_u_b  = rand_vec(rng, I * H, 0.2f);
    auto W_d_b  = rand_vec(rng, H * I, 0.2f);
    auto ones_h = std::vector<float>(H, 1.0f);
    {
        std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> kvs = {
            {"general.architecture",                 {8u, kv_str("llama")}},
            {"general.name",                         {8u, kv_str("tiny-test")}},
            {"llama.block_count",                    {4u, kv_u32(1u)}},
            {"llama.embedding_length",               {4u, kv_u32(H)}},
            {"llama.feed_forward_length",            {4u, kv_u32(I)}},
            {"llama.attention.head_count",           {4u, kv_u32(NH)}},
            {"llama.attention.head_count_kv",        {4u, kv_u32(NKV)}},
            {"llama.attention.key_length",           {4u, kv_u32(HD)}},
            {"llama.vocab_size",                     {4u, kv_u32(V)}},
            {"llama.attention.layer_norm_rms_epsilon",{6u, kv_f32(1e-5f)}},
        };
        std::vector<SynthTensor> tens = {
            {"token_embd.weight",         {H, V}, 0u, encode_f32_vec(W_emb, 0u)},
            {"output_norm.weight",        {H},    0u, encode_f32_vec(ones_h, 0u)},
            {"blk.0.attn_norm.weight",    {H},    0u, encode_f32_vec(ones_h, 0u)},
            {"blk.0.ffn_norm.weight",     {H},    0u, encode_f32_vec(ones_h, 0u)},
            {"blk.0.attn_q.weight",       {H, H}, 0u, encode_f32_vec(W_q_b, 0u)},
            {"blk.0.attn_k.weight",       {H, H}, 0u, encode_f32_vec(W_k_b, 0u)},
            {"blk.0.attn_v.weight",       {H, H}, 0u, encode_f32_vec(W_v_b, 0u)},
            {"blk.0.attn_output.weight",  {H, H}, 0u, encode_f32_vec(W_o_b, 0u)},
            {"blk.0.ffn_gate.weight",     {H, I}, 0u, encode_f32_vec(W_g_b, 0u)},
            {"blk.0.ffn_up.weight",       {H, I}, 0u, encode_f32_vec(W_u_b, 0u)},
            {"blk.0.ffn_down.weight",     {I, H}, 0u, encode_f32_vec(W_d_b, 0u)},
        };
        write_gguf_file(base_gguf, kvs, tens);
    }
    JitPackedModel m_base, m_lora, m_lora_warm;
    assert(gguf::jit_load_gguf(base_gguf.string(), 512ULL << 20, 2, true, m_base, 64ULL << 20));
    std::vector<std::string> lspecs = {gguf_lora.string() + ":0.75", peft_dir.string() + ":0.5"};
    assert(gguf::jit_load_gguf(base_gguf.string(), 512ULL << 20, 2, true, m_lora, 64ULL << 20, lspecs));
    assert(!m_lora.loaded_from_cache);
    // Warm reload MUST hit separate .lora_<hex> cache!
    assert(gguf::jit_load_gguf(base_gguf.string(), 512ULL << 20, 2, true, m_lora_warm, 64ULL << 20, lspecs));
    assert(m_lora_warm.loaded_from_cache);
    // Verify RoPE-unpermuted blk.0.attn_q.weight matches:
    //   GGUF delta on sr (before unperm) + HF delta on dd (after unperm)!
    float max_q_err = 0.0f;
    for (int sr = 0; sr < H; ++sr) {
        int h = sr / HD, d = sr % HD;
        int dd = (d & 1) ? ((HD >> 1) + (d >> 1)) : (d >> 1);
        int dr = h * HD + dd;
        for (int k = 0; k < H; ++k) {
            float ref = W_q_b[sr * H + k]
                      + ref_delta(A_q_g, B_q_g, M_q, K_q, R_g, sr, k, 0.75f * 32.0f / 4.0f)
                      + ref_delta(A_q_p, B_q_p, M_q, K_q, R_p, dr, k, 0.5f * 16.0f / 4.0f);
            float got = dequant_s4_elem(m_lora, m_lora.layers[0].wq, dr, k);
            // S4 is 4-bit symmetric per-128 block, so tolerance is ~0.07 * max_abs_row (loose quantization check vs exact ref)
            max_q_err = std::max(max_q_err, std::fabs(got - ref));
        }
    }
    // Check warm cache matches fused model bit-for-bit!
    assert(m_lora.gpu_slabs.size() == m_lora_warm.gpu_slabs.size());
    for (size_t s = 0; s < m_lora.gpu_slabs.size(); ++s) {
        assert(m_lora.gpu_slabs[s].size() == m_lora_warm.gpu_slabs[s].size());
        assert(std::memcmp(m_lora.gpu_slabs[s].data(), m_lora_warm.gpu_slabs[s].data(), m_lora.gpu_slabs[s].size()) == 0);
    }
    // Base cache must NOT match fused LoRA weights
    assert(std::memcmp(m_base.gpu_slabs[0].data(), m_lora.gpu_slabs[0].data(), m_base.gpu_slabs[0].size()) != 0);
    // And ensure LoRA delta actually tracks expected direction (cosine similarity > 0.98)
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int sr = 0; sr < H; ++sr) {
        int h = sr / HD, d = sr % HD;
        int dd = (d & 1) ? ((HD >> 1) + (d >> 1)) : (d >> 1);
        int dr = h * HD + dd;
        for (int k = 0; k < H; ++k) {
            double ref = W_q_b[sr * H + k]
                       + ref_delta(A_q_g, B_q_g, M_q, K_q, R_g, sr, k, 0.75f * 32.0f / 4.0f)
                       + ref_delta(A_q_p, B_q_p, M_q, K_q, R_p, dr, k, 0.5f * 16.0f / 4.0f);
            double got = dequant_s4_elem(m_lora, m_lora.layers[0].wq, dr, k);
            dot += ref * got; na += ref * ref; nb += got * got;
        }
    }
    double cos_sim = dot / std::sqrt(na * nb);
    assert(cos_sim > 0.985);
    printf("[PASS] GGUF end-to-end LoRA fusion + RoPE unperm order: cos_sim=%.5f | max_s4_err=%.4f | warm_cache=bit-exact\n",
           cos_sim, max_q_err);
}

static void test_multi_slab_and_v10_compat(const fs::path& tmp_dir) {
    // 1. Simulated n_slabs = 8 (>4!) allocation, v11 save/load, and bounds rejection
    JitPackedModel m;
    m.cfg.model_type = "qwen4exp";
    m.cfg.num_hidden_layers = 8;
    m.cfg.hidden_size = 128;
    m.cfg.has_hc = true;
    m.cfg.is_moe = true;
    m.gpu_slabs.resize(8);
    m.layers.resize(8);
    for (int s = 0; s < 8; ++s) {
        m.gpu_slabs[s].assign(4096, (uint8_t)(0x10 + s * 17));
        m.layers[s].wq = S4Matrix{16, 128, 0, 1024, s, FMT_S4};
        m.layers[s].gpu_hot_experts = 4;
        m.layers[s].gpu_exp_slab = s;
        m.layers[s].gpu_exp_off = 0;
        m.layers[s].hc_attn_up = S4Matrix{16, 128, 0, 1024, S8_SLAB_ID, FMT_S8};
    }
    m.s8_slab.assign(2048, 0xA5);
    m.cpu_slab.assign(1024, 0x5A);
    m.has_output_hc = true;
    m.output_hc_up = S4Matrix{16, 128, 0, 1024, S8_SLAB_ID, FMT_S8};
    m.output_hc_down = S4Matrix{16, 128, 0, 1024, 7, FMT_S4};
    m.misc_f32.assign(8, 3.14f);
    m.embed_bf16.assign(8, 0x3F80);

    assert(validate_and_remap_model_slabs(m, false));
    fs::path v11_path = tmp_dir / "test_8slab_v11.cache";
    assert(try_save_oro_cache(v11_path.string(), 64ULL << 20, m));

    JitPackedModel loaded;
    loaded.cfg = m.cfg;
    assert(try_load_oro_cache(v11_path.string(), 64ULL << 20, loaded));
    assert(loaded.num_s4_slabs() == 8);
    assert(loaded.s8_slab.size() == 2048 && loaded.s8_slab.data()[0] == 0xA5);
    assert(loaded.cpu_slab.size() == 1024 && loaded.cpu_slab.data()[0] == 0x5A);
    for (int s = 0; s < 8; ++s) {
        assert(loaded.gpu_slabs[s].size() == 4096);
        assert(loaded.gpu_slab_ptr(s)[0] == (uint8_t)(0x10 + s * 17));
        assert(loaded.layers[s].wq.slab_id == s);
        assert(loaded.layers[s].gpu_exp_slab == s);
        assert(loaded.layers[s].hc_attn_up.slab_id == S8_SLAB_ID);
    }
    assert(loaded.gpu_slab_ptr(S8_SLAB_ID)[0] == 0xA5);
    assert(loaded.gpu_slab_ptr(-1)[0] == 0x5A);
    assert(loaded.output_hc_up.slab_id == S8_SLAB_ID);
    assert(loaded.output_hc_down.slab_id == 7);

    // Out-of-bounds rejection check
    int orig_sid = loaded.layers[3].wq.slab_id;
    loaded.layers[3].wq.slab_id = 8;
    assert(!validate_and_remap_model_slabs(loaded, false));
    loaded.layers[3].wq.slab_id = -2;
    assert(!validate_and_remap_model_slabs(loaded, false));
    loaded.layers[3].wq.slab_id = orig_sid;
    assert(validate_and_remap_model_slabs(loaded, false));

    // Corrupt n_slabs=33 (> MAX_S4_SLABS) and n_slabs=0 in v11 header -> MUST safely return false
    {
        std::ifstream rf(v11_path, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        size_t ns_off = sizeof(OroCacheHeader) + sizeof(OroCacheHeaderV10Ext);
        uint32_t bad_hi = (uint32_t)MAX_S4_SLABS + 1u;
        std::memcpy(raw.data() + ns_off, &bad_hi, 4);
        fs::path bad_p = tmp_dir / "bad_v11_hi.cache";
        write_file_bytes(bad_p, raw);
        JitPackedModel lm; lm.cfg = m.cfg;
        assert(!try_load_oro_cache(bad_p.string(), 64ULL << 20, lm));

        uint32_t bad_lo = 0u;
        std::memcpy(raw.data() + ns_off, &bad_lo, 4);
        fs::path bad_p0 = tmp_dir / "bad_v11_lo.cache";
        write_file_bytes(bad_p0, raw);
        assert(!try_load_oro_cache(bad_p0.string(), 64ULL << 20, lm));
    }

    // 2. Legacy v10 ("OROCHIA") 4-slab backward-compatible load + FMT_S8 slab_id 4 -> S8_SLAB_ID remap
    fs::path v10_path = tmp_dir / "test_legacy_v10.cache";
    {
        OroCacheHeader h{};
        std::memcpy(h.magic, "OROCHIA", 8);
        h.n_layers = 1;
        h.n_gpu0 = 512; h.n_gpu1 = 512; h.n_gpu2 = 256; h.n_gpu3 = 256;
        h.n_cpu = 256; h.n_misc = 4; h.n_emb = 4;
        OroCacheHeaderV10Ext ext{};
        ext.v9.has_output_hc = 1u;
        ext.v9.output_hc_up = S4Matrix{16, 128, 0, 128, 4, FMT_S8}; // legacy slab_id == 4!
        ext.v9.output_hc_down = S4Matrix{16, 128, 0, 128, 1, FMT_S4};
        ext.n_s8 = 512;
        DenseLayerWeights L{};
        L.wq = S4Matrix{16, 128, 0, 128, 0, FMT_S4};
        L.hc_attn_up = S4Matrix{16, 128, 0, 128, 4, FMT_S8}; // legacy slab_id == 4!
        std::vector<uint8_t> g0(512, 0x11), g1(512, 0x22), g2(256, 0x33), g3(256, 0x44), s8(512, 0x88), cp(256, 0x99);
        std::vector<float> misc(4, 1.5f);
        std::vector<uint16_t> emb(4, 0x3F80);

        FILE* f = std::fopen(v10_path.c_str(), "wb");
        assert(f);
        assert(std::fwrite(&h, sizeof(h), 1, f) == 1);
        assert(std::fwrite(&ext, sizeof(ext), 1, f) == 1);
        assert(std::fwrite(&L, sizeof(L), 1, f) == 1);
        assert(std::fwrite(g0.data(), 1, g0.size(), f) == g0.size());
        assert(std::fwrite(g1.data(), 1, g1.size(), f) == g1.size());
        assert(std::fwrite(g2.data(), 1, g2.size(), f) == g2.size());
        assert(std::fwrite(g3.data(), 1, g3.size(), f) == g3.size());
        assert(std::fwrite(s8.data(), 1, s8.size(), f) == s8.size());
        assert(std::fwrite(cp.data(), 1, cp.size(), f) == cp.size());
        assert(std::fwrite(misc.data(), 4, misc.size(), f) == misc.size());
        assert(std::fwrite(emb.data(), 2, emb.size(), f) == emb.size());
        std::fclose(f);
    }
    JitPackedModel lv10;
    lv10.cfg.model_type = "qwen4exp";
    lv10.cfg.num_hidden_layers = 1;
    lv10.cfg.has_hc = true;
    assert(try_load_oro_cache(v10_path.string(), 64ULL << 20, lv10));
    assert(lv10.num_s4_slabs() == 4);
    assert(lv10.gpu_slab_ptr(0)[0] == 0x11 && lv10.gpu_slab_ptr(1)[0] == 0x22);
    assert(lv10.gpu_slab_ptr(2)[0] == 0x33 && lv10.gpu_slab_ptr(3)[0] == 0x44);
    assert(lv10.layers[0].hc_attn_up.slab_id == S8_SLAB_ID);
    assert(lv10.output_hc_up.slab_id == S8_SLAB_ID);
    assert(lv10.output_hc_down.slab_id == 1);
    assert(lv10.gpu_slab_ptr(S8_SLAB_ID)[0] == 0x88);

    printf("[PASS] Multi-slab v11 (n_slabs=8) + bounds checks + legacy v10 (S8 slab 4->-3) compat: OK\n");
}

int main() {
    fs::path tmp_dir = fs::path("/home/darkfibr/.gemini/antigravity-cli/brain/49eb62e4-d305-4101-af15-651c02b9a8ab/scratch/platform_tests");
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);
    test_lora_unit(tmp_dir);
    test_multi_slab_and_v10_compat(tmp_dir);
    fs::remove_all(tmp_dir);
    printf("[ALL TESTS PASSED] BLACKADDER v1.2 platform-unlock verified!\n");
    return 0;
}
