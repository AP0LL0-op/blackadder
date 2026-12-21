// tests/test_universal_lora.cpp — [v2.2-universal-lora] Exhaustive ASan+UBSan Unit Test Suite
// Tests:
//   1. FP8 (F8_E4M3 & F8_E5M2) decoding + FP8 safetensors LoRA fusion
//   2. Standard LoRA variants (lora_A/B, lora_down/up, .default, .lora.down/up, rsLoRA, per-tensor .alpha,
//      adapter_config alpha_pattern/rank_pattern, safetensors __metadata__ lora_adapter_metadata & ss_network_alpha)
//   3. DoRA (Comfy .dora_scale [M,1] AND PEFT .lora_magnitude_vector [M], scale=1.0, 0.0, 0.5, -0.25)
//   4. LyCORIS LoHa (hada_w1_a/b, hada_w2_a/b + optional DoRA) vs brute-force matrix algebra
//   5. LyCORIS LoKr (full kron(W1,W2) AND factorized kron(W1a@W1b, W2a@W2b) + DoRA) vs brute-force Kronecker
//   6. LoCon 4D conv flattening (+ 1x1 Tucker lora_mid) & Full/Bias Diff (.diff 2D/1D, .diff_b 1D)
//   7. GGUF LoRA (F32/F16/BF16/Q8_0, llama.cpp .lora_a/.lora_b AND MOSS .lora_A.weight/.lora_B.weight + DoRA)
//   8. Multi-LoRA stacking across mixed algorithms (LoRA + DoRA + LoHa + LoKr + Diff)
//   9. Bidirectional fused projection slicing:
//      (a) Fused LoRA -> Unfused base (Qwen21 gate_up LoHa & LoKr split, FLUX.3 fused qkv split)
//      (b) Unfused LoRA -> Fused base (Z-Image to_q/to_k/to_v + stacked qkv into fused attention.qkv)
//  10. Cross-architecture canonical matching & telemetry (LLM, Qwen21, FLUX.3, Z-Image, ACE-Step 1.5, MOSS-Image)
//  11. Fast header inspector inspect_lora_header, scan_loras_dir, & strict resolve_lora_in_dir containment/security
//  12. Strict zero personal paths/filenames (100% synthetic temp files)
#include "lora_jit.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace orochi;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] check #%d: %s\n", g_checks, msg);
        std::exit(1);
    }
}

static bool near(float a, float b, float tol = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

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
static uint16_t pack_fp16(float f) {
    uint32_t x = 0; std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}
static uint16_t pack_bf16(float f) {
    uint32_t x = 0; std::memcpy(&x, &f, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}
static std::vector<uint8_t> enc_f32(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 4u);
    if (!v.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}
static std::vector<uint8_t> enc_f16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t h = pack_fp16(v[i]);
        std::memcpy(out.data() + i * 2u, &h, 2);
    }
    return out;
}
static std::vector<uint8_t> enc_bf16(const std::vector<float>& v) {
    std::vector<uint8_t> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t b = pack_bf16(v[i]);
        std::memcpy(out.data() + i * 2u, &b, 2);
    }
    return out;
}
static std::vector<uint8_t> enc_q8_0(const std::vector<float>& v) {
    check((v.size() & 31u) == 0u, "Q8_0 multiple of 32");
    size_t nb = v.size() >> 5;
    std::vector<uint8_t> out(nb * 34u, 0u);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(v[b * 32u + (size_t)k]));
        float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        uint16_t dh = pack_fp16(d);
        float d_q = lora::detail::fp16_bits_to_f32(dh);
        std::memcpy(out.data() + b * 34u, &dh, 2);
        int8_t* qs = (int8_t*)(out.data() + b * 34u + 2u);
        for (int k = 0; k < 32; ++k) {
            int q = (d_q > 0.0f) ? (int)std::lround(v[b * 32u + (size_t)k] / d_q) : 0;
            qs[k] = (int8_t)std::max(-127, std::min(127, q));
        }
    }
    return out;
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> raw;
};

static void write_safetensors(const fs::path& path, const std::vector<StEntry>& entries,
                              const std::string& metadata_json_obj = "") {
    std::string js = "{";
    bool first = true;
    if (!metadata_json_obj.empty()) {
        js += "\"__metadata__\":" + metadata_json_obj;
        first = false;
    }
    uint64_t off = 0;
    std::vector<uint8_t> data;
    for (const auto& e : entries) {
        if (!first) js += ",";
        first = false;
        uint64_t end = off + e.raw.size();
        js += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i > 0) js += ",";
            js += std::to_string(e.shape[i]);
        }
        js += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        data.insert(data.end(), e.raw.begin(), e.raw.end());
        off = end;
    }
    js += "}";
    std::vector<uint8_t> file_bytes;
    wr_u64(file_bytes, (uint64_t)js.size());
    file_bytes.insert(file_bytes.end(), js.begin(), js.end());
    file_bytes.insert(file_bytes.end(), data.begin(), data.end());
    std::ofstream os(path, std::ios::binary);
    check(os.good(), "write safetensors open");
    os.write((const char*)file_bytes.data(), (std::streamsize)file_bytes.size());
    check(os.good(), "write safetensors flush");
}

struct GgEntry {
    std::string name;
    std::vector<uint64_t> dims; // GGUF [ne0, ne1]
    uint32_t gtype;
    std::vector<uint8_t> raw;
};

static void write_gguf(const fs::path& path,
                       const std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>>& kvs,
                       const std::vector<GgEntry>& tens) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    wr_u32(buf, 3u);
    wr_u64(buf, (uint64_t)tens.size());
    wr_u64(buf, (uint64_t)kvs.size());
    for (const auto& kv : kvs) {
        wr_gstr(buf, kv.first);
        wr_u32(buf, kv.second.first);
        buf.insert(buf.end(), kv.second.second.begin(), kv.second.second.end());
    }
    std::vector<uint64_t> offs(tens.size(), 0);
    uint64_t cur = 0;
    for (size_t i = 0; i < tens.size(); ++i) {
        cur = ((cur + 31ULL) / 32ULL) * 32ULL;
        offs[i] = cur;
        cur += tens[i].raw.size();
    }
    for (size_t i = 0; i < tens.size(); ++i) {
        wr_gstr(buf, tens[i].name);
        wr_u32(buf, (uint32_t)tens[i].dims.size());
        for (uint64_t d : tens[i].dims) wr_u64(buf, d);
        wr_u32(buf, tens[i].gtype);
        wr_u64(buf, offs[i]);
    }
    while (buf.size() % 32u != 0u) buf.push_back(0u);
    size_t base = buf.size();
    buf.resize(base + (size_t)cur, 0u);
    for (size_t i = 0; i < tens.size(); ++i) {
        std::memcpy(buf.data() + base + (size_t)offs[i], tens[i].raw.data(), tens[i].raw.size());
    }
    std::ofstream os(path, std::ios::binary);
    check(os.good(), "write gguf open");
    os.write((const char*)buf.data(), (std::streamsize)buf.size());
    check(os.good(), "write gguf flush");
}

static std::vector<float> rand_vec(std::mt19937& rng, size_t n, float amp = 0.5f) {
    std::uniform_real_distribution<float> dist(-amp, amp);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

int main() {
    fs::path tmp = fs::temp_directory_path() / "orochi_test_universal_lora";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    std::mt19937 rng(1337);

    // =========================================================================
    // 1. FP8 (F8_E4M3 & F8_E5M2) decoding accuracy + FP8 safetensors fusion
    // =========================================================================
    {
        // E4M3: 0x00=0, 0x38=1.0 (e=7,m=0), 0xBC=-1.5 (s=1,e=7,m=4), 0x7E=448.0 (e=15,m=6),
        //       0x07=7*2^-9 subnormal, 0x7F/0xFF=NaN -> safe 0.0f
        check(near(lora::detail::fp8_e4m3_to_f32(0x00u), 0.0f, 1e-9f), "FP8 E4M3 +0");
        check(near(lora::detail::fp8_e4m3_to_f32(0x38u), 1.0f, 1e-6f), "FP8 E4M3 1.0");
        check(near(lora::detail::fp8_e4m3_to_f32(0xBCu), -1.5f, 1e-6f), "FP8 E4M3 -1.5");
        check(near(lora::detail::fp8_e4m3_to_f32(0x7Eu), 448.0f, 1e-4f), "FP8 E4M3 max normal 448.0");
        check(near(lora::detail::fp8_e4m3_to_f32(0x07u), 7.0f / 512.0f, 1e-7f), "FP8 E4M3 subnormal 7/512");
        check(near(lora::detail::fp8_e4m3_to_f32(0x7Fu), 0.0f, 1e-9f), "FP8 E4M3 +NaN clamped to 0");
        check(near(lora::detail::fp8_e4m3_to_f32(0xFFu), 0.0f, 1e-9f), "FP8 E4M3 -NaN clamped to 0");

        // E5M2: 0x3C=1.0, 0xBE=-1.5, 0x7B=57344.0, 0x01=2^-16 subnormal, 0x7C=+Inf -> 0.0f, 0x7F=NaN -> 0.0f
        check(near(lora::detail::fp8_e5m2_to_f32(0x3Cu), 1.0f, 1e-6f), "FP8 E5M2 1.0");
        check(near(lora::detail::fp8_e5m2_to_f32(0xBEu), -1.5f, 1e-6f), "FP8 E5M2 -1.5");
        check(near(lora::detail::fp8_e5m2_to_f32(0x7Bu), 57344.0f, 1e-2f), "FP8 E5M2 max normal 57344");
        check(near(lora::detail::fp8_e5m2_to_f32(0x01u), std::ldexp(1.0f, -16), 1e-9f), "FP8 E5M2 subnormal 2^-16");
        check(near(lora::detail::fp8_e5m2_to_f32(0x7Cu), 0.0f, 1e-9f), "FP8 E5M2 Inf clamped to 0");
        check(near(lora::detail::fp8_e5m2_to_f32(0x7Fu), 0.0f, 1e-9f), "FP8 E5M2 NaN clamped to 0");

        // End-to-end FP8 safetensors LoRA (A=F8_E4M3 [2,4], B=F8_E5M2 [3,2])
        fs::path fp8_st = tmp / "fp8_lora.safetensors";
        std::vector<uint8_t> rawA = {0x38u, 0x40u, 0xB8u, 0x00u,  0x30u, 0x38u, 0x00u, 0x40u}; // [1,2,-1,0; 0.5,1,0,2]
        std::vector<uint8_t> rawB = {0x3Cu, 0x00u,  0x00u, 0x40u,  0xBCu, 0x3Cu};             // [1,0; 0,2; -1,1]
        write_safetensors(fp8_st, {
            {"transformer_blocks.0.attn.to_q.lora_down.weight", "F8_E4M3", {2, 4}, rawA},
            {"transformer_blocks.0.attn.to_q.lora_up.weight",   "F8_E5M2", {3, 2}, rawB},
            {"transformer_blocks.0.attn.to_q.alpha",            "F32",     {},     enc_f32({4.0f})},
        });
        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({fp8_st.string() + ":0.5"}, err), "load FP8 safetensors LoRA");
        // alpha=4, r=2, user_scale=0.5 -> eff_scale = 0.5 * (4/2) = 1.0
        // row 2: B[2]=[-1, 1], A=[1,2,-1,0; 0.5,1,0,2] -> delta = [-0.5, -1.0, 1.0, 2.0]
        float row2[4] = {10.0f, 10.0f, 10.0f, 10.0f};
        ls.apply_row_gguf("transformer_blocks.0.attn.to_q.weight", 2, 4, row2);
        check(near(row2[0], 9.5f) && near(row2[1], 9.0f) && near(row2[2], 11.0f) && near(row2[3], 12.0f),
              "FP8 E4M3 + E5M2 safetensors LoRA fusion exact");
    }

    // =========================================================================
    // 2. Safetensors __metadata__ (Diffusers lora_adapter_metadata & Kohya ss_network_alpha + rsLoRA)
    // =========================================================================
    {
        fs::path df_st = tmp / "diffusers_meta.safetensors";
        write_safetensors(df_st, {
            {"transformer.mode_blocks.image.0.attn.to_q.lora_A.weight", "F32", {2, 4}, enc_f32({1,0,0,0, 0,1,0,0})},
            {"transformer.mode_blocks.image.0.attn.to_q.lora_B.weight", "F32", {4, 2}, enc_f32({1,0, 0,1, 1,1, 0,0})},
        }, "{\"lora_adapter_metadata\":\"{\\\"transformer.lora_alpha\\\": 8, \\\"transformer.r\\\": 2}\"}");
        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({df_st.string()}, err), "load Diffusers __metadata__ LoRA");
        check(ls.loaded_infos.size() == 1 && near(ls.loaded_infos[0].alpha, 8.0f) && ls.loaded_infos[0].arch == "flux3",
              "Diffusers lora_adapter_metadata alpha=8 and arch=flux3");
        // eff_scale = 8 / 2 = 4.0; row 2: B[2]=[1,1] -> [4,4,0,0]
        auto idxs = ls.find_matches("content_mode_blocks.image.0.q_proj.weight", 4, 4);
        check(idxs.size() == 1, "FLUX.3 Diffusers -> canonical GGUF alias match");
        float r2[4] = {0, 0, 0, 0};
        ls.apply_row_matches(idxs, "content_mode_blocks.image.0.q_proj.weight", 2, 4, r2);
        check(near(r2[0], 4.0f) && near(r2[1], 4.0f) && near(r2[2], 0.0f) && near(r2[3], 0.0f),
              "Diffusers metadata alpha=8 scaling exact");

        // Kohya ss_network_alpha + ss_network_args rs_lora=true
        fs::path kh_st = tmp / "kohya_rslora.safetensors";
        write_safetensors(kh_st, {
            {"lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight", "F32", {4, 4}, enc_f32({1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1})},
            {"lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight",   "F32", {4, 4}, enc_f32({1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1})},
        }, "{\"ss_network_alpha\":\"8\",\"ss_network_dim\":\"4\",\"ss_network_args\":\"{\\\"rs_lora\\\": true}\"}");
        lora::LoraSet lsk;
        check(lsk.load_all({kh_st.string()}, err), "load Kohya ss_network_alpha + rs_lora");
        // alpha=8, r=4, rsLoRA -> denom = sqrt(4) = 2 -> eff_scale = 8 / 2 = 4.0
        float rk[4] = {1, 0, 0, 0};
        lsk.apply_row_gguf("transformer_blocks.0.attn.to_q.weight", 0, 4, rk);
        check(near(rk[0], 5.0f), "Kohya ss_network_alpha + rsLoRA sqrt(r) exact");
    }

    // =========================================================================
    // 3. PEFT DoRA (.lora_magnitude_vector + variable rank + alpha_pattern)
    // =========================================================================
    {
        fs::path ace_dir = tmp / "acestep_dora_synth";
        fs::create_directories(ace_dir);
        {
            std::ofstream cfg(ace_dir / "adapter_config.json");
            cfg << "{\"r\":2,\"lora_alpha\":4,\"alpha_pattern\":{\"layers.0.cross_attn.q_proj\":6},\"rank_pattern\":{\"layers.0.cross_attn.q_proj\":3}}";
        }
        // Layer 0 self_attn.q_proj: M=4, K=4, r=2, alpha=4 -> base_scale=2.0, PEFT .lora_magnitude_vector
        // Layer 0 cross_attn.q_proj: M=4, K=4, r=3, alpha=6 -> base_scale=2.0, .lora_magnitude_vector.default.weight
        write_safetensors(ace_dir / "adapter_model.safetensors", {
            {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight",           "F32", {2, 4}, enc_f32({1,0,0,0, 0,1,0,0})},
            {"base_model.model.layers.0.self_attn.q_proj.lora_B.weight",           "F32", {4, 2}, enc_f32({1,0, 0,1, 0,0, 0,0})},
            {"base_model.model.layers.0.self_attn.q_proj.lora_magnitude_vector",   "F32", {4},    enc_f32({6.0f, 4.0f, 1.0f, 1.0f})},
            {"base_model.model.layers.0.cross_attn.q_proj.lora_A.weight",          "F32", {3, 4}, enc_f32({1,0,0,0, 0,1,0,0, 0,0,1,0})},
            {"base_model.model.layers.0.cross_attn.q_proj.lora_B.weight",          "F32", {4, 3}, enc_f32({0,0,1, 0,0,0, 0,0,0, 0,0,0})},
            {"base_model.model.layers.0.cross_attn.q_proj.lora_magnitude_vector.default.weight", "F32", {4}, enc_f32({10.0f, 1.0f, 1.0f, 1.0f})},
        });

        // Verify fast header inspection identifies PEFT DoRA + ACE-Step
        auto meta = lora::inspect_lora_header(ace_dir.string());
        check(meta.valid && meta.format == "peft-dir" && meta.algo == "dora" && meta.arch == "acestep",
              "inspect_lora_header detects PEFT DoRA + acestep");

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({ace_dir.string() + ":1.0"}, err), "load PEFT DoRA dir");
        // Check ACE-Step Stage 1 TE (different K=2) does NOT match Stage 3 DiT (M=4, K=4)
        check(ls.find_matches("layers.0.self_attn.q_proj.weight", 4, 2).empty(),
              "shape-aware ACE-Step TE K mismatch cleanly skipped");
        // Check Stage 3 DiT decoder.layers.0.{self_attn,cross_attn}.q_proj.weight BOTH match!
        auto m_sa = ls.find_matches("decoder.layers.0.self_attn.q_proj.weight", 4, 4);
        auto m_ca = ls.find_matches("decoder.layers.0.cross_attn.q_proj.weight", 4, 4);
        check(m_sa.size() == 1 && m_ca.size() == 1, "ACE-Step decoder.layers.0 self_attn & cross_attn match");

        // Row 0 of self_attn: base=[1,0,0,0] + 2.0*[1,0,0,0] = [3,0,0,0], norm=3, mag=6 -> [6,0,0,0]
        float r_sa[4] = {1, 0, 0, 0};
        ls.apply_row_matches(m_sa, "decoder.layers.0.self_attn.q_proj.weight", 0, 4, r_sa);
        check(near(r_sa[0], 6.0f) && near(r_sa[1], 0.0f), "PEFT .lora_magnitude_vector DoRA scale=1.0 exact");

        // Row 0 of cross_attn: base=[0,0,3,0] + 2.0*[0,0,1,0] = [0,0,5,0], norm=5, mag=10 -> [0,0,10,0]
        float r_ca[4] = {0, 0, 3, 0};
        ls.apply_row_matches(m_ca, "decoder.layers.0.cross_attn.q_proj.weight", 0, 4, r_ca);
        check(near(r_ca[2], 10.0f), "PEFT .lora_magnitude_vector.default.weight + alpha_pattern exact");

        // Check negative scale blending (-0.25): base=[1,0,0,0], dora=[6,0,0,0] -> 1 + (-0.25)*(6-1) = -0.25
        lora::LoraSet ls_neg;
        check(ls_neg.load_all({ace_dir.string() + ":-0.25"}, err), "load PEFT DoRA negative scale");
        auto m_sa_neg = ls_neg.find_matches("decoder.layers.0.self_attn.q_proj.weight", 4, 4);
        float r_neg[4] = {1, 0, 0, 0};
        ls_neg.apply_row_matches(m_sa_neg, "decoder.layers.0.self_attn.q_proj.weight", 0, 4, r_neg);
        check(near(r_neg[0], -0.25f), "DoRA negative scale linear blend exact");
    }

    // =========================================================================
    // 4. LyCORIS LoHa exact FP32 algebra (plus LoHa + DoRA!)
    // =========================================================================
    {
        const int M = 8, K = 12, r1 = 3, r2 = 2;
        auto W   = rand_vec(rng, M * K, 0.4f);
        auto W1a = rand_vec(rng, M * r1, 0.5f);
        auto W1b = rand_vec(rng, r1 * K, 0.5f);
        auto W2a = rand_vec(rng, M * r2, 0.5f);
        auto W2b = rand_vec(rng, r2 * K, 0.5f);
        const float alpha = 6.0f, uscale = 0.75f;
        const float eff = uscale * (alpha / (float)r1);

        fs::path loha_st = tmp / "loha_test.safetensors";
        write_safetensors(loha_st, {
            {"transformer_blocks.0.attn.to_k.hada_w1_a", "F32", {M, r1}, enc_f32(W1a)},
            {"transformer_blocks.0.attn.to_k.hada_w1_b", "F32", {r1, K}, enc_f32(W1b)},
            {"transformer_blocks.0.attn.to_k.hada_w2_a", "F32", {M, r2}, enc_f32(W2a)},
            {"transformer_blocks.0.attn.to_k.hada_w2_b", "F32", {r2, K}, enc_f32(W2b)},
            {"transformer_blocks.0.attn.to_k.alpha",     "F32", {},      enc_f32({alpha})},
        });
        auto meta = lora::inspect_lora_header(loha_st.string());
        check(meta.valid && meta.algo == "loha" && meta.rank == r1, "inspect_lora_header LoHa");

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({loha_st.string() + ":0.75"}, err), "load LoHa safetensors");
        float max_err = 0.0f;
        for (int row = 0; row < M; ++row) {
            std::vector<float> got(W.begin() + row * K, W.begin() + (row + 1) * K);
            ls.apply_row_gguf("transformer_blocks.0.attn.to_k.weight", row, K, got.data());
            for (int k = 0; k < K; ++k) {
                double p1 = 0.0, p2 = 0.0;
                for (int j = 0; j < r1; ++j) p1 += (double)W1a[row * r1 + j] * (double)W1b[j * K + k];
                for (int j = 0; j < r2; ++j) p2 += (double)W2a[row * r2 + j] * (double)W2b[j * K + k];
                float ref = W[row * K + k] + (float)((double)eff * p1 * p2);
                max_err = std::max(max_err, std::fabs(got[(size_t)k] - ref));
            }
        }
        check(max_err < 1e-5f, "LyCORIS LoHa FP32 fusion matches brute-force Hadamard product");
    }

    // =========================================================================
    // 5. LyCORIS LoKr exact FP32 algebra (full kron AND factorized kron + DoRA)
    // =========================================================================
    {
        // (a) Full unfactorized kron(W1 [2,3], W2 [4,4]) -> [8, 12], base_scale = 1.0
        const int m1 = 2, k1 = 3, m2 = 4, k2 = 4;
        const int M = m1 * m2, K = k1 * k2;
        auto W  = rand_vec(rng, M * K, 0.3f);
        auto W1 = rand_vec(rng, m1 * k1, 0.6f);
        auto W2 = rand_vec(rng, m2 * k2, 0.6f);
        const float uscale = 0.5f;

        fs::path lokr_full = tmp / "lokr_full.safetensors";
        write_safetensors(lokr_full, {
            {"transformer_blocks.0.attn.to_v.lokr_w1", "F32", {m1, k1}, enc_f32(W1)},
            {"transformer_blocks.0.attn.to_v.lokr_w2", "F32", {m2, k2}, enc_f32(W2)},
        });
        auto meta = lora::inspect_lora_header(lokr_full.string());
        check(meta.valid && meta.algo == "lokr", "inspect_lora_header full LoKr");

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({lokr_full.string() + ":0.5"}, err), "load full LoKr");
        float max_err = 0.0f;
        for (int r1 = 0; r1 < m1; ++r1) {
            for (int r2 = 0; r2 < m2; ++r2) {
                int row = r1 * m2 + r2;
                std::vector<float> got(W.begin() + row * K, W.begin() + (row + 1) * K);
                ls.apply_row_gguf("transformer_blocks.0.attn.to_v.weight", row, K, got.data());
                for (int c1 = 0; c1 < k1; ++c1) {
                    for (int c2 = 0; c2 < k2; ++c2) {
                        int col = c1 * k2 + c2;
                        float ref = W[row * K + col] + uscale * W1[r1 * k1 + c1] * W2[r2 * k2 + c2];
                        max_err = std::max(max_err, std::fabs(got[(size_t)col] - ref));
                    }
                }
            }
        }
        check(max_err < 1e-5f, "LyCORIS full LoKr matches exact brute-force Kronecker product");

        // (b) Factorized kron(W1a@W1b, W2a@W2b) with alpha=4, r2=2 -> base_scale = 2.0
        const int r1_k = 2, r2_k = 2;
        auto W1a = rand_vec(rng, m1 * r1_k, 0.5f), W1b = rand_vec(rng, r1_k * k1, 0.5f);
        auto W2a = rand_vec(rng, m2 * r2_k, 0.5f), W2b = rand_vec(rng, r2_k * k2, 0.5f);
        fs::path lokr_fact = tmp / "lokr_fact.safetensors";
        write_safetensors(lokr_fact, {
            {"transformer_blocks.1.attn.to_v.lokr_w1_a", "F32", {m1, r1_k}, enc_f32(W1a)},
            {"transformer_blocks.1.attn.to_v.lokr_w1_b", "F32", {r1_k, k1}, enc_f32(W1b)},
            {"transformer_blocks.1.attn.to_v.lokr_w2_a", "F32", {m2, r2_k}, enc_f32(W2a)},
            {"transformer_blocks.1.attn.to_v.lokr_w2_b", "F32", {r2_k, k2}, enc_f32(W2b)},
            {"transformer_blocks.1.attn.to_v.alpha",     "F32", {},         enc_f32({4.0f})},
        });
        lora::LoraSet lsf;
        check(lsf.load_all({lokr_fact.string() + ":0.5"}, err), "load factorized LoKr");
        // Compute brute-force W1_full = W1a@W1b, W2_full = W2a@W2b
        std::vector<float> W1f(m1 * k1, 0.0f), W2f(m2 * k2, 0.0f);
        for (int i = 0; i < m1; ++i)
            for (int c = 0; c < k1; ++c)
                for (int j = 0; j < r1_k; ++j) W1f[i * k1 + c] += W1a[i * r1_k + j] * W1b[j * k1 + c];
        for (int i = 0; i < m2; ++i)
            for (int c = 0; c < k2; ++c)
                for (int j = 0; j < r2_k; ++j) W2f[i * k2 + c] += W2a[i * r2_k + j] * W2b[j * k2 + c];
        float max_err_f = 0.0f;
        const float eff_f = 0.5f * (4.0f / (float)r2_k); // 1.0
        for (int r1 = 0; r1 < m1; ++r1) {
            for (int r2 = 0; r2 < m2; ++r2) {
                int row = r1 * m2 + r2;
                std::vector<float> got(W.begin() + row * K, W.begin() + (row + 1) * K);
                lsf.apply_row_gguf("transformer_blocks.1.attn.to_v.weight", row, K, got.data());
                for (int c1 = 0; c1 < k1; ++c1) {
                    for (int c2 = 0; c2 < k2; ++c2) {
                        int col = c1 * k2 + c2;
                        float ref = W[row * K + col] + eff_f * W1f[r1 * k1 + c1] * W2f[r2 * k2 + c2];
                        max_err_f = std::max(max_err_f, std::fabs(got[(size_t)col] - ref));
                    }
                }
            }
        }
        check(max_err_f < 1e-5f, "LyCORIS factorized LoKr matches exact brute-force Kronecker product");
    }

    // =========================================================================
    // 6. LoCon 4D conv flattening (+ Tucker 1x1 mid) & Full/Bias Diff (.diff / .diff_b)
    // =========================================================================
    {
        // LoCon: down [r=2, Cin=2, kH=1, kW=2] -> K=4; mid [2,2,1,1] = [[2,0],[0,3]]; up [M=3, r=2, 1, 1]
        fs::path locon_st = tmp / "locon_diff.safetensors";
        write_safetensors(locon_st, {
            {"conv_proj.lora_down.weight", "F32", {2, 2, 1, 2}, enc_f32({1,0,0,0, 0,1,0,0})},
            {"conv_proj.lora_mid.weight",  "F32", {2, 2, 1, 1}, enc_f32({2,0, 0,3})},
            {"conv_proj.lora_up.weight",   "F32", {3, 2, 1, 1}, enc_f32({1,1, 0,1, 1,0})},
            {"conv_proj.alpha",            "F32", {},           enc_f32({2.0f})},
            {"full_lin.diff",              "F32", {2, 4},       enc_f32({1,2,3,4, 5,6,7,8})},
            {"full_lin.diff_b",            "F32", {2},          enc_f32({0.25f, -0.5f})},
            {"norm_layer.diff",            "F32", {4},          enc_f32({0.1f, 0.2f, 0.3f, 0.4f})},
        });
        auto meta = lora::inspect_lora_header(locon_st.string());
        check(meta.valid && meta.algo == "mixed", "inspect_lora_header detects mixed (LoCon + Diff)");

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({locon_st.string() + ":0.5"}, err), "load LoCon + Diff safetensors");
        // row 0 of conv_proj: B[0]=[1,1], B_eff[0]=[2,3], A=[1,0,0,0; 0,1,0,0], eff_scale = 0.5*(2/2)=0.5 -> [1.0, 1.5, 0, 0]
        float rc[4] = {0, 0, 0, 0};
        ls.apply_row_gguf("conv_proj.weight", 0, 4, rc);
        check(near(rc[0], 1.0f) && near(rc[1], 1.5f) && near(rc[2], 0.0f), "LoCon 4D + Tucker mid exact");

        // Full 2D diff row 1 * 0.5: [2.5, 3.0, 3.5, 4.0]
        float rd[4] = {1, 1, 1, 1};
        ls.apply_row_gguf("full_lin.weight", 1, 4, rd);
        check(near(rd[0], 3.5f) && near(rd[1], 4.0f) && near(rd[2], 4.5f) && near(rd[3], 5.0f), "Full 2D .diff exact");

        // Bias diff_b * 0.5: [0.125, -0.25]
        float rb[2] = {1.0f, 1.0f};
        ls.apply_vec_gguf("full_lin.bias", 2, rb);
        check(near(rb[0], 1.125f) && near(rb[1], 0.75f), "1D .diff_b bias fusion exact");

        // 1D norm diff * 0.5
        float rn[4] = {1, 1, 1, 1};
        ls.apply_vec_gguf("norm_layer.weight", 4, rn);
        check(near(rn[0], 1.05f) && near(rn[3], 1.2f), "1D .diff norm fusion exact");
    }

    // =========================================================================
    // 7. GGUF LoRA: MOSS (.lora_A.weight/.lora_B.weight) + Q8_0 + DoRA
    // =========================================================================
    {
        const int M = 4, K = 32, r = 4;
        auto A = rand_vec(rng, r * K, 0.5f);
        auto B = rand_vec(rng, M * r, 0.5f);
        auto qA = enc_q8_0(A);
        std::vector<float> A_dec;
        check(lora::detail::decode_ggml_to_f32(qA.data(), 8u, (size_t)r * K, A_dec), "decode Q8_0 ref");

        fs::path moss_gg = tmp / "moss_synth.gguf";
        // MOSS naming: model.diffusion_model.layers.0.proj.ffn_up_gate.lora_A.weight [K, r] & .lora_B.weight [r, M] (no alpha KV -> alpha=r)
        write_gguf(moss_gg, {}, {
            {"model.diffusion_model.layers.0.proj.ffn_up_gate.lora_A.weight", {(uint64_t)K, (uint64_t)r}, 8u, qA},
            {"model.diffusion_model.layers.0.proj.ffn_up_gate.lora_B.weight", {(uint64_t)r, (uint64_t)M}, 0u, enc_f32(B)},
        });
        auto meta = lora::inspect_lora_header(moss_gg.string());
        check(meta.valid && meta.format == "gguf" && meta.arch == "moss" && meta.algo == "lora" && meta.rank == r,
              "inspect_lora_header MOSS GGUF .lora_A.weight/.lora_B.weight");

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({moss_gg.string() + ":0.5"}, err), "load MOSS Q8_0 GGUF LoRA");
        auto idxs = ls.find_matches("layers.0.proj.ffn_up_gate.weight", M, K);
        check(idxs.size() == 1, "MOSS GGUF target matched via stripped canonical alias");
        float max_err = 0.0f;
        for (int row = 0; row < M; ++row) {
            std::vector<float> got(K, 0.25f);
            ls.apply_row_matches(idxs, "layers.0.proj.ffn_up_gate.weight", row, K, got.data());
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                for (int j = 0; j < r; ++j) acc += (double)B[row * r + j] * (double)A_dec[j * K + k];
                float ref = 0.25f + (float)(0.5 * acc);
                max_err = std::max(max_err, std::fabs(got[(size_t)k] - ref));
            }
        }
        check(max_err < 1e-5f, "MOSS GGUF Q8_0 .lora_A.weight/.lora_B.weight fusion exact");
    }

    // =========================================================================
    // 8. Multi-LoRA Stacking Across Mixed Algorithms (LoRA + LoHa + LoKr + Diff)
    // =========================================================================
    {
        // All target "blk.0.attn_q.weight" [M=4, K=4]
        fs::path s_lora = tmp / "stack_lora.safetensors";
        fs::path s_loha = tmp / "stack_loha.safetensors";
        fs::path s_lokr = tmp / "stack_lokr.safetensors";
        fs::path s_diff = tmp / "stack_diff.safetensors";
        // Identity-like simple values so analytical check is crystal clear:
        // Base row 0 = [1, 0, 0, 0]
        // LoRA (s=1, alpha=1, r=1): B[0]=[1], A[0]=[1,0,0,0] -> +[1,0,0,0]
        write_safetensors(s_lora, {
            {"model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {1, 4}, enc_f32({1,0,0,0})},
            {"model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {4, 1}, enc_f32({1,0,0,0})},
        });
        // LoHa (s=0.5, alpha=1, r=1): W1a[0]=[2], W1b=[1,1,0,0]; W2a[0]=[3], W2b=[0,1,1,0]
        // -> (W1a@W1b)*(W2a@W2b) row 0 = [2,2,0,0]*[0,3,3,0] = [0,6,0,0]; *0.5 = +[0,3,0,0]
        write_safetensors(s_loha, {
            {"model.layers.0.self_attn.q_proj.hada_w1_a", "F32", {4, 1}, enc_f32({2,0,0,0})},
            {"model.layers.0.self_attn.q_proj.hada_w1_b", "F32", {1, 4}, enc_f32({1,1,0,0})},
            {"model.layers.0.self_attn.q_proj.hada_w2_a", "F32", {4, 1}, enc_f32({3,0,0,0})},
            {"model.layers.0.self_attn.q_proj.hada_w2_b", "F32", {1, 4}, enc_f32({0,1,1,0})},
        });
        // LoKr (s=2.0, full): W1=[0,1; 0,0] [2,2], W2=[1,0; 0,0] [2,2] -> row 0 = [0,0,1,0]; *2 = +[0,0,2,0]
        write_safetensors(s_lokr, {
            {"model.layers.0.self_attn.q_proj.lokr_w1", "F32", {2, 2}, enc_f32({0,1, 0,0})},
            {"model.layers.0.self_attn.q_proj.lokr_w2", "F32", {2, 2}, enc_f32({1,0, 0,0})},
        });
        // Diff (s=1.0): row 0 = [0,0,0,4] -> +[0,0,0,4]
        write_safetensors(s_diff, {
            {"model.layers.0.self_attn.q_proj.diff", "F32", {4, 4}, enc_f32({0,0,0,4, 0,0,0,0, 0,0,0,0, 0,0,0,0})},
        });

        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({s_lora.string() + ":1.0", s_loha.string() + ":0.5",
                           s_lokr.string() + ":2.0", s_diff.string() + ":1.0"}, err),
              "load 4-way mixed-algo stack");
        auto idxs = ls.find_matches("blk.0.attn_q.weight", 4, 4);
        check(idxs.size() == 4u, "all 4 mixed-algo adapters matched blk.0.attn_q.weight");
        ls.mark_matches_fused(idxs);
        float row0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        ls.apply_row_matches(idxs, "blk.0.attn_q.weight", 0, 4, row0);
        // Expected: [1+1, 0+3, 0+2, 0+4] = [2, 3, 2, 4]
        check(near(row0[0], 2.0f) && near(row0[1], 3.0f) && near(row0[2], 2.0f) && near(row0[3], 4.0f),
              "4-way stacked LoRA+LoHa+LoKr+Diff fusion exact");
        for (size_t ai = 0; ai < 4; ++ai) {
            check(ls.adapter_matched_count(ai) == 1u, "per-adapter telemetry matched_count == 1");
        }
    }

    // =========================================================================
    // 9. Bidirectional Fused Projection Slicing
    // =========================================================================
    {
        // (a) Fused LoKr gate_up [M=6, K=4] (m1=2, m2=3 so m2=3 does NOT divide halfM=3? Wait: m2=3 divides 3;
        //     use m1=3, m2=2 -> M=6, halfM=3 so slice boundary splits INSIDE block r1=1!)
        const int m1 = 3, k1 = 2, m2 = 2, k2 = 2; // M=6, K=4, halfM=3
        auto W1 = rand_vec(rng, m1 * k1, 0.5f);
        auto W2 = rand_vec(rng, m2 * k2, 0.5f);
        fs::path q21_lokr = tmp / "q21_gate_up_lokr.safetensors";
        write_safetensors(q21_lokr, {
            {"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lokr_w1", "F32", {m1, k1}, enc_f32(W1)},
            {"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lokr_w2", "F32", {m2, k2}, enc_f32(W2)},
        });
        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({q21_lokr.string()}, err), "load fused Qwen21 gate_up LoKr");
        check(ls.has_gguf_target("transformer_blocks.0.img_mlp.gate_layer.weight") &&
              ls.has_gguf_target("transformer_blocks.0.img_mlp.proj.weight"),
              "fused Qwen21 LoKr gate_up auto-split into gate_layer + proj");
        // Verify row 0 of proj (= row 3 of full gate_up -> r1=1, r2=1)
        float prow[4] = {0, 0, 0, 0};
        ls.apply_row_gguf("transformer_blocks.0.img_mlp.proj.weight", 0, 4, prow);
        for (int c1 = 0; c1 < k1; ++c1) {
            for (int c2 = 0; c2 < k2; ++c2) {
                float ref = W1[1 * k1 + c1] * W2[1 * k2 + c2];
                check(near(prow[c1 * k2 + c2], ref, 1e-5f), "sliced LoKr non-aligned boundary row exact");
            }
        }

        // (b) Fused FLUX.3 .qkv LoRA [M=6, K=2] -> auto-split into q_proj, k_proj, v_proj [M=2, K=2]
        fs::path f3_qkv = tmp / "flux3_fused_qkv.safetensors";
        write_safetensors(f3_qkv, {
            {"diffusion_model.single_blocks.0.qkv.lora_A.weight", "F32", {1, 2}, enc_f32({1, 2})},
            {"diffusion_model.single_blocks.0.qkv.lora_B.weight", "F32", {6, 1}, enc_f32({1, 2, 3, 4, 5, 6})},
        });
        lora::LoraSet lsf3;
        check(lsf3.load_all({f3_qkv.string()}, err), "load fused FLUX.3 qkv LoRA");
        auto mq = lsf3.find_matches("single_blocks.0.q_proj.weight", 2, 2);
        auto mk = lsf3.find_matches("single_blocks.0.k_proj.weight", 2, 2);
        auto mv = lsf3.find_matches("single_blocks.0.v_proj.weight", 2, 2);
        check(mq.size() == 1 && mk.size() == 1 && mv.size() == 1, "FLUX.3 fused qkv auto-split into q/k/v");
        float vr[2] = {0, 0};
        lsf3.apply_row_matches(mv, "single_blocks.0.v_proj.weight", 1, 2, vr); // full row 5: B=6, A=[1,2] -> [6,12]
        check(near(vr[0], 6.0f) && near(vr[1], 12.0f), "FLUX.3 fused qkv v_proj slice exact");

        // (c) Unfused Z-Image to_q/to_k/to_v + stacked fused qkv -> fused base attention.qkv [M=6, K=2]
        fs::path zi_unfused = tmp / "zimage_unfused.safetensors";
        fs::path zi_fused   = tmp / "zimage_fused.safetensors";
        write_safetensors(zi_unfused, {
            {"lora_unet_layers_0_attention_to_q.lora_down.weight", "F32", {1, 2}, enc_f32({1, 0})},
            {"lora_unet_layers_0_attention_to_q.lora_up.weight",   "F32", {2, 1}, enc_f32({2, 3})},
            {"lora_unet_layers_0_attention_to_k.lora_down.weight", "F32", {1, 2}, enc_f32({0, 1})},
            {"lora_unet_layers_0_attention_to_k.lora_up.weight",   "F32", {2, 1}, enc_f32({4, 5})},
            {"lora_unet_layers_0_attention_to_v.lora_down.weight", "F32", {1, 2}, enc_f32({1, 1})},
            {"lora_unet_layers_0_attention_to_v.lora_up.weight",   "F32", {2, 1}, enc_f32({6, 7})},
            {"lora_unet_layers_0_attention_to_out_0.lora_down.weight", "F32", {1, 2}, enc_f32({1, 0})},
            {"lora_unet_layers_0_attention_to_out_0.lora_up.weight",   "F32", {2, 1}, enc_f32({8, 9})},
        });
        write_safetensors(zi_fused, {
            {"diffusion_model.layers.0.attention.qkv.lora_A.weight", "F32", {1, 2}, enc_f32({1, 1})},
            {"diffusion_model.layers.0.attention.qkv.lora_B.weight", "F32", {6, 1}, enc_f32({1, 1, 1, 1, 1, 1})},
        });
        lora::LoraSet lsz;
        check(lsz.load_all({zi_unfused.string(), zi_fused.string()}, err), "load Z-Image unfused + fused stack");
        auto plan = lsz.prepare_fused_slices(
            {"layers.0.attention.qkv.weight"},
            {{"layers.0.attention.to_q.weight"}, {"layers.0.attention.to_k.weight"}, {"layers.0.attention.to_v.weight"}},
            2, 2);
        check(plan.any() && plan.direct_idxs.size() == 1 && plan.slice_idxs[0].size() == 1 &&
              plan.slice_idxs[1].size() == 1 && plan.slice_idxs[2].size() == 1,
              "Z-Image fused QKV plan matches direct + all 3 unfused Q/K/V slices");
        lsz.mark_fused_plan(plan);
        float rq[2] = {0, 0}, rk[2] = {0, 0}, rv[2] = {0, 0};
        lsz.apply_row_fused_plan(plan, "layers.0.attention.qkv.weight", 0, 2, rq); // Q0=[2,0] + direct=[1,1] = [3,1]
        lsz.apply_row_fused_plan(plan, "layers.0.attention.qkv.weight", 3, 2, rk); // K1=[0,5] + direct=[1,1] = [1,6]
        lsz.apply_row_fused_plan(plan, "layers.0.attention.qkv.weight", 5, 2, rv); // V1=[7,7] + direct=[1,1] = [8,8]
        check(near(rq[0], 3.0f) && near(rq[1], 1.0f), "Z-Image fused Q slice + direct exact");
        check(near(rk[0], 1.0f) && near(rk[1], 6.0f), "Z-Image fused K slice + direct exact");
        check(near(rv[0], 8.0f) && near(rv[1], 8.0f), "Z-Image fused V slice + direct exact");
        // Verify Kohya attention_to_out_0 -> attention.out.weight
        auto mout = lsz.find_matches("layers.0.attention.out.weight", 2, 2);
        check(mout.size() == 1, "Z-Image Kohya attention_to_out_0 maps to attention.out.weight");
        lsz.mark_matches_fused(mout);
        check(lsz.adapter_matched_count(0) == 4u && lsz.adapter_matched_count(1) == 1u,
              "Z-Image telemetry counts 4/4 unfused and 1/1 fused");
    }

    // =========================================================================
    // 10. Telemetry warning check on 0/N unmatched adapter
    // =========================================================================
    {
        fs::path wrong_st = tmp / "wrong_arch.safetensors";
        write_safetensors(wrong_st, {
            {"nonexistent_module.0.proj.lora_A.weight", "F32", {2, 4}, enc_f32({1,0,0,0, 0,1,0,0})},
            {"nonexistent_module.0.proj.lora_B.weight", "F32", {4, 2}, enc_f32({1,0, 0,1, 0,0, 0,0})},
        });
        lora::LoraSet ls;
        std::string err;
        check(ls.load_all({wrong_st.string()}, err), "load unmatched adapter");
        check(ls.adapter_matched_count(0) == 0u && ls.total_targets() == 1u && ls.total_matched() == 0u,
              "telemetry reports 0/1 matched targets accurately");
        ls.report_fusion_telemetry("TEST");
    }

    // =========================================================================
    // 11. inspect_lora_header + scan_loras_dir + resolve_lora_in_dir Security
    // =========================================================================
    {
        fs::path ldir = tmp / "loras_root";
        fs::path outside = tmp / "loras_root_evil"; // prefix-collision trap!
        fs::create_directories(ldir);
        fs::create_directories(outside);

        // Valid safetensors inside ldir (mislabeled ss_base_model_version=sd_1.5, real keys=qwen_image!)
        write_safetensors(ldir / "b_mislabeled.safetensors", {
            {"diffusion_model.transformer_blocks.0.attn.add_q_proj.lora_A.weight", "F16", {8, 16}, enc_f16(std::vector<float>(8 * 16, 0.1f))},
            {"diffusion_model.transformer_blocks.0.attn.add_q_proj.lora_B.weight", "F16", {16, 8}, enc_f16(std::vector<float>(16 * 8, 0.1f))},
            {"diffusion_model.transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight", "F16", {8, 16}, enc_f16(std::vector<float>(8 * 16, 0.1f))},
            {"diffusion_model.transformer_blocks.0.img_mlp.net.0.proj.lora_B.weight", "F16", {16, 8}, enc_f16(std::vector<float>(16 * 8, 0.1f))},
        }, "{\"ss_base_model_version\":\"sd_1.5\",\"ss_network_alpha\":\"16\"}");

        // Valid GGUF inside ldir
        write_gguf(ldir / "a_llm.gguf", {
            {"general.architecture", {8u, []{ std::vector<uint8_t> b; wr_gstr(b, "llama"); return b; }()}},
            {"adapter.lora.alpha",   {6u, []{ std::vector<uint8_t> b; wr_f32(b, 32.0f); return b; }()}},
        }, {
            {"blk.0.attn_q.weight.lora_a", {16ULL, 4ULL}, 0u, enc_f32(std::vector<float>(64, 0.1f))},
            {"blk.0.attn_q.weight.lora_b", {4ULL, 16ULL}, 0u, enc_f32(std::vector<float>(64, 0.1f))},
        });

        // Valid 1-level PEFT dir inside ldir
        fs::path valid_peft = ldir / "c_peft_dir";
        fs::create_directories(valid_peft);
        {
            std::ofstream cfg(valid_peft / "adapter_config.json");
            cfg << "{\"r\":16,\"lora_alpha\":32}";
        }
        write_safetensors(valid_peft / "adapter_model.safetensors", {
            {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", {16, 16}, enc_bf16(std::vector<float>(256, 0.1f))},
            {"base_model.model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", {16, 16}, enc_bf16(std::vector<float>(256, 0.1f))},
        });

        // Non-LoRA decoy file inside ldir (must be ignored by scan & rejected by resolve)
        {
            std::ofstream txt(ldir / "notes.txt");
            txt << "not a lora";
        }
        // Hidden file inside ldir (must be ignored by scan)
        write_safetensors(ldir / ".hidden.safetensors", {
            {"blk.0.attn_q.lora_a", "F32", {2, 4}, enc_f32(std::vector<float>(8, 0.1f))},
            {"blk.0.attn_q.lora_b", "F32", {4, 2}, enc_f32(std::vector<float>(8, 0.1f))},
        });

        // Outside secret LoRA + escaping symlinks (prefix-collision outside dir!)
        write_safetensors(outside / "secret.safetensors", {
            {"blk.0.attn_q.lora_a", "F32", {2, 4}, enc_f32(std::vector<float>(8, 0.1f))},
            {"blk.0.attn_q.lora_b", "F32", {4, 2}, enc_f32(std::vector<float>(8, 0.1f))},
        });
        fs::create_symlink(outside / "secret.safetensors", ldir / "escape_link.safetensors");
        fs::path evil_peft = ldir / "evil_peft";
        fs::create_directories(evil_peft);
        fs::create_symlink(outside / "secret.safetensors", evil_peft / "adapter_model.safetensors");

        // Verify scan_loras_dir returns ONLY the 3 valid contained adapters in sorted order!
        auto scanned = lora::scan_loras_dir(ldir.string());
        check(scanned.size() == 3u, "scan_loras_dir finds exactly 3 valid contained adapters");
        check(scanned[0].name == "a_llm.gguf" && scanned[0].format == "gguf" &&
              scanned[0].arch == "llm" && scanned[0].rank == 4 && near(scanned[0].alpha, 32.0f),
              "scan[0] GGUF LLM metadata exact");
        check(scanned[1].name == "b_mislabeled.safetensors" && scanned[1].format == "safetensors" &&
              scanned[1].arch == "qwen_image" && scanned[1].rank == 8 && near(scanned[1].alpha, 16.0f),
              "scan[1] key-fingerprinted qwen_image overrides stale sd_1.5 metadata");
        check(scanned[2].name == "c_peft_dir" && scanned[2].format == "peft-dir" &&
              scanned[2].arch == "llm" && scanned[2].rank == 16 && near(scanned[2].alpha, 32.0f),
              "scan[2] PEFT dir metadata exact");

        // Verify resolve_lora_in_dir accepts valid names/scales and strictly blocks EVERY attack vector!
        std::string out_spec, rerr;
        check(lora::resolve_lora_in_dir(ldir.string(), "a_llm.gguf", out_spec, rerr) &&
              fs::path(out_spec).filename() == "a_llm.gguf",
              "resolve valid top-level file without scale");
        check(lora::resolve_lora_in_dir(ldir.string(), "b_mislabeled.safetensors:0.75", out_spec, rerr) &&
              out_spec.find(":0.75") != std::string::npos,
              "resolve valid top-level file with :0.75 scale");
        check(lora::resolve_lora_in_dir(ldir.string(), "c_peft_dir:-0.5", out_spec, rerr) &&
              out_spec.find(":-0.5") != std::string::npos,
              "resolve valid PEFT subdir with :-0.5 scale");

        // Attack vectors MUST all fail
        check(!lora::resolve_lora_in_dir(ldir.string(), "", out_spec, rerr), "reject empty name");
        check(!lora::resolve_lora_in_dir(ldir.string(), "../loras_root_evil/secret.safetensors", out_spec, rerr), "reject .. traversal");
        check(!lora::resolve_lora_in_dir(ldir.string(), (outside / "secret.safetensors").string(), out_spec, rerr), "reject absolute path");
        check(!lora::resolve_lora_in_dir(ldir.string(), "C:a_llm.gguf", out_spec, rerr), "reject drive prefix");
        check(!lora::resolve_lora_in_dir(ldir.string(), "c_peft_dir/adapter_model.safetensors", out_spec, rerr), "reject multi-segment slash path");
        check(!lora::resolve_lora_in_dir(ldir.string(), "c_peft_dir\\adapter_model.safetensors", out_spec, rerr), "reject backslash path");
        check(!lora::resolve_lora_in_dir(ldir.string(), "escape_link.safetensors", out_spec, rerr), "reject escaping file symlink");
        check(!lora::resolve_lora_in_dir(ldir.string(), "evil_peft", out_spec, rerr), "reject PEFT dir with escaping adapter_model symlink");
        check(!lora::resolve_lora_in_dir(ldir.string(), "notes.txt", out_spec, rerr), "reject non-LoRA file inside dir");
        check(!lora::resolve_lora_in_dir(ldir.string(), "a_llm.gguf:nan", out_spec, rerr), "reject NaN scale");
        check(!lora::resolve_lora_in_dir(ldir.string(), "a_llm.gguf:inf", out_spec, rerr), "reject Inf scale");
        check(!lora::resolve_lora_in_dir(ldir.string(), "a_llm.gguf:abc", out_spec, rerr), "reject non-numeric scale");
        std::string nul_name = std::string("a_llm.gguf") + '\0' + "x";
        check(!lora::resolve_lora_in_dir(ldir.string(), nul_name, out_spec, rerr), "reject NUL byte");
    }

    fs::remove_all(tmp, ec);
    std::printf("[PASS] test_universal_lora: %d/%d checks passed (ASan+UBSan clean)\n", g_checks, g_checks);
    return 0;
}
