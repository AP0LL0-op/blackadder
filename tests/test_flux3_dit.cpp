// tests/test_flux3_dit.cpp — ASan+UBSan deterministic unit tests for BLACKADDER v2.2 FLUX.3-Image-Klein DiT
// Build & run:
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-missing-field-initializers -Ibuild -Isrc tests/test_flux3_dit.cpp -o build/test_flux3_dit -lvulkan -lpthread && ./build/test_flux3_dit
#include "embedded_spv.hpp"
#include "dit_flux3_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace orochi;

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol * (1.0f + std::max(std::fabs(a), std::fabs(b)));
}

static void wr_u32(std::ostream& os, uint32_t v) {
    uint8_t b[4] = {(uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
                    (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu)};
    os.write((const char*)b, 4);
}
static void wr_u64(std::ostream& os, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    os.write((const char*)b, 8);
}
static void wr_str(std::ostream& os, const std::string& s) {
    wr_u64(os, (uint64_t)s.size());
    os.write(s.data(), (std::streamsize)s.size());
}

static void write_synth_flux3_gguf(const std::string& path, bool include_ref_time_in) {
    std::ofstream os(path, std::ios::binary);
    os.write("GGUF", 4);
    wr_u32(os, 3u); // version
    std::vector<std::string> names = {
        "content_mode_blocks.image.0.attn_out.weight",
        "single_stream_modulations.txt.lin.weight"
    };
    if (include_ref_time_in) names.push_back("ref_time_in.in_layer.weight");
    wr_u64(os, (uint64_t)names.size()); // n_tensors
    wr_u64(os, 0u);                     // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        wr_str(os, names[i]);
        wr_u32(os, 2u);
        wr_u64(os, 4u);
        wr_u64(os, 4u);
        wr_u32(os, 0u); // F32
        wr_u64(os, (uint64_t)(i * 64u));
    }
    // Pad to 32B alignment + payload
    std::vector<uint8_t> pad(256, 0);
    os.write((const char*)pad.data(), (std::streamsize)pad.size());
}

int main() {
    // 1. Prompt wrap & mult-of-80 padding math
    {
        std::string w = flux3_prompt_wrap("tactical blackfish patch");
        check(w == "<|im_start|>user\ntactical blackfish patch<|im_end|>\n<|im_start|>assistant\n",
              "flux3 prompt wrap exact match");
        auto pad_len = [](int L) { return L + ((FLUX3_PAD_MULTIPLE - (L % FLUX3_PAD_MULTIPLE)) % FLUX3_PAD_MULTIPLE); };
        check(pad_len(1) == 80 && pad_len(80) == 80 && pad_len(81) == 160 && pad_len(160) == 160,
              "mult-of-80 right-padding arithmetic");
    }

    // 2. Exact ModelSamplingFlux(shift=1.93586, timesteps=10000) + simple_scheduler(steps)
    {
        auto s16 = flux3_build_sigmas(16, FLUX3_DEFAULT_SHIFT);
        check(s16.size() == 17, "sigmas length == steps + 1");
        check(near(s16[0], 1.0f, 1e-6f), "sigma[0] == 1.0");
        check(near(s16.back(), 0.0f, 1e-6f), "sigma[steps] == 0.0");
        // Verify exact step 8 (x=8 -> off=5000 -> idx=4999 -> t=5000/10000=0.5 -> exp(1.93586)/(exp(1.93586)+1))
        double em = std::exp((double)FLUX3_DEFAULT_SHIFT);
        float exp_mid = (float)(em / (em + 1.0));
        check(near(s16[8], exp_mid, 1e-6f), "exact ModelSamplingFlux midpoint at t=0.5");
        // Verify step 15 (x=15 -> off=9375 -> idx=624 -> t=625/10000=0.0625)
        float exp_last = (float)(em / (em + (1.0 / 0.0625 - 1.0)));
        check(near(s16[15], exp_last, 1e-6f), "exact ModelSamplingFlux final non-zero sigma");
        for (size_t i = 0; i + 1 < s16.size(); ++i) check(s16[i] > s16[i + 1], "sigmas strictly descending");
    }

    // 3. Exact timestep_embedding (time_factor=1000.0, cos first, sin second, max_period=10000)
    {
        std::vector<float> te0(256), te1(256);
        flux3_timestep_embed(0.0f, 256, te0.data());
        for (int j = 0; j < 128; ++j) {
            check(near(te0[(size_t)j], 1.0f, 1e-6f), "t=0 cos == 1");
            check(near(te0[(size_t)(128 + j)], 0.0f, 1e-6f), "t=0 sin == 0");
        }
        flux3_timestep_embed(0.5f, 256, te1.data());
        // j=0: freq=1.0, arg=0.5*1000=500.0
        check(near(te1[0], std::cos(500.0f), 1e-5f), "t=0.5 cos(500) exact (time_factor=1000)");
        check(near(te1[128], std::sin(500.0f), 1e-5f), "t=0.5 sin(500) exact (time_factor=1000)");
        // j=64: freq=exp(-log(10000)*0.5)=1/100=0.01, arg=500*0.01=5.0
        check(near(te1[64], std::cos(5.0f), 1e-5f), "t=0.5 j=64 cos(5.0) exact");
        check(near(te1[192], std::sin(5.0f), 1e-5f), "t=0.5 j=64 sin(5.0) exact");
    }

    // 4. Exact 4-axis EmbedND IDs & interleaved RoPE norm preservation
    {
        auto img = flux3_image_ids(4, 6, 0.0f, 0.5f);
        check(img.size() == 24, "image_ids count == H*W");
        check(near(img[0][0], 0.0f) && near(img[0][1], 0.0f) && near(img[0][2], 0.0f) && near(img[0][3], 0.0f),
              "img(0,0) id == (0,0,0,0)");
        // row=3, col=5 -> (0, 1.5, 2.5, 0)
        check(near(img[23][0], 0.0f) && near(img[23][1], 1.5f) && near(img[23][2], 2.5f) && near(img[23][3], 0.0f),
              "img(3,5) id == (0, 1.5, 2.5, 0) with 0.5 scale");

        auto refs = flux3_ref_ids({{2, 2}, {2, 3}}, 0.5f);
        check(refs.size() == 10, "ref_ids total length");
        check(near(refs[0][3], -1.0f) && near(refs[4][3], -2.0f), "ref l-axis == -1, -2");

        auto txt = flux3_text_ids(5);
        check(txt.size() == 5 && near(txt[4][3], 4.0f) && near(txt[4][1], 0.0f), "text_ids (0,0,0,k)");

        const int axes[4] = {32, 32, 32, 32};
        std::vector<float> rope_cs;
        flux3_build_rope_table(img, axes, 10000.0f, rope_cs);
        check(rope_cs.size() == 24u * 128u, "rope table size == T * 128");
        // Verify rotation preserves L2 norm for every token & matches explicit (cos, sin) at axis 1 j=0 (row=3 -> ang=1.5)
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> v(128), rot(128);
        for (float& x : v) x = dist(rng);
        flux3_rope_apply_ref(v.data(), rope_cs.data() + 23u * 128u, rot.data(), 128);
        double n_in = 0.0, n_out = 0.0;
        for (int i = 0; i < 128; ++i) { n_in += (double)v[(size_t)i] * v[(size_t)i]; n_out += (double)rot[(size_t)i] * rot[(size_t)i]; }
        check(near((float)n_in, (float)n_out, 1e-5f), "4-axis interleaved RoPE preserves L2 norm");
        // Axis 1 starts at float index 32 (pair 16): ang = 1.5 * 1.0 = 1.5
        check(near(rope_cs[23u * 128u + 32u], std::cos(1.5f), 1e-6f) &&
              near(rope_cs[23u * 128u + 33u], std::sin(1.5f), 1e-6f),
              "4-axis RoPE axis-1 pair-0 exact (cos 1.5, sin 1.5)");
    }

    // 5. AdaLN-Zero (shift+scale), Packed SwiGLU (gate first, up second), and RAW-gate Parallel Residual (NO tanh!)
    {
        constexpr int H = 16;
        std::vector<float> x(H), shift(H), scale(H), y(H);
        for (int i = 0; i < H; ++i) {
            x[(size_t)i] = (float)(i - 7);
            shift[(size_t)i] = 0.25f * (float)i;
            scale[(size_t)i] = 0.1f * (float)(i - 3);
        }
        flux3_adaln_modulate_ref(x.data(), shift.data(), scale.data(), y.data(), H, 1e-6f);
        double mean = 0.0; for (float v : x) mean += v; mean /= H;
        double var = 0.0;  for (float v : x) { double d = v - mean; var += d * d; }
        float inv = 1.0f / std::sqrt((float)(var / H) + 1e-6f);
        for (int i = 0; i < H; ++i) {
            float exp_y = ((x[(size_t)i] - (float)mean) * inv) * (1.0f + scale[(size_t)i]) + shift[(size_t)i];
            check(near(y[(size_t)i], exp_y, 1e-5f), "AdaLN LayerNorm*(1+scale)+shift exact");
        }

        // Packed SwiGLU: gate = [0..3], up = [4..7]
        float mlp[8] = {1.0f, -2.0f, 0.0f, 3.0f, 2.0f, 5.0f, 7.0f, -1.0f};
        float sg[4]{};
        flux3_swiglu_packed_ref(mlp, sg, 4);
        check(near(sg[0], flux3_silu(1.0f) * 2.0f, 1e-6f), "SwiGLU gate*up [0]");
        check(near(sg[1], flux3_silu(-2.0f) * 5.0f, 1e-6f), "SwiGLU gate*up [1]");
        check(near(sg[2], 0.0f, 1e-6f), "SwiGLU gate*up [2]");
        check(near(sg[3], flux3_silu(3.0f) * (-1.0f), 1e-6f), "SwiGLU gate*up [3]");

        // Parallel residual with gate = 2.5 (> 1.0 to explicitly prove NO tanh clamping!)
        float px[2] = {1.0f, -1.0f}, pa[2] = {0.5f, 1.0f}, pm[2] = {1.5f, -0.5f}, pg[2] = {2.5f, -3.0f}, po[2]{};
        flux3_parallel_residual_ref(px, pa, pm, pg, po, 2);
        check(near(po[0], 1.0f + (0.5f + 1.5f) * 2.5f, 1e-6f), "Parallel residual raw gate=2.5 (no tanh)");
        check(near(po[1], -1.0f + (1.0f - 0.5f) * (-3.0f), 1e-6f), "Parallel residual raw gate=-3.0 (no tanh)");
    }

    // 6. 1x1 patchify <-> unpatchify roundtrip
    {
        constexpr int C = 128, H = 4, W = 5;
        std::vector<float> lat((size_t)C * H * W), tok, back;
        for (size_t i = 0; i < lat.size(); ++i) lat[i] = std::sin((float)i * 0.13f);
        flux3_patchify_1x1(lat.data(), C, H, W, tok);
        flux3_unpatchify_1x1(tok.data(), C, H, W, back);
        check(back == lat, "1x1 patchify <-> unpatchify bit-exact roundtrip");
    }

    // 7. LoRA alias mapping (Diffusers flux3-klein-angles AND Comfy flux3-klein-consistency)
    {
        auto has = [](const std::vector<std::string>& v, const std::string& target) {
            return std::find(v.begin(), v.end(), target) != v.end();
        };
        auto a1 = flux3_lora_aliases("content_mode_blocks.image.2.q_proj.weight");
        check(has(a1, "content_mode_blocks.image.2.q_proj.weight"), "direct GGUF alias");
        check(has(a1, "diffusion_model.content_mode_blocks.image.2.q_proj.weight"), "Comfy consistency LoRA alias");
        check(has(a1, "transformer.mode_blocks.image.2.attn.to_q.weight"), "Diffusers angles LoRA alias (q_proj)");

        auto a2 = flux3_lora_aliases("content_mode_blocks.image_cond.4.attn_out.weight");
        check(has(a2, "transformer.mode_blocks.image_cond.4.attn.to_out.0.weight"), "Diffusers angles LoRA alias (image_cond attn_out)");

        auto a3 = flux3_lora_aliases("single_blocks.27.mlp_in.weight");
        check(has(a3, "diffusion_model.single_blocks.27.mlp_in.weight"), "Comfy single_blocks mlp_in alias");
        check(has(a3, "transformer.single_transformer_blocks.27.ff.linear_in.weight"), "Diffusers single_blocks ff.linear_in alias");

        auto a4 = flux3_lora_aliases("txt_mode_blocks.0.mlp_out.weight");
        check(has(a4, "transformer.txt_mode_blocks.0.ff.linear_out.weight"), "Diffusers txt_mode_blocks ff.linear_out alias");
    }

    // 8. Synthetic GGUF auto-detection (SD flow_map vs Base vs non-Flux3)
    {
        const std::string p_sd   = "/tmp/test_flux3_sd.gguf";
        const std::string p_base = "/tmp/test_flux3_base.gguf";
        write_synth_flux3_gguf(p_sd, true);
        write_synth_flux3_gguf(p_base, false);
        check(is_flux3_dit_gguf(p_sd),   "detect Flux3-SD GGUF");
        check(is_flux3_dit_gguf(p_base), "detect Flux3-Base GGUF");
        check(!is_flux3_dit_gguf("/tmp/nonexistent_flux3.gguf"), "reject nonexistent GGUF");

        gguf::GgufIndex idx_sd, idx_base;
        check(gguf::parse_single_gguf_header(p_sd, 0, false, idx_sd) &&
              idx_sd.has_tensor("ref_time_in.in_layer.weight"), "SD has ref_time_in -> flow_map=true");
        check(gguf::parse_single_gguf_header(p_base, 0, false, idx_base) &&
              !idx_base.has_tensor("ref_time_in.in_layer.weight"), "Base lacks ref_time_in -> flow_map=false");
        std::remove(p_sd.c_str());
        std::remove(p_base.c_str());
    }

    // 9. End-to-end FP32 JIT LoRA row-fusion test stacking Diffusers (angles) + Comfy (consistency) LoRAs simultaneously!
    {
        auto write_st_lora = [](const std::string& path, const std::string& key_prefix,
                                const std::vector<float>& A, const std::vector<float>& B, int r, int M, int K) {
            size_t ab = A.size() * 4u, bb = B.size() * 4u;
            std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"},"
                              "\"" + key_prefix + ".lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" +
                              std::to_string(r) + "," + std::to_string(K) + "],\"data_offsets\":[0," +
                              std::to_string(ab) + "]},"
                              "\"" + key_prefix + ".lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" +
                              std::to_string(M) + "," + std::to_string(r) + "],\"data_offsets\":[" +
                              std::to_string(ab) + "," + std::to_string(ab + bb) + "]}}";
            std::ofstream os(path, std::ios::binary);
            wr_u64(os, (uint64_t)hdr.size());
            os.write(hdr.data(), (std::streamsize)hdr.size());
            os.write((const char*)A.data(), (std::streamsize)ab);
            os.write((const char*)B.data(), (std::streamsize)bb);
        };
        const std::string lp1 = "/tmp/test_flux3_angles_lora.safetensors";
        const std::string lp2 = "/tmp/test_flux3_consist_lora.safetensors";
        // r=2, M=4, K=4; alpha defaults to r -> base_scale = 1.0
        std::vector<float> A1 = {1.0f, 2.0f, 0.0f, -1.0f,   0.5f, 0.0f, 1.0f, 2.0f};
        std::vector<float> B1 = {1.0f, 0.0f,   0.0f, 2.0f,  1.0f, 1.0f,  -1.0f, 0.5f};
        std::vector<float> A2 = {0.0f, 1.0f, 1.0f, 0.0f,    1.0f, 0.0f, 0.0f, 1.0f};
        std::vector<float> B2 = {2.0f, 1.0f,   0.5f, 0.0f,  0.0f, 1.0f,   1.0f, -1.0f};
        write_st_lora(lp1, "transformer.mode_blocks.image.0.attn.to_q", A1, B1, 2, 4, 4);
        write_st_lora(lp2, "diffusion_model.content_mode_blocks.image.0.q_proj", A2, B2, 2, 4, 4);

        lora::LoraSet ls;
        std::string lerr;
        check(ls.load_all({lp1 + ":0.5", lp2 + ":1.0"}, lerr), "load stacked Diffusers + Comfy Flux3 LoRAs");
        auto aliases = flux3_lora_aliases("content_mode_blocks.image.0.q_proj.weight");
        std::vector<std::string> matched;
        for (const auto& a : aliases) if (ls.has_gguf_target(a)) matched.push_back(a);
        check(matched.size() == 2u, "both Diffusers AND Comfy LoRA aliases matched for stacking");

        // Verify row 0: W0 = [10,10,10,10] + 0.5*(B1[0]*A1) + 1.0*(B2[0]*A2)
        // B1[0]=(1,0) -> B1[0]*A1 = (1,2,0,-1) -> *0.5 = (0.5, 1.0, 0.0, -0.5)
        // B2[0]=(2,1) -> B2[0]*A2 = (1,2,2,1)  -> *1.0 = (1.0, 2.0, 2.0, 1.0)
        // Expected = (11.5, 13.0, 12.0, 10.5)
        float row0[4] = {10.0f, 10.0f, 10.0f, 10.0f};
        for (const auto& lk : matched) ls.apply_row_gguf(lk, 0, 4, row0);
        check(near(row0[0], 11.5f, 1e-5f) && near(row0[1], 13.0f, 1e-5f) &&
              near(row0[2], 12.0f, 1e-5f) && near(row0[3], 10.5f, 1e-5f),
              "stacked Diffusers + Comfy FP32 JIT LoRA row fusion exact");
        std::remove(lp1.c_str());
        std::remove(lp2.c_str());
    }

    // 10. Embedded SPIR-V blob check
    {
        check(flux3_dit_ops_spv_len >= 20 && (flux3_dit_ops_spv_len % 4u) == 0u, "flux3_dit_ops_spv embedded size");
        uint32_t magic = 0;
        std::memcpy(&magic, flux3_dit_ops_spv, 4);
        check(magic == 0x07230203u, "flux3_dit_ops_spv SPIR-V magic");
    }

    std::printf("[PASS] test_flux3_dit: %d/%d checks passed (ASan+UBSan clean)\n", g_checks, g_checks);
    return 0;
}
