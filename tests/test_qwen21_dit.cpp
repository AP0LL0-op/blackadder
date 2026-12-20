// test_qwen21_dit.cpp — Deterministic unit tests for BLACKADDER v2.1 Qwen-Image-2.1 DiT
// Build & run with ASan+UBSan:
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-missing-field-initializers -Ibuild -Isrc tests/test_qwen21_dit.cpp -o build/test_qwen21_dit -lvulkan -lpthread && ./build/test_qwen21_dit
#include "dit_qwen21_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
    return std::fabs(a - b) <= tol;
}

static void write_u64_le(std::ostream& os, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    os.write((const char*)b, 8);
}

int main() {
    // 1. Exact prompt template (conditioner.hpp:2560-2615)
    {
        std::string p_norm = qwen21_prompt_wrap("cybernetic black viper");
        std::string exp = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                          "<|im_start|>user\ncybernetic black viper<|im_end|>\n<|im_start|>assistant\n";
        check(p_norm == exp, "prompt wrap exact match");
        std::string p_empty = qwen21_prompt_wrap("");
        std::string exp_e = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                            "<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n";
        check(p_empty == exp_e, "empty prompt wrap uses single space");
    }

    // 2. Exact FluxScheduler resolution-dependent sigmas + DiscreteFlow sigma_to_t
    {
        check(near(qwen21_flux_mu(256), 0.5f, 1e-6f), "mu at 256 == 0.5");
        check(near(qwen21_flux_mu(4096), 1.15f, 1e-6f), "mu at 4096 == 1.15");
        auto s512 = qwen21_build_sigmas(20, 32 * 32); // 512x512 -> 1024 latent tokens
        auto s1024 = qwen21_build_sigmas(20, 64 * 64); // 1024x1024 -> 4096 latent tokens
        check(s512.size() == 21 && s1024.size() == 21, "sigmas length == steps + 1");
        check(near(s512[0], 1.0f, 1e-6f) && near(s512.back(), 0.0f, 1e-6f), "sigma endpoints 1.0 -> 0.0");
        check(s1024[10] > s512[10], "higher resolution shifts sigmas upward");
        // Verify exact closed-form midpoint at t=0.5 for 1024x1024 (mu=1.15)
        float exp_mid = std::exp(1.15f) / (std::exp(1.15f) + 1.0f);
        check(near(s1024[10], exp_mid, 1e-6f), "exact FluxScheduler midpoint at 1024x1024");
        // Verify mu override works
        auto s_ov = qwen21_build_sigmas(10, 1024, 0.5f, 1.15f, 0.8f);
        check(near(s_ov[5], std::exp(0.8f) / (std::exp(0.8f) + 1.0f), 1e-6f), "mu override midpoint");
        // Verify DiscreteFlowDenoiser sigma_to_t = sigma * 1000.0f
        check(near(qwen21_sigma_to_t(0.75f), 750.0f, 1e-5f), "DiscreteFlow sigma_to_t sign");
        // Verify strictly monotonic descending
        for (size_t i = 0; i + 1 < s1024.size(); ++i) check(s1024[i] > s1024[i + 1], "sigmas strictly descending");
    }

    // 3. Exact Qwen21Layout (T2I + Edit with ref image + error check)
    {
        auto t2i = Qwen21Layout::build(13, {}, {{32, 32}});
        check(t2i.segments.size() == 2, "T2I has 2 segments (text, target)");
        check(t2i.prefix_length == 13, "T2I prefix_length == text_len");
        check(t2i.positions.size() == 13 + 1024, "T2I total positions");
        check(t2i.segments[0].image_index == -1 && t2i.segments[0].start == 0 && t2i.segments[0].end == 13, "T2I seg 0 text");
        check(t2i.segments[1].image_index == 0 && t2i.segments[1].start == 13 && t2i.segments[1].end == 1037, "T2I seg 1 img");
        check(near(t2i.positions[5][0], 5.0f) && near(t2i.positions[5][1], 5.0f) && near(t2i.positions[5][2], 5.0f), "text pos (p,p,p)");
        check(near(t2i.positions[13][0], 13.0f) && near(t2i.positions[13][1], -16.0f) && near(t2i.positions[13][2], -16.0f), "img top-left centered");
        check(near(t2i.positions[13 + 1023][0], 13.0f) && near(t2i.positions[13 + 1023][1], 15.0f) && near(t2i.positions[13 + 1023][2], 15.0f), "img bottom-right centered");

        // Edit layout: 5 text + 256 ref vision tokens (= 32x32 latent = 1024 tokens) + 7 text + 32x32 target
        std::vector<int32_t> slots(5 + 256 + 7, 0);
        for (int i = 5; i < 5 + 256; ++i) slots[(size_t)i] = 1;
        auto edit = Qwen21Layout::build((int64_t)slots.size(), slots, {{32, 32}, {32, 32}});
        check(edit.segments.size() == 4, "Edit has 4 segments (txt, ref, txt, target)");
        check(edit.prefix_length == 5 + 1024 + 7, "Edit prefix length includes ref image");
        // Check frame index jumps: text 0..4 -> p=5, ref p=5 (max(32,32)=32) -> p=37, text 37..43 -> p=44, target p=44
        check(near(edit.positions[5][0], 5.0f), "Edit ref starts at p=5");
        check(near(edit.positions[5 + 1024][0], 37.0f), "Edit post-ref text starts at p=37");
        check(near(edit.positions[edit.prefix_length][0], 44.0f), "Edit target starts at p=44");

        // Mismatched ref slot count must throw
        bool threw = false;
        try { (void)Qwen21Layout::build(10, {}, {{32, 32}, {32, 32}}); } catch (const std::exception&) { threw = true; }
        check(threw, "missing ref slots throws");
    }

    // 4. Exact 3-axis Qwen-Image-2.1 RoPE (axes_dim={16,56,56}, theta=10000)
    {
        const int axes[3] = {16, 56, 56};
        std::vector<std::array<float, 3>> pos = {{0.0f, 0.0f, 0.0f}, {7.0f, -12.0f, 15.0f}};
        std::vector<float> cs;
        qwen21_build_rope_table(pos, axes, 10000.0f, cs);
        check(cs.size() == 2 * 128, "RoPE table size == T * 128");
        // pos=0 is identity (cos=1, sin=0)
        for (int k = 0; k < 64; ++k) {
            check(near(cs[(size_t)k * 2 + 0], 1.0f, 1e-6f), "pos 0 cos==1");
            check(near(cs[(size_t)k * 2 + 1], 0.0f, 1e-6f), "pos 0 sin==0");
        }
        // Check exact angles on each axis (pair 3 -> axis 0, pair 8+5=13 -> axis 1, pair 8+28+9=45 -> axis 2)
        float a0 = 7.0f / std::pow(10000.0f, (2.0f * 3.0f) / 16.0f);
        float a1 = -12.0f / std::pow(10000.0f, (2.0f * 5.0f) / 56.0f);
        float a2 = 15.0f / std::pow(10000.0f, (2.0f * 9.0f) / 56.0f);
        check(near(cs[128 + 3 * 2 + 0], std::cos(a0), 1e-6f) && near(cs[128 + 3 * 2 + 1], std::sin(a0), 1e-6f), "RoPE axis 0 exact");
        check(near(cs[128 + 13 * 2 + 0], std::cos(a1), 1e-6f) && near(cs[128 + 13 * 2 + 1], std::sin(a1), 1e-6f), "RoPE axis 1 exact");
        check(near(cs[128 + 45 * 2 + 0], std::cos(a2), 1e-6f) && near(cs[128 + 45 * 2 + 1], std::sin(a2), 1e-6f), "RoPE axis 2 exact");

        // Norm preservation under interleaved rotation
        std::vector<float> x(128), y(128);
        double n0 = 0.0, n1 = 0.0;
        for (int i = 0; i < 128; ++i) { x[(size_t)i] = std::sin((float)i * 0.7f + 0.3f); n0 += x[(size_t)i] * x[(size_t)i]; }
        qwen21_apply_rope_ref(x.data(), cs.data() + 128, y.data(), 128);
        for (int i = 0; i < 128; ++i) n1 += y[(size_t)i] * y[(size_t)i];
        check(std::fabs(n0 - n1) < 1e-4, "RoPE preserves L2 norm");
        // Verify exact interleaved pair 0 rotation sign vs Rope::apply_rope
        float c0 = cs[128], s0 = cs[129];
        check(near(y[0], x[0] * c0 - x[1] * s0, 1e-6f) && near(y[1], x[0] * s0 + x[1] * c0, 1e-6f), "RoPE interleaved sign exact");
    }

    // 5. Shared modulation.1 slicing (row 0 target, row 1 prefix; (1+scale) & tanh(gate), no shift)
    {
        const int H = 4, T = 3, pfx = 1;
        std::vector<float> mod(2 * 4 * H, 0.0f);
        for (int r = 0; r < 2; ++r)
            for (int sl = 0; sl < 4; ++sl)
                for (int i = 0; i < H; ++i)
                    mod[(size_t)((r * 4 + sl) * H + i)] = (float)(r + 1) * 0.1f + (float)sl * 0.25f + (float)i * 0.01f;
        std::vector<float> x(T * H, 2.0f), out(T * H, 0.0f);
        qwen21_modulate_ref(x.data(), mod.data(), 0, T, pfx, H, false, out.data());
        // Row 0 is prefix -> uses mod row 1 slot 0; rows 1,2 are target -> mod row 0 slot 0
        check(near(out[0], 2.0f * (1.0f + 0.2f), 1e-6f), "prefix scale uses row 1");
        check(near(out[H], 2.0f * (1.0f + 0.1f), 1e-6f), "target scale uses row 0");
        qwen21_modulate_ref(x.data(), mod.data(), 3, T, pfx, H, true, out.data());
        check(near(out[0], 2.0f * std::tanh(0.2f + 0.75f), 1e-6f), "prefix gate uses row 1 tanh");
        check(near(out[2 * H], 2.0f * std::tanh(0.1f + 0.75f), 1e-6f), "target gate uses row 0 tanh");
    }

    // 6. ZeroCenterRMSNorm, LayerNorm (no affine), GELU, 1x1 patchify/unpatchify
    {
        const float x4[4] = {1.0f, 3.0f, -1.0f, -3.0f};
        const float w4[4] = {0.5f, -0.5f, 0.0f, 1.0f};
        float o4[4]{};
        qwen21_zero_center_rmsnorm(x4, w4, o4, 4, 1e-6f);
        float rms = std::sqrt((1.0f + 9.0f + 1.0f + 9.0f) / 4.0f + 1e-6f);
        check(near(o4[0], (1.0f / rms) * 1.5f, 1e-5f) && near(o4[1], (3.0f / rms) * 0.5f, 1e-5f), "ZeroCenterRMSNorm (1+w)");
        qwen21_layernorm_no_affine(x4, o4, 4, 1e-6f);
        check(near(o4[0] + o4[1] + o4[2] + o4[3], 0.0f, 1e-5f), "LayerNorm zero mean");
        check(near(qwen21_gelu(0.0f), 0.0f, 1e-6f) && near(qwen21_gelu(2.0f), 1.9545977f, 1e-4f), "GELU tanh match");

        std::vector<float> lat(64 * 4 * 6), tok, rt;
        for (size_t i = 0; i < lat.size(); ++i) lat[i] = (float)i * 0.125f - 10.0f;
        qwen21_patchify_1x1(lat.data(), 64, 4, 6, tok);
        qwen21_unpatchify_1x1(tok.data(), 64, 4, 6, rt);
        check(rt == lat, "1x1 patchify/unpatchify exact round-trip");
    }

    // 7. CFG combine + Euler update
    {
        const float vc[4] = {2.0f, -1.0f, 5.0f, 0.5f};
        const float vu[4] = {0.0f,  1.0f, 1.0f, 0.5f};
        float vg[4]{};
        qwen21_cfg_combine(vc, vu, 4.0f, vg, 4);
        check(near(vg[0], 8.0f) && near(vg[1], -7.0f) && near(vg[2], 17.0f) && near(vg[3], 0.5f), "CFG v_u + cfg*(v_c - v_u)");
        float x = 1.0f, s0 = 1.0f, s1 = 0.8f;
        x += (s1 - s0) * vg[0];
        check(near(x, 1.0f - 0.2f * 8.0f, 1e-6f), "Euler step sign");
    }

    // 8. FP16 KV prefix-cache pack/unpack accuracy & clamp
    {
        const float tests[] = {0.0f, -0.0f, 1e-4f, 0.123456f, -3.14159f, 42.5f, 500.0f, -10000.0f};
        for (float v : tests) {
            float u = qwen21_unpack_f16(qwen21_pack_f16(v));
            float rel = (std::fabs(v) > 1e-6f) ? std::fabs(u - v) / std::fabs(v) : std::fabs(u - v);
            check(rel < 1e-3f, "FP16 KV pack/unpack relative error < 1e-3");
        }
        check(near(qwen21_unpack_f16(qwen21_pack_f16(1e9f)), 65000.0f, 64.0f), "FP16 KV clamps +overflow");
        check(near(qwen21_unpack_f16(qwen21_pack_f16(-1e9f)), -65000.0f, 64.0f), "FP16 KV clamps -overflow");
    }

    // 9. ComfyUI LoRA key mapping + synthetic BF16 DoRA gate_up split + blend identity check
    {
        check(lora::hf_to_gguf_tensor_name("diffusion_model.transformer_blocks.0.attn.to_q") == "transformer_blocks.0.attn.to_q.weight", "ComfyUI to_q map");
        check(lora::hf_to_gguf_tensor_name("diffusion_model.transformer_blocks.31.attn.to_out.0") == "transformer_blocks.31.attn.to_out.0.weight", "ComfyUI to_out.0 map");
        check(lora::hf_to_gguf_tensor_name("transformer_blocks.5.img_mlp.gate_layer") == "transformer_blocks.5.img_mlp.gate_layer.weight", "bare transformer_blocks map");
        check(lora::hf_to_gguf_tensor_name("lora_unet_transformer_blocks_7_img_mlp_out") == "transformer_blocks.7.img_mlp.out.weight", "lora_unet map");

        // Create temporary BF16 ComfyUI DoRA safetensors: gate_up [M=4, K=2, r=1] + dora_scale [4, 1]
        std::string tmp_st = "build/test_qwen21_dora.safetensors";
        std::vector<uint16_t> A = {f32_to_bf16(1.0f), f32_to_bf16(0.0f)}; // [1, 2]
        std::vector<uint16_t> B = {f32_to_bf16(1.0f), f32_to_bf16(0.0f), f32_to_bf16(0.0f), f32_to_bf16(2.0f)}; // [4, 1]
        std::vector<uint16_t> D = {f32_to_bf16(4.0f), f32_to_bf16(1.0f), f32_to_bf16(1.0f), f32_to_bf16(6.0f)}; // [4, 1]
        std::string hdr = "{"
            "\"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_A.weight\":{\"dtype\":\"BF16\",\"shape\":[1,2],\"data_offsets\":[0,4]},"
            "\"diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight\":{\"dtype\":\"BF16\",\"shape\":[4,1],\"data_offsets\":[4,12]},"
            "\"diffusion_model.transformer_blocks.0.img_mlp.gate_up.dora_scale\":{\"dtype\":\"BF16\",\"shape\":[4,1],\"data_offsets\":[12,20]}"
            "}";
        {
            std::ofstream os(tmp_st, std::ios::binary);
            check(os.good(), "open temp safetensors");
            write_u64_le(os, (uint64_t)hdr.size());
            os.write(hdr.data(), (std::streamsize)hdr.size());
            os.write((const char*)A.data(), 4);
            os.write((const char*)B.data(), 8);
            os.write((const char*)D.data(), 8);
        }

        // Verify scale = 1.0 exact DoRA decomposition & gate_up split
        {
            lora::LoraSet ls;
            std::string err;
            check(ls.load_all({tmp_st}, err), "load synthetic ComfyUI DoRA");
            check(ls.has_gguf_target("transformer_blocks.0.img_mlp.gate_layer.weight"), "split gate_layer target");
            check(ls.has_gguf_target("transformer_blocks.0.img_mlp.proj.weight"), "split proj target");
            float g_row[2] = {1.0f, 0.0f}; // + B[0]*A = [2.0, 0.0], norm=2.0, dora_scale=4.0 -> [4.0, 0.0]
            ls.apply_row_gguf("transformer_blocks.0.img_mlp.gate_layer.weight", 0, 2, g_row);
            check(near(g_row[0], 4.0f, 1e-4f) && near(g_row[1], 0.0f, 1e-4f), "DoRA gate_layer row 0 exact");
            float p_row[2] = {1.0f, 0.0f}; // + B[3]*A = [3.0, 0.0], norm=3.0, dora_scale=6.0 -> [6.0, 0.0]
            ls.apply_row_gguf("transformer_blocks.0.img_mlp.proj.weight", 1, 2, p_row);
            check(near(p_row[0], 6.0f, 1e-4f) && near(p_row[1], 0.0f, 1e-4f), "DoRA proj row 1 exact");
        }
        // Verify scale = 0.0 exact identity and scale = 0.5 linear blend
        {
            lora::LoraSet ls0; std::string err;
            check(ls0.load_all({tmp_st + ":0.0"}, err), "load DoRA scale=0.0");
            float r0[2] = {1.0f, 0.5f};
            ls0.apply_row_gguf("transformer_blocks.0.img_mlp.gate_layer.weight", 0, 2, r0);
            check(near(r0[0], 1.0f, 1e-6f) && near(r0[1], 0.5f, 1e-6f), "DoRA scale=0.0 identity");

            lora::LoraSet ls5;
            check(ls5.load_all({tmp_st + ":0.5"}, err), "load DoRA scale=0.5");
            float r5[2] = {1.0f, 0.0f}; // base=1, dora=4 -> 1 + 0.5*(4-1) = 2.5
            ls5.apply_row_gguf("transformer_blocks.0.img_mlp.gate_layer.weight", 0, 2, r5);
            check(near(r5[0], 2.5f, 1e-4f) && near(r5[1], 0.0f, 1e-4f), "DoRA scale=0.5 blend");
        }
        std::remove(tmp_st.c_str());
    }

    // 10. PNG RGBA & RGB encoder sanity + in-memory decode round-trip
    {
        uint8_t px[4 * 4 * 4]{};
        for (size_t i = 0; i < 16; ++i) { px[i * 4] = 10; px[i * 4 + 1] = 200; px[i * 4 + 2] = 90; px[i * 4 + 3] = 128; }
        auto p_rgb = qwen21_encode_png_rgba(4, 4, px, false);
        auto p_rgba = qwen21_encode_png_rgba(4, 4, px, true);
        check(p_rgb.size() > 33 && p_rgb[25] == 2, "RGB PNG color type == 2");
        check(p_rgba.size() > p_rgb.size() && p_rgba[25] == 6, "RGBA PNG color type == 6");
        std::vector<uint8_t> dec;
        std::string derr;
        check(qwen21_load_image_rgba_mem(p_rgba.data(), p_rgba.size(), 4, 4, dec, derr), "in-memory RGBA PNG decode");
        check(dec.size() == 64 && dec[0] == 10 && dec[1] == 200 && dec[2] == 90 && dec[3] == 128, "in-memory RGBA pixel exact");
    }

    std::printf("[PASS] test_qwen21_dit: %d/%d checks passed\n", g_checks, g_checks);
    return 0;
}
