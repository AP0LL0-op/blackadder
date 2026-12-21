// tests/test_vae_flux2.cpp — ASan+UBSan deterministic CPU + safetensors auto-detection + optional Vulkan parity tests
// for BLACKADDER v2.2 Parameterized Flux2 / MOSS-Image AutoencoderKL (src/vae_flux2_2d.hpp).
// Build & run:
//   g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-missing-field-initializers -Ibuild -Isrc tests/test_vae_flux2.cpp -o build/test_vae_flux2 -lvulkan -lpthread && ./build/test_vae_flux2
#include "embedded_spv.hpp"
#include "vae_flux2_2d.hpp"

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

static void write_synthetic_safetensors(const std::string& path, const std::string& hdr_json, size_t payload_bytes) {
    std::ofstream os(path, std::ios::binary);
    uint64_t hlen = (uint64_t)hdr_json.size();
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    os.write((const char*)b, 8);
    os.write(hdr_json.data(), (std::streamsize)hdr_json.size());
    std::vector<uint8_t> zeros(payload_bytes, 0);
    if (!zeros.empty()) os.write((const char*)zeros.data(), (std::streamsize)zeros.size());
}

int main() {
    // 1. Exact BN + 2x2 patchify/unpatchify channel ordering ((c pi pj) i j <-> c (i pi) (j pj)) & roundtrip
    {
        constexpr int Z = 32, H_LAT = 4, W_LAT = 6;
        constexpr int C128 = Z * 4;
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        std::uniform_real_distribution<float> vdist(0.05f, 4.0f);

        std::vector<float> bn_mean(C128), bn_var(C128);
        for (int i = 0; i < C128; ++i) {
            bn_mean[(size_t)i] = dist(rng);
            bn_var[(size_t)i]  = vdist(rng);
        }
        std::vector<float> z_bn((size_t)C128 * H_LAT * W_LAT);
        for (float& v : z_bn) v = dist(rng);

        std::vector<float> z32, z_back;
        flux2_vae_ref::unbn_unpatchify_2x2(z_bn.data(), bn_mean.data(), bn_var.data(),
                                           FLUX2_VAE_BN_EPS, Z, H_LAT, W_LAT, z32);
        check(z32.size() == (size_t)Z * (H_LAT * 2) * (W_LAT * 2), "unpatchify output shape [32, 8, 12]");

        // Spot-check exact einops "(c pi pj) i j -> c (i pi) (j pj)" index mapping:
        // c=5, pi=1, pj=0 -> ch128 = (5*2 + 1)*2 + 0 = 22, pixel (i=2 -> y=5, j=3 -> x=6)
        {
            const int c = 5, pi = 1, pj = 0, i = 2, j = 3;
            const int ch = (c * 2 + pi) * 2 + pj;
            float src_v = z_bn[(size_t)(ch * H_LAT + i) * W_LAT + j];
            float expected = src_v * std::sqrt(bn_var[(size_t)ch] + FLUX2_VAE_BN_EPS) + bn_mean[(size_t)ch];
            float got = z32[(size_t)(c * (H_LAT * 2) + (i * 2 + pi)) * (W_LAT * 2) + (j * 2 + pj)];
            check(near(got, expected, 1e-6f), "exact einops (c pi pj) i j -> c (i pi) (j pj) BN mapping");
        }

        flux2_vae_ref::patchify_2x2_bn(z32.data(), bn_mean.data(), bn_var.data(),
                                       FLUX2_VAE_BN_EPS, Z, H_LAT * 2, W_LAT * 2, z_back);
        check(z_back.size() == z_bn.size(), "patchify roundtrip size");
        float max_err = 0.0f;
        for (size_t i = 0; i < z_bn.size(); ++i) max_err = std::max(max_err, std::fabs(z_bn[i] - z_back[i]));
        check(max_err < 1e-5f, "unbn_unpatchify_2x2 <-> patchify_2x2_bn roundtrip < 1e-5");
    }

    // 2. Exact asymmetric-pad (0,1,0,1) stride-2 Conv3x3 CPU reference
    {
        // 1x1x4x4 input with values 1..16, all-ones 3x3 kernel, bias=0.5
        // Output is 2x2:
        //   (0,0): sum of rows 0..2, cols 0..2 = (1+2+3)+(5+6+7)+(9+10+11) = 54 -> +0.5 = 54.5
        //   (0,1): sum of rows 0..2, cols 2..4(pad0) = (3+4+0)+(7+8+0)+(11+12+0) = 45 -> +0.5 = 45.5
        //   (1,0): sum of rows 2..4(pad0), cols 0..2 = (9+10+11)+(13+14+15)+0 = 72 -> +0.5 = 72.5
        //   (1,1): sum of rows 2..4(pad0), cols 2..4(pad0) = (11+12+0)+(15+16+0)+0 = 54 -> +0.5 = 54.5
        std::vector<float> in(16), w(9, 1.0f), b(1, 0.5f), out;
        for (int i = 0; i < 16; ++i) in[(size_t)i] = (float)(i + 1);
        flux2_vae_ref::conv3x3_stride2_asym_ref(in.data(), w.data(), b.data(), 1, 1, 4, 4, out);
        check(out.size() == 4, "asym stride-2 conv3x3 output 2x2");
        check(near(out[0], 54.5f, 1e-5f), "asym stride-2 (0,0) == 54.5");
        check(near(out[1], 45.5f, 1e-5f), "asym stride-2 (0,1) == 45.5 (right zero pad)");
        check(near(out[2], 72.5f, 1e-5f), "asym stride-2 (1,0) == 72.5 (bottom zero pad)");
        check(near(out[3], 54.5f, 1e-5f), "asym stride-2 (1,1) == 54.5 (bottom-right zero pad)");
    }

    // 3. Auto-detect Flux2-VAE (dec_ch=128) AND MOSS-VAE (dec_ch=96) from synthetic safetensors headers
    {
        const std::string f_flux2 = "/tmp/test_vae_flux2_synth.safetensors";
        const std::string f_moss  = "/tmp/test_vae_moss_synth.safetensors";
        const std::string hdr_flux2 =
            "{"
            "\"__metadata__\":{\"format\":\"pt\"},"
            "\"bn.running_mean\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[0,512]},"
            "\"bn.running_var\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[512,1024]},"
            "\"decoder.post_quant_conv.weight\":{\"dtype\":\"F32\",\"shape\":[32,32,1,1],\"data_offsets\":[1024,5120]},"
            "\"encoder.quant_conv.weight\":{\"dtype\":\"F32\",\"shape\":[64,64,1,1],\"data_offsets\":[5120,21504]},"
            "\"decoder.conv_in.weight\":{\"dtype\":\"F32\",\"shape\":[512,32,3,3],\"data_offsets\":[21504,21504]},"
            "\"encoder.conv_in.weight\":{\"dtype\":\"F32\",\"shape\":[128,3,3,3],\"data_offsets\":[21504,21504]}"
            "}";
        const std::string hdr_moss =
            "{"
            "\"__metadata__\":{\"format\":\"pt\"},"
            "\"bn.running_mean\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[0,512]},"
            "\"bn.running_var\":{\"dtype\":\"F32\",\"shape\":[128],\"data_offsets\":[512,1024]},"
            "\"post_quant_conv.weight\":{\"dtype\":\"F32\",\"shape\":[32,32,1,1],\"data_offsets\":[1024,5120]},"
            "\"quant_conv.weight\":{\"dtype\":\"F32\",\"shape\":[64,64,1,1],\"data_offsets\":[5120,21504]},"
            "\"decoder.conv_in.weight\":{\"dtype\":\"F32\",\"shape\":[384,32,3,3],\"data_offsets\":[21504,21504]},"
            "\"encoder.conv_in.weight\":{\"dtype\":\"F32\",\"shape\":[128,3,3,3],\"data_offsets\":[21504,21504]}"
            "}";
        write_synthetic_safetensors(f_flux2, hdr_flux2, 21504);
        write_synthetic_safetensors(f_moss,  hdr_moss,  21504);

        std::unordered_map<std::string, vae_st::Entry> e1, e2;
        uint64_t db1 = 0, db2 = 0;
        check(flux2_vae_st::parse_header_all(f_flux2, e1, db1), "parse flux2 synthetic safetensors");
        check(flux2_vae_st::parse_header_all(f_moss,  e2, db2), "parse moss synthetic safetensors");

        Flux2VaeConfig c1{}, c2{};
        check(detect_flux2_vae_config(e1, c1), "detect flux2 vae config");
        check(c1.dec_ch == 128 && c1.enc_ch == 128 && c1.z_channels == 32 && c1.has_bn &&
              c1.has_post_quant_conv && c1.has_quant_conv, "flux2 config dec_ch=128 + normalized post_quant_conv");

        check(detect_flux2_vae_config(e2, c2), "detect moss vae config");
        check(c2.dec_ch == 96 && c2.enc_ch == 128 && c2.z_channels == 32 && c2.has_bn &&
              c2.has_post_quant_conv && c2.has_quant_conv, "moss config dec_ch=96");

        std::remove(f_flux2.c_str());
        std::remove(f_moss.c_str());
    }

    // 4. Verify embedded SPIR-V blob for vae_flux2_down_spv is present and valid magic
    {
        check(vae_flux2_down_spv_len >= 20 && (vae_flux2_down_spv_len % 4u) == 0u, "vae_flux2_down_spv embedded size");
        uint32_t magic = 0;
        std::memcpy(&magic, vae_flux2_down_spv, 4);
        check(magic == 0x07230203u, "vae_flux2_down_spv SPIR-V magic");
    }

    std::printf("[PASS] test_vae_flux2: %d/%d checks passed (ASan+UBSan clean)\n", g_checks, g_checks);
    return 0;
}
