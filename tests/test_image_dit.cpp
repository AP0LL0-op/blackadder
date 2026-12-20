// tests/test_image_dit.cpp — ASan+UBSan deterministic unit tests for BLACKADDER v2.0 Z-Image-Turbo DiT + Flux PNG writer
#include "dit_image_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace orochi;

static uint32_t rd_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static bool approx(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

static int test_png_writer() {
    // 5x3 test image (exercises non-power-of-two width/height + multi-byte RGB + CRC32 + Adler32)
    constexpr int W = 5, H = 3;
    std::vector<uint8_t> rgb(W * H * 3);
    for (int i = 0; i < W * H * 3; ++i) rgb[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    auto png = encode_png_rgb24(W, H, rgb.data());
    assert(png.size() > 8 + 25 + 12 + 12);
    // 1. PNG signature
    static constexpr uint8_t SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    assert(std::memcmp(png.data(), SIG, 8) == 0);
    // 2. Walk chunks & validate CRC32 for every chunk
    size_t pos = 8;
    bool saw_ihdr = false, saw_idat = false, saw_iend = false;
    while (pos + 12 <= png.size()) {
        uint32_t len = rd_be32(png.data() + pos);
        assert(pos + 12 + len <= png.size());
        const uint8_t* type = png.data() + pos + 4;
        const uint8_t* data = png.data() + pos + 8;
        uint32_t got_crc = rd_be32(png.data() + pos + 8 + len);
        uint32_t exp_crc = png_internal::crc32_update(0u, type, 4 + len);
        assert(got_crc == exp_crc);
        if (std::memcmp(type, "IHDR", 4) == 0) {
            assert(len == 13);
            assert((int)rd_be32(data) == W && (int)rd_be32(data + 4) == H);
            assert(data[8] == 8 && data[9] == 2 && data[10] == 0 && data[11] == 0 && data[12] == 0);
            saw_ihdr = true;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            assert(len >= 11);
            assert(data[0] == 0x78 && data[1] == 0x01); // zlib CMF/FLG valid
            assert(((uint32_t)data[0] * 256u + data[1]) % 31u == 0u);
            saw_idat = true;
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            assert(len == 0);
            saw_iend = true;
        }
        pos += 12 + len;
    }
    assert(pos == png.size() && saw_ihdr && saw_idat && saw_iend);
    // 3. Base64 sanity check
    std::string b64 = base64_encode_bytes((const uint8_t*)"PNG", 3);
    assert(b64 == "UE5H");
    std::printf("[PASS] test_png_writer (sig/IHDR/IDAT/IEND/CRC32/zlib/base64)\n");
    return 0;
}

static int test_mrope_3axis() {
    int axes[3] = {32, 48, 48};
    int L_txt = 0, L_img = 0;
    std::vector<float> cs;
    z_image_mrope_build_table(/*h_lat=*/8, /*w_lat=*/12, /*n_txt=*/5, /*seq_multi_of=*/32, 256.0f, axes, cs, L_txt, L_img);
    assert(L_txt == 32);
    assert(L_img == 32); // 4*6 = 24 real patches -> padded to 32
    assert((int)cs.size() == (L_txt + L_img) * 128);

    // Text token 0 has pos (1, 0, 0) -> axis 1 & 2 pairs must be cos=1, sin=0
    const float* t0 = cs.data();
    assert(approx(t0[0], std::cos(1.0f)) && approx(t0[1], std::sin(1.0f)));
    for (int p = 16; p < 64; ++p) {
        assert(approx(t0[2 * p], 1.0f) && approx(t0[2 * p + 1], 0.0f));
    }
    // Text pad token 31 has pos (32, 0, 0) per rope.hpp:913
    const float* tp = cs.data() + 31 * 128;
    assert(approx(tp[0], std::cos(32.0f)) && approx(tp[1], std::sin(32.0f)));

    // Real image token at row=2, col=3 (idx = 2*6 + 3 = 15) has pos (L_txt+1=33, 2, 3)
    const float* im = cs.data() + (L_txt + 15) * 128;
    assert(approx(im[0], std::cos(33.0f)) && approx(im[1], std::sin(33.0f)));
    assert(approx(im[2 * 16], std::cos(2.0f)) && approx(im[2 * 16 + 1], std::sin(2.0f)));
    assert(approx(im[2 * 40], std::cos(3.0f)) && approx(im[2 * 40 + 1], std::sin(3.0f)));

    // Image pad token (idx = 24) has pos (0, 0, 0) -> identity rotation
    const float* ip = cs.data() + (L_txt + 24) * 128;
    for (int p = 0; p < 64; ++p) assert(approx(ip[2 * p], 1.0f) && approx(ip[2 * p + 1], 0.0f));

    // Verify norm-preserving 2D rotation
    float x[128], y[128];
    for (int i = 0; i < 128; ++i) x[i] = std::sin(0.3f * (float)i + 0.5f);
    z_image_mrope_apply_ref(x, im, y, 128);
    float nx = 0.0f, ny = 0.0f;
    for (int i = 0; i < 128; ++i) { nx += x[i] * x[i]; ny += y[i] * y[i]; }
    assert(approx(nx, ny, 1e-3f));
    std::printf("[PASS] test_mrope_3axis (theta=256, axes={32,48,48}, SEQ_MULTI_OF=32, norm-preserving)\n");
    return 0;
}

static int test_adaln_and_timestep() {
    float x[4] = {1.0f, -2.0f, 3.0f, 0.5f};
    float sc[4] = {0.25f, -0.5f, 1.0f, 0.0f};
    float gate[4] = {0.0f, 1.0f, -1.0f, 10.0f};
    float y[4], out[4];
    z_image_adaln_modulate_ref(x, sc, y, 4);
    assert(approx(y[0], 1.25f) && approx(y[1], -1.0f) && approx(y[2], 6.0f) && approx(y[3], 0.5f));
    z_image_adaln_gate_ref(x, y, gate, out, 4);
    assert(approx(out[0], x[0])); // tanh(0) == 0 -> exact residual pass-through
    assert(approx(out[1], x[1] + std::tanh(1.0f) * y[1]));
    assert(approx(out[3], x[3] + std::tanh(10.0f) * y[3]));

    // Timestep embedding: cos first, sin second
    float te[256];
    z_image_timestep_embed(0.0f, 256, te);
    for (int j = 0; j < 128; ++j) assert(approx(te[j], 1.0f) && approx(te[j + 128], 0.0f));
    z_image_timestep_embed(500.0f, 256, te);
    assert(approx(te[0], std::cos(500.0f)) && approx(te[128], std::sin(500.0f)));
    float freq64 = std::exp(-std::log(10000.0f) * 64.0f / 128.0f);
    assert(approx(te[64], std::cos(500.0f * freq64)) && approx(te[192], std::sin(500.0f * freq64)));
    std::printf("[PASS] test_adaln_and_timestep (modulate, tanh gate, sinusoidal cos/sin)\n");
    return 0;
}

static int test_flow_schedule_and_prompt() {
    auto s8 = z_image_build_sigmas(8, 3.0f);
    assert(s8.size() == 9);
    // Exact check against sd.cpp DiscreteFlowDenoiser + SimpleScheduler (shift=3.0, steps=8)
    assert(approx(s8[0], 1.0f, 1e-6f));
    assert(approx(s8[1], z_image_time_snr_shift(3.0f, 875.0f / 1000.0f), 1e-6f));
    assert(approx(s8[7], z_image_time_snr_shift(3.0f, 125.0f / 1000.0f), 1e-6f));
    assert(approx(s8[8], 0.0f, 1e-6f));
    for (int i = 0; i < 8; ++i) assert(s8[i] > s8[i + 1]);

    // Check Euler step sign consistency on linear flow z_t = (1-sigma)*x0 + sigma*eps
    float x0 = 2.5f, eps = -1.2f, v_true = eps - x0;
    float xt = eps;
    for (int i = 0; i < 8; ++i) xt += (s8[i + 1] - s8[i]) * v_true;
    assert(approx(xt, x0, 1e-5f));

    // Check shift == 1.0 reduces to linear schedule
    auto s_lin = z_image_build_sigmas(4, 1.0f);
    assert(approx(s_lin[0], 1.0f) && approx(s_lin[1], 0.75f) && approx(s_lin[2], 0.50f) && approx(s_lin[3], 0.25f) && approx(s_lin[4], 0.0f));

    // Check exact Z-Image chat template wrapper
    std::string w = z_image_prompt_wrap("a cybernetic viper");
    assert(w == "<|im_start|>user\na cybernetic viper<|im_end|>\n<|im_start|>assistant\n");
    std::printf("[PASS] test_flow_schedule_and_prompt (DiscreteFlow shift=3.0, Euler exactness, template)\n");
    return 0;
}

static int test_patchify_roundtrip() {
    constexpr int C = 16, H = 8, W = 12;
    std::vector<float> orig(C * H * W), toks, recon;
    for (int i = 0; i < C * H * W; ++i) orig[i] = (float)i * 0.125f - 10.0f;
    z_image_patchify_2x2(orig.data(), C, H, W, toks);
    assert((int)toks.size() == (H / 2) * (W / 2) * (4 * C));
    // Verify patch_last=false order: token 0, subpixel (py=0,px=1), channel c -> orig[c*H*W + 0*W + 1]
    for (int c = 0; c < C; ++c) assert(toks[C + c] == orig[c * H * W + 1]);
    // token 0, subpixel (py=1,px=0), channel c -> orig[c*H*W + 1*W + 0]
    for (int c = 0; c < C; ++c) assert(toks[2 * C + c] == orig[c * H * W + W]);
    z_image_unpatchify_2x2(toks.data(), C, H, W, recon);
    assert(recon.size() == orig.size());
    for (size_t i = 0; i < orig.size(); ++i) assert(recon[i] == orig[i]);
    std::printf("[PASS] test_patchify_roundtrip (16x8x12 patch_last=false exact round-trip)\n");
    return 0;
}

int main() {
    int rc = 0;
    rc |= test_png_writer();
    rc |= test_mrope_3axis();
    rc |= test_adaln_and_timestep();
    rc |= test_flow_schedule_and_prompt();
    rc |= test_patchify_roundtrip();
    std::printf("=== ALL Z-IMAGE-TURBO DiT UNIT TESTS PASSED ===\n");
    return rc;
}
