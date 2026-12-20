// tests/test_vae_qwen21.cpp — ASan+UBSan CPU + real Vulkan 1.2 GPU parity tests for Qwen-Image-2.1 VAE
#include "embedded_spv.hpp"
#include "vae_qwen21.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace orochi;

static uint32_t rd_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static bool approx(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * (1.0f + std::max(std::fabs(a), std::fabs(b)));
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static std::vector<uint32_t> pack_f16_vec(const std::vector<float>& w) {
    size_t n_u32 = (w.size() + 1u) >> 1u;
    std::vector<uint32_t> out(n_u32, 0u);
    for (size_t i = 0; i < n_u32; ++i) {
        uint16_t h0 = f32_to_fp16(w[i * 2u]);
        uint16_t h1 = (i * 2u + 1u < w.size()) ? f32_to_fp16(w[i * 2u + 1u]) : 0u;
        out[i] = (uint32_t)h0 | ((uint32_t)h1 << 16u);
    }
    return out;
}

static std::vector<uint32_t> pack_f16_3x3_pairs(const std::vector<float>& w, size_t OC, size_t IC) {
    const size_t oc_pairs = (OC + 1u) >> 1u;
    const size_t stride = IC * 9u;
    std::vector<uint32_t> out(oc_pairs * stride, 0u);
    for (size_t op = 0; op < oc_pairs; ++op) {
        const size_t oc0 = op * 2u, oc1 = oc0 + 1u;
        for (size_t ic = 0; ic < IC; ++ic) {
            for (size_t k = 0; k < 9u; ++k) {
                float v0 = w[(oc0 * IC + ic) * 9u + k];
                float v1 = (oc1 < OC) ? w[(oc1 * IC + ic) * 9u + k] : 0.0f;
                out[op * stride + ic * 9u + k] =
                    (uint32_t)f32_to_fp16(v0) | ((uint32_t)f32_to_fp16(v1) << 16u);
            }
        }
    }
    return out;
}

static std::vector<float> roundtrip_f16(const std::vector<float>& w) {
    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = fp16_to_f32(f32_to_fp16(w[i]));
    return out;
}

static void test_latent_stats_roundtrip() {
    constexpr int H = 4, W = 6;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> z_norm(QWEN21_VAE_Z_DIM * H * W);
    for (float& v : z_norm) v = dist(rng);

    std::vector<float> z_vae(z_norm.size()), z_back(z_norm.size());
    qwen21_vae_ref::denorm_latents(z_norm.data(), H, W, z_vae.data());
    // Spot-check exact Qwen-Image-2.1 constants (channel 0 & 63, scale_factor=1.0)
    assert(approx(z_vae[0], z_norm[0] * 3.2001f + 0.5126f, 1e-6f));
    size_t c63 = 63u * H * W;
    assert(approx(z_vae[c63], z_norm[c63] * 3.8161f + 0.0304f, 1e-6f));

    qwen21_vae_ref::norm_latents(z_vae.data(), H, W, z_back.data());
    float d = max_abs_diff(z_norm, z_back);
    assert(d < 1e-5f);
    std::printf("[PASS] test_latent_stats_roundtrip (max_diff=%.2e)\n", d);
}

static void verify_png(const std::vector<uint8_t>& png, int w, int h, uint8_t expected_ctype,
                       const std::vector<uint8_t>& rgba) {
    static constexpr uint8_t SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    assert(png.size() > 8 + 25 + 12 + 12);
    assert(std::memcmp(png.data(), SIG, 8) == 0);
    size_t pos = 8;
    bool saw_ihdr = false, saw_idat = false, saw_iend = false;
    std::vector<uint8_t> idat;
    while (pos + 12 <= png.size()) {
        uint32_t len = rd_be32(png.data() + pos);
        assert(pos + 12 + len <= png.size());
        const uint8_t* type = png.data() + pos + 4;
        const uint8_t* data = png.data() + pos + 8;
        assert(rd_be32(png.data() + pos + 8 + len) == png_internal::crc32_update(0u, type, 4 + len));
        if (std::memcmp(type, "IHDR", 4) == 0) {
            assert(len == 13);
            assert((int)rd_be32(data) == w && (int)rd_be32(data + 4) == h);
            assert(data[8] == 8 && data[9] == expected_ctype && data[10] == 0 && data[11] == 0 && data[12] == 0);
            saw_ihdr = true;
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data, data + len);
            saw_idat = true;
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            assert(len == 0);
            saw_iend = true;
        }
        pos += 12 + len;
    }
    assert(pos == png.size() && saw_ihdr && saw_idat && saw_iend);
    assert(idat.size() >= 11 && idat[0] == 0x78 && idat[1] == 0x01 && (((uint32_t)idat[0] * 256u + idat[1]) % 31u == 0u));

    // Decompress stored DEFLATE blocks and verify Adler32 + exact pixel scanlines
    std::vector<uint8_t> raw;
    size_t z = 2;
    bool bfinal = false;
    while (!bfinal) {
        assert(z + 5 <= idat.size());
        uint8_t hdr = idat[z++];
        assert((hdr & 0x06u) == 0x00u); // stored block
        bfinal = (hdr & 0x01u) != 0u;
        uint16_t blen = (uint16_t)idat[z] | ((uint16_t)idat[z + 1] << 8);
        uint16_t nlen = (uint16_t)idat[z + 2] | ((uint16_t)idat[z + 3] << 8);
        assert((uint16_t)(blen ^ nlen) == 0xFFFFu);
        z += 4;
        assert(z + blen <= idat.size());
        raw.insert(raw.end(), idat.data() + z, idat.data() + z + blen);
        z += blen;
    }
    assert(z + 4 == idat.size());
    assert(rd_be32(idat.data() + z) == png_internal::adler32_compute(raw.data(), raw.size()));

    size_t bpp = (expected_ctype == 6) ? 4u : 3u;
    size_t stride = (size_t)w * bpp;
    assert(raw.size() == (size_t)h * (1u + stride));
    for (int y = 0; y < h; ++y) {
        assert(raw[(size_t)y * (1u + stride)] == 0u);
        for (int x = 0; x < w; ++x) {
            for (size_t c = 0; c < bpp; ++c) {
                assert(raw[(size_t)y * (1u + stride) + 1u + (size_t)x * bpp + c] ==
                       rgba[((size_t)y * w + x) * 4u + c]);
            }
        }
    }
}

static void test_png_rgb_and_rgba() {
    constexpr int W = 7, H = 5;
    std::vector<uint8_t> rgba(W * H * 4);
    for (size_t i = 0; i < rgba.size(); ++i) rgba[i] = (uint8_t)((i * 53u + 17u) & 0xFFu);

    auto png_rgb  = encode_png_rgba_mem(rgba.data(), W, H, false);
    auto png_rgba = encode_png_rgba_mem(rgba.data(), W, H, true);
    verify_png(png_rgb,  W, H, 2u, rgba);
    verify_png(png_rgba, W, H, 6u, rgba);

    // Verify file writer helper round-trip
    const std::string p_rgb  = "build/test_qwen21_rgb.png";
    const std::string p_rgba = "build/test_qwen21_rgba.png";
    assert(Qwen21Vae::write_png_rgba(p_rgb,  rgba.data(), W, H, false));
    assert(Qwen21Vae::write_png_rgba(p_rgba, rgba.data(), W, H, true));
    auto rd_file = [](const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "rb");
        assert(f != nullptr);
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> d((size_t)sz);
        assert(std::fread(d.data(), 1, d.size(), f) == d.size());
        std::fclose(f);
        std::remove(p.c_str());
        return d;
    };
    assert(rd_file(p_rgb) == png_rgb);
    assert(rd_file(p_rgba) == png_rgba);
    std::printf("[PASS] test_png_rgb_and_rgba (RGB+RGBA sig/IHDR/IDAT/IEND/CRC32/Adler32/pixels/file)\n");
}

static void test_dupup_and_avgdown_cpu() {
    // Spot-check all Qwen-Image-2.1 exact channel ratios
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // DupUp3D(16->8, ft=2, fs=2): repeats=4 -> ci = 2*co + 1 (odd channel!)
    {
        std::vector<float> x(16 * 2 * 2), y(8 * 4 * 4);
        for (float& v : x) v = nd(rng);
        qwen21_vae_ref::dup_up_3d_t1(x.data(), 16, 8, 2, 2, 2, 2, y.data());
        for (int co = 0; co < 8; ++co)
            for (int oy = 0; oy < 4; ++oy)
                for (int ox = 0; ox < 4; ++ox)
                    assert(y[(co * 4 + oy) * 4 + ox] == x[((2 * co + 1) * 2 + (oy >> 1)) * 2 + (ox >> 1)]);
    }
    // DupUp3D(16->8, ft=1, fs=2): repeats=2 -> ci = 2*co + (oy & 1)
    {
        std::vector<float> x(16 * 2 * 2), y(8 * 4 * 4);
        for (float& v : x) v = nd(rng);
        qwen21_vae_ref::dup_up_3d_t1(x.data(), 16, 8, 1, 2, 2, 2, y.data());
        for (int co = 0; co < 8; ++co)
            for (int oy = 0; oy < 4; ++oy)
                for (int ox = 0; ox < 4; ++ox)
                    assert(y[(co * 4 + oy) * 4 + ox] == x[((2 * co + (oy & 1)) * 2 + (oy >> 1)) * 2 + (ox >> 1)]);
    }
    // AvgDown3D(8->16, ft=2, fs=2): gs=4 -> even co = 0, odd co = 0.25*sum2x2(co/2)
    {
        std::vector<float> x(8 * 4 * 4), y(16 * 2 * 2);
        for (float& v : x) v = nd(rng);
        qwen21_vae_ref::avg_down_3d_t1(x.data(), 8, 16, 2, 2, 4, 4, y.data());
        for (int co = 0; co < 16; ++co) {
            for (int oy = 0; oy < 2; ++oy) {
                for (int ox = 0; ox < 2; ++ox) {
                    float expv = 0.0f;
                    if (co & 1) {
                        int ci = co >> 1;
                        expv = 0.25f * (x[(ci * 4 + oy * 2) * 4 + ox * 2] +
                                        x[(ci * 4 + oy * 2) * 4 + ox * 2 + 1] +
                                        x[(ci * 4 + oy * 2 + 1) * 4 + ox * 2] +
                                        x[(ci * 4 + oy * 2 + 1) * 4 + ox * 2 + 1]);
                    }
                    assert(approx(y[(co * 2 + oy) * 2 + ox], expv, 1e-6f));
                }
            }
        }
    }
    // AvgDown3D(8->8, ft=1, fs=1): identity skip (encoder stage 4)
    {
        std::vector<float> x(8 * 3 * 3), y(8 * 3 * 3);
        for (float& v : x) v = nd(rng);
        qwen21_vae_ref::avg_down_3d_t1(x.data(), 8, 8, 1, 1, 3, 3, y.data());
        assert(max_abs_diff(x, y) == 0.0f);
    }
    std::printf("[PASS] test_dupup_and_avgdown_cpu (all Qwen-Image-2.1 channel-group ratios exact)\n");
}

static void run_gpu_op_tests() {
    DenseVulkanEngine vk;
    if (!vk.init_vulkan()) {
        std::printf("[SKIP] run_gpu_op_tests (no Vulkan Wave32 GPU)\n");
        return;
    }
    if (!vk.has_shader_f16) {
        std::printf("[SKIP] run_gpu_op_tests (GPU lacks shaderFloat16)\n");
        vkDestroyFence(vk.dev, vk.sync_fence, nullptr);
        vkDestroyCommandPool(vk.dev, vk.cmd_pool, nullptr);
        vkDestroyDevice(vk.dev, nullptr);
        vkDestroyInstance(vk.instance, nullptr);
        return;
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    auto run_shader = [&](const Qwen21Vae::PC& pc,
                          const std::vector<float>& in_v,
                          const std::vector<uint32_t>& w_u,
                          const std::vector<float>& b_v,
                          const std::vector<float>& aux_v,
                          size_t out_n,
                          uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u) {
        VkBuf bi  = vk.make_buf(std::max<size_t>(16, in_v.size() * 4), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf bw  = vk.make_buf(std::max<size_t>(16, w_u.size() * 4),  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf bb  = vk.make_buf(std::max<size_t>(16, b_v.size() * 4),  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf bo  = vk.make_buf(std::max<size_t>(16, out_n * 4),       rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf ba  = vk.make_buf(std::max<size_t>(16, aux_v.size() * 4), rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf brb = vk.make_host_cached_buf(std::max<size_t>(16, out_n * 4), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!in_v.empty())  vk.upload_chunked(bi, in_v.data(),  in_v.size() * 4);
        if (!w_u.empty())   vk.upload_chunked(bw, w_u.data(),   w_u.size() * 4);
        if (!b_v.empty())   vk.upload_chunked(bb, b_v.data(),   b_v.size() * 4);
        if (!aux_v.empty()) vk.upload_chunked(ba, aux_v.data(), aux_v.size() * 4);

        VkPipe p = vk.make_pipe_mem(vae_qwen21_spv, vae_qwen21_spv_len, {bi, bw, bb, bo, ba}, sizeof(pc), true);
        vk.begin_cmd();
        vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(vk.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(vk.cmd, gx, gy, gz);
        vk.transfer_barrier();
        VkBufferCopy cp{0, 0, (VkDeviceSize)out_n * 4ULL};
        vkCmdCopyBuffer(vk.cmd, bo.buf, brb.buf, 1, &cp);
        vk.submit_and_wait();

        std::vector<float> out(out_n);
        std::memcpy(out.data(), brb.mapped, out_n * 4);

        vk.free_pipe(p);
        vk.free_buf(bi); vk.free_buf(bw); vk.free_buf(bb); vk.free_buf(bo); vk.free_buf(ba); vk.free_buf(brb);
        return out;
    };

    // 1. Mode 0: RMS_norm + SiLU (eps=1e-12)
    {
        constexpr int C = 48, H = 9, W = 11;
        std::vector<float> x(C * H * W), g(C), ref(C * H * W);
        for (float& v : x) v = nd(rng);
        for (float& v : g) v = nd(rng) + 1.0f;
        qwen21_vae_ref::rms_norm_silu_nchw(x.data(), g.data(), C, H, W, true, QWEN21_VAE_NORM_EPS, ref.data());
        Qwen21Vae::PC pc{0u, C, C, H, W, 0u, 0u, 0u, 1u, QWEN21_VAE_NORM_EPS, H, W, 0u, 0u};
        auto got = run_shader(pc, x, {}, g, {}, ref.size(), (H * W + 127u) / 128u);
        float d = max_abs_diff(ref, got);
        assert(d < 1e-4f);
        std::printf("[PASS] GPU mode 0 RMSNorm+SiLU (max_diff=%.2e)\n", d);
    }

    // 2. Mode 1: Conv2D 3x3 + bias + residual (non-mult-16 H,W, odd Ci/Co!)
    {
        constexpr int Ci = 19, Co = 23, H = 19, W = 21;
        std::vector<float> x(Ci * H * W), w(Co * Ci * 9), b(Co), aux(Co * H * W), ref(Co * H * W);
        for (float& v : x) v = nd(rng);
        for (float& v : w) v = nd(rng) * 0.2f;
        for (float& v : b) v = nd(rng);
        for (float& v : aux) v = nd(rng);
        auto w_r = roundtrip_f16(w);
        qwen21_vae_ref::conv2d_3x3_nchw(x.data(), w_r.data(), b.data(), Ci, Co, H, W, 1, false, ref.data());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += aux[i];
        Qwen21Vae::PC pc{1u, Ci, Co, H, W, 0u, 0u, 0u, 2u, 0.0f, H, W, 0u, 0u};
        auto got = run_shader(pc, x, pack_f16_3x3_pairs(w, Co, Ci), b, aux, ref.size(), (W + 15u) / 16u, (H + 7u) / 8u, (Co + 31u) / 32u);
        float d = max_abs_diff(ref, got);
        assert(d < 1e-2f);
        std::printf("[PASS] GPU mode 1 Conv2D 3x3+aux (%dx%dx%d->%d, max_diff=%.2e)\n", Ci, H, W, Co, d);
    }

    // 3. Mode 2: Conv2D 1x1 + bias + residual
    {
        constexpr int Ci = 37, Co = 29, H = 11, W = 13;
        std::vector<float> x(Ci * H * W), w(Co * Ci), b(Co), aux(Co * H * W), ref(Co * H * W);
        for (float& v : x) v = nd(rng);
        for (float& v : w) v = nd(rng) * 0.2f;
        for (float& v : b) v = nd(rng);
        for (float& v : aux) v = nd(rng);
        auto w_r = roundtrip_f16(w);
        qwen21_vae_ref::conv2d_1x1_nchw(x.data(), w_r.data(), b.data(), Ci, Co, H, W, ref.data());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += aux[i];
        Qwen21Vae::PC pc{2u, Ci, Co, H, W, 0u, 0u, 0u, 2u, 0.0f, H, W, 0u, 0u};
        auto got = run_shader(pc, x, pack_f16_vec(w), b, aux, ref.size(), (H * W + 127u) / 128u, (Co + 15u) / 16u);
        float d = max_abs_diff(ref, got);
        assert(d < 1e-4f);
        std::printf("[PASS] GPU mode 2 Conv2D 1x1+aux (max_diff=%.2e)\n", d);
    }

    // 4. Mode 3: Fused 2x nearest upsample + Conv2D 3x3 + DupUp3D (all 3 Qwen-Image-2.1 ratios!)
    struct UpCfg { int c_copy, c, ft, h, w; };
    for (UpCfg cfg : {UpCfg{16, 16, 2, 9, 11}, UpCfg{32, 16, 2, 8, 10}, UpCfg{32, 16, 1, 9, 10}}) {
        int ho = cfg.h * 2, wo = cfg.w * 2;
        std::vector<float> x(cfg.c * cfg.h * cfg.w), up(cfg.c * ho * wo), w(cfg.c * cfg.c * 9), b(cfg.c);
        std::vector<float> copy(cfg.c_copy * cfg.h * cfg.w), dup(cfg.c * ho * wo), ref(cfg.c * ho * wo);
        for (float& v : x) v = nd(rng);
        for (float& v : w) v = nd(rng) * 0.2f;
        for (float& v : b) v = nd(rng);
        for (float& v : copy) v = nd(rng);
        auto w_r = roundtrip_f16(w);
        qwen21_vae_ref::upsample_2x_nearest(x.data(), cfg.c, cfg.h, cfg.w, up.data());
        qwen21_vae_ref::conv2d_3x3_nchw(up.data(), w_r.data(), b.data(), cfg.c, cfg.c, ho, wo, 1, false, ref.data());
        qwen21_vae_ref::dup_up_3d_t1(copy.data(), cfg.c_copy, cfg.c, cfg.ft, 2, cfg.h, cfg.w, dup.data());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += dup[i];
        uint32_t flags = 2u | ((uint32_t)cfg.ft << 2u);
        Qwen21Vae::PC pc{3u, (uint32_t)cfg.c, (uint32_t)cfg.c, (uint32_t)cfg.h, (uint32_t)cfg.w,
                         0u, 0u, 0u, flags, 0.0f, (uint32_t)ho, (uint32_t)wo, (uint32_t)cfg.c_copy, 0u};
        auto got = run_shader(pc, x, pack_f16_3x3_pairs(w, (size_t)cfg.c, (size_t)cfg.c), b, copy, ref.size(),
                              ((uint32_t)wo + 15u) / 16u, ((uint32_t)ho + 7u) / 8u, ((uint32_t)cfg.c + 31u) / 32u);
        float d = max_abs_diff(ref, got);
        assert(d < 1e-2f);
        std::printf("[PASS] GPU mode 3 Fused Up2x+Conv3x3+DupUp3D (%d->%d ft=%d %dx%d, max_diff=%.2e)\n",
                    cfg.c_copy, cfg.c, cfg.ft, cfg.h, cfg.w, d);
    }

    // 5. Mode 4: Fused AsymPad(0,1,0,1) + Conv2D 3x3 s=2 + AvgDown3D (ft=1 & ft=2!)
    struct DnCfg { int c_copy, c, ft, h, w; };
    for (DnCfg cfg : {DnCfg{16, 16, 1, 18, 20}, DnCfg{16, 32, 2, 16, 18}}) {
        int ho = cfg.h / 2, wo = cfg.w / 2;
        std::vector<float> x(cfg.c * cfg.h * cfg.w), w(cfg.c * cfg.c * 9), b(cfg.c);
        std::vector<float> copy(cfg.c_copy * cfg.h * cfg.w), avg(cfg.c * ho * wo), ref(cfg.c * ho * wo);
        for (float& v : x) v = nd(rng);
        for (float& v : w) v = nd(rng) * 0.2f;
        for (float& v : b) v = nd(rng);
        for (float& v : copy) v = nd(rng);
        auto w_r = roundtrip_f16(w);
        qwen21_vae_ref::conv2d_3x3_nchw(x.data(), w_r.data(), b.data(), cfg.c, cfg.c, cfg.h, cfg.w, 2, true, ref.data());
        qwen21_vae_ref::avg_down_3d_t1(copy.data(), cfg.c_copy, cfg.c, cfg.ft, 2, cfg.h, cfg.w, avg.data());
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += avg[i];
        uint32_t flags = 2u | ((uint32_t)cfg.ft << 2u);
        Qwen21Vae::PC pc{4u, (uint32_t)cfg.c, (uint32_t)cfg.c, (uint32_t)cfg.h, (uint32_t)cfg.w,
                         0u, 0u, 0u, flags, 0.0f, (uint32_t)ho, (uint32_t)wo, (uint32_t)cfg.c_copy, 0u};
        auto got = run_shader(pc, x, pack_f16_3x3_pairs(w, (size_t)cfg.c, (size_t)cfg.c), b, copy, ref.size(),
                              ((uint32_t)wo + 7u) / 8u, ((uint32_t)ho + 7u) / 8u, ((uint32_t)cfg.c + 31u) / 32u);
        float d = max_abs_diff(ref, got);
        assert(d < 1e-2f);
        std::printf("[PASS] GPU mode 4 Fused AsymPad+Conv3x3s2+AvgDown3D (%d->%d ft=%d %dx%d, max_diff=%.2e)\n",
                    cfg.c_copy, cfg.c, cfg.ft, cfg.h, cfg.w, d);
    }

    // 6. Mode 5: Flash single-head self-attention at C=1152 (decoder), C=768 (encoder), and C=48 (non-mult-32)
    for (int C : {1152, 768, 48}) {
        constexpr int H = 3, W = 3; // 9 tokens -> exercises partial BK=4 tail!
        const int hw = H * W;
        std::vector<float> q(hw * C), k(hw * C), v(hw * C), ref(hw * C);
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        float sc = 1.0f / std::sqrt((float)C);
        for (int i = 0; i < hw; ++i) {
            std::vector<float> s(hw);
            float mx = -1e30f;
            for (int j = 0; j < hw; ++j) {
                double dot = 0.0;
                for (int d = 0; d < C; ++d) dot += (double)q[i * C + d] * k[j * C + d];
                s[j] = (float)dot * sc;
                mx = std::max(mx, s[j]);
            }
            float l = 0.0f;
            for (int j = 0; j < hw; ++j) { s[j] = std::exp(s[j] - mx); l += s[j]; }
            for (int d = 0; d < C; ++d) {
                double acc = 0.0;
                for (int j = 0; j < hw; ++j) acc += (double)s[j] * v[j * C + d];
                ref[i * C + d] = (float)(acc / l);
            }
        }
        std::vector<uint32_t> k_bits(k.size());
        std::memcpy(k_bits.data(), k.data(), k.size() * 4);
        Qwen21Vae::PC pc{5u, (uint32_t)C, (uint32_t)C, H, W, 0u, 0u, 0u, 0u, sc, H, W, 0u, 0u};
        auto got = run_shader(pc, q, k_bits, v, {}, ref.size(), (hw + 3u) / 4u);
        float d = max_abs_diff(ref, got);
        assert(d < 5e-3f);
        std::printf("[PASS] GPU mode 5 Flash Attention (C=%d, hw=%d, max_diff=%.2e)\n", C, hw, d);
    }

    // 7. Mode 6: NCHW <-> HWC with src_off + Mode 7: Residual add
    {
        constexpr int C = 7, H = 4, W = 5, hw = H * W;
        std::vector<float> big(3 * C * hw), hwc(hw * C), nchw(C * hw), aux(C * hw), add_ref(C * hw);
        for (float& x : big) x = nd(rng);
        for (float& x : aux) x = nd(rng);
        for (int c = 0; c < C; ++c)
            for (int p = 0; p < hw; ++p)
                hwc[p * C + c] = big[2 * C * hw + c * hw + p];
        Qwen21Vae::PC pc0{6u, C, C, H, W, 0u, 0u, 2u * C * hw, 0u, 0.0f, H, W, 0u, 0u};
        auto got_hwc = run_shader(pc0, big, {}, {}, {}, hwc.size(), (C * hw + 127u) / 128u);
        assert(max_abs_diff(hwc, got_hwc) == 0.0f);

        Qwen21Vae::PC pc1{6u, C, C, H, W, 0u, 0u, 0u, 1u, 0.0f, H, W, 0u, 0u};
        auto got_nchw = run_shader(pc1, got_hwc, {}, {}, {}, nchw.size(), (C * hw + 127u) / 128u);
        assert(max_abs_diff(std::vector<float>(big.begin() + 2 * C * hw, big.end()), got_nchw) == 0.0f);

        for (size_t i = 0; i < add_ref.size(); ++i) add_ref[i] = got_nchw[i] + aux[i];
        Qwen21Vae::PC pc7{7u, C, C, H, W, 0u, 0u, 0u, 0u, 0.0f, H, W, 0u, 0u};
        auto got_add = run_shader(pc7, got_nchw, {}, {}, aux, add_ref.size(), (C * hw + 127u) / 128u);
        assert(max_abs_diff(add_ref, got_add) == 0.0f);
        std::printf("[PASS] GPU mode 6 NCHW<->HWC slice & mode 7 residual add (exact 0.00e+00)\n");
    }

    // Verify 100% teardown (zero VRAM leaked)
    assert(std::fabs(vk.vram_used_gib) < 1e-6);
    vkDestroyFence(vk.dev, vk.sync_fence, nullptr);
    vkDestroyCommandPool(vk.dev, vk.cmd_pool, nullptr);
    vkDestroyDevice(vk.dev, nullptr);
    vkDestroyInstance(vk.instance, nullptr);
    std::printf("[PASS] Teardown audit (vram_used_gib=%.6f)\n", vk.vram_used_gib);
}

int main() {
    test_latent_stats_roundtrip();
    test_png_rgb_and_rgba();
    test_dupup_and_avgdown_cpu();
    run_gpu_op_tests();
    std::printf("=== ALL QWEN-IMAGE-2.1 VAE UNIT TESTS PASSED ===\n");
    return 0;
}
