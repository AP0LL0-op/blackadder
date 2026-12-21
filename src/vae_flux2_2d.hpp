#pragma once
// vae_flux2_2d.hpp — BLACKADDER v2.2 Parameterized Pure-Vulkan 1.2 Flux2 / MOSS-Image AutoencoderKL
// Supports BOTH:
//   - Flux2-VAE (flux2-vae.safetensors: dec_ch=128 -> 512/512/256/128, enc_ch=128, 32-ch -> 2x2 BN 128-ch, 16x spatial)
//   - MOSS-VAE  (moss-image/vae/diffusion_pytorch_model.safetensors: dec_ch=96 -> 384/384/192/96, enc_ch=128, 16x spatial)
// Reuses shaders/vae_conv2d.comp (GroupNorm32, Conv3x3, Conv1x1, Upsample2x, Flash mid-attn) +
// shaders/vae_flux2_down.comp (asymmetric-pad stride-2 Conv3x3 for encoder downsamplers).
// Zero Python, zero ROCm, zero external deps — pure C++17 + Vulkan 1.2 Wave32!
#include "vae_flux_2d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {

static constexpr float FLUX2_VAE_BN_EPS   = 1e-4f;
static constexpr float FLUX2_VAE_NORM_EPS = 1e-6f;

// --- Pure-CPU Flux2 / MOSS-VAE reference helpers (shared verbatim with tests/test_vae_flux2.cpp) ---
namespace flux2_vae_ref {

// Exact ComfyUI AutoencoderKL::decode pre-processing:
//   z = z * sqrt(bn_var + 1e-4) + bn_mean
//   z = rearrange(z, "(c pi pj) i j -> c (i pi) (j pj)", pi=2, pj=2)
static inline void unbn_unpatchify_2x2(const float* z_bn, const float* bn_mean, const float* bn_var,
                                       float bn_eps, int z_ch, int h_lat, int w_lat,
                                       std::vector<float>& out_z) {
    const int h2 = h_lat * 2;
    const int w2 = w_lat * 2;
    const size_t hw_lat = (size_t)h_lat * (size_t)w_lat;
    const size_t hw2 = (size_t)h2 * (size_t)w2;
    out_z.assign((size_t)z_ch * hw2, 0.0f);
    for (int c = 0; c < z_ch; ++c) {
        for (int pi = 0; pi < 2; ++pi) {
            for (int pj = 0; pj < 2; ++pj) {
                const int ch = (c * 2 + pi) * 2 + pj;
                const float s = bn_var ? std::sqrt(bn_var[ch] + bn_eps) : 1.0f;
                const float m = bn_mean ? bn_mean[ch] : 0.0f;
                const float* src = z_bn + (size_t)ch * hw_lat;
                float* dst_c = out_z.data() + (size_t)c * hw2;
                for (int i = 0; i < h_lat; ++i) {
                    const int oy = i * 2 + pi;
                    for (int j = 0; j < w_lat; ++j) {
                        const int ox = j * 2 + pj;
                        dst_c[(size_t)oy * (size_t)w2 + (size_t)ox] = src[(size_t)i * (size_t)w_lat + (size_t)j] * s + m;
                    }
                }
            }
        }
    }
}

// Exact ComfyUI AutoencoderKL::encode post-processing:
//   z = rearrange(z, "c (i pi) (j pj) -> (c pi pj) i j", pi=2, pj=2)
//   z = (z - bn_mean) / sqrt(bn_var + 1e-4)
static inline void patchify_2x2_bn(const float* z_raw, const float* bn_mean, const float* bn_var,
                                   float bn_eps, int z_ch, int h8, int w8,
                                   std::vector<float>& out_z_bn) {
    const int h_lat = h8 / 2;
    const int w_lat = w8 / 2;
    const size_t hw8 = (size_t)h8 * (size_t)w8;
    const size_t hw_lat = (size_t)h_lat * (size_t)w_lat;
    out_z_bn.assign((size_t)(z_ch * 4) * hw_lat, 0.0f);
    for (int c = 0; c < z_ch; ++c) {
        const float* src_c = z_raw + (size_t)c * hw8;
        for (int pi = 0; pi < 2; ++pi) {
            for (int pj = 0; pj < 2; ++pj) {
                const int ch = (c * 2 + pi) * 2 + pj;
                const float inv_s = bn_var ? (1.0f / std::sqrt(bn_var[ch] + bn_eps)) : 1.0f;
                const float m = bn_mean ? bn_mean[ch] : 0.0f;
                float* dst = out_z_bn.data() + (size_t)ch * hw_lat;
                for (int i = 0; i < h_lat; ++i) {
                    const int iy = i * 2 + pi;
                    for (int j = 0; j < w_lat; ++j) {
                        const int ix = j * 2 + pj;
                        dst[(size_t)i * (size_t)w_lat + (size_t)j] =
                            (src_c[(size_t)iy * (size_t)w8 + (size_t)ix] - m) * inv_s;
                    }
                }
            }
        }
    }
}

// Exact CPU reference for Downsample: F.pad(x, (0,1,0,1), value=0) + Conv2d(k=3, stride=2, pad=0)
static inline void conv3x3_stride2_asym_ref(const float* in, const float* w, const float* b,
                                            int Ci, int Co, int H, int W,
                                            std::vector<float>& out) {
    const int Ho = H / 2;
    const int Wo = W / 2;
    const size_t hw_in = (size_t)H * (size_t)W;
    const size_t hw_out = (size_t)Ho * (size_t)Wo;
    out.assign((size_t)Co * hw_out, 0.0f);
    for (int oc = 0; oc < Co; ++oc) {
        const float bv = b ? b[oc] : 0.0f;
        for (int oy = 0; oy < Ho; ++oy) {
            for (int ox = 0; ox < Wo; ++ox) {
                double acc = (double)bv;
                for (int ic = 0; ic < Ci; ++ic) {
                    const float* wf = w + ((size_t)oc * (size_t)Ci + (size_t)ic) * 9u;
                    const float* in_c = in + (size_t)ic * hw_in;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky;
                        if (iy >= H) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = ox * 2 + kx;
                            if (ix >= W) continue;
                            acc += (double)in_c[(size_t)iy * (size_t)W + (size_t)ix] * (double)wf[ky * 3 + kx];
                        }
                    }
                }
                out[(size_t)oc * hw_out + (size_t)oy * (size_t)Wo + (size_t)ox] = (float)acc;
            }
        }
    }
}

} // namespace flux2_vae_ref

// Full safetensors header parser for Flux2 / MOSS AutoencoderKL (keeps bn.*, post_quant_conv.*, quant_conv.*, decoder.*, encoder.*)
namespace flux2_vae_st {

static inline bool parse_header_all(const std::string& path,
                                    std::unordered_map<std::string, vae_st::Entry>& out,
                                    uint64_t& out_data_base) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[FLUX2 VAE ERR] Cannot open %s\n", path.c_str()); return false; }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64ULL << 20)) {
        std::fclose(f);
        fprintf(stderr, "[FLUX2 VAE ERR] Invalid safetensors header in %s\n", path.c_str());
        return false;
    }
    std::string hdr((size_t)hlen, '\0');
    if (std::fread(&hdr[0], 1, (size_t)hlen, f) != (size_t)hlen) { std::fclose(f); return false; }
    std::fclose(f);
    out_data_base = 8ULL + hlen;

    size_t i = 0;
    vae_st::skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        vae_st::skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') break;
        std::string key = vae_st::parse_str(hdr, i);
        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
        vae_st::skip_ws(hdr, i);
        if (key == "__metadata__" || i >= hdr.size() || hdr[i] != '{') {
            vae_st::skip_val(hdr, i);
        } else {
            vae_st::Entry e{};
            ++i;
            while (i < hdr.size()) {
                vae_st::skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string fk = vae_st::parse_str(hdr, i);
                vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
                vae_st::skip_ws(hdr, i);
                if (fk == "dtype") {
                    e.dtype = vae_st::parse_str(hdr, i);
                } else if (fk == "shape" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    while (i < hdr.size()) {
                        vae_st::skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ']') { ++i; break; }
                        e.shape.push_back(vae_st::parse_i64(hdr, i));
                        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    e.begin = (uint64_t)vae_st::parse_i64(hdr, i);
                    vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    e.end = (uint64_t)vae_st::parse_i64(hdr, i);
                    vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    vae_st::skip_val(hdr, i);
                }
                vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            // Normalize legacy prefixes (matching comfy/sd.py:688)
            if (key.rfind("decoder.post_quant_conv.", 0) == 0) key = key.substr(8);
            else if (key.rfind("encoder.quant_conv.", 0) == 0) key = key.substr(8);
            out.emplace(std::move(key), std::move(e));
        }
        vae_st::skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return !out.empty();
}

} // namespace flux2_vae_st

struct Flux2VaeConfig {
    uint32_t z_channels = 32;  // inner VAE latent channels before 2x2 patchify (32 -> 128)
    uint32_t dec_ch     = 128; // base decoder channels: 128 (Flux2-VAE) or 96 (MOSS-VAE)
    uint32_t enc_ch     = 128; // base encoder channels: 128
    bool has_bn              = false;
    bool has_post_quant_conv = false;
    bool has_quant_conv      = false;
};

static inline bool detect_flux2_vae_config(const std::unordered_map<std::string, vae_st::Entry>& entries,
                                           Flux2VaeConfig& out_cfg) {
    out_cfg = Flux2VaeConfig{};
    auto it_dec = entries.find("decoder.conv_in.weight");
    if (it_dec == entries.end() || it_dec->second.shape.size() != 4) return false;
    uint32_t c_top = (uint32_t)it_dec->second.shape[0];
    uint32_t z_ch  = (uint32_t)it_dec->second.shape[1];
    if (c_top == 0 || (c_top % 4u) != 0 || z_ch == 0) return false;
    out_cfg.dec_ch = c_top / 4u;
    out_cfg.z_channels = z_ch;
    if ((out_cfg.dec_ch % 32u) != 0 || (4u * out_cfg.dec_ch) > 512u) return false;

    if (auto it_enc = entries.find("encoder.conv_in.weight");
        it_enc != entries.end() && it_enc->second.shape.size() == 4) {
        out_cfg.enc_ch = (uint32_t)it_enc->second.shape[0];
    }
    if ((out_cfg.enc_ch % 32u) != 0 || (4u * out_cfg.enc_ch) > 512u) return false;

    out_cfg.has_bn = (entries.find("bn.running_mean") != entries.end() &&
                      entries.find("bn.running_var") != entries.end());
    out_cfg.has_post_quant_conv = (entries.find("post_quant_conv.weight") != entries.end());
    out_cfg.has_quant_conv      = (entries.find("quant_conv.weight") != entries.end());
    return true;
}

class Flux2Vae {
public:
    Flux2VaeConfig cfg{};
    bool loaded = false;
    bool is_encoder = false;
    uint32_t max_h = 0, max_w = 0;

    std::vector<float> bn_mean;
    std::vector<float> bn_var;

    VkBuf b_w{}, b_b{};
    VkBuf b_a{}, b_b_act{}, b_c{};
    VkBuf b_q{}, b_k{}, b_v{};
    VkBuf b_rb{};

    // Strictly distinct-binding pipelines (zero read-write buffer aliasing!)
    VkPipe p_ac_b{}, p_ba_c{}, p_bc_a{}, p_ca_b{}, p_attn{};
    VkPipe p_c_q{}, p_c_k{}, p_c_v{};
    VkPipe p_down_ac_b{}; // asymmetric-pad stride-2 Conv3x3 (encoder only)

    std::unordered_map<std::string, uint32_t> w_off;
    std::unordered_map<std::string, uint32_t> b_off;

    struct VaePC {
        uint32_t mode, C_in, C_out, H, W, w_off, b_off, aux_off, flags;
        float    eps;
        uint32_t H_out, W_out;
    };

    void free_workspace(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_ac_b); eng.free_pipe(p_ba_c); eng.free_pipe(p_bc_a); eng.free_pipe(p_ca_b);
        eng.free_pipe(p_attn);
        eng.free_pipe(p_c_q); eng.free_pipe(p_c_k); eng.free_pipe(p_c_v);
        eng.free_pipe(p_down_ac_b);
        eng.free_buf(b_a); eng.free_buf(b_b_act); eng.free_buf(b_c);
        eng.free_buf(b_q); eng.free_buf(b_k); eng.free_buf(b_v);
        eng.free_buf(b_rb);
        max_h = max_w = 0;
    }

    void free_vulkan(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        free_workspace(eng);
        eng.free_buf(b_w); eng.free_buf(b_b);
        w_off.clear(); b_off.clear();
        bn_mean.clear(); bn_var.clear();
        loaded = false;
        is_encoder = false;
    }

    bool load(DenseVulkanEngine& eng, const std::string& path, bool encoder_mode,
              uint32_t target_h, uint32_t target_w) {
        free_vulkan(eng);
        std::unordered_map<std::string, vae_st::Entry> entries;
        uint64_t data_base = 0;
        if (!flux2_vae_st::parse_header_all(path, entries, data_base)) {
            fprintf(stderr, "[FLUX2 VAE ERR] Failed parsing safetensors header: %s\n", path.c_str());
            return false;
        }
        if (!detect_flux2_vae_config(entries, cfg)) {
            fprintf(stderr, "[FLUX2 VAE ERR] Unrecognized Flux2/MOSS VAE tensor layout in %s\n", path.c_str());
            return false;
        }
        if (!cfg.has_bn) {
            fprintf(stderr, "[FLUX2 VAE ERR] Missing bn.running_mean/var in %s\n", path.c_str());
            return false;
        }

        // Select only tensors needed for this mode (decoder OR encoder) + BN stats
        std::vector<std::pair<std::string, vae_st::Entry>> ordered;
        ordered.reserve(entries.size());
        for (const auto& kv : entries) {
            const std::string& k = kv.first;
            bool want = false;
            if (k == "bn.running_mean" || k == "bn.running_var") {
                want = true;
            } else if (!encoder_mode) {
                want = (k.rfind("decoder.", 0) == 0 || k.rfind("post_quant_conv.", 0) == 0);
            } else {
                want = (k.rfind("encoder.", 0) == 0 || k.rfind("quant_conv.", 0) == 0);
            }
            if (want) ordered.push_back(kv);
        }
        std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
            return a.second.begin < b.second.begin;
        });

        std::vector<float> host_w, host_b;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[FLUX2 VAE ERR] Cannot open %s\n", path.c_str()); return false; }

        auto decode_to_f32 = [](const uint8_t* raw, const std::string& dtype, size_t n_elem, float* dst) -> bool {
            if (dtype == "F32") {
                std::memcpy(dst, raw, n_elem * 4u);
                return true;
            }
            if (dtype == "BF16") {
                const uint16_t* p = (const uint16_t*)raw;
                for (size_t i = 0; i < n_elem; ++i) dst[i] = bf16_to_f32(p[i]);
                return true;
            }
            if (dtype == "F16") {
                const uint16_t* p = (const uint16_t*)raw;
                for (size_t i = 0; i < n_elem; ++i) dst[i] = fp16_to_f32(p[i]);
                return true;
            }
            return false;
        };

        for (const auto& [name, e] : ordered) {
            size_t n_elem = 1;
            for (int64_t d : e.shape) n_elem *= (size_t)d;
            if (e.end < e.begin) {
                std::fclose(f);
                fprintf(stderr, "[FLUX2 VAE ERR] Corrupt data_offsets on tensor '%s'\n", name.c_str());
                return false;
            }
            size_t n_bytes = (size_t)(e.end - e.begin);
            std::vector<uint8_t> raw(n_bytes);
            if (gguf::fseek64(f, data_base + e.begin) != 0 || std::fread(raw.data(), 1, n_bytes, f) != n_bytes) {
                std::fclose(f);
                fprintf(stderr, "[FLUX2 VAE ERR] Short read on tensor '%s'\n", name.c_str());
                return false;
            }
            if (name == "bn.running_mean") {
                bn_mean.resize(n_elem);
                if (!decode_to_f32(raw.data(), e.dtype, n_elem, bn_mean.data())) { std::fclose(f); return false; }
                continue;
            }
            if (name == "bn.running_var") {
                bn_var.resize(n_elem);
                if (!decode_to_f32(raw.data(), e.dtype, n_elem, bn_var.data())) { std::fclose(f); return false; }
                continue;
            }
            bool is_bias = (name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0);
            std::vector<float>& dst = is_bias ? host_b : host_w;
            uint32_t off = (uint32_t)dst.size();
            dst.resize(off + n_elem);
            if (!decode_to_f32(raw.data(), e.dtype, n_elem, dst.data() + off)) {
                std::fclose(f);
                fprintf(stderr, "[FLUX2 VAE ERR] Unsupported dtype '%s' on '%s'\n", e.dtype.c_str(), name.c_str());
                return false;
            }
            if (is_bias) b_off[name] = off; else w_off[name] = off;
        }
        std::fclose(f);

        if (bn_mean.size() != (size_t)(cfg.z_channels * 4u) || bn_var.size() != (size_t)(cfg.z_channels * 4u)) {
            fprintf(stderr, "[FLUX2 VAE ERR] BN dim mismatch (mean=%zu var=%zu expected=%u)\n",
                    bn_mean.size(), bn_var.size(), cfg.z_channels * 4u);
            return false;
        }

        is_encoder = encoder_mode;
        auto up_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_w = eng.make_weight_buf(std::max<VkDeviceSize>(16, (VkDeviceSize)host_w.size() * 4ULL), up_usage);
        b_b = eng.make_weight_buf(std::max<VkDeviceSize>(16, (VkDeviceSize)host_b.size() * 4ULL), up_usage);
        if (!host_w.empty()) eng.upload_chunked(b_w, host_w.data(), (VkDeviceSize)host_w.size() * 4ULL);
        if (!host_b.empty()) eng.upload_chunked(b_b, host_b.data(), (VkDeviceSize)host_b.size() * 4ULL);

        if (!ensure_workspace(eng, target_h, target_w)) {
            free_vulkan(eng);
            return false;
        }
        loaded = true;
        printf("[FLUX2 VAE] Loaded %s (%zu tensors, ch=%u, z=%u->%u BN, %.1f MiB weights, ws %ux%u)\n",
               encoder_mode ? "encoder" : "decoder", ordered.size(),
               encoder_mode ? cfg.enc_ch : cfg.dec_ch,
               cfg.z_channels, cfg.z_channels * 4u,
               (double)(host_w.size() + host_b.size()) * 4.0 / 1048576.0,
               target_w, target_h);
        fflush(stdout);
        return true;
    }

    bool ensure_workspace(DenseVulkanEngine& eng, uint32_t H, uint32_t W) {
        if (max_h >= H && max_w >= W && b_a.buf) return true;
        free_workspace(eng);

        const uint32_t h8 = H / 8u, w8 = W / 8u;
        const uint32_t top_c = is_encoder ? (4u * cfg.enc_ch) : (4u * cfg.dec_ch);
        VkDeviceSize sz_ab = 0, sz_c = 0, sz_rb = 0;
        if (!is_encoder) {
            // Decode peak @ HxW: b_a & b_b_act hold 2*dec_ch (up_blocks.2 upsample -> up_blocks.3.resnets.0),
            // b_c holds max(dec_ch, 4*dec_ch/4) = dec_ch at HxW (or 4*dec_ch at H/2 x W/2 = dec_ch*H*W).
            sz_ab = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)(2u * cfg.dec_ch) * (VkDeviceSize)H * (VkDeviceSize)W * 4ULL);
            sz_c  = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)cfg.dec_ch * (VkDeviceSize)H * (VkDeviceSize)W * 4ULL);
            sz_rb = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)3u * (VkDeviceSize)H * (VkDeviceSize)W * 4ULL);
        } else {
            // Encode peak @ HxW: enc_ch (128) across down_blocks.0; at H/2xW/2: 2*enc_ch (half the elements).
            sz_ab = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)cfg.enc_ch * (VkDeviceSize)H * (VkDeviceSize)W * 4ULL);
            sz_c  = sz_ab;
            sz_rb = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)(2u * cfg.z_channels) * (VkDeviceSize)h8 * (VkDeviceSize)w8 * 4ULL);
        }
        VkDeviceSize sz_qk = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)top_c * (VkDeviceSize)h8 * (VkDeviceSize)w8 * 4ULL);
        auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        b_a     = eng.make_buf(sz_ab, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_b_act = eng.make_buf(sz_ab, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_c     = eng.make_buf(sz_c,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_q     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_k     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_v     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb    = eng.make_host_cached_buf(sz_rb, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        auto mk = [&](const VkBuf& in, const VkBuf& w, const VkBuf& b, const VkBuf& out, const VkBuf& aux) {
            return eng.make_pipe_mem(vae_conv2d_spv, vae_conv2d_spv_len, {in, w, b, out, aux}, sizeof(VaePC), true);
        };
        p_ac_b = mk(b_a, b_w, b_b, b_b_act, b_c);
        p_ba_c = mk(b_b_act, b_w, b_b, b_c, b_a);
        p_bc_a = mk(b_b_act, b_w, b_b, b_a, b_c);
        p_ca_b = mk(b_c, b_w, b_b, b_b_act, b_a);
        p_c_q  = mk(b_c, b_w, b_b, b_q, b_a);
        p_c_k  = mk(b_c, b_w, b_b, b_k, b_a);
        p_c_v  = mk(b_c, b_w, b_b, b_v, b_a);
        p_attn = mk(b_q, b_k, b_v, b_b_act, b_a);
        if (is_encoder) {
            p_down_ac_b = eng.make_pipe_mem(vae_flux2_down_spv, vae_flux2_down_spv_len,
                                            {b_a, b_w, b_b, b_b_act, b_c}, sizeof(VaePC), true);
        }
        max_h = H; max_w = W;
        return true;
    }

    bool has_w(const std::string& n) const { return w_off.find(n) != w_off.end(); }
    uint32_t gw(const std::string& n) const {
        auto it = w_off.find(n);
        if (it == w_off.end()) { fprintf(stderr, "[FLUX2 VAE ERR] Missing weight '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }
    uint32_t gb(const std::string& n) const {
        auto it = b_off.find(n);
        if (it == b_off.end()) { fprintf(stderr, "[FLUX2 VAE ERR] Missing bias '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }

    // Decode normalized Flux2/MOSS latent [128, H/16, W/16] (NCHW FP32) -> RGB8 [H, W, 3]
    bool decode(DenseVulkanEngine& eng, const float* latents_128_nchw, uint32_t H, uint32_t W,
                std::vector<uint8_t>& out_rgb, double* out_ms = nullptr) {
        if (!loaded || is_encoder || !latents_128_nchw || (H % 16u) != 0 || (W % 16u) != 0) return false;
        if (!ensure_workspace(eng, H, W)) return false;

        auto t0 = std::chrono::steady_clock::now();
        const uint32_t h_lat = H / 16u, w_lat = W / 16u;
        const uint32_t h8 = H / 8u, w8 = W / 8u;
        std::vector<float> z32;
        flux2_vae_ref::unbn_unpatchify_2x2(latents_128_nchw, bn_mean.data(), bn_var.data(),
                                           FLUX2_VAE_BN_EPS, (int)cfg.z_channels, (int)h_lat, (int)w_lat, z32);
        eng.upload_chunked(b_a, z32.data(), (VkDeviceSize)z32.size() * 4ULL);

        const uint32_t c1 = cfg.dec_ch;
        const uint32_t c2 = cfg.dec_ch * 2u;
        const uint32_t c4 = cfg.dec_ch * 4u;

        auto gnorm = [&](const VkPipe& p, uint32_t C, uint32_t h, uint32_t w, const std::string& base, bool silu) {
            VaePC pc{0u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, silu ? 1u : 0u, FLUX2_VAE_NORM_EPS, h, w};
            eng.dispatch(p, &pc, sizeof(pc), 32u);
            eng.barrier();
        };
        auto conv3 = [&](const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
            VaePC pc{1u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w};
            vkCmdBindPipeline(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
            vkCmdPushConstants(eng.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(eng.cmd, (w + 15u) / 16u, (h + 15u) / 16u, (Co + 7u) / 8u);
            eng.barrier();
        };
        auto conv1 = [&](const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
            VaePC pc{2u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w};
            uint32_t hw = h * w;
            eng.dispatch2d(p, &pc, sizeof(pc), (hw + 127u) / 128u, (Co + 3u) / 4u);
            eng.barrier();
        };
        auto upsample = [&](const VkPipe& p, uint32_t C, uint32_t h, uint32_t w) {
            uint32_t ho = h * 2u, wo = w * 2u;
            VaePC pc{3u, C, C, h, w, 0u, 0u, 0u, 0u, 0.0f, ho, wo};
            eng.dispatch(p, &pc, sizeof(pc), (C * ho * wo + 127u) / 128u);
            eng.barrier();
        };
        auto copy_buf = [&](const VkBuf& src, const VkBuf& dst, VkDeviceSize bytes) {
            eng.transfer_barrier();
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(eng.cmd, src.buf, dst.buf, 1, &cp);
            eng.transfer_barrier();
        };
        auto resblock = [&](uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base) {
            gnorm(p_ac_b, Ci, h, w, base + ".norm1", true);       // b_a -> b_b_act
            conv3(p_ba_c, Ci, Co, h, w, base + ".conv1", false);  // b_b_act -> b_c
            gnorm(p_ca_b, Co, h, w, base + ".norm2", true);       // b_c -> b_b_act
            if (Ci != Co) {
                std::string sc_key = has_w(base + ".conv_shortcut.weight")
                    ? (base + ".conv_shortcut") : (base + ".nin_shortcut");
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", false);  // b_b_act -> b_c
                conv1(p_ac_b, Ci, Co, h, w, sc_key, true);            // b_a + aux(b_c) -> b_b_act
                copy_buf(b_b_act, b_a, (VkDeviceSize)Co * h * w * 4ULL);
            } else {
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", true);   // b_b_act + aux(b_a) -> b_c
                copy_buf(b_c, b_a, (VkDeviceSize)Co * h * w * 4ULL);
            }
        };

        eng.begin_cmd();
        // 0. Optional post_quant_conv (32 -> 32)
        if (cfg.has_post_quant_conv) {
            conv1(p_ac_b, cfg.z_channels, cfg.z_channels, h8, w8, "post_quant_conv", false);
            copy_buf(b_b_act, b_a, (VkDeviceSize)cfg.z_channels * h8 * w8 * 4ULL);
        }

        // 1. decoder.conv_in: [32, h8, w8] -> [c4, h8, w8]
        conv3(p_ac_b, cfg.z_channels, c4, h8, w8, "decoder.conv_in", false);
        copy_buf(b_b_act, b_a, (VkDeviceSize)c4 * h8 * w8 * 4ULL);

        // 2. decoder.mid_block.resnets.0
        resblock(c4, c4, h8, w8, "decoder.mid_block.resnets.0");

        // 3. decoder.mid_block.attentions.0 (single-head O(1) Flash attention on HWC [hw, c4])
        {
            uint32_t hw = h8 * w8;
            VkDeviceSize bytes = (VkDeviceSize)c4 * hw * 4ULL;
            gnorm(p_ac_b, c4, h8, w8, "decoder.mid_block.attentions.0.group_norm", false);
            auto qkv_step = [&](const std::string& nm, const VkPipe& pt) {
                conv1(p_ba_c, c4, c4, h8, w8, nm, false); // b_b_act -> b_c (NCHW)
                VaePC tpc{5u, c4, c4, h8, w8, 0u, 0u, 0u, 0u, 0.0f, h8, w8};
                eng.dispatch(pt, &tpc, sizeof(tpc), (c4 * hw + 127u) / 128u); // b_c -> b_{q,k,v} (HWC)
                eng.barrier();
            };
            qkv_step("decoder.mid_block.attentions.0.to_q", p_c_q);
            qkv_step("decoder.mid_block.attentions.0.to_k", p_c_k);
            qkv_step("decoder.mid_block.attentions.0.to_v", p_c_v);
            {
                VaePC apc{4u, c4, c4, h8, w8, 0u, 0u, 0u, 0u, 1.0f / std::sqrt((float)c4), h8, w8};
                eng.dispatch(p_attn, &apc, sizeof(apc), (hw + 3u) / 4u);
                eng.barrier();
            }
            {
                VaePC tpc{5u, c4, c4, h8, w8, 0u, 0u, 0u, 1u, 0.0f, h8, w8};
                eng.dispatch(p_ba_c, &tpc, sizeof(tpc), (c4 * hw + 127u) / 128u);
                eng.barrier();
            }
            conv1(p_ca_b, c4, c4, h8, w8, "decoder.mid_block.attentions.0.to_out.0", true);
            copy_buf(b_b_act, b_a, bytes);
        }

        // 4. decoder.mid_block.resnets.1
        resblock(c4, c4, h8, w8, "decoder.mid_block.resnets.1");

        // 5. decoder.up_blocks.0..3 (Diffusers order: 0=lowest res c4, 3=full res c1)
        uint32_t ch = h8, cw = w8;
        // up_blocks.0: c4 -> c4 (3 resnets + upsample)
        for (int j = 0; j < 3; ++j)
            resblock(c4, c4, ch, cw, "decoder.up_blocks.0.resnets." + std::to_string(j));
        upsample(p_ac_b, c4, ch, cw); ch *= 2u; cw *= 2u;
        conv3(p_ba_c, c4, c4, ch, cw, "decoder.up_blocks.0.upsamplers.0.conv", false);
        copy_buf(b_c, b_a, (VkDeviceSize)c4 * ch * cw * 4ULL);

        // up_blocks.1: c4 -> c4 (3 resnets + upsample)
        for (int j = 0; j < 3; ++j)
            resblock(c4, c4, ch, cw, "decoder.up_blocks.1.resnets." + std::to_string(j));
        upsample(p_ac_b, c4, ch, cw); ch *= 2u; cw *= 2u;
        conv3(p_ba_c, c4, c4, ch, cw, "decoder.up_blocks.1.upsamplers.0.conv", false);
        copy_buf(b_c, b_a, (VkDeviceSize)c4 * ch * cw * 4ULL);

        // up_blocks.2: c4->c2, c2->c2, c2->c2 + upsample (lands at full HxW -> write via p_bc_a directly into b_a!)
        resblock(c4, c2, ch, cw, "decoder.up_blocks.2.resnets.0");
        resblock(c2, c2, ch, cw, "decoder.up_blocks.2.resnets.1");
        resblock(c2, c2, ch, cw, "decoder.up_blocks.2.resnets.2");
        upsample(p_ac_b, c2, ch, cw); ch *= 2u; cw *= 2u;
        conv3(p_bc_a, c2, c2, ch, cw, "decoder.up_blocks.2.upsamplers.0.conv", false);

        // up_blocks.3: c2->c1, c1->c1, c1->c1 (no upsampler)
        resblock(c2, c1, ch, cw, "decoder.up_blocks.3.resnets.0");
        resblock(c1, c1, ch, cw, "decoder.up_blocks.3.resnets.1");
        resblock(c1, c1, ch, cw, "decoder.up_blocks.3.resnets.2");

        // 6. decoder.conv_norm_out (GroupNorm32 + SiLU) + decoder.conv_out (c1 -> 3)
        gnorm(p_ac_b, c1, ch, cw, "decoder.conv_norm_out", true);
        conv3(p_ba_c, c1, 3u, ch, cw, "decoder.conv_out", false);
        eng.transfer_barrier();
        VkBufferCopy c_out{0, 0, (VkDeviceSize)3u * ch * cw * 4ULL};
        vkCmdCopyBuffer(eng.cmd, b_c.buf, b_rb.buf, 1, &c_out);
        eng.submit_and_wait();

        const float* p = (const float*)b_rb.mapped;
        const size_t hw = (size_t)H * (size_t)W;
        out_rgb.resize(hw * 3u);
        for (size_t i = 0; i < hw; ++i) {
            for (int c = 0; c < 3; ++c) {
                float v = p[(size_t)c * hw + i] * 0.5f + 0.5f;
                if (!(v >= 0.0f)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                out_rgb[i * 3u + (size_t)c] = (uint8_t)std::lrintf(v * 255.0f);
            }
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Encode RGB8 [H, W, 3] -> normalized Flux2/MOSS latent [128, H/16, W/16] (NCHW FP32)
    bool encode(DenseVulkanEngine& eng, const uint8_t* rgb_u8, uint32_t H, uint32_t W,
                std::vector<float>& out_lat128_nchw, double* out_ms = nullptr) {
        if (!loaded || !is_encoder || !rgb_u8 || (H % 16u) != 0 || (W % 16u) != 0) return false;
        if (!ensure_workspace(eng, H, W)) return false;

        auto t0 = std::chrono::steady_clock::now();
        const size_t hw = (size_t)H * (size_t)W;
        std::vector<float> img_nchw(3u * hw);
        for (size_t i = 0; i < hw; ++i) {
            img_nchw[0u * hw + i] = (float)rgb_u8[i * 3u + 0u] / 127.5f - 1.0f;
            img_nchw[1u * hw + i] = (float)rgb_u8[i * 3u + 1u] / 127.5f - 1.0f;
            img_nchw[2u * hw + i] = (float)rgb_u8[i * 3u + 2u] / 127.5f - 1.0f;
        }
        eng.upload_chunked(b_a, img_nchw.data(), (VkDeviceSize)img_nchw.size() * 4ULL);

        const uint32_t e1 = cfg.enc_ch;
        const uint32_t e2 = cfg.enc_ch * 2u;
        const uint32_t e4 = cfg.enc_ch * 4u;

        auto gnorm = [&](const VkPipe& p, uint32_t C, uint32_t h, uint32_t w, const std::string& base, bool silu) {
            VaePC pc{0u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, silu ? 1u : 0u, FLUX2_VAE_NORM_EPS, h, w};
            eng.dispatch(p, &pc, sizeof(pc), 32u);
            eng.barrier();
        };
        auto conv3 = [&](const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
            VaePC pc{1u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w};
            vkCmdBindPipeline(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
            vkCmdBindDescriptorSets(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
            vkCmdPushConstants(eng.cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(eng.cmd, (w + 15u) / 16u, (h + 15u) / 16u, (Co + 7u) / 8u);
            eng.barrier();
        };
        auto conv1 = [&](const VkPipe& p, uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base, bool add_aux = false) {
            VaePC pc{2u, Ci, Co, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, add_aux ? 2u : 0u, 0.0f, h, w};
            uint32_t hwx = h * w;
            eng.dispatch2d(p, &pc, sizeof(pc), (hwx + 127u) / 128u, (Co + 3u) / 4u);
            eng.barrier();
        };
        auto copy_buf = [&](const VkBuf& src, const VkBuf& dst, VkDeviceSize bytes) {
            eng.transfer_barrier();
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(eng.cmd, src.buf, dst.buf, 1, &cp);
            eng.transfer_barrier();
        };
        auto down_conv3 = [&](uint32_t C, uint32_t h, uint32_t w, const std::string& base) {
            uint32_t ho = h / 2u, wo = w / 2u;
            VaePC pc{0u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, 0u, 0.0f, ho, wo};
            vkCmdBindPipeline(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ac_b.pipe);
            vkCmdBindDescriptorSets(eng.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_down_ac_b.layout, 0, 1, &p_down_ac_b.dset, 0, nullptr);
            vkCmdPushConstants(eng.cmd, p_down_ac_b.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(eng.cmd, (wo + 7u) / 8u, (ho + 7u) / 8u, (C + 7u) / 8u);
            eng.barrier();
            copy_buf(b_b_act, b_a, (VkDeviceSize)C * ho * wo * 4ULL);
        };
        auto resblock = [&](uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base) {
            gnorm(p_ac_b, Ci, h, w, base + ".norm1", true);
            conv3(p_ba_c, Ci, Co, h, w, base + ".conv1", false);
            gnorm(p_ca_b, Co, h, w, base + ".norm2", true);
            if (Ci != Co) {
                std::string sc_key = has_w(base + ".conv_shortcut.weight")
                    ? (base + ".conv_shortcut") : (base + ".nin_shortcut");
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", false);
                conv1(p_ac_b, Ci, Co, h, w, sc_key, true);
                copy_buf(b_b_act, b_a, (VkDeviceSize)Co * h * w * 4ULL);
            } else {
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", true);
                copy_buf(b_c, b_a, (VkDeviceSize)Co * h * w * 4ULL);
            }
        };

        eng.begin_cmd();
        uint32_t ch = H, cw = W;
        // 1. encoder.conv_in: 3 -> e1
        conv3(p_ac_b, 3u, e1, ch, cw, "encoder.conv_in", false);
        copy_buf(b_b_act, b_a, (VkDeviceSize)e1 * ch * cw * 4ULL);

        // 2. encoder.down_blocks.0: e1->e1 (2 resnets + stride-2 asym downsample)
        resblock(e1, e1, ch, cw, "encoder.down_blocks.0.resnets.0");
        resblock(e1, e1, ch, cw, "encoder.down_blocks.0.resnets.1");
        down_conv3(e1, ch, cw, "encoder.down_blocks.0.downsamplers.0.conv");
        ch /= 2u; cw /= 2u;

        // 3. encoder.down_blocks.1: e1->e2, e2->e2 + downsample
        resblock(e1, e2, ch, cw, "encoder.down_blocks.1.resnets.0");
        resblock(e2, e2, ch, cw, "encoder.down_blocks.1.resnets.1");
        down_conv3(e2, ch, cw, "encoder.down_blocks.1.downsamplers.0.conv");
        ch /= 2u; cw /= 2u;

        // 4. encoder.down_blocks.2: e2->e4, e4->e4 + downsample
        resblock(e2, e4, ch, cw, "encoder.down_blocks.2.resnets.0");
        resblock(e4, e4, ch, cw, "encoder.down_blocks.2.resnets.1");
        down_conv3(e4, ch, cw, "encoder.down_blocks.2.downsamplers.0.conv");
        ch /= 2u; cw /= 2u;

        // 5. encoder.down_blocks.3: e4->e4 (2 resnets, no downsample)
        resblock(e4, e4, ch, cw, "encoder.down_blocks.3.resnets.0");
        resblock(e4, e4, ch, cw, "encoder.down_blocks.3.resnets.1");

        // 6. encoder.mid_block: resnets.0 -> attentions.0 -> resnets.1
        resblock(e4, e4, ch, cw, "encoder.mid_block.resnets.0");
        {
            uint32_t hw8 = ch * cw;
            VkDeviceSize bytes = (VkDeviceSize)e4 * hw8 * 4ULL;
            gnorm(p_ac_b, e4, ch, cw, "encoder.mid_block.attentions.0.group_norm", false);
            auto qkv_step = [&](const std::string& nm, const VkPipe& pt) {
                conv1(p_ba_c, e4, e4, ch, cw, nm, false);
                VaePC tpc{5u, e4, e4, ch, cw, 0u, 0u, 0u, 0u, 0.0f, ch, cw};
                eng.dispatch(pt, &tpc, sizeof(tpc), (e4 * hw8 + 127u) / 128u);
                eng.barrier();
            };
            qkv_step("encoder.mid_block.attentions.0.to_q", p_c_q);
            qkv_step("encoder.mid_block.attentions.0.to_k", p_c_k);
            qkv_step("encoder.mid_block.attentions.0.to_v", p_c_v);
            {
                VaePC apc{4u, e4, e4, ch, cw, 0u, 0u, 0u, 0u, 1.0f / std::sqrt((float)e4), ch, cw};
                eng.dispatch(p_attn, &apc, sizeof(apc), (hw8 + 3u) / 4u);
                eng.barrier();
            }
            {
                VaePC tpc{5u, e4, e4, ch, cw, 0u, 0u, 0u, 1u, 0.0f, ch, cw};
                eng.dispatch(p_ba_c, &tpc, sizeof(tpc), (e4 * hw8 + 127u) / 128u);
                eng.barrier();
            }
            conv1(p_ca_b, e4, e4, ch, cw, "encoder.mid_block.attentions.0.to_out.0", true);
            copy_buf(b_b_act, b_a, bytes);
        }
        resblock(e4, e4, ch, cw, "encoder.mid_block.resnets.1");

        // 7. encoder.conv_norm_out (GroupNorm32 + SiLU) + encoder.conv_out (e4 -> 2*z_ch) + optional quant_conv
        const uint32_t z2 = cfg.z_channels * 2u;
        gnorm(p_ac_b, e4, ch, cw, "encoder.conv_norm_out", true);
        conv3(p_ba_c, e4, z2, ch, cw, "encoder.conv_out", false);
        const VkBuf* out_buf = &b_c;
        if (cfg.has_quant_conv) {
            conv1(p_ca_b, z2, z2, ch, cw, "quant_conv", false);
            out_buf = &b_b_act;
        }
        eng.transfer_barrier();
        // DiagonalGaussianRegularizer(sample=False).mode() = first z_channels channels (mean)
        VkBufferCopy c_out{0, 0, (VkDeviceSize)cfg.z_channels * ch * cw * 4ULL};
        vkCmdCopyBuffer(eng.cmd, out_buf->buf, b_rb.buf, 1, &c_out);
        eng.submit_and_wait();

        const float* z_mean = (const float*)b_rb.mapped;
        flux2_vae_ref::patchify_2x2_bn(z_mean, bn_mean.data(), bn_var.data(),
                                       FLUX2_VAE_BN_EPS, (int)cfg.z_channels, (int)ch, (int)cw, out_lat128_nchw);
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
};

} // namespace orochi
