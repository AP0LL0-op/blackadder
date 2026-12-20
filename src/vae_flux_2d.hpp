#pragma once
// vae_flux_2d.hpp — BLACKADDER v2.0 Standalone Flux.1 Autoencoder Decoder (ae.safetensors)
// + Zero-Dependency Pure-C++ PNG Writer (CRC32 + zlib stored blocks) + Base64 Encoder.
// Zero Python, zero libpng, zero ROCm — pure C++17 + Vulkan 1.2 Wave32!
#include "vk_dense_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace orochi {

// Exact Flux.1 / Z-Image-Turbo VAE scaling constants (verified vs sd.cpp auto_encoder_kl.hpp:688-689)
static constexpr float FLUX_VAE_SCALE_FACTOR = 0.3611f;
static constexpr float FLUX_VAE_SHIFT_FACTOR = 0.1159f;
static constexpr float FLUX_VAE_NORM_EPS     = 1e-6f;

// --- Pure-C++ Base64 Encoder ---
static inline std::string base64_encode_bytes(const uint8_t* data, size_t len) {
    static constexpr char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)data[i] << 16;
        if (i + 1 < len) v |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)data[i + 2];
        out.push_back(B64[(v >> 18) & 63]);
        out.push_back(B64[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? B64[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? B64[v & 63] : '=');
    }
    return out;
}

// --- Zero-Dependency Pure-C++ PNG Encoder (CRC32 + Adler32 + zlib stored DEFLATE blocks) ---
namespace png_internal {
static inline uint32_t crc32_update(uint32_t crc, const uint8_t* buf, size_t len) {
    static uint32_t tbl[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            tbl[i] = c;
        }
        inited = true;
    }
    crc ^= 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) crc = tbl[(crc ^ buf[i]) & 0xFFu] ^ (crc >> 8u);
    return crc ^ 0xFFFFFFFFu;
}

static inline uint32_t adler32_compute(const uint8_t* buf, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    size_t i = 0;
    while (i < len) {
        size_t chunk = std::min<size_t>(5552u, len - i);
        for (size_t j = 0; j < chunk; ++j) {
            s1 += buf[i + j];
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
        i += chunk;
    }
    return (s2 << 16u) | s1;
}

static inline void put_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)(v & 0xFFu));
}

static inline void put_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    put_be32(out, (uint32_t)len);
    size_t type_pos = out.size();
    out.insert(out.end(), (const uint8_t*)type, (const uint8_t*)type + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    uint32_t crc = crc32_update(0u, out.data() + type_pos, 4 + len);
    put_be32(out, crc);
}
} // namespace png_internal

static inline std::vector<uint8_t> encode_png_rgb24(int w, int h, const uint8_t* rgb) {
    std::vector<uint8_t> png;
    if (w <= 0 || h <= 0 || !rgb) return png;
    const size_t stride = (size_t)w * 3u;
    const size_t raw_sz = (size_t)h * (1u + stride);
    std::vector<uint8_t> raw(raw_sz);
    for (int y = 0; y < h; ++y) {
        size_t dst = (size_t)y * (1u + stride);
        raw[dst] = 0u; // Filter type 0 (None)
        std::memcpy(raw.data() + dst + 1u, rgb + (size_t)y * stride, stride);
    }

    // Wrap raw scanlines in zlib header + stored DEFLATE blocks + Adler32 trailer
    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw_sz + (raw_sz / 65535u + 2u) * 5u + 6u);
    zbuf.push_back(0x78u); // CMF: DEFLATE, 32K window
    zbuf.push_back(0x01u); // FLG: no dict, fastest level (0x7801 % 31 == 0)
    size_t off = 0;
    while (off < raw_sz) {
        uint16_t blen = (uint16_t)std::min<size_t>(65535u, raw_sz - off);
        bool is_last = (off + blen >= raw_sz);
        zbuf.push_back(is_last ? 0x01u : 0x00u);
        uint16_t nlen = (uint16_t)(~blen);
        zbuf.push_back((uint8_t)(blen & 0xFFu));
        zbuf.push_back((uint8_t)((blen >> 8) & 0xFFu));
        zbuf.push_back((uint8_t)(nlen & 0xFFu));
        zbuf.push_back((uint8_t)((nlen >> 8) & 0xFFu));
        zbuf.insert(zbuf.end(), raw.data() + off, raw.data() + off + blen);
        off += blen;
    }
    png_internal::put_be32(zbuf, png_internal::adler32_compute(raw.data(), raw_sz));

    static constexpr uint8_t SIG[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.reserve(8 + 25 + 12 + zbuf.size() + 12);
    png.insert(png.end(), SIG, SIG + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    png_internal::put_be32(ihdr, (uint32_t)w);
    png_internal::put_be32(ihdr, (uint32_t)h);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(2u); // color type: RGB
    ihdr.push_back(0u); // compression
    ihdr.push_back(0u); // filter
    ihdr.push_back(0u); // interlace
    png_internal::put_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    png_internal::put_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    png_internal::put_chunk(png, "IEND", nullptr, 0);
    return png;
}

static inline bool write_png_rgb24(const std::string& path, int w, int h, const uint8_t* rgb) {
    auto png = encode_png_rgb24(w, h, rgb);
    if (png.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(png.data(), 1, png.size(), f) == png.size());
    std::fclose(f);
    return ok;
}

// --- Minimal JSON safetensors header parser (decoder.* only, F32/BF16/F16) ---
namespace vae_st {
struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;
};

static inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static inline std::string parse_str(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) { ++i; out.push_back(s[i++]); }
        else out.push_back(s[i++]);
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

static inline int64_t parse_i64(const std::string& s, size_t& i) {
    skip_ws(s, i);
    bool neg = false;
    if (i < s.size() && s[i] == '-') { neg = true; ++i; }
    int64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i++] - '0'); }
    return neg ? -v : v;
}

static inline void skip_val(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { parse_str(s, i); return; }
    if (s[i] == '{') {
        ++i; skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; return; }
        while (i < s.size()) {
            parse_str(s, i); skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_val(s, i); skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; break; }
            break;
        }
        return;
    }
    if (s[i] == '[') {
        ++i; skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return; }
        while (i < s.size()) {
            skip_val(s, i); skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; break; }
            break;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n') ++i;
}

static inline bool parse_header(const std::string& path,
                                std::unordered_map<std::string, Entry>& out,
                                uint64_t& out_data_base) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[VAE ERR] Cannot open %s\n", path.c_str()); return false; }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64ULL << 20)) {
        std::fclose(f);
        fprintf(stderr, "[VAE ERR] Invalid safetensors header in %s\n", path.c_str());
        return false;
    }
    std::string hdr((size_t)hlen, '\0');
    if (std::fread(&hdr[0], 1, (size_t)hlen, f) != (size_t)hlen) { std::fclose(f); return false; }
    std::fclose(f);
    out_data_base = 8ULL + hlen;

    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return false;
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}') break;
        std::string key = parse_str(hdr, i);
        skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
        skip_ws(hdr, i);
        if (key == "__metadata__" || i >= hdr.size() || hdr[i] != '{') {
            skip_val(hdr, i);
        } else {
            Entry e{};
            ++i;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                std::string fk = parse_str(hdr, i);
                skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ':') ++i;
                skip_ws(hdr, i);
                if (fk == "dtype") {
                    e.dtype = parse_str(hdr, i);
                } else if (fk == "shape" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ']') { ++i; break; }
                        e.shape.push_back(parse_i64(hdr, i));
                        skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets" && i < hdr.size() && hdr[i] == '[') {
                    ++i;
                    e.begin = (uint64_t)parse_i64(hdr, i);
                    skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
                    e.end = (uint64_t)parse_i64(hdr, i);
                    skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ']') ++i;
                } else {
                    skip_val(hdr, i);
                }
                skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            if (key.rfind("decoder.", 0) == 0) out.emplace(std::move(key), std::move(e));
        }
        skip_ws(hdr, i); if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return !out.empty();
}
} // namespace vae_st

class FluxVaeDecoder {
public:
    bool loaded = false;
    uint32_t max_h = 0, max_w = 0;

    VkBuf b_w{}, b_b{};
    VkBuf b_a{}, b_b_act{}, b_c{};
    VkBuf b_q{}, b_k{}, b_v{};
    VkBuf b_rb{};
    // Distinct-descriptor Vulkan pipelines (zero read-write buffer aliasing!)
    VkPipe p_ac_b{}, p_ba_c{}, p_bc_a{}, p_ca_b{}, p_attn{};
    VkPipe p_c_q{}, p_c_k{}, p_c_v{};

    std::unordered_map<std::string, uint32_t> w_off;
    std::unordered_map<std::string, uint32_t> b_off;

    struct VaePC {
        uint32_t mode, C_in, C_out, H, W, w_off, b_off, aux_off, flags;
        float    eps;
        uint32_t H_out, W_out;
    };

    void free_vulkan(DenseVulkanEngine& eng) {
        if (!eng.dev) return;
        eng.free_pipe(p_ac_b); eng.free_pipe(p_ba_c); eng.free_pipe(p_bc_a); eng.free_pipe(p_ca_b);
        eng.free_pipe(p_attn);
        eng.free_pipe(p_c_q); eng.free_pipe(p_c_k); eng.free_pipe(p_c_v);
        eng.free_buf(b_w); eng.free_buf(b_b);
        eng.free_buf(b_a); eng.free_buf(b_b_act); eng.free_buf(b_c);
        eng.free_buf(b_q); eng.free_buf(b_k); eng.free_buf(b_v);
        eng.free_buf(b_rb);
        loaded = false;
        max_h = max_w = 0;
    }

    bool load(DenseVulkanEngine& eng, const std::string& path, uint32_t target_h, uint32_t target_w) {
        free_vulkan(eng);
        std::unordered_map<std::string, vae_st::Entry> entries;
        uint64_t data_base = 0;
        if (!vae_st::parse_header(path, entries, data_base)) {
            fprintf(stderr, "[VAE ERR] Failed parsing decoder tensors in %s\n", path.c_str());
            return false;
        }
        // Sort deterministically by file offset for sequential reads
        std::vector<std::pair<std::string, vae_st::Entry>> ordered(entries.begin(), entries.end());
        std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
            return a.second.begin < b.second.begin;
        });

        std::vector<float> host_w, host_b;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        for (const auto& [name, e] : ordered) {
            size_t n_elem = 1;
            for (int64_t d : e.shape) n_elem *= (size_t)d;
            size_t n_bytes = e.end - e.begin;
            std::vector<uint8_t> raw(n_bytes);
            if (gguf::fseek64(f, data_base + e.begin) != 0 || std::fread(raw.data(), 1, n_bytes, f) != n_bytes) {
                std::fclose(f);
                fprintf(stderr, "[VAE ERR] Short read on tensor '%s'\n", name.c_str());
                return false;
            }
            bool is_bias = (name.size() >= 5 && name.compare(name.size() - 5, 5, ".bias") == 0);
            std::vector<float>& dst = is_bias ? host_b : host_w;
            uint32_t off = (uint32_t)dst.size();
            dst.resize(off + n_elem);
            if (e.dtype == "F32") {
                std::memcpy(dst.data() + off, raw.data(), n_elem * 4);
            } else if (e.dtype == "BF16") {
                const uint16_t* p = (const uint16_t*)raw.data();
                for (size_t i = 0; i < n_elem; ++i) dst[off + i] = bf16_to_f32(p[i]);
            } else if (e.dtype == "F16") {
                const uint16_t* p = (const uint16_t*)raw.data();
                for (size_t i = 0; i < n_elem; ++i) dst[off + i] = fp16_to_f32(p[i]);
            } else {
                std::fclose(f);
                fprintf(stderr, "[VAE ERR] Unsupported dtype '%s' on '%s'\n", e.dtype.c_str(), name.c_str());
                return false;
            }
            if (is_bias) b_off[name] = off; else w_off[name] = off;
        }
        std::fclose(f);

        auto up_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_w = eng.make_weight_buf(std::max<VkDeviceSize>(16, host_w.size() * 4ULL), up_usage);
        b_b = eng.make_weight_buf(std::max<VkDeviceSize>(16, host_b.size() * 4ULL), up_usage);
        eng.upload_chunked(b_w, host_w.data(), host_w.size() * 4ULL);
        eng.upload_chunked(b_b, host_b.data(), host_b.size() * 4ULL);

        if (!ensure_workspace(eng, target_h, target_w)) {
            free_vulkan(eng);
            return false;
        }
        loaded = true;
        printf("[VAE] Loaded Flux.1 decoder (%zu tensors, %.1f MiB weights, ws %ux%u)\n",
               ordered.size(), (double)(host_w.size() + host_b.size()) * 4.0 / 1048576.0,
               target_w, target_h);
        fflush(stdout);
        return true;
    }

    bool ensure_workspace(DenseVulkanEngine& eng, uint32_t H, uint32_t W) {
        if (max_h >= H && max_w >= W && b_a.buf) return true;
        eng.free_pipe(p_ac_b); eng.free_pipe(p_ba_c); eng.free_pipe(p_bc_a); eng.free_pipe(p_ca_b);
        eng.free_pipe(p_attn);
        eng.free_pipe(p_c_q); eng.free_pipe(p_c_k); eng.free_pipe(p_c_v);
        eng.free_buf(b_a); eng.free_buf(b_b_act); eng.free_buf(b_c);
        eng.free_buf(b_q); eng.free_buf(b_k); eng.free_buf(b_v);
        eng.free_buf(b_rb);

        uint32_t h_lat = H / 8u, w_lat = W / 8u;
        VkDeviceSize sz_ab = (VkDeviceSize)256u * H * W * 4ULL;
        VkDeviceSize sz_c  = (VkDeviceSize)128u * H * W * 4ULL;
        VkDeviceSize sz_qk = std::max<VkDeviceSize>(256ULL, (VkDeviceSize)512u * h_lat * w_lat * 4ULL);
        auto rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        b_a     = eng.make_buf(sz_ab, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_b_act = eng.make_buf(sz_ab, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_c     = eng.make_buf(sz_c,  rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_q     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_k     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_v     = eng.make_buf(sz_qk, rw, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        b_rb    = eng.make_host_cached_buf(std::max<VkDeviceSize>(256ULL, (VkDeviceSize)3u * H * W * 4ULL),
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        auto mk = [&](const VkBuf& in, const VkBuf& w, const VkBuf& b, const VkBuf& out, const VkBuf& aux) {
            return eng.make_pipe_mem(vae_conv2d_spv, vae_conv2d_spv_len, {in, w, b, out, aux}, sizeof(VaePC), true);
        };
        // Standard pipelines: (in, b_w, b_b, out, aux) — strictly distinct in/out/aux buffers
        p_ac_b = mk(b_a, b_w, b_b, b_b_act, b_c);
        p_ba_c = mk(b_b_act, b_w, b_b, b_c, b_a);
        p_bc_a = mk(b_b_act, b_w, b_b, b_a, b_c);
        p_ca_b = mk(b_c, b_w, b_b, b_b_act, b_a);
        // Transpose NCHW -> HWC pipelines for mid.attn_1
        p_c_q  = mk(b_c, b_w, b_b, b_q, b_a);
        p_c_k  = mk(b_c, b_w, b_b, b_k, b_a);
        p_c_v  = mk(b_c, b_w, b_b, b_v, b_a);
        // Flash mid-attention pipeline: (in=b_q, w=b_k, b=b_v, out=b_b_act, aux=b_a)
        p_attn = mk(b_q, b_k, b_v, b_b_act, b_a);
        max_h = H; max_w = W;
        return true;
    }

    uint32_t gw(const std::string& n) const {
        auto it = w_off.find(n);
        if (it == w_off.end()) { fprintf(stderr, "[VAE ERR] Missing weight '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }
    uint32_t gb(const std::string& n) const {
        auto it = b_off.find(n);
        if (it == b_off.end()) { fprintf(stderr, "[VAE ERR] Missing bias '%s'\n", n.c_str()); std::exit(1); }
        return it->second;
    }

    // Decode latent [16, H/8, W/8] (NCHW FP32, unscaled DiT output) -> RGB8 [H, W, 3]
    bool decode(DenseVulkanEngine& eng, const float* latents_nchw, uint32_t H, uint32_t W, std::vector<uint8_t>& out_rgb) {
        if (!loaded || (H % 8u) != 0 || (W % 8u) != 0) return false;
        if (!ensure_workspace(eng, H, W)) return false;

        uint32_t h_lat = H / 8u, w_lat = W / 8u;
        size_t lat_n = (size_t)16u * h_lat * w_lat;
        std::vector<float> scaled(lat_n);
        const float inv_sc = 1.0f / FLUX_VAE_SCALE_FACTOR;
        for (size_t i = 0; i < lat_n; ++i) scaled[i] = latents_nchw[i] * inv_sc + FLUX_VAE_SHIFT_FACTOR;
        eng.upload_chunked(b_a, scaled.data(), lat_n * 4ULL);

        auto gnorm = [&](const VkPipe& p, uint32_t C, uint32_t h, uint32_t w, const std::string& base, bool silu) {
            VaePC pc{0u, C, C, h, w, gw(base + ".weight"), gb(base + ".bias"), 0u, silu ? 1u : 0u, FLUX_VAE_NORM_EPS, h, w};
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
        auto resblock = [&](uint32_t Ci, uint32_t Co, uint32_t h, uint32_t w, const std::string& base) {
            // Input always in b_a, output always lands in b_a (safe up to 256->128 @ 1024x1024!)
            gnorm(p_ac_b, Ci, h, w, base + ".norm1", true);          // b_a -> b_b_act
            conv3(p_ba_c, Ci, Co, h, w, base + ".conv1", false);     // b_b_act -> b_c
            gnorm(p_ca_b, Co, h, w, base + ".norm2", true);          // b_c -> b_b_act
            if (Ci != Co) {
                // Save conv2 output in b_c, then nin_shortcut(b_a) + aux(b_c) -> b_b_act, copy b_b_act -> b_a
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", false);         // b_b_act -> b_c
                conv1(p_ac_b, Ci, Co, h, w, base + ".nin_shortcut", true);   // b_a + aux(b_c) -> b_b_act
                eng.transfer_barrier();
                VkBufferCopy cp{0, 0, (VkDeviceSize)Co * h * w * 4ULL};
                vkCmdCopyBuffer(eng.cmd, b_b_act.buf, b_a.buf, 1, &cp);
                eng.transfer_barrier();
            } else {
                // conv2(b_b_act) + aux(b_a) -> b_c, copy b_c -> b_a
                conv3(p_ba_c, Co, Co, h, w, base + ".conv2", true);          // b_b_act + aux(b_a) -> b_c
                eng.transfer_barrier();
                VkBufferCopy cp{0, 0, (VkDeviceSize)Co * h * w * 4ULL};
                vkCmdCopyBuffer(eng.cmd, b_c.buf, b_a.buf, 1, &cp);
                eng.transfer_barrier();
            }
        };

        eng.begin_cmd();
        // 1. conv_in: [16, h_lat, w_lat] -> [512, h_lat, w_lat] (b_a -> b_b_act -> copy b_a)
        conv3(p_ac_b, 16u, 512u, h_lat, w_lat, "decoder.conv_in", false);
        eng.transfer_barrier();
        {
            VkBufferCopy cp{0, 0, (VkDeviceSize)512u * h_lat * w_lat * 4ULL};
            vkCmdCopyBuffer(eng.cmd, b_b_act.buf, b_a.buf, 1, &cp);
            eng.transfer_barrier();
        }

        // 2. mid.block_1
        resblock(512u, 512u, h_lat, w_lat, "decoder.mid.block_1");

        // 3. mid.attn_1 (single-head O(1)-memory Flash spatial attention on HWC [hw, 512])
        {
            uint32_t hw = h_lat * w_lat;
            VkDeviceSize bytes = (VkDeviceSize)512u * hw * 4ULL;
            gnorm(p_ac_b, 512u, h_lat, w_lat, "decoder.mid.attn_1.norm", false); // b_a -> b_b_act
            auto qkv_step = [&](const std::string& nm, const VkPipe& pt) {
                conv1(p_ba_c, 512u, 512u, h_lat, w_lat, nm, false); // b_b_act -> b_c (NCHW)
                VaePC tpc{5u, 512u, 512u, h_lat, w_lat, 0u, 0u, 0u, 0u, 0.0f, h_lat, w_lat};
                eng.dispatch(pt, &tpc, sizeof(tpc), (512u * hw + 127u) / 128u); // b_c -> b_{q,k,v} (HWC)
                eng.barrier();
            };
            qkv_step("decoder.mid.attn_1.q", p_c_q);
            qkv_step("decoder.mid.attn_1.k", p_c_k);
            qkv_step("decoder.mid.attn_1.v", p_c_v);
            // Flash single-head attention: b_q, b_k, b_v -> b_b_act (HWC)
            {
                VaePC apc{4u, 512u, 512u, h_lat, w_lat, 0u, 0u, 0u, 0u, 1.0f / std::sqrt(512.0f), h_lat, w_lat};
                eng.dispatch(p_attn, &apc, sizeof(apc), (hw + 3u) / 4u);
                eng.barrier();
            }
            // Transpose HWC -> NCHW: b_b_act -> b_c
            {
                VaePC tpc{5u, 512u, 512u, h_lat, w_lat, 0u, 0u, 0u, 1u, 0.0f, h_lat, w_lat};
                eng.dispatch(p_ba_c, &tpc, sizeof(tpc), (512u * hw + 127u) / 128u);
                eng.barrier();
            }
            // proj_out(b_c) + residual(b_a) -> b_b_act, copy b_b_act -> b_a
            conv1(p_ca_b, 512u, 512u, h_lat, w_lat, "decoder.mid.attn_1.proj_out", true);
            eng.transfer_barrier();
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(eng.cmd, b_b_act.buf, b_a.buf, 1, &cp);
            eng.transfer_barrier();
        }

        // 4. mid.block_2 + up.3 .. up.0 + norm_out + conv_out
        resblock(512u, 512u, h_lat, w_lat, "decoder.mid.block_2");

        uint32_t ch = h_lat, cw = w_lat;
        // up.3: 512->512 (3 blocks + upsample)
        for (int j = 0; j < 3; ++j)
            resblock(512u, 512u, ch, cw, "decoder.up.3.block." + std::to_string(j));
        upsample(p_ac_b, 512u, ch, cw); ch *= 2u; cw *= 2u;
        conv3(p_ba_c, 512u, 512u, ch, cw, "decoder.up.3.upsample.conv", false);
        eng.transfer_barrier();
        { VkBufferCopy cp{0, 0, (VkDeviceSize)512u * ch * cw * 4ULL}; vkCmdCopyBuffer(eng.cmd, b_c.buf, b_a.buf, 1, &cp); eng.transfer_barrier(); }

        // up.2: 512->512 (3 blocks + upsample)
        for (int j = 0; j < 3; ++j)
            resblock(512u, 512u, ch, cw, "decoder.up.2.block." + std::to_string(j));
        upsample(p_ac_b, 512u, ch, cw); ch *= 2u; cw *= 2u;
        conv3(p_ba_c, 512u, 512u, ch, cw, "decoder.up.2.upsample.conv", false);
        eng.transfer_barrier();
        { VkBufferCopy cp{0, 0, (VkDeviceSize)512u * ch * cw * 4ULL}; vkCmdCopyBuffer(eng.cmd, b_c.buf, b_a.buf, 1, &cp); eng.transfer_barrier(); }

        // up.1: 512->256, 256->256, 256->256 + upsample
        resblock(512u, 256u, ch, cw, "decoder.up.1.block.0");
        resblock(256u, 256u, ch, cw, "decoder.up.1.block.1");
        resblock(256u, 256u, ch, cw, "decoder.up.1.block.2");
        upsample(p_ac_b, 256u, ch, cw); ch *= 2u; cw *= 2u;
        // NOTE: at 1024x1024, b_b_act is 1024 MiB, b_c is 512 MiB! Submit up.1.upsample.conv into b_a!
        conv3(p_bc_a, 256u, 256u, ch, cw, "decoder.up.1.upsample.conv", false);

        // up.0: 256->128, 128->128, 128->128 (no upsample!)
        resblock(256u, 128u, ch, cw, "decoder.up.0.block.0");
        resblock(128u, 128u, ch, cw, "decoder.up.0.block.1");
        resblock(128u, 128u, ch, cw, "decoder.up.0.block.2");

        // norm_out (GroupNorm32 + SiLU) + conv_out (128->3)
        gnorm(p_ac_b, 128u, ch, cw, "decoder.norm_out", true);
        conv3(p_ba_c, 128u, 3u, ch, cw, "decoder.conv_out", false);
        eng.transfer_barrier();
        VkBufferCopy c_out{0, 0, (VkDeviceSize)3u * ch * cw * 4ULL};
        vkCmdCopyBuffer(eng.cmd, b_c.buf, b_rb.buf, 1, &c_out);
        eng.submit_and_wait();

        // Convert NCHW [-1, 1] -> packed RGB8 [H, W, 3]
        const float* p = (const float*)b_rb.mapped;
        const size_t hw = (size_t)H * W;
        out_rgb.resize(hw * 3u);
        for (size_t i = 0; i < hw; ++i) {
            for (int c = 0; c < 3; ++c) {
                float v = p[(size_t)c * hw + i] * 0.5f + 0.5f;
                if (!(v >= 0.0f)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                out_rgb[i * 3u + c] = (uint8_t)std::lrintf(v * 255.0f);
            }
        }
        return true;
    }
};

} // namespace orochi
