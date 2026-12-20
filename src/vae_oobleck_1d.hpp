#pragma once
// vae_oobleck_1d.hpp — [v2.0-audio] Pure Vulkan 1.2 AutoencoderOobleck 1D Stereo 48 kHz Decoder + WAV Writer
// Matches acestep.cpp/src/vae.h exactly:
//   conv1(64->2048, k=7, pad=3) -> 5x block(SnakeBeta + ConvTranspose1d + 3x ResUnit(dil=1,3,9))
//   -> SnakeBeta + conv2(128->2, k=7, pad=3, no bias)
//   Upsample: 10 x 6 x 4 x 4 x 2 = 1920x (25 Hz latents -> 48 kHz stereo PCM)
//   Weight norm fused in FP32 at load time; pre-transposed to [K, C_out, C_in] for coalesced GPU loads.
//   ZERO CUDA, ZERO PyTorch, ZERO Python, ZERO col2im scratch, 100% deterministic Vulkan teardown.
#include "vk_dense_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace orochi {
namespace audio_vae {

// ---------- Pure C++ 48 kHz 16-bit Stereo PCM RIFF WAV Writer ----------
struct WavHeaderInfo {
    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint32_t byte_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits_per_sample = 0;
    uint32_t data_bytes = 0;
};

static inline void wav_put_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void wav_put_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint16_t wav_get_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t wav_get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline bool encode_wav_pcm16_stereo(const float* ch0, const float* ch1, size_t n_frames,
                                           uint32_t sample_rate, std::vector<uint8_t>& out_bytes) {
    if ((!ch0 || !ch1) && n_frames > 0) return false;
    if (n_frames > (size_t)0x3FFFFFF0ULL) return false;
    const uint16_t num_ch = 2u;
    const uint16_t bps = 16u;
    const uint16_t block_align = (uint16_t)(num_ch * (bps / 8u));
    const uint32_t byte_rate = sample_rate * block_align;
    const uint32_t data_bytes = (uint32_t)(n_frames * block_align);
    const uint32_t riff_size = 36u + data_bytes;

    out_bytes.resize(44u + (size_t)data_bytes);
    uint8_t* h = out_bytes.data();
    std::memcpy(h + 0,  "RIFF", 4);
    wav_put_u32(h + 4,  riff_size);
    std::memcpy(h + 8,  "WAVE", 4);
    std::memcpy(h + 12, "fmt ", 4);
    wav_put_u32(h + 16, 16u);
    wav_put_u16(h + 20, 1u); // PCM
    wav_put_u16(h + 22, num_ch);
    wav_put_u32(h + 24, sample_rate);
    wav_put_u32(h + 28, byte_rate);
    wav_put_u16(h + 32, block_align);
    wav_put_u16(h + 34, bps);
    std::memcpy(h + 36, "data", 4);
    wav_put_u32(h + 40, data_bytes);

    uint8_t* p = h + 44;
    for (size_t i = 0; i < n_frames; ++i) {
        auto cvt = [](float v) -> int16_t {
            if (!std::isfinite(v)) v = 0.0f;
            if (v >  1.0f) v =  1.0f;
            if (v < -1.0f) v = -1.0f;
            int q = (int)std::lrintf(v * 32767.0f);
            if (q >  32767) q =  32767;
            if (q < -32767) q = -32767;
            return (int16_t)q;
        };
        int16_t l = cvt(ch0[i]);
        int16_t r = cvt(ch1[i]);
        wav_put_u16(p + 0, (uint16_t)l);
        wav_put_u16(p + 2, (uint16_t)r);
        p += 4;
    }
    return true;
}

static inline bool write_wav_pcm16_stereo(const std::string& path, const float* planar_stereo,
                                          size_t n_frames, uint32_t sample_rate = 48000u) {
    if (!planar_stereo && n_frames > 0) return false;
    std::vector<uint8_t> bytes;
    if (!encode_wav_pcm16_stereo(planar_stereo, planar_stereo + n_frames, n_frames, sample_rate, bytes))
        return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    size_t nw = std::fwrite(bytes.data(), 1, bytes.size(), f);
    bool ok = (nw == bytes.size()) && (std::fclose(f) == 0);
    return ok;
}

static inline bool parse_wav_header(const uint8_t* data, size_t len, WavHeaderInfo& out) {
    if (!data || len < 44) return false;
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) return false;
    if (std::memcmp(data + 12, "fmt ", 4) != 0 || std::memcmp(data + 36, "data", 4) != 0) return false;
    if (wav_get_u32(data + 16) != 16u) return false;
    out.audio_format = wav_get_u16(data + 20);
    out.num_channels = wav_get_u16(data + 22);
    out.sample_rate = wav_get_u32(data + 24);
    out.byte_rate = wav_get_u32(data + 28);
    out.block_align = wav_get_u16(data + 32);
    out.bits_per_sample = wav_get_u16(data + 34);
    out.data_bytes = wav_get_u32(data + 40);
    return (wav_get_u32(data + 4) == 36u + out.data_bytes) && (44u + (size_t)out.data_bytes <= len);
}

// ---------- Exact CPU Reference Helpers (for deterministic tests & verification) ----------
static inline void snake_beta_cpu(const float* x, const float* exp_a, const float* inv_b,
                                  int C, int T, float* y) {
    for (int c = 0; c < C; ++c) {
        const float a = exp_a[c];
        const float ib = inv_b[c];
        for (int t = 0; t < T; ++t) {
            float v = x[(size_t)c * T + t];
            float s = std::sin(a * v);
            y[(size_t)c * T + t] = v + (s * s) * ib;
        }
    }
}

// Weight-norm fusion matching vae.h:61-125:
//   Conv1d raw GGUF [K, IC, OC] (flat [oc * IC * K + ic * K + k]) -> transposed [K, OC, IC]
//   ConvTranspose1d raw GGUF [K, OC, IC] (flat [ic * OC * K + oc * K + k]) -> transposed [K, OC, IC]
static inline void fuse_wn_conv1d_to_kocic(const float* g, const float* v,
                                           int OC, int IC, int K, float* dst_kocic) {
    const int fan = IC * K;
    for (int oc = 0; oc < OC; ++oc) {
        double nsq = 0.0;
        for (int i = 0; i < fan; ++i) {
            double vv = (double)v[(size_t)oc * fan + i];
            nsq += vv * vv;
        }
        float s = g[oc] / ((float)std::sqrt(nsq) + 1e-12f);
        for (int ic = 0; ic < IC; ++ic) {
            for (int k = 0; k < K; ++k) {
                dst_kocic[((size_t)k * OC + oc) * IC + ic] =
                    v[((size_t)oc * IC + ic) * K + k] * s;
            }
        }
    }
}

static inline void fuse_wn_conv_t1d_to_kocic(const float* g, const float* v,
                                             int IC, int OC, int K, float* dst_kocic) {
    const int fan = OC * K;
    for (int ic = 0; ic < IC; ++ic) {
        double nsq = 0.0;
        for (int i = 0; i < fan; ++i) {
            double vv = (double)v[(size_t)ic * fan + i];
            nsq += vv * vv;
        }
        float s = g[ic] / ((float)std::sqrt(nsq) + 1e-12f);
        for (int oc = 0; oc < OC; ++oc) {
            for (int k = 0; k < K; ++k) {
                dst_kocic[((size_t)k * OC + oc) * IC + ic] =
                    v[((size_t)ic * OC + oc) * K + k] * s;
            }
        }
    }
}

// Reference PyTorch-semantics Conv1d (x: [IC, T_in], w_ocick: [OC, IC, K])
static inline void conv1d_cpu_ref(const float* x, const float* w_ocick, const float* bias,
                                  const float* skip, int IC, int OC, int T_in, int T_out,
                                  int K, int stride, int pad, int dilation, float* y) {
    for (int oc = 0; oc < OC; ++oc) {
        float b = bias ? bias[oc] : 0.0f;
        for (int to = 0; to < T_out; ++to) {
            float acc = b;
            for (int ic = 0; ic < IC; ++ic) {
                for (int k = 0; k < K; ++k) {
                    int ti = to * stride + k * dilation - pad;
                    if (ti >= 0 && ti < T_in) {
                        acc += x[(size_t)ic * T_in + ti] * w_ocick[((size_t)oc * IC + ic) * K + k];
                    }
                }
            }
            size_t oi = (size_t)oc * T_out + to;
            if (skip) acc += skip[oi];
            y[oi] = acc;
        }
    }
}

// Reference PyTorch-semantics ConvTranspose1d (x: [IC, T_in], w_icock: [IC, OC, K])
static inline void conv_transpose1d_cpu_ref(const float* x, const float* w_icock, const float* bias,
                                            int IC, int OC, int T_in, int T_out,
                                            int K, int stride, int pad, float* y) {
    for (int oc = 0; oc < OC; ++oc) {
        float b = bias ? bias[oc] : 0.0f;
        for (int to = 0; to < T_out; ++to) y[(size_t)oc * T_out + to] = b;
    }
    for (int ic = 0; ic < IC; ++ic) {
        for (int ti = 0; ti < T_in; ++ti) {
            float xv = x[(size_t)ic * T_in + ti];
            for (int oc = 0; oc < OC; ++oc) {
                for (int k = 0; k < K; ++k) {
                    int to = ti * stride + k - pad;
                    if (to >= 0 && to < T_out) {
                        y[(size_t)oc * T_out + to] += xv * w_icock[((size_t)ic * OC + oc) * K + k];
                    }
                }
            }
        }
    }
}

// Same gather-form indexing used by shaders/vae_conv1d.comp op=2 (for exact CPU parity tests!)
static inline void conv_transpose1d_gather_cpu(const float* x, const float* w_kocic, const float* bias,
                                               int IC, int OC, int T_in, int T_out,
                                               int K, int stride, int pad, float* y) {
    int n_q = (T_out - 1 + pad) / stride + 1;
    for (int oc = 0; oc < OC; ++oc) {
        float b = bias ? bias[oc] : 0.0f;
        for (int q = 0; q < n_q; ++q) {
            for (int ph = 0; ph < stride; ++ph) {
                int to = q * stride + ph - pad;
                if (to < 0 || to >= T_out) continue;
                float acc = b;
                for (int m = 0; ; ++m) {
                    int k = ph + m * stride;
                    if (k >= K) break;
                    int ti = q - m;
                    if (ti < 0 || ti >= T_in) continue;
                    for (int ic = 0; ic < IC; ++ic) {
                        acc += x[(size_t)ic * T_in + ti] * w_kocic[((size_t)k * OC + oc) * IC + ic];
                    }
                }
                y[(size_t)oc * T_out + to] = acc;
            }
        }
    }
}

} // namespace audio_vae

// ---------- Pure Vulkan 1.2 AutoencoderOobleck 1D Stereo Decoder ----------
class OobleckVae1D {
public:
    struct ConvDesc {
        uint32_t w_off = 0, b_off = 0;
        uint32_t c_in = 0, c_out = 0, k = 0, stride = 1, pad = 0, dil = 1;
        bool has_bias = true;
    };
    struct SnakeDesc { uint32_t a_off = 0, b_off = 0, c = 0; };
    struct ResUnitDesc { SnakeDesc s1, s2; ConvDesc c1, c2; };
    struct BlockDesc { SnakeDesc s; ConvDesc ct; ResUnitDesc ru[3]; };

    struct VaePC {
        uint32_t op, C_in, C_out, T_in, T_out, kernel, stride, pad, dilation, flags, w_off, b_off;
    };

    DenseVulkanEngine* vk = nullptr;
    bool loaded = false;
    int cap_t_lat = 0;
    uint32_t sample_rate = 48000u;
    uint32_t upsample = 1920u;

    ConvDesc conv1{};
    BlockDesc blk[5]{};
    SnakeDesc final_snake{};
    ConvDesc conv2{};

    VkBuf b_w{}, b_par{};
    VkBuf b_in{}, b_buf_a{}, b_buf_b{}, b_skip{}, b_out{}, b_stg{};
    VkPipe p_a2b{}, p_b2a{}, p_a2b_skip{}, p_b2a_skip{};
    VkPipe p_in2a{}, p_a2out{}, p_b2out{};

    OobleckVae1D() = default;
    ~OobleckVae1D() { destroy(); }
    OobleckVae1D(const OobleckVae1D&) = delete;
    OobleckVae1D& operator=(const OobleckVae1D&) = delete;

    void destroy() {
        if (!vk || !vk->dev) { loaded = false; return; }
        auto fp = [&](VkPipe& p) { if (p.pipe) vk->free_pipe(p); };
        auto fb = [&](VkBuf& b)  { if (b.buf)  vk->free_buf(b);  };
        fp(p_a2b); fp(p_b2a); fp(p_a2b_skip); fp(p_b2a_skip);
        fp(p_in2a); fp(p_a2out); fp(p_b2out);
        fb(b_in); fb(b_buf_a); fb(b_buf_b); fb(b_skip); fb(b_out); fb(b_stg);
        fb(b_w); fb(b_par);
        cap_t_lat = 0;
        loaded = false;
    }

    bool load(DenseVulkanEngine& engine, const std::string& gguf_path) {
        destroy();
        vk = &engine;
        gguf::GgufIndex idx;
        if (!gguf::open_gguf_index(gguf_path, false, idx)) {
            fprintf(stderr, "[AUDIO-VAE ERR] Failed opening %s\n", gguf_path.c_str());
            return false;
        }
        auto read_f32_tensor = [&](const std::string& name, std::vector<float>& dst) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[AUDIO-VAE ERR] Missing tensor '%s'\n", name.c_str());
                return false;
            }
            const auto& gt = it->second;
            size_t nel = 1;
            for (int d = 0; d < gt.ndims; ++d) nel *= (size_t)gt.dims[d];
            size_t nbytes = gguf::ggml_row_bytes(gt.type, (int)nel);
            if (nbytes == 0) {
                fprintf(stderr, "[AUDIO-VAE ERR] Unsupported type %u on '%s'\n", gt.type, name.c_str());
                return false;
            }
            FILE* f = std::fopen(idx.files[gt.file_idx].c_str(), "rb");
            if (!f) return false;
            gguf::fseek64(f, gt.abs_offset);
            std::vector<uint8_t> raw(nbytes);
            bool ok = gguf::read_exact(f, raw.data(), nbytes);
            std::fclose(f);
            if (!ok) return false;
            dst.resize(nel);
            return gguf::dequant_ggml_row(raw.data(), gt.type, (int)nel, dst.data());
        };

        std::vector<float> w_pool, par_pool;
        w_pool.reserve(85ULL * 1024ULL * 1024ULL); // ~324 MiB FP32 total
        par_pool.reserve(65536);

        auto load_bias = [&](const std::string& name, uint32_t& off, uint32_t expect_c) -> bool {
            std::vector<float> b;
            if (!read_f32_tensor(name, b) || b.size() != expect_c) {
                fprintf(stderr, "[AUDIO-VAE ERR] Bias '%s' size mismatch (got %zu, expect %u)\n",
                        name.c_str(), b.size(), expect_c);
                return false;
            }
            off = (uint32_t)par_pool.size();
            par_pool.insert(par_pool.end(), b.begin(), b.end());
            return true;
        };
        auto load_snake = [&](const std::string& pfx, uint32_t expect_c, SnakeDesc& sd) -> bool {
            std::vector<float> a, b;
            if (!read_f32_tensor(pfx + ".alpha", a) || a.size() != expect_c) return false;
            if (!read_f32_tensor(pfx + ".beta",  b) || b.size() != expect_c) return false;
            sd.c = expect_c;
            sd.a_off = (uint32_t)par_pool.size();
            for (float v : a) par_pool.push_back(std::exp(v));
            sd.b_off = (uint32_t)par_pool.size();
            for (float v : b) par_pool.push_back(1.0f / std::exp(v));
            return true;
        };
        auto load_conv = [&](const std::string& pfx, uint32_t ic, uint32_t oc, uint32_t k,
                             uint32_t stride, uint32_t pad, uint32_t dil, bool has_bias,
                             ConvDesc& cd) -> bool {
            std::vector<float> g, v;
            if (!read_f32_tensor(pfx + ".weight_g", g) || g.size() != oc) return false;
            if (!read_f32_tensor(pfx + ".weight_v", v) || v.size() != (size_t)oc * ic * k) return false;
            cd.w_off = (uint32_t)w_pool.size();
            cd.c_in = ic; cd.c_out = oc; cd.k = k; cd.stride = stride; cd.pad = pad; cd.dil = dil;
            cd.has_bias = has_bias;
            w_pool.resize(w_pool.size() + (size_t)k * oc * ic);
            audio_vae::fuse_wn_conv1d_to_kocic(g.data(), v.data(), (int)oc, (int)ic, (int)k,
                                               w_pool.data() + cd.w_off);
            if (has_bias) return load_bias(pfx + ".bias", cd.b_off, oc);
            cd.b_off = 0;
            return true;
        };
        auto load_conv_t = [&](const std::string& pfx, uint32_t ic, uint32_t oc, uint32_t k,
                               uint32_t stride, uint32_t pad, ConvDesc& cd) -> bool {
            std::vector<float> g, v;
            if (!read_f32_tensor(pfx + ".weight_g", g) || g.size() != ic) return false;
            if (!read_f32_tensor(pfx + ".weight_v", v) || v.size() != (size_t)ic * oc * k) return false;
            cd.w_off = (uint32_t)w_pool.size();
            cd.c_in = ic; cd.c_out = oc; cd.k = k; cd.stride = stride; cd.pad = pad; cd.dil = 1;
            cd.has_bias = true;
            w_pool.resize(w_pool.size() + (size_t)k * oc * ic);
            audio_vae::fuse_wn_conv_t1d_to_kocic(g.data(), v.data(), (int)ic, (int)oc, (int)k,
                                                 w_pool.data() + cd.w_off);
            return load_bias(pfx + ".bias", cd.b_off, oc);
        };

        if (!load_conv("decoder.conv1", 64, 2048, 7, 1, 3, 1, true, conv1)) return false;

        static const uint32_t strides[5] = {10, 6, 4, 4, 2};
        static const uint32_t in_ch[5]   = {2048, 1024, 512, 256, 128};
        static const uint32_t out_ch[5]  = {1024, 512, 256, 128, 128};
        static const uint32_t dils[3]    = {1, 3, 9};
        for (int i = 0; i < 5; ++i) {
            std::string bp = "decoder.block." + std::to_string(i);
            uint32_t st = strides[i], k = st * 2u, p = (k - st) / 2u;
            if (!load_snake(bp + ".snake1", in_ch[i], blk[i].s)) return false;
            if (!load_conv_t(bp + ".conv_t1", in_ch[i], out_ch[i], k, st, p, blk[i].ct)) return false;
            for (int r = 0; r < 3; ++r) {
                std::string rp = bp + ".res_unit" + std::to_string(r + 1);
                uint32_t d = dils[r];
                if (!load_snake(rp + ".snake1", out_ch[i], blk[i].ru[r].s1)) return false;
                if (!load_conv(rp + ".conv1", out_ch[i], out_ch[i], 7, 1, 3u * d, d, true, blk[i].ru[r].c1)) return false;
                if (!load_snake(rp + ".snake2", out_ch[i], blk[i].ru[r].s2)) return false;
                if (!load_conv(rp + ".conv2", out_ch[i], out_ch[i], 1, 1, 0, 1, true, blk[i].ru[r].c2)) return false;
            }
        }
        if (!load_snake("decoder.snake1", 128, final_snake)) return false;
        if (!load_conv("decoder.conv2", 128, 2, 7, 1, 3, 1, false, conv2)) return false;

        const VkBufferUsageFlags U = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        b_w   = vk->make_weight_buf(w_pool.size() * 4ULL, U);
        b_par = vk->make_weight_buf(std::max<size_t>(16, par_pool.size()) * 4ULL, U);
        vk->upload_chunked(b_w, w_pool.data(), w_pool.size() * 4ULL);
        vk->upload_chunked(b_par, par_pool.data(), par_pool.size() * 4ULL);
        loaded = true;
        printf("[AUDIO-VAE] Loaded Oobleck 1D decoder (5 blocks, 1920x, 48 kHz stereo) | weights=%.1f MiB FP32\n",
               (double)(w_pool.size() * 4ULL) / 1048576.0);
        fflush(stdout);
        return true;
    }

    void ensure_workspace(int t_lat_cap) {
        if (t_lat_cap <= cap_t_lat) return;
        auto fp = [&](VkPipe& p) { if (p.pipe) vk->free_pipe(p); };
        auto fb = [&](VkBuf& b)  { if (b.buf)  vk->free_buf(b);  };
        fp(p_a2b); fp(p_b2a); fp(p_a2b_skip); fp(p_b2a_skip);
        fp(p_in2a); fp(p_a2out); fp(p_b2out);
        fb(b_in); fb(b_buf_a); fb(b_buf_b); fb(b_skip); fb(b_out); fb(b_stg);

        cap_t_lat = t_lat_cap;
        const size_t t_aud = (size_t)cap_t_lat * upsample;
        // Max intermediate tensor size occurs at block 4 (C=128, T=t_lat*1920)
        // (Block 0..4: 2048*1, 1024*10, 512*60, 256*240, 128*960, 128*1920 => 128*1920 is max!)
        const VkDeviceSize work_bytes = (VkDeviceSize)128ULL * t_aud * 4ULL;
        const VkDeviceSize in_bytes   = (VkDeviceSize)64ULL * (size_t)cap_t_lat * 4ULL;
        const VkDeviceSize out_bytes  = (VkDeviceSize)2ULL * t_aud * 4ULL;
        const VkBufferUsageFlags S = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        b_in    = vk->make_buf(in_bytes, S, DL);
        b_buf_a = vk->make_buf(work_bytes, S, DL);
        b_buf_b = vk->make_buf(work_bytes, S, DL);
        b_skip  = vk->make_buf(work_bytes, S, DL);
        b_out   = vk->make_buf(out_bytes, S, DL);
        b_stg   = vk->make_host_cached_buf(std::max(in_bytes, out_bytes), S);

        auto mp = [&](const VkBuf& bx, const VkBuf& baux, const VkBuf& by) {
            return vk->make_pipe_mem(vae_conv1d_spv, vae_conv1d_spv_len, {bx, b_w, b_par, baux, by}, sizeof(VaePC), true);
        };
        p_in2a       = mp(b_in,    b_in,    b_buf_a);
        p_a2b        = mp(b_buf_a, b_in,    b_buf_b);
        p_b2a        = mp(b_buf_b, b_in,    b_buf_a);
        p_a2b_skip   = mp(b_buf_a, b_skip,  b_buf_b);
        p_b2a_skip   = mp(b_buf_b, b_skip,  b_buf_a);
        p_a2out      = mp(b_buf_a, b_in,    b_out);
        p_b2out      = mp(b_buf_b, b_in,    b_out);
    }

    // Decode single tile: latent_tm is [T_tile, 64] time-major -> out_planar [2, T_tile * 1920]
    bool decode_tile(const float* latent_tm, int T_tile, float* out_planar, int& out_T_audio) {
        if (!loaded || T_tile <= 0) return false;
        ensure_workspace(std::max(cap_t_lat, T_tile));

        // Transpose [T_tile, 64] -> [64, T_tile] on CPU into pinned staging (tiny: < 128 KB)
        float* stg = (float*)b_stg.mapped;
        for (int c = 0; c < 64; ++c) {
            for (int t = 0; t < T_tile; ++t) {
                stg[(size_t)c * T_tile + t] = latent_tm[(size_t)t * 64 + c];
            }
        }
        const int T_out_total = T_tile * (int)upsample;
        out_T_audio = T_out_total;

        vk->begin_cmd();
        VkBufferCopy cp_in{0, 0, (VkDeviceSize)64ULL * T_tile * 4ULL};
        vkCmdCopyBuffer(vk->cmd, b_stg.buf, b_in.buf, 1, &cp_in);
        vk->transfer_barrier();

        auto run_snake = [&](bool in_a, const SnakeDesc& sd, uint32_t T) {
            VaePC pc{0u, sd.c, sd.c, T, T, 0u, 1u, 0u, 1u, 0u, sd.a_off, sd.b_off};
            vk->dispatch(in_a ? p_a2b : p_b2a, &pc, sizeof(pc), (sd.c * T + 127u) / 128u);
            vk->barrier();
        };
        auto run_conv = [&](const VkPipe& p, const ConvDesc& cd, uint32_t T_in, uint32_t T_out, bool add_skip) {
            uint32_t flags = (cd.has_bias ? 1u : 0u) | (add_skip ? 2u : 0u);
            VaePC pc{1u, cd.c_in, cd.c_out, T_in, T_out, cd.k, cd.stride, cd.pad, cd.dil, flags, cd.w_off, cd.b_off};
            vk->dispatch2d(p, &pc, sizeof(pc), (cd.c_out + 15u) / 16u, (T_out + 31u) / 32u);
            vk->barrier();
        };
        auto run_conv_t = [&](bool in_a, const ConvDesc& cd, uint32_t T_in, uint32_t T_out) {
            uint32_t n_q = (T_out - 1u + cd.pad) / cd.stride + 1u;
            VaePC pc{2u, cd.c_in, cd.c_out, T_in, T_out, cd.k, cd.stride, cd.pad, 1u, cd.has_bias ? 1u : 0u, cd.w_off, cd.b_off};
            vkCmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (in_a ? p_a2b : p_b2a).pipe);
            vkCmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, (in_a ? p_a2b : p_b2a).layout, 0, 1,
                                    &(in_a ? p_a2b : p_b2a).dset, 0, nullptr);
            vkCmdPushConstants(vk->cmd, (in_a ? p_a2b : p_b2a).layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(vk->cmd, (cd.c_out + 15u) / 16u, (n_q + 31u) / 32u, cd.stride);
            vk->barrier();
        };

        // conv1: b_in -> b_buf_a
        uint32_t T_cur = (uint32_t)T_tile;
        run_conv(p_in2a, conv1, T_cur, T_cur, false);
        bool in_a = true;

        // 5 upsample blocks
        for (int i = 0; i < 5; ++i) {
            const BlockDesc& b = blk[i];
            run_snake(in_a, b.s, T_cur);
            in_a = !in_a;
            uint32_t T_next = T_cur * b.ct.stride;
            run_conv_t(in_a, b.ct, T_cur, T_next);
            in_a = !in_a;
            T_cur = T_next;

            for (int r = 0; r < 3; ++r) {
                const ResUnitDesc& ru = b.ru[r];
                // Save skip = current buffer into b_skip
                vk->transfer_barrier();
                VkBufferCopy cp_sk{0, 0, (VkDeviceSize)ru.c1.c_in * T_cur * 4ULL};
                vkCmdCopyBuffer(vk->cmd, (in_a ? b_buf_a : b_buf_b).buf, b_skip.buf, 1, &cp_sk);
                vk->transfer_barrier();

                run_snake(in_a, ru.s1, T_cur); in_a = !in_a;
                run_conv(in_a ? p_a2b : p_b2a, ru.c1, T_cur, T_cur, false); in_a = !in_a;
                run_snake(in_a, ru.s2, T_cur); in_a = !in_a;
                // Fused conv2(k=1) + bias + residual skip!
                run_conv(in_a ? p_a2b_skip : p_b2a_skip, ru.c2, T_cur, T_cur, true); in_a = !in_a;
            }
        }

        // Final snake + conv2 (128 -> 2, k=7, pad=3, no bias) -> b_out
        run_snake(in_a, final_snake, T_cur); in_a = !in_a;
        run_conv(in_a ? p_a2out : p_b2out, conv2, T_cur, T_cur, false);

        vk->transfer_barrier();
        VkBufferCopy cp_out{0, 0, (VkDeviceSize)2ULL * T_cur * 4ULL};
        vkCmdCopyBuffer(vk->cmd, b_out.buf, b_stg.buf, 1, &cp_out);
        vk->submit_and_wait();

        std::memcpy(out_planar, b_stg.mapped, (size_t)2ULL * T_cur * 4ULL);
        return true;
    }

    // Overlap-discard tiled decode matching acestep.cpp/src/vae.h:472-565
    // latent_tm: [T_latent, 64] -> out_planar: [2, T_latent * 1920]
    bool decode_tiled(const float* latent_tm, int T_latent, std::vector<float>& out_planar,
                      int chunk_size = 256, int overlap = 64) {
        if (!loaded || T_latent <= 0) return false;
        while (chunk_size - 2 * overlap <= 0 && overlap > 0) overlap /= 2;

        const int max_T_audio = T_latent * (int)upsample;
        out_planar.assign((size_t)2ULL * max_T_audio, 0.0f);

        if (T_latent <= chunk_size) {
            int T_out = 0;
            return decode_tile(latent_tm, T_latent, out_planar.data(), T_out);
        }

        const int stride = chunk_size - 2 * overlap;
        const int num_steps = (T_latent + stride - 1) / stride;
        std::vector<float> tile_buf;
        int write_pos = 0;
        for (int i = 0; i < num_steps; ++i) {
            int core_start = i * stride;
            int core_end = std::min(T_latent, core_start + stride);
            int win_start = std::max(0, core_start - overlap);
            int win_end = std::min(T_latent, core_end + overlap);
            int win_len = win_end - win_start;

            tile_buf.resize((size_t)2ULL * win_len * upsample);
            int tile_T = 0;
            if (!decode_tile(latent_tm + (size_t)win_start * 64, win_len, tile_buf.data(), tile_T))
                return false;

            int trim_start = (core_start - win_start) * (int)upsample;
            int trim_end   = (win_end - core_end) * (int)upsample;
            int core_len   = (tile_T - trim_end) - trim_start;
            if (core_len <= 0 || write_pos + core_len > max_T_audio) return false;

            std::memcpy(out_planar.data() + write_pos,
                        tile_buf.data() + trim_start, (size_t)core_len * 4ULL);
            std::memcpy(out_planar.data() + max_T_audio + write_pos,
                        tile_buf.data() + tile_T + trim_start, (size_t)core_len * 4ULL);
            write_pos += core_len;
        }
        if (write_pos != max_T_audio) {
            std::memmove(out_planar.data() + write_pos,
                         out_planar.data() + max_T_audio, (size_t)write_pos * 4ULL);
            out_planar.resize((size_t)2ULL * write_pos);
        }
        return true;
    }
};

} // namespace orochi
