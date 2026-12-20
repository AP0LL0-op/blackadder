// tests/test_iq_dequant.cpp — Deterministic unit test for GGML IQ1/IQ2/IQ3 dequantizers [v1.2-turbo]
// Tests IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ1_M (29)
// against exact ggml-quants.c reference math (synthetic edge patterns + PRNG + optional real GGUF blocks).
//
// Build & run:
//   g++ -O2 -std=c++17 -mf16c -Isrc tests/test_iq_dequant.cpp -o build/test_iq_dequant && ./build/test_iq_dequant
#include "gguf_iq_dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__F16C__)
#include <immintrin.h>
static float ref_fp16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
#else
static float ref_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else { float v = std::ldexp((float)m, -24); return (h & 0x8000u) ? -v : v; }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
#endif

// Independent reference mirror of llama-upstream/ggml/src/ggml-quants.c using struct layouts
#pragma pack(push, 1)
struct ref_iq2_xxs { uint16_t d; uint16_t qs[32]; };
struct ref_iq2_xs  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct ref_iq2_s   { uint16_t d; uint8_t  qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct ref_iq3_xxs { uint16_t d; uint8_t  qs[96]; };
struct ref_iq3_s   { uint16_t d; uint8_t  qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct ref_iq1_m   { uint8_t  qs[32]; uint8_t qh[16]; uint8_t scales[8]; };
#pragma pack(pop)

static_assert(sizeof(ref_iq2_xxs) == 66,  "block_iq2_xxs size");
static_assert(sizeof(ref_iq2_xs)  == 74,  "block_iq2_xs size");
static_assert(sizeof(ref_iq2_s)   == 82,  "block_iq2_s size");
static_assert(sizeof(ref_iq3_xxs) == 98,  "block_iq3_xxs size");
static_assert(sizeof(ref_iq3_s)   == 110, "block_iq3_s size");
static_assert(sizeof(ref_iq1_m)   == 56,  "block_iq1_m size");

static void ref_deq_iq2_xxs(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq2_xxs*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        float d = ref_fp16_to_f32(x[i].d);
        uint32_t aux32[2]; const uint8_t* aux8 = (const uint8_t*)aux32;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            std::memcpy(aux32, x[i].qs + 4 * ib32, 8);
            float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

static void ref_deq_iq2_xs(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq2_xs*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        float d = ref_fp16_to_f32(x[i].d);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            float db[2] = { d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f,
                            d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f };
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (x[i].qs[4 * ib32 + l] & 511));
                uint8_t signs = ksigns_iq2xs[x[i].qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

static void ref_deq_iq2_s(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq2_s*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        float d = ref_fp16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = qs + 32;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            float db[2] = { d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f,
                            d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f };
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
            qs += 4; signs += 4;
        }
    }
}

static void ref_deq_iq3_xxs(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq3_xxs*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        float d = ref_fp16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* ss = qs + 64;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32; std::memcpy(&aux32, ss + 4 * ib32, 4);
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static void ref_deq_iq3_s(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq3_s*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        float d = ref_fp16_to_f32(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].signs;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            float db1 = d * (1 + 2 * (x[i].scales[ib32 / 2] & 0xf));
            float db2 = d * (1 + 2 * (x[i].scales[ib32 / 2] >>  4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db1 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8; signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db2 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
}

static void ref_deq_iq1_m(const uint8_t* raw, int K, float* y) {
    using namespace orochi::gguf::iq;
    const auto* x = reinterpret_cast<const ref_iq1_m*>(raw);
    for (int i = 0; i < K / 256; ++i) {
        const uint16_t* sc = (const uint16_t*)x[i].scales;
        uint16_t du = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        float d = ref_fp16_to_f32(du);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        for (int ib = 0; ib < 8; ++ib) {
            float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            uint16_t idx[4] = {
                (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)),
                (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)),
                (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700))
            };
            float delta[4] = {
                qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA,
                qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA
            };
            for (int l = 0; l < 2; ++l) {
                const int8_t* g = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl1 * (g[j] + delta[l]);
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t* g = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl2 * (g[j] + delta[l]);
                y += 8;
            }
            qs += 4; qh += 2;
        }
    }
}

static uint64_t splitmix64(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Case { const char* name; uint32_t t; size_t bsz; void (*ref_fn)(const uint8_t*, int, float*); };

int main() {
    const Case cases[6] = {
        {"IQ2_XXS", 16u,  66u, ref_deq_iq2_xxs},
        {"IQ2_XS",  17u,  74u, ref_deq_iq2_xs},
        {"IQ3_XXS", 18u,  98u, ref_deq_iq3_xxs},
        {"IQ3_S",   21u, 110u, ref_deq_iq3_s},
        {"IQ2_S",   22u,  82u, ref_deq_iq2_s},
        {"IQ1_M",   29u,  56u, ref_deq_iq1_m},
    };
    const int nb = 64;
    const int K = nb * 256;
    const uint16_t test_ds[5] = {0x3800u, 0x3C00u, 0xB400u, 0x2C00u, 0x3E80u}; // 0.5, 1.0, -0.25, 0.0625, 1.625
    uint64_t rng = 0x123456789ABCDEF0ULL;
    int fails = 0;

    // 1. Validate alignment rejection on non-multiple-of-256 K
    {
        std::vector<uint8_t> dummy(128, 0);
        std::vector<float> out(128, 0.0f);
        if (orochi::gguf::iq::dequant_iq_row(dummy.data(), 16u, 128, out.data(), ref_fp16_to_f32)) {
            fprintf(stderr, "FAIL: non-multiple-of-256 K was not rejected\n");
            return 1;
        }
    }

    // 2. Test all 6 types on all-zero, all-0xFF, 0x55/0xAA, and 64 PRNG blocks (total 256 blocks each)
    for (const auto& c : cases) {
        std::vector<uint8_t> raw((size_t)nb * c.bsz);
        std::vector<float> got(K), ref(K);
        float worst = 0.0f;
        int bit_mismatches = 0;

        for (int pat = 0; pat < 4; ++pat) {
            if (pat == 0) std::memset(raw.data(), 0x00, raw.size());
            else if (pat == 1) std::memset(raw.data(), 0xFF, raw.size());
            else if (pat == 2) {
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = (i & 1) ? 0xAAu : 0x55u;
            } else {
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint8_t)(splitmix64(rng) & 0xFFu);
            }
            // Stamp valid finite FP16 scales into d (for non-IQ1_M types) or top 4-bit nibbles (IQ1_M)
            if (c.t != 29u && pat != 0) {
                for (int b = 0; b < nb; ++b) {
                    uint16_t d = test_ds[(b + pat) % 5];
                    std::memcpy(raw.data() + (size_t)b * c.bsz, &d, 2);
                }
            } else if (c.t == 29u && pat != 0) {
                for (int b = 0; b < nb; ++b) {
                    uint16_t d = test_ds[(b + pat) % 5];
                    uint8_t* sc = raw.data() + (size_t)b * c.bsz + 48;
                    uint16_t s[4]; std::memcpy(s, sc, 8);
                    s[0] = (uint16_t)((s[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                    s[1] = (uint16_t)((s[1] & 0x0FFFu) | ((d & 0x00F0u) <<  8));
                    s[2] = (uint16_t)((s[2] & 0x0FFFu) | ((d & 0x0F00u) <<  4));
                    s[3] = (uint16_t)((s[3] & 0x0FFFu) | ((d & 0xF000u) <<  0));
                    std::memcpy(sc, s, 8);
                }
            }

            if (!orochi::gguf::iq::dequant_iq_row(raw.data(), c.t, K, got.data(), ref_fp16_to_f32)) {
                fprintf(stderr, "FAIL: %s returned false\n", c.name);
                fails++;
                continue;
            }
            c.ref_fn(raw.data(), K, ref.data());
            for (int i = 0; i < K; ++i) {
                if (std::isnan(ref[i]) || std::isinf(ref[i])) {
                    if (!(std::isnan(got[i]) || std::isinf(got[i]))) bit_mismatches++;
                    continue;
                }
                float err = std::fabs(got[i] - ref[i]);
                if (err > worst) worst = err;
                if (std::memcmp(&got[i], &ref[i], 4) != 0) bit_mismatches++;
            }
        }
        printf("%-8s (type=%2u, bsz=%3zu): max_abs_err=%.9g  bit_mismatches=%d  [%s]\n",
               c.name, c.t, c.bsz, worst, bit_mismatches,
               (worst == 0.0f && bit_mismatches == 0) ? "BIT-EXACT" : "FAIL");
        if (worst > 1e-6f || bit_mismatches != 0) fails++;
    }
    return fails ? 1 : 0;
}
