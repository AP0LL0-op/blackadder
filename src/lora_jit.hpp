#pragma once
// lora_jit.hpp — [v1.2-platform] Zero-Overhead JIT-Fused Multi-LoRA Loader (GGUF + HuggingFace PEFT Safetensors)
// Pure C++17, zero external dependencies, self-contained & thread-safe.
// Fuses W_fused = W + sum_i (scale_i * alpha_i / r_i) * (B_i @ A_i) in FP32 row-by-row
// directly inside gguf_jit.hpp / safetensors_jit.hpp prior to S4/S8 quantization ->
// 0.00% runtime tok/s overhead and 0 MiB extra VRAM across every architecture.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {
namespace lora {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

struct LoraMatrix {
    std::string gguf_name;   // e.g. "blk.0.attn_q.weight"
    std::string hf_name;     // e.g. "model.layers.0.self_attn.q_proj.weight" (best-effort)
    int M = 0;               // out_features (rows of W)
    int K = 0;               // in_features  (cols of W)
    int r = 0;               // LoRA rank
    float alpha = 0.0f;      // effective alpha (before r or sqrt(r) division)
    float eff_scale = 0.0f;  // user_scale * (alpha / (use_rslora ? sqrt(r) : r))
    float user_scale = 1.0f; // [v2.1-qwen-image] raw user multiplier (for DoRA blending)
    float base_scale = 1.0f; // [v2.1-qwen-image] alpha / denom (without user_scale)
    bool is_hf_layout = false; // true = HF split-half RoPE row order; false = GGUF source row order
    std::vector<float> A;    // [r, K] row-major FP32
    std::vector<float> B;    // [M, r] row-major FP32
    std::vector<float> dora_scale; // [v2.1-qwen-image] optional [M] DoRA row magnitude vector
};

struct LoadedLoraInfo {
    std::string path;
    std::string format;      // "gguf" or "peft-safetensors"
    float scale = 1.0f;
    float alpha = 0.0f;
    int r = 0;
    size_t n_targets = 0;
};

namespace detail {

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline bool read_exact_f(FILE* f, void* dst, size_t nbytes) {
    return nbytes == 0 || std::fread(dst, 1, nbytes, f) == nbytes;
}

static inline bool fseek_u64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (long long)off, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
}

static inline bool read_u32_le(FILE* f, uint32_t& out) {
    uint8_t b[4];
    if (!read_exact_f(f, b, 4)) return false;
    out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return true;
}

static inline bool read_u64_le(FILE* f, uint64_t& out) {
    uint8_t b[8];
    if (!read_exact_f(f, b, 8)) return false;
    out = 0;
    for (int i = 0; i < 8; ++i) out |= (uint64_t)b[i] << (8 * i);
    return true;
}

static inline bool read_gguf_str(FILE* f, std::string& out) {
    uint64_t n = 0;
    if (!read_u64_le(f, n) || n > (64ULL << 20)) return false;
    out.resize((size_t)n);
    return read_exact_f(f, out.data(), (size_t)n);
}

static inline bool skip_gguf_val(FILE* f, uint32_t vtype, bool capture_num, double& out_num, bool& got_num) {
    got_num = false;
    switch (vtype) {
        case 0: { uint8_t v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 1: { int8_t  v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 2: { uint16_t v = 0; if (!read_exact_f(f, &v, 2)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 3: { int16_t  v = 0; if (!read_exact_f(f, &v, 2)) return false; if (capture_num) { out_num = v; got_num = true; } return true; }
        case 4: { uint32_t v = 0; if (!read_u32_le(f, v)) return false; if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 5: { uint32_t u = 0; if (!read_u32_le(f, u)) return false; int32_t v; std::memcpy(&v, &u, 4); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 6: { uint32_t u = 0; if (!read_u32_le(f, u)) return false; float v; std::memcpy(&v, &u, 4); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 7: { uint8_t v = 0; if (!read_exact_f(f, &v, 1)) return false; if (capture_num) { out_num = v ? 1.0 : 0.0; got_num = true; } return true; }
        case 8: { std::string s; return read_gguf_str(f, s); }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!read_u32_le(f, et) || !read_u64_le(f, cnt) || cnt > (64ULL << 20)) return false;
            double dummy = 0.0; bool gd = false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_val(f, et, false, dummy, gd)) return false;
            }
            return true;
        }
        case 10: { uint64_t v = 0; if (!read_u64_le(f, v)) return false; if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 11: { uint64_t u = 0; if (!read_u64_le(f, u)) return false; int64_t v; std::memcpy(&v, &u, 8); if (capture_num) { out_num = (double)v; got_num = true; } return true; }
        case 12: { uint64_t u = 0; if (!read_u64_le(f, u)) return false; double v; std::memcpy(&v, &u, 8); if (capture_num) { out_num = v; got_num = true; } return true; }
        default: return false;
    }
}

static inline bool decode_ggml_to_f32(const uint8_t* raw, uint32_t gtype, size_t n_elems, std::vector<float>& dst) {
    dst.resize(n_elems);
    if (gtype == 0) { // F32
        std::memcpy(dst.data(), raw, n_elems * 4ULL);
        return true;
    }
    if (gtype == 1) { // F16
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n_elems; ++i) dst[i] = fp16_bits_to_f32(p[i]);
        return true;
    }
    if (gtype == 30) { // BF16
        const uint16_t* p = (const uint16_t*)raw;
        for (size_t i = 0; i < n_elems; ++i) dst[i] = bf16_bits_to_f32(p[i]);
        return true;
    }
    if (gtype == 8) { // Q8_0 (32 elems, 2B f16 scale + 32 int8)
        if ((n_elems & 31ULL) != 0ULL) return false;
        size_t nb = n_elems >> 5;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 34ULL;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            float d = fp16_bits_to_f32(dh);
            const int8_t* qs = (const int8_t*)(blk + 2);
            for (int k = 0; k < 32; ++k) dst[b * 32ULL + k] = d * (float)qs[k];
        }
        return true;
    }
    return false;
}

static inline uint64_t ggml_tensor_bytes(uint32_t gtype, uint64_t n_elems) {
    switch (gtype) {
        case 0:  return n_elems * 4ULL;
        case 1:  return n_elems * 2ULL;
        case 30: return n_elems * 2ULL;
        case 8:  return ((n_elems & 31ULL) == 0ULL) ? ((n_elems >> 5) * 34ULL) : 0ULL;
        default: return 0ULL;
    }
}

static inline void fnv1a_bytes(uint64_t& h, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
}

static inline void fnv1a_str(uint64_t& h, const std::string& s) {
    uint64_t n = s.size();
    fnv1a_bytes(h, &n, sizeof(n));
    fnv1a_bytes(h, s.data(), s.size());
}

static inline bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static inline bool starts_with(const std::string& s, const std::string& pfx) {
    return s.size() >= pfx.size() && s.compare(0, pfx.size(), pfx) == 0;
}

static inline bool file_exists_any(const std::string& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

static inline std::string read_text_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Lightweight JSON helpers for safetensors headers & PEFT adapter_config.json
static inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static inline bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else out.push_back(e);
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static inline bool find_json_key(const std::string& js, const char* key, size_t& vp, size_t start = 0, size_t end = std::string::npos) {
    if (end == std::string::npos || end > js.size()) end = js.size();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = start;
    while (pos < end) {
        pos = js.find(pat, pos);
        if (pos == std::string::npos || pos >= end) return false;
        size_t c = pos + pat.size();
        while (c < end && (js[c] == ' ' || js[c] == '\t' || js[c] == '\r' || js[c] == '\n')) ++c;
        if (c < end && js[c] == ':') {
            ++c;
            while (c < end && (js[c] == ' ' || js[c] == '\t' || js[c] == '\r' || js[c] == '\n')) ++c;
            vp = c;
            return true;
        }
        pos += pat.size();
    }
    return false;
}

static inline bool find_json_object_span(const std::string& js, size_t open_pos, size_t& close_pos) {
    if (open_pos >= js.size() || js[open_pos] != '{') return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < js.size(); ++i) {
        char c = js[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) { close_pos = i; return true; }
            }
        }
    }
    return false;
}

static inline double parse_json_num(const std::string& js, const char* key, double def, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return def;
    if (vp >= js.size() || js[vp] == 'n') return def;
    char* ep = nullptr;
    double v = std::strtod(js.c_str() + vp, &ep);
    return (ep != js.c_str() + vp && std::isfinite(v)) ? v : def;
}

static inline bool parse_json_bool(const std::string& js, const char* key, bool def, size_t start = 0, size_t end = std::string::npos) {
    size_t vp = 0;
    if (!find_json_key(js, key, vp, start, end)) return def;
    if (js.compare(vp, 4, "true") == 0) return true;
    if (js.compare(vp, 5, "false") == 0) return false;
    return def;
}

// Parse flat { "pattern": number } dict (for PEFT rank_pattern / alpha_pattern)
static inline std::vector<std::pair<std::string, double>> parse_json_pattern_map(const std::string& js, const char* key) {
    std::vector<std::pair<std::string, double>> out;
    size_t vp = 0, end = 0;
    if (!find_json_key(js, key, vp) || vp >= js.size() || js[vp] != '{') return out;
    if (!find_json_object_span(js, vp, end)) return out;
    size_t i = vp + 1;
    while (i < end) {
        skip_ws(js, i);
        if (i >= end || js[i] == '}') break;
        if (js[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_json_str(js, i, k)) break;
        skip_ws(js, i);
        if (i >= end || js[i] != ':') break;
        ++i;
        skip_ws(js, i);
        char* ep = nullptr;
        double v = std::strtod(js.c_str() + i, &ep);
        if (ep == js.c_str() + i || !std::isfinite(v)) break;
        out.push_back({std::move(k), v});
        i = (size_t)(ep - js.c_str());
    }
    return out;
}

static inline bool pattern_matches_key(const std::string& mod_key, const std::string& pat) {
    if (pat.empty()) return false;
    if (mod_key == pat || ends_with(mod_key, "." + pat) || ends_with(mod_key, pat)) return true;
    return mod_key.find(pat) != std::string::npos;
}

} // namespace detail

// Parse CLI/API spec "path" or "path:scale" (Windows drive-letter safe; preserves paths containing ':').
static inline bool parse_lora_spec(const std::string& spec, LoraSpec& out) {
    if (spec.empty()) return false;
    if (detail::file_exists_any(spec)) {
        out.path = spec;
        out.scale = 1.0f;
        return true;
    }
    size_t colon = spec.rfind(':');
    size_t slash = spec.find_last_of("/\\");
    if (colon != std::string::npos && colon > 0 &&
        (slash == std::string::npos || colon > slash) &&
        !(colon == 1 && std::isalpha((unsigned char)spec[0]))) {
        std::string p = spec.substr(0, colon);
        std::string s = spec.substr(colon + 1);
        if (!p.empty() && !s.empty()) {
            char* ep = nullptr;
            float sc = std::strtof(s.c_str(), &ep);
            if (ep == s.c_str() + s.size() && std::isfinite(sc)) {
                out.path = std::move(p);
                out.scale = sc;
                return true;
            }
        }
    }
    out.path = spec;
    out.scale = 1.0f;
    return true;
}

static inline std::vector<LoraSpec> parse_lora_specs(const std::vector<std::string>& raw_specs) {
    std::vector<LoraSpec> out;
    out.reserve(raw_specs.size());
    for (const auto& s : raw_specs) {
        LoraSpec ls;
        if (parse_lora_spec(s, ls)) out.push_back(std::move(ls));
    }
    return out;
}

// Resolve directory or file path to actual LoRA artifact + format ("gguf" vs "peft-safetensors").
static inline bool resolve_lora_file(const std::string& in_path, std::string& out_file,
                                     std::string& out_cfg_file, bool& out_is_gguf) {
    namespace fs = std::filesystem;
    std::error_code ec;
    out_cfg_file.clear();
    if (!fs::exists(in_path, ec)) return false;
    if (fs::is_directory(in_path, ec)) {
        fs::path st = fs::path(in_path) / "adapter_model.safetensors";
        if (fs::is_regular_file(st, ec)) {
            out_file = st.string();
            fs::path cfg = fs::path(in_path) / "adapter_config.json";
            if (fs::is_regular_file(cfg, ec)) out_cfg_file = cfg.string();
            out_is_gguf = false;
            return true;
        }
        return false;
    }
    out_file = in_path;
    if (detail::ends_with(in_path, ".safetensors")) {
        fs::path cfg = fs::path(in_path).parent_path() / "adapter_config.json";
        if (fs::is_regular_file(cfg, ec)) out_cfg_file = cfg.string();
        out_is_gguf = false;
        return true;
    }
    // Check GGUF magic header
    FILE* f = std::fopen(in_path.c_str(), "rb");
    if (!f) return false;
    char mg[4]{};
    bool ok = detail::read_exact_f(f, mg, 4) && std::memcmp(mg, "GGUF", 4) == 0;
    std::fclose(f);
    if (ok) {
        out_is_gguf = true;
        return true;
    }
    return false;
}

// Deterministic FNV-1a 64-bit cache suffix ".lora_<16hex>" over canonical paths, sizes, mtimes, and scales.
static inline std::string compute_cache_suffix(const std::vector<LoraSpec>& specs) {
    if (specs.empty()) return "";
    namespace fs = std::filesystem;
    uint64_t h = 14695981039346656037ULL;
    uint64_t cnt = specs.size();
    detail::fnv1a_bytes(h, &cnt, sizeof(cnt));
    for (const auto& sp : specs) {
        std::string resolved, cfg_file;
        bool is_gguf = false;
        std::error_code ec;
        std::string key_path = sp.path;
        if (resolve_lora_file(sp.path, resolved, cfg_file, is_gguf)) {
            fs::path cp = fs::canonical(resolved, ec);
            key_path = ec ? resolved : cp.string();
        } else {
            fs::path cp = fs::weakly_canonical(sp.path, ec);
            if (!ec) key_path = cp.string();
        }
        detail::fnv1a_str(h, key_path);
        uint64_t fsz = 0, mtime_ns = 0;
        if (!resolved.empty()) {
            fsz = fs::file_size(resolved, ec);
            if (ec) { fsz = 0; ec.clear(); }
            auto wt = fs::last_write_time(resolved, ec);
            if (!ec) {
                mtime_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(wt.time_since_epoch()).count();
            }
        }
        detail::fnv1a_bytes(h, &fsz, sizeof(fsz));
        detail::fnv1a_bytes(h, &mtime_ns, sizeof(mtime_ns));
        if (!cfg_file.empty()) {
            uint64_t csz = fs::file_size(cfg_file, ec);
            if (ec) { csz = 0; ec.clear(); }
            auto cwt = fs::last_write_time(cfg_file, ec);
            uint64_t cmt = ec ? 0ULL : (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(cwt.time_since_epoch()).count();
            detail::fnv1a_bytes(h, &csz, sizeof(csz));
            detail::fnv1a_bytes(h, &cmt, sizeof(cmt));
        }
        float sc_norm = (sp.scale == 0.0f) ? 0.0f : sp.scale;
        uint32_t sc_bits = 0;
        std::memcpy(&sc_bits, &sc_norm, 4);
        detail::fnv1a_bytes(h, &sc_bits, sizeof(sc_bits));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), ".lora_%016llx", (unsigned long long)h);
    return std::string(buf);
}

// Canonical HF PEFT weight/module name -> GGUF tensor name (Llama / Qwen / Muse / Gemma / Qwen3.5 / Qwen4).
static inline std::string hf_to_gguf_tensor_name(const std::string& raw_base) {
    std::string s = raw_base;
    while (detail::starts_with(s, "base_model.model.")) s = s.substr(17);
    if (detail::starts_with(s, "base_model.")) s = s.substr(11);
    if (detail::ends_with(s, ".weight")) s = s.substr(0, s.size() - 7);
    if (detail::ends_with(s, ".default")) s = s.substr(0, s.size() - 8);

    // Strip known language-model wrapper prefixes cleanly
    const char* layer_pfxs[] = {
        "model.language_model.layers.",
        "language_model.model.layers.",
        "model.layers.",
        "language_model.layers.",
        "layers."
    };
    for (const char* pfx : layer_pfxs) {
        size_t plen = std::strlen(pfx);
        if (s.compare(0, plen, pfx) == 0) {
            size_t dot = s.find('.', plen);
            if (dot != std::string::npos) {
                std::string lidx = s.substr(plen, dot - plen);
                bool digits = !lidx.empty();
                for (char c : lidx) if (!std::isdigit((unsigned char)c)) { digits = false; break; }
                if (digits) {
                    std::string tail = s.substr(dot + 1);
                    std::string bp = "blk." + lidx + ".";
                    if (tail == "self_attn.q_proj")            return bp + "attn_q.weight";
                    if (tail == "self_attn.k_proj")            return bp + "attn_k.weight";
                    if (tail == "self_attn.v_proj")            return bp + "attn_v.weight";
                    if (tail == "self_attn.o_proj")            return bp + "attn_output.weight";
                    if (tail == "mlp.gate_proj")               return bp + "ffn_gate.weight";
                    if (tail == "mlp.up_proj")                 return bp + "ffn_up.weight";
                    if (tail == "mlp.down_proj")               return bp + "ffn_down.weight";
                    if (tail == "linear_attn.in_proj_qkv")     return bp + "attn_qkv.weight";
                    if (tail == "linear_attn.in_proj_z")       return bp + "attn_gate.weight";
                    if (tail == "linear_attn.out_proj")        return bp + "ssm_out.weight";
                    if (tail == "mlp.shared_expert.gate_proj") return bp + "ffn_gate_shexp.weight";
                    if (tail == "mlp.shared_expert.up_proj")   return bp + "ffn_up_shexp.weight";
                    if (tail == "mlp.shared_expert.down_proj") return bp + "ffn_down_shexp.weight";
                    if (tail == "self_attn.gate_proj")         return bp + "attn_gate.weight";
                    if (tail == "self_attn.qkv_proj")          return bp + "attn_qkv.weight";
                }
            }
        }
    }
    if (s == "lm_head" || s == "model.lm_head" || s == "language_model.lm_head")
        return "output.weight";
    if (s == "model.embed_tokens" || s == "embed_tokens" ||
        s == "model.language_model.embed_tokens" || s == "language_model.model.embed_tokens")
        return "token_embd.weight";
    // [v2.1-qwen-image] ComfyUI / Diffusers Qwen-Image-2.1 DiT keys
    if (detail::starts_with(s, "diffusion_model.transformer_blocks."))
        return s.substr(16) + ".weight";
    if (detail::starts_with(s, "transformer_blocks."))
        return s + ".weight";
    if (detail::starts_with(s, "lora_unet_transformer_blocks_")) {
        std::string tail = s.substr(29);
        size_t us = tail.find('_');
        if (us != std::string::npos) {
            std::string bidx = tail.substr(0, us);
            bool digits = !bidx.empty();
            for (char c : bidx) if (!std::isdigit((unsigned char)c)) { digits = false; break; }
            if (digits) {
                std::string r = tail.substr(us + 1);
                std::string bp = "transformer_blocks." + bidx + ".";
                if (r == "attn_to_q")     return bp + "attn.to_q.weight";
                if (r == "attn_to_k")     return bp + "attn.to_k.weight";
                if (r == "attn_to_v")     return bp + "attn.to_v.weight";
                if (r == "attn_to_out_0") return bp + "attn.to_out.0.weight";
                if (r == "img_mlp_gate_up")    return bp + "img_mlp.gate_up.weight";
                if (r == "img_mlp_gate_layer") return bp + "img_mlp.gate_layer.weight";
                if (r == "img_mlp_proj")       return bp + "img_mlp.proj.weight";
                if (r == "img_mlp_out")        return bp + "img_mlp.out.weight";
            }
        }
    }
    // Already a GGUF-style blk.N.* name?
    if (detail::starts_with(s, "blk.")) return s + ".weight";
    return s + ".weight";
}

class LoraSet {
public:
    std::vector<LoraMatrix> matrices;
    std::unordered_map<std::string, std::vector<size_t>> by_gguf;
    std::unordered_map<std::string, std::vector<size_t>> by_hf;
    std::vector<LoadedLoraInfo> loaded_infos;
    mutable std::atomic<uint64_t> fused_tensors{0};
    mutable std::atomic<uint64_t> shape_mismatches{0};

    bool empty() const noexcept { return matrices.empty(); }

    void clear() {
        matrices.clear();
        by_gguf.clear();
        by_hf.clear();
        loaded_infos.clear();
        fused_tensors.store(0);
        shape_mismatches.store(0);
    }

    void add_entry(LoraMatrix m) {
        size_t idx = matrices.size();
        std::string gn = m.gguf_name;
        std::string hn = m.hf_name;
        matrices.push_back(std::move(m));
        if (!gn.empty()) by_gguf[gn].push_back(idx);
        if (!hn.empty()) by_hf[hn].push_back(idx);
    }

    bool has_gguf_target(const std::string& gguf_name) const {
        return !matrices.empty() && by_gguf.find(gguf_name) != by_gguf.end();
    }

    bool has_hf_target(const std::string& hf_weight_name) const {
        if (matrices.empty()) return false;
        if (by_hf.find(hf_weight_name) != by_hf.end()) return true;
        return by_gguf.find(hf_to_gguf_tensor_name(hf_weight_name)) != by_gguf.end();
    }

    bool has_gguf_layout(const std::string& gguf_name, bool want_hf_layout) const {
        auto it = by_gguf.find(gguf_name);
        if (it == by_gguf.end()) return false;
        for (size_t idx : it->second) {
            if (matrices[idx].is_hf_layout == want_hf_layout) return true;
        }
        return false;
    }

    // Thread-safe FP32 row fusion: row_f[k] += eff_scale * sum_j B[row, j] * A[j, k].
    // layout_filter: -1 = apply all matching adapters; 0 = only GGUF-order; 1 = only HF-order.
    void apply_row_gguf(const std::string& gguf_name, int64_t row, int K, float* row_f, int layout_filter = -1) const {
        if (matrices.empty() || !row_f || row < 0) return;
        auto it = by_gguf.find(gguf_name);
        if (it == by_gguf.end()) return;
        apply_indices(it->second, gguf_name, row, K, row_f, layout_filter);
    }

    void apply_row_hf(const std::string& hf_weight_name, int64_t row, int K, float* row_f) const {
        if (matrices.empty() || !row_f || row < 0) return;
        auto it = by_hf.find(hf_weight_name);
        if (it != by_hf.end()) {
            apply_indices(it->second, hf_weight_name, row, K, row_f, -1);
            return;
        }
        std::string gn = hf_to_gguf_tensor_name(hf_weight_name);
        auto itg = by_gguf.find(gn);
        if (itg != by_gguf.end()) {
            apply_indices(itg->second, gn, row, K, row_f, -1);
        }
    }

    void mark_tensor_fused(const std::string& gguf_name) const {
        if (by_gguf.find(gguf_name) != by_gguf.end())
            fused_tensors.fetch_add(1, std::memory_order_relaxed);
    }

    std::string summary_string() const {
        std::ostringstream os;
        for (size_t i = 0; i < loaded_infos.size(); ++i) {
            if (i > 0) os << ", ";
            const auto& li = loaded_infos[i];
            std::string bn = std::filesystem::path(li.path).filename().string();
            if (bn.empty()) bn = li.path;
            os << bn << " (r=" << li.r << ", a=" << li.alpha << ", s=" << li.scale
               << ", " << li.format << ", " << li.n_targets << "t)";
        }
        return os.str();
    }

    // Load GGUF LoRA adapter (llama.cpp convert_lora_to_gguf.py layout)
    bool load_gguf_lora(const std::string& file_path, float user_scale, std::string& out_err) {
        FILE* f = std::fopen(file_path.c_str(), "rb");
        if (!f) { out_err = "Cannot open GGUF LoRA: " + file_path; return false; }

        char magic[4]{};
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!detail::read_exact_f(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !detail::read_u32_le(f, ver) || (ver != 2 && ver != 3) ||
            !detail::read_u64_le(f, n_tensors) || !detail::read_u64_le(f, n_kv)) {
            std::fclose(f);
            out_err = "Invalid GGUF v2/v3 header in LoRA: " + file_path;
            return false;
        }

        uint64_t alignment = 32;
        bool has_global_alpha = false;
        double global_alpha = 0.0;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vtype = 0;
            if (!detail::read_gguf_str(f, key) || !detail::read_u32_le(f, vtype)) {
                std::fclose(f);
                out_err = "Corrupt GGUF LoRA metadata in: " + file_path;
                return false;
            }
            bool want_alpha = (key == "adapter.lora.alpha");
            bool want_align = (key == "general.alignment");
            double num = 0.0; bool got = false;
            if (!detail::skip_gguf_val(f, vtype, want_alpha || want_align, num, got)) {
                std::fclose(f);
                out_err = "Unsupported metadata type in GGUF LoRA: " + key;
                return false;
            }
            if (want_alpha && got) { global_alpha = num; has_global_alpha = true; }
            if (want_align && got && num >= 1.0) alignment = (uint64_t)num;
        }

        struct Ggt {
            std::string name;
            uint32_t ndims = 0;
            uint64_t dims[4] = {1, 1, 1, 1};
            uint32_t type = 0;
            uint64_t rel_off = 0;
        };
        std::vector<Ggt> tens(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& t = tens[i];
            if (!detail::read_gguf_str(f, t.name) || !detail::read_u32_le(f, t.ndims) || t.ndims > 4) {
                std::fclose(f);
                out_err = "Corrupt GGUF LoRA tensor header in: " + file_path;
                return false;
            }
            for (uint32_t d = 0; d < t.ndims; ++d) {
                if (!detail::read_u64_le(f, t.dims[d])) { std::fclose(f); out_err = "Truncated dims"; return false; }
            }
            if (!detail::read_u32_le(f, t.type) || !detail::read_u64_le(f, t.rel_off)) {
                std::fclose(f);
                out_err = "Truncated tensor meta in: " + file_path;
                return false;
            }
        }
#ifdef _WIN32
        uint64_t pos = (uint64_t)_ftelli64(f);
#else
        uint64_t pos = (uint64_t)ftello(f);
#endif
        uint64_t data_base = ((pos + alignment - 1ULL) / alignment) * alignment;

        struct Pair { const Ggt* a = nullptr; const Ggt* b = nullptr; const Ggt* alpha = nullptr; };
        std::unordered_map<std::string, Pair> pairs;
        auto norm_base = [](std::string b) {
            if (!detail::ends_with(b, ".weight") && !detail::ends_with(b, ".bias")) b += ".weight";
            return b;
        };
        for (const auto& t : tens) {
            if (detail::ends_with(t.name, ".lora_a")) {
                std::string bn = norm_base(t.name.substr(0, t.name.size() - 7));
                pairs[bn].a = &t;
            } else if (detail::ends_with(t.name, ".lora_b")) {
                std::string bn = norm_base(t.name.substr(0, t.name.size() - 7));
                pairs[bn].b = &t;
            } else if (detail::ends_with(t.name, ".lora_alpha")) {
                std::string bn = norm_base(t.name.substr(0, t.name.size() - 11));
                pairs[bn].alpha = &t;
            } else if (detail::ends_with(t.name, ".alpha")) {
                std::string bn = norm_base(t.name.substr(0, t.name.size() - 6));
                pairs[bn].alpha = &t;
            }
        }

        auto load_tensor_f32 = [&](const Ggt& t, std::vector<float>& dst) -> bool {
            uint64_t nel = 1;
            for (uint32_t d = 0; d < t.ndims; ++d) nel *= t.dims[d];
            uint64_t nb = detail::ggml_tensor_bytes(t.type, nel);
            if (nb == 0) {
                out_err = "Unsupported GGML dtype " + std::to_string(t.type) + " for LoRA tensor " + t.name;
                return false;
            }
            std::vector<uint8_t> raw((size_t)nb);
            if (!detail::fseek_u64(f, data_base + t.rel_off) || !detail::read_exact_f(f, raw.data(), (size_t)nb)) {
                out_err = "Failed reading LoRA tensor " + t.name;
                return false;
            }
            if (!detail::decode_ggml_to_f32(raw.data(), t.type, (size_t)nel, dst)) {
                out_err = "Failed decoding LoRA tensor " + t.name;
                return false;
            }
            return true;
        };

        size_t added = 0;
        int rep_r = 0;
        float rep_alpha = 0.0f;
        for (const auto& kv : pairs) {
            const auto& pr = kv.second;
            if (!pr.a || !pr.b) continue;
            if (pr.a->ndims != 2 || pr.b->ndims != 2) continue;
            // GGUF dims are column-major [ne0, ne1]:
            //   lora_a: [K, r] -> r rows of K
            //   lora_b: [r, M] -> M rows of r
            uint64_t K = pr.a->dims[0], ra = pr.a->dims[1];
            uint64_t rb = pr.b->dims[0], M = pr.b->dims[1];
            if (ra == 0 || ra != rb || K == 0 || M == 0) {
                std::fclose(f);
                out_err = "LoRA rank mismatch for " + kv.first;
                return false;
            }
            float alpha = has_global_alpha ? (float)global_alpha : (float)ra;
            if (pr.alpha) {
                std::vector<float> av;
                if (load_tensor_f32(*pr.alpha, av) && !av.empty() && std::isfinite(av[0]))
                    alpha = av[0];
            }
            if (!has_global_alpha && !pr.alpha) {
                fprintf(stderr, "[OROCHI LORA WARN] No alpha metadata for %s; defaulting alpha=r=%llu\n",
                        kv.first.c_str(), (unsigned long long)ra);
            }
            LoraMatrix lm;
            lm.gguf_name = kv.first;
            lm.M = (int)M;
            lm.K = (int)K;
            lm.r = (int)ra;
            lm.alpha = alpha;
            lm.eff_scale = user_scale * (alpha / (float)ra);
            lm.is_hf_layout = false;
            if (!load_tensor_f32(*pr.a, lm.A) || !load_tensor_f32(*pr.b, lm.B)) {
                std::fclose(f);
                return false;
            }
            if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
            add_entry(std::move(lm));
            added++;
        }
        std::fclose(f);
        if (added == 0) {
            out_err = "No valid lora_a/lora_b pairs found in GGUF: " + file_path;
            return false;
        }
        loaded_infos.push_back(LoadedLoraInfo{file_path, "gguf", user_scale, rep_alpha, rep_r, added});
        return true;
    }

    // Load HuggingFace PEFT safetensors LoRA (adapter_model.safetensors + sibling adapter_config.json)
    bool load_peft_safetensors_lora(const std::string& st_path, const std::string& cfg_path,
                                    float user_scale, std::string& out_err) {
        int cfg_r = 0;
        double cfg_alpha = 0.0;
        bool has_cfg_alpha = false;
        bool use_rslora = false;
        std::vector<std::pair<std::string, double>> rank_pat, alpha_pat;
        if (!cfg_path.empty()) {
            std::string js = detail::read_text_file(cfg_path);
            if (!js.empty()) {
                cfg_r = (int)std::llround(detail::parse_json_num(js, "r", 0.0));
                (void)cfg_r;
                size_t vp = 0;
                if (detail::find_json_key(js, "lora_alpha", vp)) {
                    cfg_alpha = detail::parse_json_num(js, "lora_alpha", (double)cfg_r);
                    has_cfg_alpha = true;
                }
                use_rslora = detail::parse_json_bool(js, "use_rslora", false);
                rank_pat  = detail::parse_json_pattern_map(js, "rank_pattern");
                alpha_pat = detail::parse_json_pattern_map(js, "alpha_pattern");
            }
        }

        FILE* f = std::fopen(st_path.c_str(), "rb");
        if (!f) { out_err = "Cannot open safetensors LoRA: " + st_path; return false; }
        uint64_t hdr_len = 0;
        if (!detail::read_u64_le(f, hdr_len) || hdr_len == 0 || hdr_len > (128ULL << 20)) {
            std::fclose(f);
            out_err = "Invalid safetensors header in LoRA: " + st_path;
            return false;
        }
        std::string hdr((size_t)hdr_len, '\0');
        if (!detail::read_exact_f(f, hdr.data(), (size_t)hdr_len)) {
            std::fclose(f);
            out_err = "Truncated safetensors header in LoRA: " + st_path;
            return false;
        }
        uint64_t data_base = 8ULL + hdr_len;

        struct Stt {
            std::string name;
            std::string dtype;
            std::vector<uint64_t> shape;
            uint64_t begin = 0, end = 0;
        };
        std::vector<Stt> tens;
        size_t i = 0;
        detail::skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') { std::fclose(f); out_err = "Bad safetensors JSON"; return false; }
        ++i;
        while (i < hdr.size()) {
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] == '}') break;
            if (hdr[i] == ',') { ++i; continue; }
            std::string tname;
            if (!detail::parse_json_str(hdr, i, tname)) { std::fclose(f); out_err = "Bad tensor key in safetensors"; return false; }
            detail::skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ':') { std::fclose(f); out_err = "Expected ':' in safetensors"; return false; }
            ++i;
            detail::skip_ws(hdr, i);
            size_t obj_end = 0;
            if (!detail::find_json_object_span(hdr, i, obj_end)) { std::fclose(f); out_err = "Bad tensor obj in safetensors"; return false; }
            if (tname != "__metadata__") {
                Stt st;
                st.name = std::move(tname);
                size_t vp = 0;
                if (detail::find_json_key(hdr, "dtype", vp, i, obj_end)) {
                    detail::parse_json_str(hdr, vp, st.dtype);
                }
                if (detail::find_json_key(hdr, "shape", vp, i, obj_end) && vp < obj_end && hdr[vp] == '[') {
                    size_t p = vp + 1;
                    while (p < obj_end && hdr[p] != ']') {
                        detail::skip_ws(hdr, p);
                        if (p < obj_end && hdr[p] == ',') { ++p; continue; }
                        if (p < obj_end && hdr[p] == ']') break;
                        char* ep = nullptr;
                        unsigned long long dim = std::strtoull(hdr.c_str() + p, &ep, 10);
                        if (ep == hdr.c_str() + p) break;
                        st.shape.push_back((uint64_t)dim);
                        p = (size_t)(ep - hdr.c_str());
                    }
                }
                if (detail::find_json_key(hdr, "data_offsets", vp, i, obj_end) && vp < obj_end && hdr[vp] == '[') {
                    size_t p = vp + 1;
                    char* ep = nullptr;
                    st.begin = (uint64_t)std::strtoull(hdr.c_str() + p, &ep, 10);
                    p = (size_t)(ep - hdr.c_str());
                    while (p < obj_end && (hdr[p] == ',' || hdr[p] == ' ' || hdr[p] == '\t')) ++p;
                    st.end = (uint64_t)std::strtoull(hdr.c_str() + p, &ep, 10);
                }
                tens.push_back(std::move(st));
            }
            i = obj_end + 1;
        }

        // Pair ...lora_A(.<adapter>)?.weight with ...lora_B(.<adapter>)?.weight (+ optional .alpha / .dora_scale)
        struct Pair { const Stt* a = nullptr; const Stt* b = nullptr; const Stt* alpha = nullptr; const Stt* dora = nullptr; }; // [v2.1-qwen-image]
        std::unordered_map<std::string, Pair> pairs;
        auto match_ab = [](const std::string& name, const char* tag, std::string& out_base) -> bool {
            size_t pos = name.rfind(tag);
            if (pos == std::string::npos) return false;
            std::string tail = name.substr(pos + std::strlen(tag));
            if (tail == ".weight") {
                out_base = name.substr(0, pos);
                return true;
            }
            // Handle ".lora_A.default.weight" or ".lora_A.<adapter>.weight"
            if (tail.size() > 8 && tail[0] == '.' && detail::ends_with(tail, ".weight")) {
                std::string mid = tail.substr(1, tail.size() - 8);
                if (mid.find('.') == std::string::npos) {
                    out_base = name.substr(0, pos);
                    return true;
                }
            }
            return false;
        };
        for (const auto& t : tens) {
            std::string base;
            if (match_ab(t.name, ".lora_A", base)) pairs[base].a = &t;
            else if (match_ab(t.name, ".lora_B", base)) pairs[base].b = &t;
            else if (detail::ends_with(t.name, ".dora_scale")) pairs[t.name.substr(0, t.name.size() - 11)].dora = &t; // [v2.1-qwen-image]
            else if (detail::ends_with(t.name, ".alpha")) pairs[t.name.substr(0, t.name.size() - 6)].alpha = &t; // [v2.1-qwen-image]
        }

        auto load_st_f32 = [&](const Stt& t, std::vector<float>& dst) -> bool {
            uint64_t nel = 1;
            for (uint64_t d : t.shape) nel *= d;
            uint64_t elem_b = (t.dtype == "F32") ? 4ULL : ((t.dtype == "F16" || t.dtype == "BF16") ? 2ULL : 0ULL);
            if (elem_b == 0 || t.end < t.begin || (t.end - t.begin) != nel * elem_b) {
                out_err = "Unsupported dtype/size (" + t.dtype + ") in safetensors LoRA tensor " + t.name;
                return false;
            }
            std::vector<uint8_t> raw((size_t)(t.end - t.begin));
            if (!detail::fseek_u64(f, data_base + t.begin) || !detail::read_exact_f(f, raw.data(), raw.size())) {
                out_err = "Failed reading safetensors LoRA tensor " + t.name;
                return false;
            }
            uint32_t gt = (t.dtype == "F32") ? 0u : (t.dtype == "F16" ? 1u : 30u);
            return detail::decode_ggml_to_f32(raw.data(), gt, (size_t)nel, dst);
        };

        size_t added = 0;
        int rep_r = 0;
        float rep_alpha = 0.0f;
        for (const auto& kv : pairs) {
            const auto& pr = kv.second;
            if (!pr.a || !pr.b) continue;
            if (pr.a->shape.size() != 2 || pr.b->shape.size() != 2) continue;
            // PyTorch / PEFT safetensors shapes are row-major:
            //   lora_A: [r, K]
            //   lora_B: [M, r]
            uint64_t ra = pr.a->shape[0], K = pr.a->shape[1];
            uint64_t M  = pr.b->shape[0], rb = pr.b->shape[1];
            if (ra == 0 || ra != rb || K == 0 || M == 0) {
                std::fclose(f);
                out_err = "PEFT LoRA rank mismatch for " + kv.first;
                return false;
            }
            int eff_r = (int)ra;
            for (const auto& rp : rank_pat) {
                if (detail::pattern_matches_key(kv.first, rp.first) && rp.second > 0.0) {
                    eff_r = (int)std::llround(rp.second);
                    break;
                }
            }
            float alpha = has_cfg_alpha ? (float)cfg_alpha : (float)ra;
            for (const auto& ap : alpha_pat) {
                if (detail::pattern_matches_key(kv.first, ap.first) && std::isfinite(ap.second)) {
                    alpha = (float)ap.second;
                    break;
                }
            }
            if (pr.alpha) { // [v2.1-qwen-image] per-tensor alpha scalar
                std::vector<float> av;
                if (load_st_f32(*pr.alpha, av) && !av.empty() && std::isfinite(av[0])) alpha = av[0];
            }
            float denom = use_rslora ? std::sqrt((float)eff_r) : (float)eff_r;
            if (denom <= 0.0f) denom = (float)ra;

            std::string hf_base = kv.first;
            while (detail::starts_with(hf_base, "base_model.model.")) hf_base = hf_base.substr(17);
            if (detail::starts_with(hf_base, "base_model.")) hf_base = hf_base.substr(11);
            if (detail::ends_with(hf_base, ".default")) hf_base = hf_base.substr(0, hf_base.size() - 8);

            LoraMatrix lm;
            lm.gguf_name = hf_to_gguf_tensor_name(kv.first);
            lm.hf_name = hf_base + ".weight";
            lm.M = (int)M;
            lm.K = (int)K;
            lm.r = (int)ra;
            lm.alpha = alpha;
            lm.user_scale = user_scale;
            lm.base_scale = alpha / denom;
            lm.eff_scale = user_scale * lm.base_scale;
            lm.is_hf_layout = true;
            if (!load_st_f32(*pr.a, lm.A) || !load_st_f32(*pr.b, lm.B)) {
                std::fclose(f);
                return false;
            }
            if (pr.dora) { // [v2.1-qwen-image] optional DoRA magnitude vector
                if (!load_st_f32(*pr.dora, lm.dora_scale) || lm.dora_scale.size() != (size_t)M) {
                    std::fclose(f);
                    out_err = "DoRA scale size mismatch for " + kv.first;
                    return false;
                }
            }
            if (rep_r == 0) { rep_r = lm.r; rep_alpha = lm.alpha; }
            // [v2.1-qwen-image] Split fused ComfyUI img_mlp.gate_up into unfused gate_layer + proj (qwen_image_2_1.hpp:268-270)
            if (detail::ends_with(lm.gguf_name, ".img_mlp.gate_up.weight") && (lm.M % 2) == 0) {
                int halfM = lm.M / 2;
                std::string pfx = lm.gguf_name.substr(0, lm.gguf_name.size() - std::strlen("gate_up.weight"));
                size_t br_half = (size_t)halfM * (size_t)lm.r;
                LoraMatrix lg, lp;
                lg.gguf_name = pfx + "gate_layer.weight";
                lg.hf_name = lg.gguf_name;
                lg.M = halfM; lg.K = lm.K; lg.r = lm.r; lg.alpha = lm.alpha;
                lg.user_scale = lm.user_scale; lg.base_scale = lm.base_scale; lg.eff_scale = lm.eff_scale;
                lg.is_hf_layout = lm.is_hf_layout;
                lg.A = lm.A;
                lg.B.assign(lm.B.begin(), lm.B.begin() + (ptrdiff_t)br_half);
                if (!lm.dora_scale.empty()) lg.dora_scale.assign(lm.dora_scale.begin(), lm.dora_scale.begin() + halfM);

                lp.gguf_name = pfx + "proj.weight";
                lp.hf_name = lp.gguf_name;
                lp.M = halfM; lp.K = lm.K; lp.r = lm.r; lp.alpha = lm.alpha;
                lp.user_scale = lm.user_scale; lp.base_scale = lm.base_scale; lp.eff_scale = lm.eff_scale;
                lp.is_hf_layout = lm.is_hf_layout;
                lp.A = std::move(lm.A);
                lp.B.assign(lm.B.begin() + (ptrdiff_t)br_half, lm.B.end());
                if (!lm.dora_scale.empty()) lp.dora_scale.assign(lm.dora_scale.begin() + halfM, lm.dora_scale.end());

                add_entry(std::move(lg));
                add_entry(std::move(lp));
                added += 2;
            } else {
                add_entry(std::move(lm));
                added++;
            }
        }
        std::fclose(f);
        if (added == 0) {
            out_err = "No valid lora_A/lora_B pairs found in safetensors: " + st_path;
            return false;
        }
        loaded_infos.push_back(LoadedLoraInfo{st_path, "peft-safetensors", user_scale, rep_alpha, rep_r, added});
        return true;
    }

    bool load_all(const std::vector<std::string>& raw_specs, std::string& out_err) {
        clear();
        auto specs = parse_lora_specs(raw_specs);
        for (const auto& sp : specs) {
            std::string resolved, cfg_file;
            bool is_gguf = false;
            if (!resolve_lora_file(sp.path, resolved, cfg_file, is_gguf)) {
                out_err = "LoRA adapter not found or unrecognized format: " + sp.path;
                return false;
            }
            bool ok = is_gguf
                ? load_gguf_lora(resolved, sp.scale, out_err)
                : load_peft_safetensors_lora(resolved, cfg_file, sp.scale, out_err);
            if (!ok) return false;
        }
        return true;
    }

private:
    void apply_indices(const std::vector<size_t>& idxs, const std::string& label,
                       int64_t row, int K, float* row_f, int layout_filter) const {
        for (size_t idx : idxs) {
            const LoraMatrix& m = matrices[idx];
            if (layout_filter >= 0 && (int)m.is_hf_layout != layout_filter) continue;
            if (m.K != K || row < 0 || row >= m.M) {
                if (shape_mismatches.fetch_add(1, std::memory_order_relaxed) == 0) {
                    fprintf(stderr, "[OROCHI LORA WARN] Shape mismatch on '%s': base row=%lld K=%d vs LoRA M=%d K=%d (skipping)\n",
                            label.c_str(), (long long)row, K, m.M, m.K);
                }
                continue;
            }
            const float* b_row = m.B.data() + (size_t)row * (size_t)m.r;
            if (!m.dora_scale.empty() && (size_t)row < m.dora_scale.size()) { // [v2.1-qwen-image] exact DoRA row magnitude decomposition
                std::vector<float> base_row;
                const bool blend = (m.user_scale != 1.0f);
                if (blend) base_row.assign(row_f, row_f + K);
                const float sc = blend ? m.base_scale : m.eff_scale;
                for (int j = 0; j < m.r; ++j) {
                    float coef = sc * b_row[j];
                    if (coef == 0.0f) continue;
                    const float* a_row = m.A.data() + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) row_f[k] += coef * a_row[k];
                }
                double ss = 0.0;
                for (int k = 0; k < K; ++k) ss += (double)row_f[k] * (double)row_f[k];
                float norm = (float)std::sqrt(ss);
                if (norm > 1e-8f) {
                    float mag_ratio = m.dora_scale[row] / norm;
                    if (blend) {
                        for (int k = 0; k < K; ++k) {
                            float dora_v = row_f[k] * mag_ratio;
                            row_f[k] = base_row[k] + m.user_scale * (dora_v - base_row[k]);
                        }
                    } else {
                        for (int k = 0; k < K; ++k) row_f[k] *= mag_ratio;
                    }
                }
            } else {
                for (int j = 0; j < m.r; ++j) {
                    float coef = m.eff_scale * b_row[j];
                    if (coef == 0.0f) continue;
                    const float* a_row = m.A.data() + (size_t)j * (size_t)K;
                    for (int k = 0; k < K; ++k) row_f[k] += coef * a_row[k];
                }
            }
        }
    }
};

} // namespace lora
} // namespace orochi
