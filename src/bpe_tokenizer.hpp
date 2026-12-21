#pragma once
// bpe_tokenizer.hpp — Zero-dependency Pure C++17 Hugging Face `tokenizer.json` BPE Tokenizer
// ZERO Python! Supports Qwen2.5, Qwen3, Qwen3.5, Llama-3, DeepSeek, Mistral byte-level BPE.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace orochi {

class BpeTokenizer {
public:
    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> merges; // "tokA\x01tokB" -> rank
    std::vector<std::pair<std::string, int>> added_tokens; // sorted longest-first

    std::string byte_to_u8[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte;
    bool use_tekken_pretok = false;
    bool use_metaspace = false;
    bool use_qwen4_pretok = false;
    bool use_gpt4o_pretok = false;
    bool use_ignore_merges = false;

    BpeTokenizer() { init_byte_table(); }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) { s.push_back((char)cp); }
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_table() {
        bool printable[256]{};
        for (int b = 33; b <= 126; ++b) printable[b] = true;
        for (int b = 161; b <= 172; ++b) printable[b] = true;
        for (int b = 174; b <= 255; ++b) printable[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = printable[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            byte_to_u8[b] = cp_to_utf8(cp);
            u8_to_byte[byte_to_u8[b]] = (uint8_t)b;
        }
    }

    // Minimal fast JSON string decoder starting at opening '"'
    static bool parse_json_str(const std::string& s, size_t& pos, std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        out.clear();
        ++pos;
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < s.size()) {
                char e = s[pos++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'u' && pos + 4 <= s.size()) {
                    uint32_t cp = (uint32_t)std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16);
                    pos += 4;
                    // Handle surrogate pair
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = (uint32_t)std::strtoul(s.substr(pos + 2, 4).c_str(), nullptr, 16);
                        pos += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        out.push_back((char)(0xF0 | (cp >> 18)));
                        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out += cp_to_utf8(cp);
                    }
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void skip_ws(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }

    bool load(const std::string& model_dir) {
        std::ifstream f(model_dir + "/tokenizer.json", std::ios::binary);
        if (!f) { fprintf(stderr, "[OROCHI ERR] Missing %s/tokenizer.json\n", model_dir.c_str()); return false; }
        std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        {
            size_t pt = js.find("\"pre_tokenizer\"");
            if (pt != std::string::npos) {
                std::string head = js.substr(pt, std::min<size_t>(2048, js.size() - pt));
                bool has_plu = (head.find("p{Lu}") != std::string::npos);
                bool has_n13 = (head.find("p{N}{1,3}") != std::string::npos);
                if (has_plu && has_n13) use_gpt4o_pretok = true;
                else use_tekken_pretok = has_plu;
            }
            size_t dc = js.find("\"decoder\"");
            if (dc != std::string::npos) {
                std::string dhead = js.substr(dc, std::min<size_t>(1024, js.size() - dc));
                if (dhead.find("ByteFallback") != std::string::npos || dhead.find("Metaspace") != std::string::npos ||
                    dhead.find("\xE2\x96\x81") != std::string::npos || dhead.find("\\u2581") != std::string::npos) {
                    use_metaspace = true;
                }
            }
        }

        // 1. Parse added_tokens array
        size_t at = js.find("\"added_tokens\"");
        if (at != std::string::npos) {
            size_t lb = js.find('[', at);
            if (lb != std::string::npos) {
                size_t p = lb + 1;
                int depth = 1;
                while (p < js.size() && depth > 0) {
                    if (js[p] == '[') depth++;
                    else if (js[p] == ']') { depth--; if (depth == 0) break; }
                    else if (js[p] == '{') {
                        size_t oend = js.find('}', p);
                        if (oend == std::string::npos) break;
                        std::string obj = js.substr(p, oend - p + 1);
                        size_t idp = obj.find("\"id\"");
                        size_t ctp = obj.find("\"content\"");
                        if (idp != std::string::npos && ctp != std::string::npos) {
                            size_t c1 = obj.find(':', idp) + 1;
                            int id = (int)std::strtol(obj.c_str() + c1, nullptr, 10);
                            size_t c2 = obj.find('"', obj.find(':', ctp) + 1);
                            std::string tok;
                            if (c2 != std::string::npos && parse_json_str(obj, c2, tok) && !tok.empty()) {
                                added_tokens.push_back({tok, id});
                                vocab[tok] = id;
                                if ((size_t)id >= id_to_tok.size()) id_to_tok.resize(id + 1);
                                id_to_tok[id] = tok;
                            }
                        }
                        p = oend;
                    }
                    ++p;
                }
            }
        }
        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // 2. Parse model.vocab object
        size_t mp = js.find("\"model\"");
        size_t vp = (mp != std::string::npos) ? js.find("\"vocab\"", mp) : js.find("\"vocab\"");
        if (vp == std::string::npos) return false;
        size_t p = js.find('{', vp);
        if (p == std::string::npos) return false;
        ++p;
        std::string key;
        while (p < js.size()) {
            skip_ws(js, p);
            if (p >= js.size() || js[p] == '}') { ++p; break; }
            if (js[p] == ',') { ++p; continue; }
            if (!parse_json_str(js, p, key)) break;
            skip_ws(js, p);
            if (p < js.size() && js[p] == ':') ++p;
            skip_ws(js, p);
            char* ep = nullptr;
            int id = (int)std::strtol(js.c_str() + p, &ep, 10);
            p = (size_t)(ep - js.c_str());
            vocab[key] = id;
            if ((size_t)id >= id_to_tok.size()) id_to_tok.resize(id + 1);
            id_to_tok[id] = key;
        }

        // 3. Parse model.merges array (supports both "a b" strings and ["a", "b"] pairs!)
        size_t mg = js.find("\"merges\"", p);
        if (mg != std::string::npos) {
            size_t q = js.find('[', mg);
            if (q != std::string::npos) {
                ++q;
                int rank = 0;
                std::string a, b, ab;
                while (q < js.size()) {
                    skip_ws(js, q);
                    if (q >= js.size() || js[q] == ']') break;
                    if (js[q] == ',') { ++q; continue; }
                    if (js[q] == '"') {
                        if (!parse_json_str(js, q, ab)) break;
                        size_t sp = ab.find(' ');
                        if (sp != std::string::npos) {
                            std::string k = ab.substr(0, sp);
                            k.push_back('\x01');
                            k += ab.substr(sp + 1);
                            merges[k] = rank++;
                        }
                    } else if (js[q] == '[') {
                        ++q; skip_ws(js, q);
                        if (!parse_json_str(js, q, a)) break;
                        skip_ws(js, q); if (q < js.size() && js[q] == ',') ++q;
                        skip_ws(js, q);
                        if (!parse_json_str(js, q, b)) break;
                        skip_ws(js, q); if (q < js.size() && js[q] == ']') ++q;
                        std::string k = a; k.push_back('\x01'); k += b;
                        merges[k] = rank++;
                    } else {
                        ++q;
                    }
                }
            }
        }
        printf("[OROCHI BPE] Loaded native C++ tokenizer: %zu vocab, %zu merges, %zu special tokens (0%% Python!)\n",
               vocab.size(), merges.size(), added_tokens.size());
        return !vocab.empty();
    }

    int token_to_id(const std::string& t) const {
        auto it = vocab.find(t);
        return (it != vocab.end()) ? it->second : -1;
    }

    void bpe_encode_chunk(const std::string& raw, std::vector<int>& out) const {
        if (raw.empty()) return;
        if (use_ignore_merges || is_tekken_family()) {
            std::string enc;
            enc.reserve(raw.size() * 2);
            for (unsigned char b : raw) enc += byte_to_u8[b];
            auto it_whole = vocab.find(enc);
            if (it_whole != vocab.end()) {
                out.push_back(it_whole->second);
                return;
            }
        }
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) syms.push_back(byte_to_u8[b]);

        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            int best_idx = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string k = syms[i]; k.push_back('\x01'); k += syms[i + 1];
                auto it = merges.find(k);
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = (int)i;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) {
                out.push_back(it->second);
            } else {
                // Single UTF-8 char byte-encoded fallback (matches llama-vocab.cpp)
                for (size_t i = 0; i < s.size();) {
                    unsigned char c = (unsigned char)s[i];
                    size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
                    if (i + len > s.size()) len = 1;
                    auto itb = vocab.find(s.substr(i, len));
                    if (itb != vocab.end()) out.push_back(itb->second);
                    i += len;
                }
            }
        }
    }

    // GPT-4 / Qwen cl100k-compatible & Mistral/Tekken pre-tokenizer splitters
    static bool is_letter(unsigned char c) { return std::isalpha(c) != 0 || c >= 0x80; }
    static bool is_upper(unsigned char c)  { return std::isupper(c) != 0; }
    static bool is_lower(unsigned char c)  { return std::islower(c) != 0 || c >= 0x80; }
    static bool is_ws(unsigned char c)     { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

    // Exact LLAMA_VOCAB_PRE_TYPE_TEKKEN pre-tokenizer (Mistral Tekken / Pixtral / Nemotron-Cascade-3)
    void encode_plain_tekken(const std::string& text, std::vector<int>& out) const {
        encode_plain_unicode_o200k(text, out, false, 1);
    }

    void bpe_encode_metaspace_chunk(const std::string& raw, std::vector<int>& out) const {
        if (raw.empty()) return;
        std::vector<std::string> syms;
        size_t i = 0;
        while (i < raw.size()) {
            unsigned char c = (unsigned char)raw[i];
            if (c == ' ') {
                syms.push_back("\xE2\x96\x81");
                ++i;
                continue;
            }
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > raw.size()) len = 1;
            std::string ch = raw.substr(i, len);
            if (vocab.find(ch) != vocab.end()) {
                syms.push_back(std::move(ch));
            } else {
                for (size_t k = 0; k < len; ++k) {
                    char hb[8];
                    std::snprintf(hb, sizeof(hb), "<0x%02X>", (unsigned char)raw[i + k]);
                    syms.push_back(hb);
                }
            }
            i += len;
        }
        while (syms.size() >= 2) {
            int best_rank = std::numeric_limits<int>::max();
            int best_idx = -1;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                std::string key = syms[k]; key.push_back('\x01'); key += syms[k + 1];
                auto it = merges.find(key);
                if (it != merges.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = (int)k;
                }
            }
            if (best_idx < 0) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + best_idx + 1);
        }
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
        }
    }

    void encode_plain_metaspace(const std::string& text, std::vector<int>& out) const {
        // Split gently on newlines & space-boundaries (keeping single space attached to next word, or runs of spaces together)
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            if (text[i] == '\n' || text[i] == '\r') {
                while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
                bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
                continue;
            }
            if (text[i] == ' ') {
                while (i < n && text[i] == ' ') ++i;
                if (i - start == 1 && i < n && text[i] != '\n' && text[i] != '\r') {
                    while (i < n && text[i] != ' ' && text[i] != '\n' && text[i] != '\r') ++i;
                } else if (i - start > 1 && i < n && text[i] != '\n' && text[i] != '\r') {
                    --i;
                }
                bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
                continue;
            }
            while (i < n && text[i] != ' ' && text[i] != '\n' && text[i] != '\r') ++i;
            bpe_encode_metaspace_chunk(text.substr(start, i - start), out);
        }
    }

    static inline bool uc_in_ranges(uint32_t cp, const uint32_t* ranges, size_t n_pairs) noexcept {
        size_t lo = 0, hi = n_pairs;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            uint32_t a = ranges[mid * 2], b = ranges[mid * 2 + 1];
            if (cp < a) hi = mid;
            else if (cp > b) lo = mid + 1;
            else return true;
        }
        return false;
    }

    static bool uc_is_L(uint32_t cp) noexcept {
        if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
        static constexpr uint32_t kUcRangesL[] = {
            0x41u,0x5Au, 0x61u,0x7Au, 0xAAu,0xAAu, 0xB5u,0xB5u, 0xBAu,0xBAu, 0xC0u,0xD6u, 0xD8u,0xF6u, 0xF8u,0x2C1u,
            0x2C6u,0x2D1u, 0x2E0u,0x2E4u, 0x2ECu,0x2ECu, 0x2EEu,0x2EEu, 0x370u,0x374u, 0x376u,0x377u, 0x37Au,0x37Du, 0x37Fu,0x37Fu,
            0x386u,0x386u, 0x388u,0x38Au, 0x38Cu,0x38Cu, 0x38Eu,0x3A1u, 0x3A3u,0x3F5u, 0x3F7u,0x481u, 0x48Au,0x52Fu, 0x531u,0x556u,
            0x559u,0x559u, 0x560u,0x588u, 0x5D0u,0x5EAu, 0x5EFu,0x5F2u, 0x620u,0x64Au, 0x66Eu,0x66Fu, 0x671u,0x6D3u, 0x6D5u,0x6D5u,
            0x6E5u,0x6E6u, 0x6EEu,0x6EFu, 0x6FAu,0x6FCu, 0x6FFu,0x6FFu, 0x710u,0x710u, 0x712u,0x72Fu, 0x74Du,0x7A5u, 0x7B1u,0x7B1u,
            0x7CAu,0x7EAu, 0x7F4u,0x7F5u, 0x7FAu,0x7FAu, 0x800u,0x815u, 0x81Au,0x81Au, 0x824u,0x824u, 0x828u,0x828u, 0x840u,0x858u,
            0x860u,0x86Au, 0x870u,0x887u, 0x889u,0x88Eu, 0x8A0u,0x8C9u, 0x904u,0x939u, 0x93Du,0x93Du, 0x950u,0x950u, 0x958u,0x961u,
            0x971u,0x980u, 0x985u,0x98Cu, 0x98Fu,0x990u, 0x993u,0x9A8u, 0x9AAu,0x9B0u, 0x9B2u,0x9B2u, 0x9B6u,0x9B9u, 0x9BDu,0x9BDu,
            0x9CEu,0x9CEu, 0x9DCu,0x9DDu, 0x9DFu,0x9E1u, 0x9F0u,0x9F1u, 0x9FCu,0x9FCu, 0xA05u,0xA0Au, 0xA0Fu,0xA10u, 0xA13u,0xA28u,
            0xA2Au,0xA30u, 0xA32u,0xA33u, 0xA35u,0xA36u, 0xA38u,0xA39u, 0xA59u,0xA5Cu, 0xA5Eu,0xA5Eu, 0xA72u,0xA74u, 0xA85u,0xA8Du,
            0xA8Fu,0xA91u, 0xA93u,0xAA8u, 0xAAAu,0xAB0u, 0xAB2u,0xAB3u, 0xAB5u,0xAB9u, 0xABDu,0xABDu, 0xAD0u,0xAD0u, 0xAE0u,0xAE1u,
            0xAF9u,0xAF9u, 0xB05u,0xB0Cu, 0xB0Fu,0xB10u, 0xB13u,0xB28u, 0xB2Au,0xB30u, 0xB32u,0xB33u, 0xB35u,0xB39u, 0xB3Du,0xB3Du,
            0xB5Cu,0xB5Du, 0xB5Fu,0xB61u, 0xB71u,0xB71u, 0xB83u,0xB83u, 0xB85u,0xB8Au, 0xB8Eu,0xB90u, 0xB92u,0xB95u, 0xB99u,0xB9Au,
            0xB9Cu,0xB9Cu, 0xB9Eu,0xB9Fu, 0xBA3u,0xBA4u, 0xBA8u,0xBAAu, 0xBAEu,0xBB9u, 0xBD0u,0xBD0u, 0xC05u,0xC0Cu, 0xC0Eu,0xC10u,
            0xC12u,0xC28u, 0xC2Au,0xC39u, 0xC3Du,0xC3Du, 0xC58u,0xC5Au, 0xC5Du,0xC5Du, 0xC60u,0xC61u, 0xC80u,0xC80u, 0xC85u,0xC8Cu,
            0xC8Eu,0xC90u, 0xC92u,0xCA8u, 0xCAAu,0xCB3u, 0xCB5u,0xCB9u, 0xCBDu,0xCBDu, 0xCDDu,0xCDEu, 0xCE0u,0xCE1u, 0xCF1u,0xCF2u,
            0xD04u,0xD0Cu, 0xD0Eu,0xD10u, 0xD12u,0xD3Au, 0xD3Du,0xD3Du, 0xD4Eu,0xD4Eu, 0xD54u,0xD56u, 0xD5Fu,0xD61u, 0xD7Au,0xD7Fu,
            0xD85u,0xD96u, 0xD9Au,0xDB1u, 0xDB3u,0xDBBu, 0xDBDu,0xDBDu, 0xDC0u,0xDC6u, 0xE01u,0xE30u, 0xE32u,0xE33u, 0xE40u,0xE46u,
            0xE81u,0xE82u, 0xE84u,0xE84u, 0xE86u,0xE8Au, 0xE8Cu,0xEA3u, 0xEA5u,0xEA5u, 0xEA7u,0xEB0u, 0xEB2u,0xEB3u, 0xEBDu,0xEBDu,
            0xEC0u,0xEC4u, 0xEC6u,0xEC6u, 0xEDCu,0xEDFu, 0xF00u,0xF00u, 0xF40u,0xF47u, 0xF49u,0xF6Cu, 0xF88u,0xF8Cu, 0x1000u,0x102Au,
            0x103Fu,0x103Fu, 0x1050u,0x1055u, 0x105Au,0x105Du, 0x1061u,0x1061u, 0x1065u,0x1066u, 0x106Eu,0x1070u, 0x1075u,0x1081u, 0x108Eu,0x108Eu,
            0x10A0u,0x10C5u, 0x10C7u,0x10C7u, 0x10CDu,0x10CDu, 0x10D0u,0x10FAu, 0x10FCu,0x1248u, 0x124Au,0x124Du, 0x1250u,0x1256u, 0x1258u,0x1258u,
            0x125Au,0x125Du, 0x1260u,0x1288u, 0x128Au,0x128Du, 0x1290u,0x12B0u, 0x12B2u,0x12B5u, 0x12B8u,0x12BEu, 0x12C0u,0x12C0u, 0x12C2u,0x12C5u,
            0x12C8u,0x12D6u, 0x12D8u,0x1310u, 0x1312u,0x1315u, 0x1318u,0x135Au, 0x1380u,0x138Fu, 0x13A0u,0x13F5u, 0x13F8u,0x13FDu, 0x1401u,0x166Cu,
            0x166Fu,0x167Fu, 0x1681u,0x169Au, 0x16A0u,0x16EAu, 0x16F1u,0x16F8u, 0x1700u,0x1711u, 0x171Fu,0x1731u, 0x1740u,0x1751u, 0x1760u,0x176Cu,
            0x176Eu,0x1770u, 0x1780u,0x17B3u, 0x17D7u,0x17D7u, 0x17DCu,0x17DCu, 0x1820u,0x1878u, 0x1880u,0x1884u, 0x1887u,0x18A8u, 0x18AAu,0x18AAu,
            0x18B0u,0x18F5u, 0x1900u,0x191Eu, 0x1950u,0x196Du, 0x1970u,0x1974u, 0x1980u,0x19ABu, 0x19B0u,0x19C9u, 0x1A00u,0x1A16u, 0x1A20u,0x1A54u,
            0x1AA7u,0x1AA7u, 0x1B05u,0x1B33u, 0x1B45u,0x1B4Cu, 0x1B83u,0x1BA0u, 0x1BAEu,0x1BAFu, 0x1BBAu,0x1BE5u, 0x1C00u,0x1C23u, 0x1C4Du,0x1C4Fu,
            0x1C5Au,0x1C7Du, 0x1C80u,0x1C8Au, 0x1C90u,0x1CBAu, 0x1CBDu,0x1CBFu, 0x1CE9u,0x1CECu, 0x1CEEu,0x1CF3u, 0x1CF5u,0x1CF6u, 0x1CFAu,0x1CFAu,
            0x1D00u,0x1DBFu, 0x1E00u,0x1F15u, 0x1F18u,0x1F1Du, 0x1F20u,0x1F45u, 0x1F48u,0x1F4Du, 0x1F50u,0x1F57u, 0x1F59u,0x1F59u, 0x1F5Bu,0x1F5Bu,
            0x1F5Du,0x1F5Du, 0x1F5Fu,0x1F7Du, 0x1F80u,0x1FB4u, 0x1FB6u,0x1FBCu, 0x1FBEu,0x1FBEu, 0x1FC2u,0x1FC4u, 0x1FC6u,0x1FCCu, 0x1FD0u,0x1FD3u,
            0x1FD6u,0x1FDBu, 0x1FE0u,0x1FECu, 0x1FF2u,0x1FF4u, 0x1FF6u,0x1FFCu, 0x2071u,0x2071u, 0x207Fu,0x207Fu, 0x2090u,0x209Cu, 0x2102u,0x2102u,
            0x2107u,0x2107u, 0x210Au,0x2113u, 0x2115u,0x2115u, 0x2119u,0x211Du, 0x2124u,0x2124u, 0x2126u,0x2126u, 0x2128u,0x2128u, 0x212Au,0x212Du,
            0x212Fu,0x2139u, 0x213Cu,0x213Fu, 0x2145u,0x2149u, 0x214Eu,0x214Eu, 0x2183u,0x2184u, 0x2C00u,0x2CE4u, 0x2CEBu,0x2CEEu, 0x2CF2u,0x2CF3u,
            0x2D00u,0x2D25u, 0x2D27u,0x2D27u, 0x2D2Du,0x2D2Du, 0x2D30u,0x2D67u, 0x2D6Fu,0x2D6Fu, 0x2D80u,0x2D96u, 0x2DA0u,0x2DA6u, 0x2DA8u,0x2DAEu,
            0x2DB0u,0x2DB6u, 0x2DB8u,0x2DBEu, 0x2DC0u,0x2DC6u, 0x2DC8u,0x2DCEu, 0x2DD0u,0x2DD6u, 0x2DD8u,0x2DDEu, 0x2E2Fu,0x2E2Fu, 0x3005u,0x3006u,
            0x3031u,0x3035u, 0x303Bu,0x303Cu, 0x3041u,0x3096u, 0x309Du,0x309Fu, 0x30A1u,0x30FAu, 0x30FCu,0x30FFu, 0x3105u,0x312Fu, 0x3131u,0x318Eu,
            0x31A0u,0x31BFu, 0x31F0u,0x31FFu, 0x3400u,0x4DBFu, 0x4E00u,0xA48Cu, 0xA4D0u,0xA4FDu, 0xA500u,0xA60Cu, 0xA610u,0xA61Fu, 0xA62Au,0xA62Bu,
            0xA640u,0xA66Eu, 0xA67Fu,0xA69Du, 0xA6A0u,0xA6E5u, 0xA717u,0xA71Fu, 0xA722u,0xA788u, 0xA78Bu,0xA7CDu, 0xA7D0u,0xA7D1u, 0xA7D3u,0xA7D3u,
            0xA7D5u,0xA7DCu, 0xA7F2u,0xA801u, 0xA803u,0xA805u, 0xA807u,0xA80Au, 0xA80Cu,0xA822u, 0xA840u,0xA873u, 0xA882u,0xA8B3u, 0xA8F2u,0xA8F7u,
            0xA8FBu,0xA8FBu, 0xA8FDu,0xA8FEu, 0xA90Au,0xA925u, 0xA930u,0xA946u, 0xA960u,0xA97Cu, 0xA984u,0xA9B2u, 0xA9CFu,0xA9CFu, 0xA9E0u,0xA9E4u,
            0xA9E6u,0xA9EFu, 0xA9FAu,0xA9FEu, 0xAA00u,0xAA28u, 0xAA40u,0xAA42u, 0xAA44u,0xAA4Bu, 0xAA60u,0xAA76u, 0xAA7Au,0xAA7Au, 0xAA7Eu,0xAAAFu,
            0xAAB1u,0xAAB1u, 0xAAB5u,0xAAB6u, 0xAAB9u,0xAABDu, 0xAAC0u,0xAAC0u, 0xAAC2u,0xAAC2u, 0xAADBu,0xAADDu, 0xAAE0u,0xAAEAu, 0xAAF2u,0xAAF4u,
            0xAB01u,0xAB06u, 0xAB09u,0xAB0Eu, 0xAB11u,0xAB16u, 0xAB20u,0xAB26u, 0xAB28u,0xAB2Eu, 0xAB30u,0xAB5Au, 0xAB5Cu,0xAB69u, 0xAB70u,0xABE2u,
            0xAC00u,0xD7A3u, 0xD7B0u,0xD7C6u, 0xD7CBu,0xD7FBu, 0xF900u,0xFA6Du, 0xFA70u,0xFAD9u, 0xFB00u,0xFB06u, 0xFB13u,0xFB17u, 0xFB1Du,0xFB1Du,
            0xFB1Fu,0xFB28u, 0xFB2Au,0xFB36u, 0xFB38u,0xFB3Cu, 0xFB3Eu,0xFB3Eu, 0xFB40u,0xFB41u, 0xFB43u,0xFB44u, 0xFB46u,0xFBB1u, 0xFBD3u,0xFD3Du,
            0xFD50u,0xFD8Fu, 0xFD92u,0xFDC7u, 0xFDF0u,0xFDFBu, 0xFE70u,0xFE74u, 0xFE76u,0xFEFCu, 0xFF21u,0xFF3Au, 0xFF41u,0xFF5Au, 0xFF66u,0xFFBEu,
            0xFFC2u,0xFFC7u, 0xFFCAu,0xFFCFu, 0xFFD2u,0xFFD7u, 0xFFDAu,0xFFDCu, 0x10000u,0x1000Bu, 0x1000Du,0x10026u, 0x10028u,0x1003Au, 0x1003Cu,0x1003Du,
            0x1003Fu,0x1004Du, 0x10050u,0x1005Du, 0x10080u,0x100FAu, 0x10280u,0x1029Cu, 0x102A0u,0x102D0u, 0x10300u,0x1031Fu, 0x1032Du,0x10340u, 0x10342u,0x10349u,
            0x10350u,0x10375u, 0x10380u,0x1039Du, 0x103A0u,0x103C3u, 0x103C8u,0x103CFu, 0x10400u,0x1049Du, 0x104B0u,0x104D3u, 0x104D8u,0x104FBu, 0x10500u,0x10527u,
            0x10530u,0x10563u, 0x10570u,0x1057Au, 0x1057Cu,0x1058Au, 0x1058Cu,0x10592u, 0x10594u,0x10595u, 0x10597u,0x105A1u, 0x105A3u,0x105B1u, 0x105B3u,0x105B9u,
            0x105BBu,0x105BCu, 0x105C0u,0x105F3u, 0x10600u,0x10736u, 0x10740u,0x10755u, 0x10760u,0x10767u, 0x10780u,0x10785u, 0x10787u,0x107B0u, 0x107B2u,0x107BAu,
            0x10800u,0x10805u, 0x10808u,0x10808u, 0x1080Au,0x10835u, 0x10837u,0x10838u, 0x1083Cu,0x1083Cu, 0x1083Fu,0x10855u, 0x10860u,0x10876u, 0x10880u,0x1089Eu,
            0x108E0u,0x108F2u, 0x108F4u,0x108F5u, 0x10900u,0x10915u, 0x10920u,0x10939u, 0x10980u,0x109B7u, 0x109BEu,0x109BFu, 0x10A00u,0x10A00u, 0x10A10u,0x10A13u,
            0x10A15u,0x10A17u, 0x10A19u,0x10A35u, 0x10A60u,0x10A7Cu, 0x10A80u,0x10A9Cu, 0x10AC0u,0x10AC7u, 0x10AC9u,0x10AE4u, 0x10B00u,0x10B35u, 0x10B40u,0x10B55u,
            0x10B60u,0x10B72u, 0x10B80u,0x10B91u, 0x10C00u,0x10C48u, 0x10C80u,0x10CB2u, 0x10CC0u,0x10CF2u, 0x10D00u,0x10D23u, 0x10D4Au,0x10D65u, 0x10D6Fu,0x10D85u,
            0x10E80u,0x10EA9u, 0x10EB0u,0x10EB1u, 0x10EC2u,0x10EC4u, 0x10F00u,0x10F1Cu, 0x10F27u,0x10F27u, 0x10F30u,0x10F45u, 0x10F70u,0x10F81u, 0x10FB0u,0x10FC4u,
            0x10FE0u,0x10FF6u, 0x11003u,0x11037u, 0x11071u,0x11072u, 0x11075u,0x11075u, 0x11083u,0x110AFu, 0x110D0u,0x110E8u, 0x11103u,0x11126u, 0x11144u,0x11144u,
            0x11147u,0x11147u, 0x11150u,0x11172u, 0x11176u,0x11176u, 0x11183u,0x111B2u, 0x111C1u,0x111C4u, 0x111DAu,0x111DAu, 0x111DCu,0x111DCu, 0x11200u,0x11211u,
            0x11213u,0x1122Bu, 0x1123Fu,0x11240u, 0x11280u,0x11286u, 0x11288u,0x11288u, 0x1128Au,0x1128Du, 0x1128Fu,0x1129Du, 0x1129Fu,0x112A8u, 0x112B0u,0x112DEu,
            0x11305u,0x1130Cu, 0x1130Fu,0x11310u, 0x11313u,0x11328u, 0x1132Au,0x11330u, 0x11332u,0x11333u, 0x11335u,0x11339u, 0x1133Du,0x1133Du, 0x11350u,0x11350u,
            0x1135Du,0x11361u, 0x11380u,0x11389u, 0x1138Bu,0x1138Bu, 0x1138Eu,0x1138Eu, 0x11390u,0x113B5u, 0x113B7u,0x113B7u, 0x113D1u,0x113D1u, 0x113D3u,0x113D3u,
            0x11400u,0x11434u, 0x11447u,0x1144Au, 0x1145Fu,0x11461u, 0x11480u,0x114AFu, 0x114C4u,0x114C5u, 0x114C7u,0x114C7u, 0x11580u,0x115AEu, 0x115D8u,0x115DBu,
            0x11600u,0x1162Fu, 0x11644u,0x11644u, 0x11680u,0x116AAu, 0x116B8u,0x116B8u, 0x11700u,0x1171Au, 0x11740u,0x11746u, 0x11800u,0x1182Bu, 0x118A0u,0x118DFu,
            0x118FFu,0x11906u, 0x11909u,0x11909u, 0x1190Cu,0x11913u, 0x11915u,0x11916u, 0x11918u,0x1192Fu, 0x1193Fu,0x1193Fu, 0x11941u,0x11941u, 0x119A0u,0x119A7u,
            0x119AAu,0x119D0u, 0x119E1u,0x119E1u, 0x119E3u,0x119E3u, 0x11A00u,0x11A00u, 0x11A0Bu,0x11A32u, 0x11A3Au,0x11A3Au, 0x11A50u,0x11A50u, 0x11A5Cu,0x11A89u,
            0x11A9Du,0x11A9Du, 0x11AB0u,0x11AF8u, 0x11BC0u,0x11BE0u, 0x11C00u,0x11C08u, 0x11C0Au,0x11C2Eu, 0x11C40u,0x11C40u, 0x11C72u,0x11C8Fu, 0x11D00u,0x11D06u,
            0x11D08u,0x11D09u, 0x11D0Bu,0x11D30u, 0x11D46u,0x11D46u, 0x11D60u,0x11D65u, 0x11D67u,0x11D68u, 0x11D6Au,0x11D89u, 0x11D98u,0x11D98u, 0x11EE0u,0x11EF2u,
            0x11F02u,0x11F02u, 0x11F04u,0x11F10u, 0x11F12u,0x11F33u, 0x11FB0u,0x11FB0u, 0x12000u,0x12399u, 0x12480u,0x12543u, 0x12F90u,0x12FF0u, 0x13000u,0x1342Fu,
            0x13441u,0x13446u, 0x13460u,0x143FAu, 0x14400u,0x14646u, 0x16100u,0x1611Du, 0x16800u,0x16A38u, 0x16A40u,0x16A5Eu, 0x16A70u,0x16ABEu, 0x16AD0u,0x16AEDu,
            0x16B00u,0x16B2Fu, 0x16B40u,0x16B43u, 0x16B63u,0x16B77u, 0x16B7Du,0x16B8Fu, 0x16D40u,0x16D6Cu, 0x16E40u,0x16E7Fu, 0x16F00u,0x16F4Au, 0x16F50u,0x16F50u,
            0x16F93u,0x16F9Fu, 0x16FE0u,0x16FE1u, 0x16FE3u,0x16FE3u, 0x17000u,0x187F7u, 0x18800u,0x18CD5u, 0x18CFFu,0x18D08u, 0x1AFF0u,0x1AFF3u, 0x1AFF5u,0x1AFFBu,
            0x1AFFDu,0x1AFFEu, 0x1B000u,0x1B122u, 0x1B132u,0x1B132u, 0x1B150u,0x1B152u, 0x1B155u,0x1B155u, 0x1B164u,0x1B167u, 0x1B170u,0x1B2FBu, 0x1BC00u,0x1BC6Au,
            0x1BC70u,0x1BC7Cu, 0x1BC80u,0x1BC88u, 0x1BC90u,0x1BC99u, 0x1D400u,0x1D454u, 0x1D456u,0x1D49Cu, 0x1D49Eu,0x1D49Fu, 0x1D4A2u,0x1D4A2u, 0x1D4A5u,0x1D4A6u,
            0x1D4A9u,0x1D4ACu, 0x1D4AEu,0x1D4B9u, 0x1D4BBu,0x1D4BBu, 0x1D4BDu,0x1D4C3u, 0x1D4C5u,0x1D505u, 0x1D507u,0x1D50Au, 0x1D50Du,0x1D514u, 0x1D516u,0x1D51Cu,
            0x1D51Eu,0x1D539u, 0x1D53Bu,0x1D53Eu, 0x1D540u,0x1D544u, 0x1D546u,0x1D546u, 0x1D54Au,0x1D550u, 0x1D552u,0x1D6A5u, 0x1D6A8u,0x1D6C0u, 0x1D6C2u,0x1D6DAu,
            0x1D6DCu,0x1D6FAu, 0x1D6FCu,0x1D714u, 0x1D716u,0x1D734u, 0x1D736u,0x1D74Eu, 0x1D750u,0x1D76Eu, 0x1D770u,0x1D788u, 0x1D78Au,0x1D7A8u, 0x1D7AAu,0x1D7C2u,
            0x1D7C4u,0x1D7CBu, 0x1DF00u,0x1DF1Eu, 0x1DF25u,0x1DF2Au, 0x1E030u,0x1E06Du, 0x1E100u,0x1E12Cu, 0x1E137u,0x1E13Du, 0x1E14Eu,0x1E14Eu, 0x1E290u,0x1E2ADu,
            0x1E2C0u,0x1E2EBu, 0x1E4D0u,0x1E4EBu, 0x1E5D0u,0x1E5EDu, 0x1E5F0u,0x1E5F0u, 0x1E7E0u,0x1E7E6u, 0x1E7E8u,0x1E7EBu, 0x1E7EDu,0x1E7EEu, 0x1E7F0u,0x1E7FEu,
            0x1E800u,0x1E8C4u, 0x1E900u,0x1E943u, 0x1E94Bu,0x1E94Bu, 0x1EE00u,0x1EE03u, 0x1EE05u,0x1EE1Fu, 0x1EE21u,0x1EE22u, 0x1EE24u,0x1EE24u, 0x1EE27u,0x1EE27u,
            0x1EE29u,0x1EE32u, 0x1EE34u,0x1EE37u, 0x1EE39u,0x1EE39u, 0x1EE3Bu,0x1EE3Bu, 0x1EE42u,0x1EE42u, 0x1EE47u,0x1EE47u, 0x1EE49u,0x1EE49u, 0x1EE4Bu,0x1EE4Bu,
            0x1EE4Du,0x1EE4Fu, 0x1EE51u,0x1EE52u, 0x1EE54u,0x1EE54u, 0x1EE57u,0x1EE57u, 0x1EE59u,0x1EE59u, 0x1EE5Bu,0x1EE5Bu, 0x1EE5Du,0x1EE5Du, 0x1EE5Fu,0x1EE5Fu,
            0x1EE61u,0x1EE62u, 0x1EE64u,0x1EE64u, 0x1EE67u,0x1EE6Au, 0x1EE6Cu,0x1EE72u, 0x1EE74u,0x1EE77u, 0x1EE79u,0x1EE7Cu, 0x1EE7Eu,0x1EE7Eu, 0x1EE80u,0x1EE89u,
            0x1EE8Bu,0x1EE9Bu, 0x1EEA1u,0x1EEA3u, 0x1EEA5u,0x1EEA9u, 0x1EEABu,0x1EEBBu, 0x20000u,0x2A6DFu, 0x2A700u,0x2B739u, 0x2B740u,0x2B81Du, 0x2B820u,0x2CEA1u,
            0x2CEB0u,0x2EBE0u, 0x2EBF0u,0x2EE5Du, 0x2F800u,0x2FA1Du, 0x30000u,0x3134Au, 0x31350u,0x323AFu,
        };
        return uc_in_ranges(cp, kUcRangesL, sizeof(kUcRangesL) / (2 * sizeof(uint32_t)));
    }

    static bool uc_is_M(uint32_t cp) noexcept {
        if (cp < 0x300u) return false;
        static constexpr uint32_t kUcRangesM[] = {
            0x300u,0x36Fu, 0x483u,0x489u, 0x591u,0x5BDu, 0x5BFu,0x5BFu, 0x5C1u,0x5C2u, 0x5C4u,0x5C5u, 0x5C7u,0x5C7u, 0x610u,0x61Au,
            0x64Bu,0x65Fu, 0x670u,0x670u, 0x6D6u,0x6DCu, 0x6DFu,0x6E4u, 0x6E7u,0x6E8u, 0x6EAu,0x6EDu, 0x711u,0x711u, 0x730u,0x74Au,
            0x7A6u,0x7B0u, 0x7EBu,0x7F3u, 0x7FDu,0x7FDu, 0x816u,0x819u, 0x81Bu,0x823u, 0x825u,0x827u, 0x829u,0x82Du, 0x859u,0x85Bu,
            0x897u,0x89Fu, 0x8CAu,0x8E1u, 0x8E3u,0x903u, 0x93Au,0x93Cu, 0x93Eu,0x94Fu, 0x951u,0x957u, 0x962u,0x963u, 0x981u,0x983u,
            0x9BCu,0x9BCu, 0x9BEu,0x9C4u, 0x9C7u,0x9C8u, 0x9CBu,0x9CDu, 0x9D7u,0x9D7u, 0x9E2u,0x9E3u, 0x9FEu,0x9FEu, 0xA01u,0xA03u,
            0xA3Cu,0xA3Cu, 0xA3Eu,0xA42u, 0xA47u,0xA48u, 0xA4Bu,0xA4Du, 0xA51u,0xA51u, 0xA70u,0xA71u, 0xA75u,0xA75u, 0xA81u,0xA83u,
            0xABCu,0xABCu, 0xABEu,0xAC5u, 0xAC7u,0xAC9u, 0xACBu,0xACDu, 0xAE2u,0xAE3u, 0xAFAu,0xAFFu, 0xB01u,0xB03u, 0xB3Cu,0xB3Cu,
            0xB3Eu,0xB44u, 0xB47u,0xB48u, 0xB4Bu,0xB4Du, 0xB55u,0xB57u, 0xB62u,0xB63u, 0xB82u,0xB82u, 0xBBEu,0xBC2u, 0xBC6u,0xBC8u,
            0xBCAu,0xBCDu, 0xBD7u,0xBD7u, 0xC00u,0xC04u, 0xC3Cu,0xC3Cu, 0xC3Eu,0xC44u, 0xC46u,0xC48u, 0xC4Au,0xC4Du, 0xC55u,0xC56u,
            0xC62u,0xC63u, 0xC81u,0xC83u, 0xCBCu,0xCBCu, 0xCBEu,0xCC4u, 0xCC6u,0xCC8u, 0xCCAu,0xCCDu, 0xCD5u,0xCD6u, 0xCE2u,0xCE3u,
            0xCF3u,0xCF3u, 0xD00u,0xD03u, 0xD3Bu,0xD3Cu, 0xD3Eu,0xD44u, 0xD46u,0xD48u, 0xD4Au,0xD4Du, 0xD57u,0xD57u, 0xD62u,0xD63u,
            0xD81u,0xD83u, 0xDCAu,0xDCAu, 0xDCFu,0xDD4u, 0xDD6u,0xDD6u, 0xDD8u,0xDDFu, 0xDF2u,0xDF3u, 0xE31u,0xE31u, 0xE34u,0xE3Au,
            0xE47u,0xE4Eu, 0xEB1u,0xEB1u, 0xEB4u,0xEBCu, 0xEC8u,0xECEu, 0xF18u,0xF19u, 0xF35u,0xF35u, 0xF37u,0xF37u, 0xF39u,0xF39u,
            0xF3Eu,0xF3Fu, 0xF71u,0xF84u, 0xF86u,0xF87u, 0xF8Du,0xF97u, 0xF99u,0xFBCu, 0xFC6u,0xFC6u, 0x102Bu,0x103Eu, 0x1056u,0x1059u,
            0x105Eu,0x1060u, 0x1062u,0x1064u, 0x1067u,0x106Du, 0x1071u,0x1074u, 0x1082u,0x108Du, 0x108Fu,0x108Fu, 0x109Au,0x109Du, 0x135Du,0x135Fu,
            0x1712u,0x1715u, 0x1732u,0x1734u, 0x1752u,0x1753u, 0x1772u,0x1773u, 0x17B4u,0x17D3u, 0x17DDu,0x17DDu, 0x180Bu,0x180Du, 0x180Fu,0x180Fu,
            0x1885u,0x1886u, 0x18A9u,0x18A9u, 0x1920u,0x192Bu, 0x1930u,0x193Bu, 0x1A17u,0x1A1Bu, 0x1A55u,0x1A5Eu, 0x1A60u,0x1A7Cu, 0x1A7Fu,0x1A7Fu,
            0x1AB0u,0x1ACEu, 0x1B00u,0x1B04u, 0x1B34u,0x1B44u, 0x1B6Bu,0x1B73u, 0x1B80u,0x1B82u, 0x1BA1u,0x1BADu, 0x1BE6u,0x1BF3u, 0x1C24u,0x1C37u,
            0x1CD0u,0x1CD2u, 0x1CD4u,0x1CE8u, 0x1CEDu,0x1CEDu, 0x1CF4u,0x1CF4u, 0x1CF7u,0x1CF9u, 0x1DC0u,0x1DFFu, 0x20D0u,0x20F0u, 0x2CEFu,0x2CF1u,
            0x2D7Fu,0x2D7Fu, 0x2DE0u,0x2DFFu, 0x302Au,0x302Fu, 0x3099u,0x309Au, 0xA66Fu,0xA672u, 0xA674u,0xA67Du, 0xA69Eu,0xA69Fu, 0xA6F0u,0xA6F1u,
            0xA802u,0xA802u, 0xA806u,0xA806u, 0xA80Bu,0xA80Bu, 0xA823u,0xA827u, 0xA82Cu,0xA82Cu, 0xA880u,0xA881u, 0xA8B4u,0xA8C5u, 0xA8E0u,0xA8F1u,
            0xA8FFu,0xA8FFu, 0xA926u,0xA92Du, 0xA947u,0xA953u, 0xA980u,0xA983u, 0xA9B3u,0xA9C0u, 0xA9E5u,0xA9E5u, 0xAA29u,0xAA36u, 0xAA43u,0xAA43u,
            0xAA4Cu,0xAA4Du, 0xAA7Bu,0xAA7Du, 0xAAB0u,0xAAB0u, 0xAAB2u,0xAAB4u, 0xAAB7u,0xAAB8u, 0xAABEu,0xAABFu, 0xAAC1u,0xAAC1u, 0xAAEBu,0xAAEFu,
            0xAAF5u,0xAAF6u, 0xABE3u,0xABEAu, 0xABECu,0xABEDu, 0xFB1Eu,0xFB1Eu, 0xFE00u,0xFE0Fu, 0xFE20u,0xFE2Fu, 0x101FDu,0x101FDu, 0x102E0u,0x102E0u,
            0x10376u,0x1037Au, 0x10A01u,0x10A03u, 0x10A05u,0x10A06u, 0x10A0Cu,0x10A0Fu, 0x10A38u,0x10A3Au, 0x10A3Fu,0x10A3Fu, 0x10AE5u,0x10AE6u, 0x10D24u,0x10D27u,
            0x10D69u,0x10D6Du, 0x10EABu,0x10EACu, 0x10EFCu,0x10EFFu, 0x10F46u,0x10F50u, 0x10F82u,0x10F85u, 0x11000u,0x11002u, 0x11038u,0x11046u, 0x11070u,0x11070u,
            0x11073u,0x11074u, 0x1107Fu,0x11082u, 0x110B0u,0x110BAu, 0x110C2u,0x110C2u, 0x11100u,0x11102u, 0x11127u,0x11134u, 0x11145u,0x11146u, 0x11173u,0x11173u,
            0x11180u,0x11182u, 0x111B3u,0x111C0u, 0x111C9u,0x111CCu, 0x111CEu,0x111CFu, 0x1122Cu,0x11237u, 0x1123Eu,0x1123Eu, 0x11241u,0x11241u, 0x112DFu,0x112EAu,
            0x11300u,0x11303u, 0x1133Bu,0x1133Cu, 0x1133Eu,0x11344u, 0x11347u,0x11348u, 0x1134Bu,0x1134Du, 0x11357u,0x11357u, 0x11362u,0x11363u, 0x11366u,0x1136Cu,
            0x11370u,0x11374u, 0x113B8u,0x113C0u, 0x113C2u,0x113C2u, 0x113C5u,0x113C5u, 0x113C7u,0x113CAu, 0x113CCu,0x113D0u, 0x113D2u,0x113D2u, 0x113E1u,0x113E2u,
            0x11435u,0x11446u, 0x1145Eu,0x1145Eu, 0x114B0u,0x114C3u, 0x115AFu,0x115B5u, 0x115B8u,0x115C0u, 0x115DCu,0x115DDu, 0x11630u,0x11640u, 0x116ABu,0x116B7u,
            0x1171Du,0x1172Bu, 0x1182Cu,0x1183Au, 0x11930u,0x11935u, 0x11937u,0x11938u, 0x1193Bu,0x1193Eu, 0x11940u,0x11940u, 0x11942u,0x11943u, 0x119D1u,0x119D7u,
            0x119DAu,0x119E0u, 0x119E4u,0x119E4u, 0x11A01u,0x11A0Au, 0x11A33u,0x11A39u, 0x11A3Bu,0x11A3Eu, 0x11A47u,0x11A47u, 0x11A51u,0x11A5Bu, 0x11A8Au,0x11A99u,
            0x11C2Fu,0x11C36u, 0x11C38u,0x11C3Fu, 0x11C92u,0x11CA7u, 0x11CA9u,0x11CB6u, 0x11D31u,0x11D36u, 0x11D3Au,0x11D3Au, 0x11D3Cu,0x11D3Du, 0x11D3Fu,0x11D45u,
            0x11D47u,0x11D47u, 0x11D8Au,0x11D8Eu, 0x11D90u,0x11D91u, 0x11D93u,0x11D97u, 0x11EF3u,0x11EF6u, 0x11F00u,0x11F01u, 0x11F03u,0x11F03u, 0x11F34u,0x11F3Au,
            0x11F3Eu,0x11F42u, 0x11F5Au,0x11F5Au, 0x13440u,0x13440u, 0x13447u,0x13455u, 0x1611Eu,0x1612Fu, 0x16AF0u,0x16AF4u, 0x16B30u,0x16B36u, 0x16F4Fu,0x16F4Fu,
            0x16F51u,0x16F87u, 0x16F8Fu,0x16F92u, 0x16FE4u,0x16FE4u, 0x16FF0u,0x16FF1u, 0x1BC9Du,0x1BC9Eu, 0x1CF00u,0x1CF2Du, 0x1CF30u,0x1CF46u, 0x1D165u,0x1D169u,
            0x1D16Du,0x1D172u, 0x1D17Bu,0x1D182u, 0x1D185u,0x1D18Bu, 0x1D1AAu,0x1D1ADu, 0x1D242u,0x1D244u, 0x1DA00u,0x1DA36u, 0x1DA3Bu,0x1DA6Cu, 0x1DA75u,0x1DA75u,
            0x1DA84u,0x1DA84u, 0x1DA9Bu,0x1DA9Fu, 0x1DAA1u,0x1DAAFu, 0x1E000u,0x1E006u, 0x1E008u,0x1E018u, 0x1E01Bu,0x1E021u, 0x1E023u,0x1E024u, 0x1E026u,0x1E02Au,
            0x1E08Fu,0x1E08Fu, 0x1E130u,0x1E136u, 0x1E2AEu,0x1E2AEu, 0x1E2ECu,0x1E2EFu, 0x1E4ECu,0x1E4EFu, 0x1E5EEu,0x1E5EFu, 0x1E8D0u,0x1E8D6u, 0x1E944u,0x1E94Au,
            0xE0100u,0xE01EFu,
        };
        return uc_in_ranges(cp, kUcRangesM, sizeof(kUcRangesM) / (2 * sizeof(uint32_t)));
    }

    static bool uc_is_N(uint32_t cp) noexcept {
        if (cp < 0x80u) return cp >= '0' && cp <= '9';
        static constexpr uint32_t kUcRangesN[] = {
            0x30u,0x39u, 0xB2u,0xB3u, 0xB9u,0xB9u, 0xBCu,0xBEu, 0x660u,0x669u, 0x6F0u,0x6F9u, 0x7C0u,0x7C9u, 0x966u,0x96Fu,
            0x9E6u,0x9EFu, 0x9F4u,0x9F9u, 0xA66u,0xA6Fu, 0xAE6u,0xAEFu, 0xB66u,0xB6Fu, 0xB72u,0xB77u, 0xBE6u,0xBF2u, 0xC66u,0xC6Fu,
            0xC78u,0xC7Eu, 0xCE6u,0xCEFu, 0xD58u,0xD5Eu, 0xD66u,0xD78u, 0xDE6u,0xDEFu, 0xE50u,0xE59u, 0xED0u,0xED9u, 0xF20u,0xF33u,
            0x1040u,0x1049u, 0x1090u,0x1099u, 0x1369u,0x137Cu, 0x16EEu,0x16F0u, 0x17E0u,0x17E9u, 0x17F0u,0x17F9u, 0x1810u,0x1819u, 0x1946u,0x194Fu,
            0x19D0u,0x19DAu, 0x1A80u,0x1A89u, 0x1A90u,0x1A99u, 0x1B50u,0x1B59u, 0x1BB0u,0x1BB9u, 0x1C40u,0x1C49u, 0x1C50u,0x1C59u, 0x2070u,0x2070u,
            0x2074u,0x2079u, 0x2080u,0x2089u, 0x2150u,0x2182u, 0x2185u,0x2189u, 0x2460u,0x249Bu, 0x24EAu,0x24FFu, 0x2776u,0x2793u, 0x2CFDu,0x2CFDu,
            0x3007u,0x3007u, 0x3021u,0x3029u, 0x3038u,0x303Au, 0x3192u,0x3195u, 0x3220u,0x3229u, 0x3248u,0x324Fu, 0x3251u,0x325Fu, 0x3280u,0x3289u,
            0x32B1u,0x32BFu, 0xA620u,0xA629u, 0xA6E6u,0xA6EFu, 0xA830u,0xA835u, 0xA8D0u,0xA8D9u, 0xA900u,0xA909u, 0xA9D0u,0xA9D9u, 0xA9F0u,0xA9F9u,
            0xAA50u,0xAA59u, 0xABF0u,0xABF9u, 0xFF10u,0xFF19u, 0x10107u,0x10133u, 0x10140u,0x10178u, 0x1018Au,0x1018Bu, 0x102E1u,0x102FBu, 0x10320u,0x10323u,
            0x10341u,0x10341u, 0x1034Au,0x1034Au, 0x103D1u,0x103D5u, 0x104A0u,0x104A9u, 0x10858u,0x1085Fu, 0x10879u,0x1087Fu, 0x108A7u,0x108AFu, 0x108FBu,0x108FFu,
            0x10916u,0x1091Bu, 0x109BCu,0x109BDu, 0x109C0u,0x109CFu, 0x109D2u,0x109FFu, 0x10A40u,0x10A48u, 0x10A7Du,0x10A7Eu, 0x10A9Du,0x10A9Fu, 0x10AEBu,0x10AEFu,
            0x10B58u,0x10B5Fu, 0x10B78u,0x10B7Fu, 0x10BA9u,0x10BAFu, 0x10CFAu,0x10CFFu, 0x10D30u,0x10D39u, 0x10D40u,0x10D49u, 0x10E60u,0x10E7Eu, 0x10F1Du,0x10F26u,
            0x10F51u,0x10F54u, 0x10FC5u,0x10FCBu, 0x11052u,0x1106Fu, 0x110F0u,0x110F9u, 0x11136u,0x1113Fu, 0x111D0u,0x111D9u, 0x111E1u,0x111F4u, 0x112F0u,0x112F9u,
            0x11450u,0x11459u, 0x114D0u,0x114D9u, 0x11650u,0x11659u, 0x116C0u,0x116C9u, 0x116D0u,0x116E3u, 0x11730u,0x1173Bu, 0x118E0u,0x118F2u, 0x11950u,0x11959u,
            0x11BF0u,0x11BF9u, 0x11C50u,0x11C6Cu, 0x11D50u,0x11D59u, 0x11DA0u,0x11DA9u, 0x11F50u,0x11F59u, 0x11FC0u,0x11FD4u, 0x12400u,0x1246Eu, 0x16130u,0x16139u,
            0x16A60u,0x16A69u, 0x16AC0u,0x16AC9u, 0x16B50u,0x16B59u, 0x16B5Bu,0x16B61u, 0x16D70u,0x16D79u, 0x16E80u,0x16E96u, 0x1CCF0u,0x1CCF9u, 0x1D2C0u,0x1D2D3u,
            0x1D2E0u,0x1D2F3u, 0x1D360u,0x1D378u, 0x1D7CEu,0x1D7FFu, 0x1E140u,0x1E149u, 0x1E2F0u,0x1E2F9u, 0x1E4F0u,0x1E4F9u, 0x1E5F1u,0x1E5FAu, 0x1E8C7u,0x1E8CFu,
            0x1E950u,0x1E959u, 0x1EC71u,0x1ECABu, 0x1ECADu,0x1ECAFu, 0x1ECB1u,0x1ECB4u, 0x1ED01u,0x1ED2Du, 0x1ED2Fu,0x1ED3Du, 0x1F100u,0x1F10Cu, 0x1FBF0u,0x1FBF9u,
        };
        return uc_in_ranges(cp, kUcRangesN, sizeof(kUcRangesN) / (2 * sizeof(uint32_t)));
    }

    static bool uc_is_ws(uint32_t cp) noexcept {
        if (cp < 0x80u) return cp == ' ' || (cp >= 0x09u && cp <= 0x0Du);
        return cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
               (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
               cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
    }

    static uint32_t decode_utf8_cp(const std::string& s, size_t& i) noexcept {
        unsigned char b0 = (unsigned char)s[i];
        if (b0 < 0x80u) { ++i; return b0; }
        size_t rem = s.size() - i;
        if ((b0 & 0xE0u) == 0xC0u && rem >= 2 && ((unsigned char)s[i + 1] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | ((uint32_t)(unsigned char)s[i + 1] & 0x3Fu);
            if (cp >= 0x80u) { i += 2; return cp; }
        } else if ((b0 & 0xF0u) == 0xE0u && rem >= 3 &&
                   ((unsigned char)s[i + 1] & 0xC0u) == 0x80u && ((unsigned char)s[i + 2] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | (((uint32_t)(unsigned char)s[i + 1] & 0x3Fu) << 6) |
                          ((uint32_t)(unsigned char)s[i + 2] & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { i += 3; return cp; }
        } else if ((b0 & 0xF8u) == 0xF0u && rem >= 4 &&
                   ((unsigned char)s[i + 1] & 0xC0u) == 0x80u && ((unsigned char)s[i + 2] & 0xC0u) == 0x80u &&
                   ((unsigned char)s[i + 3] & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) | (((uint32_t)(unsigned char)s[i + 1] & 0x3Fu) << 12) |
                          (((uint32_t)(unsigned char)s[i + 2] & 0x3Fu) << 6) | ((uint32_t)(unsigned char)s[i + 3] & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { i += 4; return cp; }
        }
        ++i;
        return 0xFFFDu;
    }

    // Exact LLAMA_VOCAB_PRE_TYPE_QWEN35 / qwen4 pre-tokenizer:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    void encode_plain_qwen4(const std::string& text, std::vector<int>& out) const {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(text.size());
        offs.reserve(text.size() + 1);
        for (size_t i = 0; i < text.size();) {
            offs.push_back(i);
            cps.push_back(decode_utf8_cp(text, i));
        }
        offs.push_back(text.size());

        auto is_LM  = [](uint32_t cp) { return uc_is_L(cp) || uc_is_M(cp); };
        auto is_sym = [](uint32_t cp) { return !uc_is_ws(cp) && !uc_is_L(cp) && !uc_is_M(cp) && !uc_is_N(cp); };
        auto eq_ci  = [](uint32_t cp, char lo, char hi) { return cp == (uint32_t)(unsigned char)lo || cp == (uint32_t)(unsigned char)hi; };

        const size_t M = cps.size();
        size_t k = 0;
        while (k < M) {
            size_t start = k;
            uint32_t cp = cps[k];

            // Branch 1: English contractions
            if (cp == '\'' && k + 1 < M) {
                uint32_t c1 = cps[k + 1];
                if (eq_ci(c1, 's', 'S') || eq_ci(c1, 't', 'T') || eq_ci(c1, 'm', 'M') || eq_ci(c1, 'd', 'D')) {
                    k += 2;
                    bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                    continue;
                }
                if (k + 2 < M) {
                    uint32_t c2 = cps[k + 2];
                    if ((eq_ci(c1, 'r', 'R') && eq_ci(c2, 'e', 'E')) ||
                        (eq_ci(c1, 'v', 'V') && eq_ci(c2, 'e', 'E')) ||
                        (eq_ci(c1, 'l', 'L') && eq_ci(c2, 'l', 'L'))) {
                        k += 3;
                        bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                        continue;
                    }
                }
            }

            // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_LM(cp)) {
                ++k;
                while (k < M && is_LM(cps[k])) ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }
            if (cp != '\r' && cp != '\n' && !uc_is_L(cp) && !uc_is_N(cp) && k + 1 < M && is_LM(cps[k + 1])) {
                k += 2;
                while (k < M && is_LM(cps[k])) ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 3: \p{N} (single Unicode number)
            if (uc_is_N(cp)) {
                ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (is_sym(cp) || (cp == ' ' && k + 1 < M && is_sym(cps[k + 1]))) {
                k = (cp == ' ') ? (k + 2) : (k + 1);
                while (k < M && is_sym(cps[k])) ++k;
                while (k < M && (cps[k] == '\r' || cps[k] == '\n')) ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 5: \s*[\r\n]+
            if (uc_is_ws(cp)) {
                size_t j = k;
                size_t last_nl = M;
                while (j < M && uc_is_ws(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl < M) {
                    k = last_nl + 1;
                    bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                    continue;
                }
                // Branch 6 & 7: \s+(?!\S) | \s+
                if (j < M && (j - start) > 1) k = j - 1;
                else k = j;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Fallback (unreachable given branches 2-5 partition all Unicode codepoints)
            ++k;
            bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
        }
    }

    bool is_gpt4o_family() const {
        if (use_gpt4o_pretok) return true;
        if (use_metaspace || use_qwen4_pretok || use_tekken_pretok) return false;
        // Muse-Glimmer-1.5 (inkling2 / llama4 Harmony/Atem): o200k-based GPT-4o pre-tokenizer
        if (vocab.find("<|start|>") != vocab.end() &&
            vocab.find("<|message|>") != vocab.end() &&
            vocab.find("<|eot|>") != vocab.end()) {
            return true;
        }
        // Llama-4 header tokens also use GPT-4o pre-tokenizer
        if (vocab.find("<|header_start|>") != vocab.end() &&
            vocab.find("<|header_end|>") != vocab.end()) {
            return true;
        }
        return false;
    }

    bool is_tekken_family() const {
        if (use_tekken_pretok) return true;
        if (use_metaspace || use_qwen4_pretok || use_gpt4o_pretok) return false;
        // Tekken / Pixtral / Ministral / Nemotron-Cascade-3 (1000-slot Tekken special token header)
        if (vocab.find("[INST]") != vocab.end() &&
            vocab.find("[/INST]") != vocab.end() &&
            (vocab.find("<SPECIAL_18>") != vocab.end() || vocab.find("<SPECIAL_100>") != vocab.end())) {
            return true;
        }
        return false;
    }

    // Exact shared Unicode pre-tokenizer matching llama.cpp's:
    // - LLAMA_VOCAB_PRE_TYPE_GPT4O  (allow_contractions=true,  max_digits=3)
    // - LLAMA_VOCAB_PRE_TYPE_TEKKEN (allow_contractions=false, max_digits=1)
    void encode_plain_unicode_o200k(const std::string& text, std::vector<int>& out,
                                    bool allow_contractions, size_t max_digits) const {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(text.size());
        offs.reserve(text.size() + 1);
        for (size_t i = 0; i < text.size();) {
            offs.push_back(i);
            cps.push_back(decode_utf8_cp(text, i));
        }
        offs.push_back(text.size());

        auto is_LM  = [](uint32_t cp) { return uc_is_L(cp) || uc_is_M(cp); };
        auto is_U   = [&](uint32_t cp) { return is_LM(cp) && !(cp >= 'a' && cp <= 'z'); };
        auto is_L   = [&](uint32_t cp) { return is_LM(cp) && !(cp >= 'A' && cp <= 'Z'); };
        auto is_pfx = [](uint32_t cp) { return cp != '\r' && cp != '\n' && !uc_is_L(cp) && !uc_is_N(cp); };
        auto is_sym = [](uint32_t cp) { return !uc_is_ws(cp) && !uc_is_L(cp) && !uc_is_N(cp); };
        auto eq_ci  = [](uint32_t cp, char lo, char hi) { return cp == (uint32_t)(unsigned char)lo || cp == (uint32_t)(unsigned char)hi; };

        const size_t M = cps.size();
        auto match_contraction = [&](size_t pos) -> size_t {
            if (!allow_contractions) return pos;
            if (pos + 1 < M && cps[pos] == '\'') {
                uint32_t c1 = cps[pos + 1];
                if (eq_ci(c1, 's', 'S') || eq_ci(c1, 't', 'T') || eq_ci(c1, 'm', 'M') || eq_ci(c1, 'd', 'D')) {
                    return pos + 2;
                }
                if (pos + 2 < M) {
                    uint32_t c2 = cps[pos + 2];
                    if ((eq_ci(c1, 'r', 'R') && eq_ci(c2, 'e', 'E')) ||
                        (eq_ci(c1, 'v', 'V') && eq_ci(c2, 'e', 'E')) ||
                        (eq_ci(c1, 'l', 'L') && eq_ci(c2, 'l', 'L'))) {
                        return pos + 3;
                    }
                }
            }
            return pos;
        };

        auto try_branch1 = [&](size_t p) -> size_t {
            size_t q = p;
            while (q < M && is_U(cps[q])) ++q;
            if (q < M && is_L(cps[q])) {
                size_t r = q + 1;
                while (r < M && is_L(cps[r])) ++r;
                return match_contraction(r);
            }
            size_t r = q;
            while (r > p && !is_L(cps[r - 1])) --r;
            if (r > p) return match_contraction(r);
            return 0;
        };

        auto try_branch2 = [&](size_t p) -> size_t {
            if (p >= M || !is_U(cps[p])) return 0;
            size_t q = p + 1;
            while (q < M && is_U(cps[q])) ++q;
            size_t r = q;
            while (r < M && is_L(cps[r])) ++r;
            return match_contraction(r);
        };

        size_t k = 0;
        while (k < M) {
            size_t start = k;
            uint32_t cp = cps[k];

            // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
            if (is_pfx(cp) && k + 1 < M) {
                if (size_t e = try_branch1(k + 1); e > 0) {
                    k = e;
                    bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                    continue;
                }
            }
            if (size_t e = try_branch1(k); e > 0) {
                k = e;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
            if (is_pfx(cp) && k + 1 < M) {
                if (size_t e = try_branch2(k + 1); e > 0) {
                    k = e;
                    bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                    continue;
                }
            }
            if (size_t e = try_branch2(k); e > 0) {
                k = e;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 3: \p{N}{1,max_digits} (1 for Tekken, 1..3 for GPT-4o)
            if (uc_is_N(cp)) {
                ++k;
                while (k < M && (k - start) < max_digits && uc_is_N(cps[k])) ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (is_sym(cp) || (cp == ' ' && k + 1 < M && is_sym(cps[k + 1]))) {
                k = (cp == ' ') ? (k + 2) : (k + 1);
                while (k < M && is_sym(cps[k])) ++k;
                while (k < M && (cps[k] == '\r' || cps[k] == '\n' || cps[k] == '/')) ++k;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            // Branch 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (uc_is_ws(cp)) {
                size_t j = k;
                size_t last_nl = M;
                while (j < M && uc_is_ws(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl < M) {
                    k = last_nl + 1;
                    bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                    continue;
                }
                if (j < M && (j - start) > 1) k = j - 1;
                else k = j;
                bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
                continue;
            }

            ++k;
            bpe_encode_chunk(text.substr(offs[start], offs[k] - offs[start]), out);
        }
    }

    // Exact LLAMA_VOCAB_PRE_TYPE_GPT4O pre-tokenizer (Muse-Glimmer-1.5 / inkling2 / llama4 / gpt-4o)
    void encode_plain_gpt4o(const std::string& text, std::vector<int>& out) const {
        encode_plain_unicode_o200k(text, out, true, 3);
    }

    void encode_plain(const std::string& text, std::vector<int>& out) const {
        if (use_metaspace) { encode_plain_metaspace(text, out); return; }
        if (use_qwen4_pretok) { encode_plain_qwen4(text, out); return; }
        if (is_gpt4o_family()) { encode_plain_gpt4o(text, out); return; }
        if (is_tekken_family()) { encode_plain_tekken(text, out); return; }
        size_t i = 0, n = text.size();
        while (i < n) {
            size_t start = i;
            unsigned char c = (unsigned char)text[i];

            // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if (c == '\'' && i + 1 < n) {
                char c1 = (char)std::tolower((unsigned char)text[i + 1]);
                char c2 = (i + 2 < n) ? (char)std::tolower((unsigned char)text[i + 2]) : 0;
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2; bpe_encode_chunk(text.substr(start, i - start), out); continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3; bpe_encode_chunk(text.substr(start, i - start), out); continue;
                }
            }

            // 2. Single digit (Qwen splits digits individually)
            if (std::isdigit(c)) {
                ++i;
                bpe_encode_chunk(text.substr(start, 1), out);
                continue;
            }

            // 3. Newline runs (with any immediately preceding spaces already consumed in branch 5)
            if (c == '\n' || c == '\r') {
                while (i < n && (text[i] == '\n' || text[i] == '\r')) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 4. Optional single leading non-letter/non-digit/non-newline (space or symbol) + letter run
            if (is_letter(c)) {
                while (i < n && is_letter((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }
            if (!is_ws(c) && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                // Keep symbol+word together only if it isn't part of a multi-symbol operator
                ++i;
                while (i < n && is_letter((unsigned char)text[i])) ++i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 5. Space(s): attach single space to following word OR punctuation run, keep indent runs grouped!
            if (c == ' ' || c == '\t') {
                if (c == ' ' && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                    i += 2;
                    while (i < n && is_letter((unsigned char)text[i])) ++i;
                    bpe_encode_chunk(text.substr(start, i - start), out);
                    continue;
                }
                if (c == ' ' && i + 1 < n && !is_ws((unsigned char)text[i + 1]) && !std::isdigit((unsigned char)text[i + 1])) {
                    i += 2;
                    while (i < n && !is_ws((unsigned char)text[i]) && !is_letter((unsigned char)text[i]) && !std::isdigit((unsigned char)text[i])) ++i;
                    while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
                    bpe_encode_chunk(text.substr(start, i - start), out);
                    continue;
                }
                while (i < n && (text[i] == ' ' || text[i] == '\t')) ++i;
                // Keep last space attached to next word/punct if multiple spaces
                if (i - start > 1 && i < n && text[i] != '\n' && text[i] != '\r') --i;
                bpe_encode_chunk(text.substr(start, i - start), out);
                continue;
            }

            // 6. Punctuation / symbol run + trailing newlines (groups ===, ->, ```, (), etc. cleanly!)
            while (i < n && !is_ws((unsigned char)text[i]) && !is_letter((unsigned char)text[i]) && !std::isdigit((unsigned char)text[i])) ++i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            bpe_encode_chunk(text.substr(start, i - start), out);
        }
    }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> out;
        const size_t n = text.size();
        if (n == 0) return out;
        if (added_tokens.empty()) {
            encode_plain(text, out);
            return out;
        }
        // Thread-safe first-byte index so 1000-slot Tekken/Nemotron special headers scan in O(1) per byte
        uint8_t first_has[256]{};
        std::vector<size_t> by_first[256];
        for (size_t idx = 0; idx < added_tokens.size(); ++idx) {
            const auto& tok_s = added_tokens[idx].first;
            if (!tok_s.empty()) {
                unsigned char b0 = (unsigned char)tok_s[0];
                first_has[b0] = 1;
                by_first[b0].push_back(idx);
            }
        }
        size_t pos = 0;
        std::string plain;
        while (pos < n) {
            unsigned char c0 = (unsigned char)text[pos];
            int matched_id = -1;
            size_t matched_len = 0;
            if (first_has[c0]) {
                const size_t rem = n - pos;
                const char c1 = (pos + 1 < n) ? text[pos + 1] : '\0';
                for (size_t idx : by_first[c0]) {
                    const auto& at = added_tokens[idx];
                    if (at.first.size() <= rem &&
                        (at.first.size() < 2 || at.first[1] == c1) &&
                        text.compare(pos, at.first.size(), at.first) == 0) {
                        matched_id = at.second;
                        matched_len = at.first.size();
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                if (!plain.empty()) { encode_plain(plain, out); plain.clear(); }
                out.push_back(matched_id);
                pos += matched_len;
            } else {
                plain.push_back(text[pos++]);
            }
        }
        if (!plain.empty()) encode_plain(plain, out);
        return out;
    }

    std::string decode_token(int id) const {
        if (id < 0 || (size_t)id >= id_to_tok.size()) return "";
        const std::string& tok = id_to_tok[id];
        for (const auto& at : added_tokens) if (at.second == id) return tok;
        if (use_metaspace) {
            if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
                char b = (char)std::strtoul(tok.c_str() + 3, nullptr, 16);
                return std::string(1, b);
            }
            std::string out;
            out.reserve(tok.size());
            for (size_t i = 0; i < tok.size();) {
                if (i + 3 <= tok.size() && (unsigned char)tok[i] == 0xE2 &&
                    (unsigned char)tok[i + 1] == 0x96 && (unsigned char)tok[i + 2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(tok[i++]);
                }
            }
            return out;
        }
        std::string bytes;
        size_t i = 0;
        while (i < tok.size()) {
            unsigned char c = (unsigned char)tok[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > tok.size()) len = 1;
            std::string ch = tok.substr(i, len);
            auto it = u8_to_byte.find(ch);
            if (it != u8_to_byte.end()) bytes.push_back((char)it->second);
            else bytes += ch;
            i += len;
        }
        return bytes;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids) s += decode_token(id);
        return s;
    }
};

} // namespace orochi
