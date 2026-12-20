#pragma once
// chat_format.hpp — JSON parsing/escaping, multi-family chat templates, and token registration helpers
#include "../bpe_tokenizer.hpp"
#include "../model_config.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

static std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o.push_back((char)c);
    }
    return o;
}

static bool is_eos(const ModelConfig& C, int tok) {
    for (int e : C.eos_token_ids) if (e == tok) return true;
    return false;
}

static inline void cf_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
}

static bool cf_skip_json_value(const std::string& s, size_t& p, int depth = 0) {
    if (depth > 32) return false;
    cf_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') {
        std::string tmp;
        return BpeTokenizer::parse_json_str(s, p, tmp);
    }
    if (c == '{') {
        ++p;
        cf_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (p < s.size()) {
            cf_skip_ws(s, p);
            std::string k;
            if (!BpeTokenizer::parse_json_str(s, p, k)) return false;
            cf_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!cf_skip_json_value(s, p, depth + 1)) return false;
            cf_skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++p;
        cf_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (p < s.size()) {
            if (!cf_skip_json_value(s, p, depth + 1)) return false;
            cf_skip_ws(s, p);
            if (p < s.size() && s[p] == ',') { ++p; continue; }
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    // Number
    size_t st = p;
    if (c == '-') ++p;
    while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
    if (p < s.size() && s[p] == '.') { ++p; while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p; }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        while (p < s.size() && std::isdigit((unsigned char)s[p])) ++p;
    }
    return p > st;
}

static bool cf_find_top_level_key(const std::string& body, const char* target_key, size_t& out_val_pos) {
    size_t p = 0;
    cf_skip_ws(body, p);
    if (p >= body.size() || body[p] != '{') return false;
    ++p;
    while (p < body.size()) {
        cf_skip_ws(body, p);
        if (p < body.size() && body[p] == '}') return false;
        std::string key;
        if (!BpeTokenizer::parse_json_str(body, p, key)) return false;
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] != ':') return false;
        ++p;
        cf_skip_ws(body, p);
        if (key == target_key) { out_val_pos = p; return true; }
        if (!cf_skip_json_value(body, p, 1)) return false;
        cf_skip_ws(body, p);
        if (p < body.size() && body[p] == ',') { ++p; continue; }
        break;
    }
    return false;
}

static bool parse_json_string_field(const std::string& body, const char* key, std::string& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp >= body.size() || body[vp] != '"') return false;
    return BpeTokenizer::parse_json_str(body, vp, out);
}

static bool parse_json_double_field(const std::string& body, const char* key, double& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp >= body.size() || body[vp] == 'n' || body[vp] == '"') return false;
    char* ep = nullptr;
    double v = std::strtod(body.c_str() + vp, &ep);
    if (ep == body.c_str() + vp) return false;
    out = v;
    return true;
}

static bool parse_json_int_field(const std::string& body, const char* key, int& out) {
    double v = 0.0;
    if (!parse_json_double_field(body, key, v)) return false;
    out = (int)v;
    return true;
}

static bool parse_json_bool_field(const std::string& body, const char* key, bool& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (body.compare(vp, 4, "true") == 0)  { out = true;  return true; }
    if (body.compare(vp, 5, "false") == 0) { out = false; return true; }
    return false;
}

static void parse_reasoning_params(const std::string& body, bool& out_think, int& out_rs) {
    bool has_think = false;
    bool think_val = false;
    if (parse_json_bool_field(body, "think", think_val)) {
        has_think = true;
    } else if (parse_json_bool_field(body, "enable_thinking", think_val)) {
        has_think = true;
    }

    int rs = -1;
    std::string rs_str;
    if (parse_json_string_field(body, "reasoning_strength", rs_str)) {
        std::string lo;
        lo.reserve(rs_str.size());
        for (unsigned char c : rs_str) lo.push_back((char)std::tolower(c));
        if (lo == "off" || lo == "none" || lo == "0") rs = 0;
        else if (lo == "low" || lo == "2") rs = 2;
        else if (lo == "med" || lo == "medium" || lo == "5") rs = 5;
        else if (lo == "high" || lo == "8") rs = 8;
        else if (lo == "xhigh" || lo == "max" || lo == "10") rs = 10;
        else {
            char* ep = nullptr;
            long v = std::strtol(lo.c_str(), &ep, 10);
            if (ep != lo.c_str()) rs = std::max(0, std::min(10, (int)v));
        }
    } else {
        int rs_num = -1;
        if (parse_json_int_field(body, "reasoning_strength", rs_num)) {
            rs = std::max(0, std::min(10, rs_num));
        }
    }

    out_rs = rs;
    if (rs == 0) {
        out_think = false;
    } else if (rs > 0) {
        out_think = has_think ? think_val : true;
    } else {
        out_think = has_think ? think_val : false;
    }
}

static std::vector<std::pair<std::string, std::string>> parse_messages(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> msgs;
    size_t vp = 0;
    if (!cf_find_top_level_key(body, "messages", vp) || vp >= body.size() || body[vp] != '[') {
        return msgs;
    }
    size_t p = vp + 1;
    while (p < body.size()) {
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] != '{') break;
        ++p;
        std::string role, content;
        bool has_role = false, has_content = false;
        while (p < body.size()) {
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == '}') { ++p; break; }
            std::string key;
            if (!BpeTokenizer::parse_json_str(body, p, key)) return msgs;
            cf_skip_ws(body, p);
            if (p >= body.size() || body[p] != ':') return msgs;
            ++p;
            cf_skip_ws(body, p);
            if (key == "role" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, role)) return msgs;
                has_role = true;
            } else if (key == "content" && p < body.size() && body[p] == '"') {
                if (!BpeTokenizer::parse_json_str(body, p, content)) return msgs;
                has_content = true;
            } else if (key == "content" && p < body.size() && body[p] == '[') {
                // Handle OpenAI multimodal content array by concatenating text parts
                ++p;
                std::string joined;
                while (p < body.size()) {
                    cf_skip_ws(body, p);
                    if (p < body.size() && body[p] == ']') { ++p; break; }
                    if (body[p] == ',') { ++p; continue; }
                    if (body[p] == '{') {
                        ++p;
                        std::string part_type, part_text;
                        while (p < body.size()) {
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == '}') { ++p; break; }
                            std::string pk;
                            if (!BpeTokenizer::parse_json_str(body, p, pk)) return msgs;
                            cf_skip_ws(body, p);
                            if (p >= body.size() || body[p] != ':') return msgs;
                            ++p;
                            cf_skip_ws(body, p);
                            if (pk == "type" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_type)) return msgs;
                            } else if (pk == "text" && p < body.size() && body[p] == '"') {
                                if (!BpeTokenizer::parse_json_str(body, p, part_text)) return msgs;
                            } else {
                                if (!cf_skip_json_value(body, p, 2)) return msgs;
                            }
                            cf_skip_ws(body, p);
                            if (p < body.size() && body[p] == ',') ++p;
                        }
                        if (part_type == "text" && !part_text.empty()) {
                            if (!joined.empty()) joined.push_back('\n');
                            joined += part_text;
                        }
                    } else {
                        if (!cf_skip_json_value(body, p, 2)) return msgs;
                    }
                }
                content = std::move(joined);
                has_content = true;
            } else {
                if (!cf_skip_json_value(body, p, 1)) return msgs;
            }
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == ',') ++p;
        }
        if (has_role && has_content) {
            msgs.push_back({std::move(role), std::move(content)});
        }
    }
    return msgs;
}

static bool is_muse_template(const BpeTokenizer& tok) {
    return tok.token_to_id("<|start|>") >= 0 && tok.token_to_id("<|message|>") >= 0 && tok.token_to_id("<|eot|>") >= 0;
}

static std::string format_chat_msgs(const BpeTokenizer& tok, const ModelConfig& C,
                                    const std::vector<std::pair<std::string, std::string>>& msgs,
                                    bool enable_think = false, int reasoning_strength = -1) {
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s;
        for (const auto& m : msgs) {
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) {
            s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s = "[gMASK]<sop>";
        for (const auto& m : msgs) {
            s += "<|" + m.first + "|>\n" + m.second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<bos>";
        for (const auto& m : msgs) {
            std::string role = (m.first == "assistant") ? "model" : m.first;
            s += "<|turn>" + role + "\n" + m.second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("<s>") >= 0) ? "<s>" : "";
        std::string sys_txt;
        for (const auto& m : msgs) {
            if (m.first == "system") { sys_txt = m.second; continue; }
            if (m.first == "user") {
                s += "[INST] ";
                if (!sys_txt.empty()) { s += sys_txt + "\n\n"; sys_txt.clear(); }
                s += m.second + " [/INST]";
            } else if (m.first == "assistant") {
                s += m.second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
            }
        }
        return s;
    }
    if (is_muse_template(tok)) {
        std::string s = (tok.token_to_id("<|begin_of_text|>") >= 0) ? "<|begin_of_text|>" : "";
        std::string sys_extra;
        size_t start_m = 0;
        if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
            sys_extra = msgs[0].second;
            start_m = 1;
        }
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.";
        if (!sys_extra.empty()) sys_body += "\n\n" + sys_extra;
        std::string sys_low = sys_extra;
        for (char& ch : sys_low) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
        if (sys_low.find("reasoning strength:") == std::string::npos) {
            int rs = (reasoning_strength >= 0 && reasoning_strength <= 10) ? reasoning_strength : 8;
            sys_body += "\n\nReasoning strength: " + std::to_string(rs) + ".";
        }
        if (sys_low.find("# valid recipients:") == std::string::npos) {
            sys_body += "\n\nUse the appropriate recipient for each message:\n\n"
                        "- \"self\": private reasoning and tool planning.\n"
                        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
                        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                        "# Valid recipients: \"self\", \"commentary\", \"user\".";
        }
        s += "<|start|>system<|message|>" + sys_body + "<|eot|>";
        for (size_t i = start_m; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            if (m.first == "assistant") {
                s += "<|start|>assistant to=user<|message|>" + m.second + "<|eot|>";
            } else {
                s += "<|start|>" + m.first + "<|message|>" + m.second + "<|eot|>";
            }
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        s += eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>";
        return s;
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|begin_of_text|>";
        for (const auto& m : msgs) {
            s += "<|start_header_id|>" + m.first + "<|end_header_id|>\n\n" + m.second + "<|eot_id|>";
        }
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return s;
    }
    std::string s;
    for (const auto& m : msgs) s += m.first + ": " + m.second + "\n";
    return s + "assistant:";
}

static std::string format_chat_suffix(const BpeTokenizer& tok, const ModelConfig& C,
                                      const std::vector<std::pair<std::string, std::string>>& msgs,
                                      size_t start_idx, bool enable_think = false, int reasoning_strength = -1) {
    if (tok.token_to_id("<|im_start|>") >= 0) {
        bool is_q3_think = (C.supports_thinking && tok.token_to_id("<think>") >= 0);
        std::string s = "<|im_end|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            s += "<|im_start|>" + m.first + "\n";
            if (is_q3_think && m.first == "assistant" && m.second.find("<think>") == std::string::npos && m.second.find("</think>") == std::string::npos) {
                s += "<think>\n\n</think>\n\n";
            }
            s += m.second + "<|im_end|>\n";
        }
        s += "<|im_start|>assistant\n";
        if (is_q3_think) s += enable_think ? "<think>\n" : "<think>\n\n</think>\n\n";
        return s;
    }
    if (tok.token_to_id("[gMASK]") >= 0 && tok.token_to_id("<|user|>") >= 0) {
        std::string s;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            s += "<|" + msgs[i].first + "|>\n" + msgs[i].second;
        }
        s += "<|assistant|>\n";
        if (C.supports_thinking && !enable_think && tok.token_to_id("<think>") >= 0) {
            s += "<think></think>";
        }
        return s;
    }
    if (tok.token_to_id("<|turn>") >= 0) {
        std::string s = "<turn|>\n";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            std::string role = (msgs[i].first == "assistant") ? "model" : msgs[i].first;
            s += "<|turn>" + role + "\n" + msgs[i].second + "<turn|>\n";
        }
        s += "<|turn>model\n";
        s += enable_think ? "<|channel>thought\n" : "<|channel>thought\n<channel|>";
        return s;
    }
    if (tok.token_to_id("[INST]") >= 0) {
        std::string s = (tok.token_to_id("</s>") >= 0) ? "</s>" : "";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "user") s += "[INST] " + msgs[i].second + " [/INST]";
            else if (msgs[i].first == "assistant") s += msgs[i].second + ((tok.token_to_id("</s>") >= 0) ? "</s>" : "");
        }
        return s;
    }
    if (is_muse_template(tok)) {
        std::string s = "<|eot|>";
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i].first == "assistant")
                s += "<|start|>assistant to=user<|message|>" + msgs[i].second + "<|eot|>";
            else
                s += "<|start|>" + msgs[i].first + "<|message|>" + msgs[i].second + "<|eot|>";
        }
        bool eff_think = (reasoning_strength == 0) ? false : enable_think;
        return s + (eff_think ? "<|start|>assistant to=self<|message|>" : "<|start|>assistant to=user<|message|>");
    }
    if (tok.token_to_id("<|start_header_id|>") >= 0) {
        std::string s = "<|eot_id|>";
        for (size_t i = start_idx; i < msgs.size(); ++i)
            s += "<|start_header_id|>" + msgs[i].first + "<|end_header_id|>\n\n" + msgs[i].second + "<|eot_id|>";
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    std::string s = "\n";
    for (size_t i = start_idx; i < msgs.size(); ++i) s += msgs[i].first + ": " + msgs[i].second + "\n";
    return s + "assistant:";
}

static std::string trim_ws(const std::string& x) {
    size_t a = 0, b = x.size();
    while (a < b && (x[a] == ' ' || x[a] == '\n' || x[a] == '\r' || x[a] == '\t')) ++a;
    while (b > a && (x[b-1] == ' ' || x[b-1] == '\n' || x[b-1] == '\r' || x[b-1] == '\t')) --b;
    return x.substr(a, b - a);
}

static std::string strip_think_block(const std::string& x) {
    std::string cur = x;
    // Muse-Glimmer user transition or Pliny/LoRA bare assistant transition (take whichever occurs last)
    size_t best_end = std::string::npos;
    for (const char* marker : {"<|start|>assistant to=user<|message|>", "<|start|>assistant<|message|>"}) {
        size_t p = cur.rfind(marker);
        if (p != std::string::npos) {
            size_t endp = p + std::strlen(marker);
            if (best_end == std::string::npos || endp > best_end) best_end = endp;
        }
    }
    if (best_end != std::string::npos) cur = cur.substr(best_end);
    size_t p_q = cur.rfind("</think>");
    if (p_q != std::string::npos) return trim_ws(cur.substr(p_q + 8));
    size_t p_g = cur.rfind("<channel|>");
    if (p_g != std::string::npos) return trim_ws(cur.substr(p_g + 10));
    return trim_ws(cur);
}

static std::string format_chat(const BpeTokenizer& tok, const ModelConfig& C, const std::string& user_msg) {
    return format_chat_msgs(tok, C, {{"user", user_msg}}, false);
}

static void register_eos_tokens(const BpeTokenizer& tok, ModelConfig& cfg) {
    for (const char* eos_tok : {"<turn|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|eot|>", "<|end_of_text|>"}) {
        if (int eid = tok.token_to_id(eos_tok); eid >= 0) {
            if (!is_eos(cfg, eid)) cfg.eos_token_ids.push_back(eid);
        }
    }
}

template <typename EngineT>
static void pin_core_tokens(const BpeTokenizer& tok, EngineT& eng) {
    eng.lm_pinned_ids.clear();
    std::vector<uint8_t> seen((size_t)std::max(1, eng.model.cfg.vocab_size), 0);
    auto add_pin = [&](int id) {
        if (id >= 0 && id < eng.model.cfg.vocab_size && !seen[id]) { seen[id] = 1; eng.lm_pinned_ids.push_back(id); }
    };
    auto pin_str = [&](const std::string& s) {
        auto ids = tok.encode(s);
        for (int id : ids) add_pin(id);
        add_pin(tok.token_to_id(s));
    };
    for (int c = 32; c < 127; ++c) {
        std::string s(1, (char)c);
        pin_str(s);
        if (c != 32) pin_str(std::string(" ") + s);
    }
    for (const char* ws : {"\n", "\n\n", "\t", "\r\n", "  ", "    ", "        ", "()", "{}", "[]", "=>", "==", "===", "!==", "&&", "||", "->"}) {
        pin_str(ws);
    }
    // Always pin chat/reasoning control tokens so Stage-1 sparse LM head NEVER misses turn/thought transitions!
    for (const char* ctl : {"<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>", "</think>", "<think>", "<channel|>", "<|channel>"}) {
        add_pin(tok.token_to_id(ctl));
    }
}

} // namespace orochi
