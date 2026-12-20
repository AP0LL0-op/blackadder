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

static bool parse_json_raw_field(const std::string& body, const char* key, std::string& out) {
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    size_t endp = vp;
    if (!cf_skip_json_value(body, endp, 0)) return false;
    out = body.substr(vp, endp - vp);
    return true;
}

static bool parse_json_string_array_field(const std::string& body, const char* key,
                                          std::vector<std::string>& out, size_t max_items = 16) {
    out.clear();
    size_t vp = 0;
    if (!cf_find_top_level_key(body, key, vp)) return false;
    if (vp < body.size() && body[vp] == '"') {
        std::string s;
        if (!BpeTokenizer::parse_json_str(body, vp, s)) return false;
        if (!s.empty()) out.push_back(std::move(s));
        return true;
    }
    if (vp >= body.size() || body[vp] != '[') return false;
    size_t p = vp + 1;
    while (p < body.size() && out.size() < max_items) {
        cf_skip_ws(body, p);
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] == ',') { ++p; continue; }
        if (body[p] == '"') {
            std::string s;
            if (!BpeTokenizer::parse_json_str(body, p, s)) break;
            if (!s.empty()) out.push_back(std::move(s));
        } else {
            if (!cf_skip_json_value(body, p, 1)) break;
        }
    }
    return true;
}

static bool constant_time_eq(const std::string& a, const std::string& b) {
    size_t max_len = std::max(a.size(), b.size());
    unsigned char diff = (a.size() == b.size()) ? 0 : 1;
    for (size_t i = 0; i < max_len; ++i) {
        unsigned char ca = (i < a.size()) ? (unsigned char)a[i] : 0;
        unsigned char cb = (i < b.size()) ? (unsigned char)b[i] : 0;
        diff |= (unsigned char)(ca ^ cb);
    }
    return diff == 0;
}

// Tool-call protocol: the model emits one JSON object per call,
// {"tool": "<name>", "args": {...}}. parse_tool_calls() below turns that
// into OpenAI tool_calls in the response. The instruction text here and
// the parser must stay in sync.
static void inject_tools_system_prompt(std::vector<std::pair<std::string, std::string>>& msgs,
                                       const std::string& tools_raw,
                                       const std::string& tool_choice_raw) {
    if (tools_raw.empty() || tools_raw == "null" || tools_raw == "[]") return;
    if (tool_choice_raw == "\"none\"") return;
    std::string note = "Available tools (JSON schemas):\n" + tools_raw;
    note += "\n\nTo call a tool, output EXACTLY one JSON object and nothing else:\n"
            "{\"tool\": \"<tool-name>\", \"args\": {<arguments as JSON>}}\n"
            "Do not wrap it in markdown fences. Do not add explanation before or after it. "
            "If you do not need a tool, answer normally in plain text.";
    if (!tool_choice_raw.empty() && tool_choice_raw != "null" && tool_choice_raw != "\"auto\"") {
        note += "\nTool choice preference: " + tool_choice_raw;
        if (tool_choice_raw == "\"required\"")
            note += "\nYou MUST call one of the tools in this response.";
    }
    if (!msgs.empty() && (msgs[0].first == "system" || msgs[0].first == "developer")) {
        msgs[0].second += "\n\n" + note;
    } else {
        msgs.insert(msgs.begin(), {"system", note});
    }
}


// Extract one tool call from a JSON object text. Returns true and fills
// name/args_str (arguments as a JSON text) if the object is a tool call:
// {"tool": "<name>", "args": {...}} or {"name": ..., "arguments": ...}.
static bool extract_tool_call(const std::string& obj, std::string& name, std::string& args_str) {
    std::string name_raw, args_raw;
    bool has = parse_json_raw_field(obj, "tool", name_raw) && name_raw.size() >= 2 && name_raw.front() == '"';
    if (!has) {
        has = parse_json_raw_field(obj, "name", name_raw) && name_raw.size() >= 2 && name_raw.front() == '"' &&
              (parse_json_raw_field(obj, "arguments", args_raw) || parse_json_raw_field(obj, "args", args_raw));
    }
    if (!has) return false;
    size_t np = 0;
    if (!BpeTokenizer::parse_json_str(name_raw, np, name) || name.empty()) return false;
    if (args_raw.empty()) {
        if (!parse_json_raw_field(obj, "args", args_raw) &&
            !parse_json_raw_field(obj, "arguments", args_raw) &&
            !parse_json_raw_field(obj, "parameters", args_raw) &&
            !parse_json_raw_field(obj, "input", args_raw))
            args_raw = "{}";
    }
    args_str = args_raw;
    if (!args_str.empty() && args_str.front() == '"') {
        size_t ap = 0; std::string un;
        if (BpeTokenizer::parse_json_str(args_str, ap, un)) args_str = un;
    }
    return true;
}

// Parse tool calls out of model output. Accepts one or more JSON objects of
// the form {"tool": "<name>", "args": {...}}. Returns the OpenAI tool_calls
// JSON array text, or "" if none found. Prose outside the objects is
// returned via prose_out. Repairs the common model error of dropping the
// final closing brace(s) on long calls.
static std::string parse_tool_calls(const std::string& content, std::string& prose_out) {
    prose_out.clear();
    std::string calls;
    int idx = 0;
    size_t p = 0;
    auto emit = [&](const std::string& name, const std::string& args_str) {
        if (!calls.empty()) calls += ",";
        calls += "{\"id\":\"call_" + std::to_string(idx++) +
                 "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                 json_escape(name) + "\",\"arguments\":\"" + json_escape(args_str) + "\"}}";
    };
    while (p < content.size()) {
        size_t brace = content.find('{', p);
        if (brace == std::string::npos) { prose_out += content.substr(p); break; }
        size_t endp = brace;
        if (cf_skip_json_value(content, endp, 0)) {
            std::string name, args_str;
            if (extract_tool_call(content.substr(brace, endp - brace), name, args_str)) {
                emit(name, args_str);
                prose_out += content.substr(p, brace - p);
            } else {
                prose_out += content.substr(p, endp - p);
            }
            p = endp;
            continue;
        }
        // Repair path: append 1-2 closing braces; accept only if the whole
        // remainder becomes one valid tool-call object.
        bool repaired = false;
        for (int extra = 1; extra <= 2 && !repaired; ++extra) {
            std::string fixed = content.substr(brace) + std::string(extra, '}');
            size_t fp = 0;
            if (!cf_skip_json_value(fixed, fp, 0) || fp != fixed.size()) continue;
            std::string name, args_str;
            if (!extract_tool_call(fixed, name, args_str)) continue;
            emit(name, args_str);
            prose_out += content.substr(p, brace - p);
            p = content.size();
            repaired = true;
        }
        if (!repaired) { prose_out += content.substr(p, brace - p + 1); p = brace + 1; }
    }
    if (idx == 0) { prose_out = content; return ""; }
    size_t a = prose_out.find_first_not_of(" \t\r\n");
    size_t b = prose_out.find_last_not_of(" \t\r\n");
    prose_out = (a == std::string::npos) ? "" : prose_out.substr(a, b - a + 1);
    return "[" + calls + "]";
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
        std::string role, content, tool_calls_raw;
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
            } else if (key == "tool_calls") {
                size_t start = p;
                if (!cf_skip_json_value(body, p, 1)) return msgs;
                tool_calls_raw = body.substr(start, p - start);
            } else {
                if (!cf_skip_json_value(body, p, 1)) return msgs;
            }
            cf_skip_ws(body, p);
            if (p < body.size() && body[p] == ',') ++p;
        }
        if (has_role && !tool_calls_raw.empty() && tool_calls_raw != "null") {
            // Re-render assistant tool_calls in the protocol form the model
            // was instructed to emit, so the history round-trips.
            std::string rendered;
            size_t q = 0;
            while (true) {
                size_t b = tool_calls_raw.find('{', q);
                if (b == std::string::npos) break;
                size_t e = b;
                if (!cf_skip_json_value(tool_calls_raw, e, 0)) break;
                std::string call = tool_calls_raw.substr(b, e - b);
                std::string fn_raw, nm_raw, args_raw;
                if (parse_json_raw_field(call, "function", fn_raw) &&
                    parse_json_raw_field(fn_raw, "name", nm_raw)) {
                    parse_json_raw_field(fn_raw, "arguments", args_raw);
                    if (!args_raw.empty() && args_raw.front() == '"') {
                        size_t ap = 0; std::string un;
                        if (BpeTokenizer::parse_json_str(args_raw, ap, un)) args_raw = un;
                    }
                    if (args_raw.empty()) args_raw = "{}";
                    if (!rendered.empty()) rendered += "\n";
                    rendered += "{\"tool\": " + nm_raw + ", \"args\": " + args_raw + "}";
                }
                q = e;
            }
            if (!rendered.empty()) {
                if (!content.empty()) content += "\n";
                content += rendered;
                has_content = true;
            }
        }
        if (has_role && has_content) {
            // Tool results go back as user turns labeled with their origin,
            // which every chat template here renders safely.
            if (role == "tool") msgs.push_back({"user", "[tool result]\n" + content});
            else msgs.push_back({std::move(role), std::move(content)});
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

static std::string strip_trailing_ctl_tags(std::string s) {
    static const char* const TAGS[] = {"<|eot|>", "<|eom|>", "<|end_of_text|>", "<|im_end|>", "<turn|>"};
    bool changed = true;
    while (changed) {
        changed = false;
        while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) {
            s.pop_back();
            changed = true;
        }
        for (const char* t : TAGS) {
            size_t tl = std::strlen(t);
            if (s.size() >= tl && s.compare(s.size() - tl, tl, t) == 0) {
                s.resize(s.size() - tl);
                changed = true;
                break;
            }
        }
    }
    return s;
}

struct SplitReasoning {
    std::string reasoning;
    std::string content;
};

struct ReasoningStreamSplitter {
    bool in_reasoning = false;
    bool saw_transition = false;
    bool leading_ws_trimmed = false;
    std::string pending;

    explicit ReasoningStreamSplitter(bool think_started = false) : in_reasoning(think_started) {}

    // Returns {match_pos, match_len, next_in_reasoning} or match_pos == npos.
    static bool find_next_marker(const std::string& s, bool allow_bare_close,
                                 size_t& out_pos, size_t& out_len, bool& out_next_reason) {
        size_t best_pos = std::string::npos, best_len = 0;
        bool best_reason = false;
        auto consider = [&](size_t p, size_t l, bool r) {
            if (p != std::string::npos && p < best_pos) { best_pos = p; best_len = l; best_reason = r; }
        };

        // Qwen / Gemma 4 tags
        consider(s.find("<think>"), 7, true);
        consider(s.find("<|channel>thought"), 17, true);
        if (allow_bare_close) {
            consider(s.find("</think>"), 8, false);
            consider(s.find("<channel|>"), 10, false);
        }

        // Muse / Pliny: (?:<|eom|>\s*)?<|start|>\s*assistant(?:\s+to=([a-zA-Z0-9_-]+))?\s*<|message|>
        size_t search_from = 0;
        while (search_from < s.size()) {
            size_t st = s.find("<|start|>", search_from);
            if (st == std::string::npos) break;
            size_t mstart = st;
            // Include preceding "<|eom|>" + optional whitespace if present
            size_t b = st;
            while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
            if (b >= 7 && s.compare(b - 7, 7, "<|eom|>") == 0) mstart = b - 7;

            size_t p = st + 9;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            if (s.compare(p, 9, "assistant") != 0) { search_from = st + 9; continue; }
            p += 9;
            while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            std::string to = "user";
            if (s.compare(p, 3, "to=") == 0) {
                p += 3;
                size_t ts = p;
                while (p < s.size() && (std::isalnum((unsigned char)s[p]) || s[p] == '_' || s[p] == '-')) ++p;
                if (p > ts) {
                    to = s.substr(ts, p - ts);
                    for (char& c : to) c = (char)std::tolower((unsigned char)c);
                }
                while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            }
            if (s.compare(p, 11, "<|message|>") == 0) {
                size_t mlen = (p + 11) - mstart;
                bool next_r = (to == "self" || to == "commentary");
                consider(mstart, mlen, next_r);
                break;
            }
            search_from = st + 9;
        }

        if (best_pos == std::string::npos) return false;
        out_pos = best_pos; out_len = best_len; out_next_reason = best_reason;
        return true;
    }

    static size_t partial_marker_tail_len(const std::string& s) {
        size_t hold = 0;
        size_t lt = s.rfind('<');
        if (lt != std::string::npos) {
            size_t tail_len = s.size() - lt;
            if (tail_len <= 64) {
                std::string tail = s.substr(lt);
                static const char* const PREFIXES[] = {
                    "<think>", "</think>", "<|channel>thought", "<channel|>",
                    "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>", "<|im_end|>", "<turn|>"
                };
                for (const char* pfx : PREFIXES) {
                    size_t pl = std::strlen(pfx);
                    size_t cmp = std::min(tail.size(), pl);
                    if (tail.compare(0, cmp, pfx, cmp) == 0) { hold = std::max(hold, tail_len); break; }
                }
                if (tail.rfind("<|eom|>", 0) == 0 || tail.rfind("<|start|>", 0) == 0) {
                    hold = std::max(hold, tail_len);
                }
            }
        }
        // Always hold back from an incomplete <|eom|>... or <|start|>... sequence (never flush prefix early!)
        size_t eom_lt = s.rfind("<|eom|>");
        if (eom_lt != std::string::npos && s.size() - eom_lt <= 72) hold = std::max(hold, s.size() - eom_lt);
        size_t st_lt = s.rfind("<|start|>");
        if (st_lt != std::string::npos && s.size() - st_lt <= 64) hold = std::max(hold, s.size() - st_lt);
        return hold;
    }

    void emit_slice(const std::string& slice, bool to_reason, SplitReasoning& out) {
        if (slice.empty()) return;
        if (to_reason) {
            out.reasoning += slice;
        } else {
            if (!leading_ws_trimmed) {
                size_t k = 0;
                while (k < slice.size() && (slice[k] == ' ' || slice[k] == '\n' || slice[k] == '\r' || slice[k] == '\t')) ++k;
                if (k < slice.size()) {
                    leading_ws_trimmed = true;
                    out.content.append(slice, k, slice.size() - k);
                }
            } else {
                out.content += slice;
            }
        }
    }

    SplitReasoning push(const std::string& chunk) {
        SplitReasoning out;
        pending += chunk;
        while (!pending.empty()) {
            size_t pos = 0, len = 0;
            bool next_r = false;
            bool allow_close = in_reasoning;
            if (!find_next_marker(pending, allow_close, pos, len, next_r)) {
                size_t hold = partial_marker_tail_len(pending);
                if (pending.size() > hold) {
                    emit_slice(pending.substr(0, pending.size() - hold), in_reasoning, out);
                    pending.erase(0, pending.size() - hold);
                }
                break;
            }
            emit_slice(pending.substr(0, pos), in_reasoning, out);
            pending.erase(0, pos + len);
            in_reasoning = next_r;
            saw_transition = true;
            if (!in_reasoning) leading_ws_trimmed = false;
        }
        return out;
    }

    SplitReasoning finish() {
        SplitReasoning out;
        if (!pending.empty()) {
            std::string tail = strip_trailing_ctl_tags(std::move(pending));
            pending.clear();
            emit_slice(tail, in_reasoning, out);
        }
        out.reasoning = trim_ws(out.reasoning);
        out.content = strip_trailing_ctl_tags(std::move(out.content));
        return out;
    }
};

static SplitReasoning split_reasoning_text(const std::string& raw, bool think_started = false) {
    bool eff_start = think_started;
    if (!eff_start) {
        // Infer start-in-reasoning if output opens with a Muse/Pliny user transition or bare closing tag
        size_t pos = 0, len = 0; bool nr = false;
        if (ReasoningStreamSplitter::find_next_marker(raw, true, pos, len, nr)) {
            std::string tag = raw.substr(pos, len);
            if (tag == "</think>" || tag == "<channel|>" ||
                (!nr && tag.find("<|start|>") != std::string::npos && pos > 0)) {
                eff_start = true;
            }
        }
    }
    ReasoningStreamSplitter sp(eff_start);
    SplitReasoning a = sp.push(raw);
    SplitReasoning b = sp.finish();
    SplitReasoning out;
    out.reasoning = trim_ws(a.reasoning + b.reasoning);
    out.content = strip_trailing_ctl_tags(a.content + b.content);
    return out;
}

struct StopSeqFilter {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string pending;
    bool hit = false;

    explicit StopSeqFilter(std::vector<std::string> s) : stops(std::move(s)) {
        for (const auto& x : stops) if (x.size() > max_len) max_len = x.size();
    }

    std::string push(const std::string& chunk) {
        if (stops.empty()) return chunk;
        if (hit) return "";
        pending += chunk;
        size_t best_pos = std::string::npos;
        for (const auto& st : stops) {
            if (st.empty()) continue;
            size_t p = pending.find(st);
            if (p != std::string::npos && p < best_pos) best_pos = p;
        }
        if (best_pos != std::string::npos) {
            hit = true;
            std::string emit = pending.substr(0, best_pos);
            pending.clear();
            return emit;
        }
        size_t hold = (max_len > 1) ? (max_len - 1) : 0;
        if (pending.size() <= hold) return "";
        std::string emit = pending.substr(0, pending.size() - hold);
        pending.erase(0, pending.size() - hold);
        return emit;
    }

    std::string finish() {
        if (hit) return "";
        std::string out = std::move(pending);
        pending.clear();
        return out;
    }
};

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
