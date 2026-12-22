// tests/test_utf8_chat_fixes.cpp — ASan+UBSan unit tests for:
//   1. Utf8StreamBuffer (RFC-3629) across 2/3/4-byte chars split at every 1-byte and 2-byte boundary,
//      invalid/overlong/surrogate/orphan bytes, and json_escape() UTF-8 preservation.
//   2. Muse Harmony bare "to=user" / "<|start|>assistant to=user" suppression (stream + non-stream)
//      and reasoning_effort -> "Reasoning strength: N." mapping in both tool and non-tool paths.
//   3. Nemotron XML tool-call parser hardening (quotes/spaces, unclosed </parameter> recovery,
//      Turn 2 [22] exact wire reproduction, truly malformed fallback).
//   4. chat_messages_match_for_cache() with omitted/whitespace reasoning_content & JSON ws diffs.
#include "bpe_tokenizer.hpp"
#include "server/chat_format.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace orochi;

static bool is_valid_utf8_rfc3629(const std::string& s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = (unsigned char)s[i];
        if (b0 <= 0x7Fu) { ++i; continue; }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n) return false;
            const unsigned char b1 = (unsigned char)s[i + 1u];
            if (b1 < 0x80u || b1 > 0xBFu) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char b1 = (unsigned char)s[i + 1u];
            const unsigned char b2 = (unsigned char)s[i + 2u];
            if (b0 == 0xE0u && (b1 < 0xA0u || b1 > 0xBFu)) return false;
            else if (b0 == 0xEDu && (b1 < 0x80u || b1 > 0x9Fu)) return false;
            else if (b1 < 0x80u || b1 > 0xBFu) return false;
            if (b2 < 0x80u || b2 > 0xBFu) return false;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char b1 = (unsigned char)s[i + 1u];
            const unsigned char b2 = (unsigned char)s[i + 2u];
            const unsigned char b3 = (unsigned char)s[i + 3u];
            if (b0 == 0xF0u && (b1 < 0x90u || b1 > 0xBFu)) return false;
            else if (b0 == 0xF4u && (b1 < 0x80u || b1 > 0x8Fu)) return false;
            else if (b1 < 0x80u || b1 > 0xBFu) return false;
            if (b2 < 0x80u || b2 > 0xBFu) return false;
            if (b3 < 0x80u || b3 > 0xBFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static void add_tok(BpeTokenizer& tok, const std::string& raw, int id, bool special = false) {
    tok.vocab[raw] = id;
    if ((size_t)id >= tok.id_to_tok.size()) tok.id_to_tok.resize((size_t)id + 1);
    tok.id_to_tok[id] = raw;
    if (special) tok.added_tokens.push_back({raw, id});
}

static BpeTokenizer make_synth_muse_tok() {
    BpeTokenizer tok;
    add_tok(tok, "<|begin_of_text|>", 128000, true);
    add_tok(tok, "<|end_of_text|>", 128001, true);
    add_tok(tok, "<|start|>", 128006, true);
    add_tok(tok, "<|message|>", 128007, true);
    add_tok(tok, "<|eom|>", 128008, true);
    add_tok(tok, "<|eot|>", 128009, true);
    return tok;
}

static void test_utf8_stream_buffer() {
    const std::vector<std::string> samples = {
        "\xC3\xA9",                 // 2-byte: é (U+00E9)
        "\xE2\x80\x94",             // 3-byte: — (U+2014)
        "\xE4\xB8\xAD",             // 3-byte: 中 (U+4E2D)
        "\xF0\x9F\xA5\xB0",         // 4-byte: 🥰 (U+1F970)
        "\xF0\x9F\x91\x8B",         // 4-byte: 👋 (U+1F44B)
        "\xF0\x9F\x98\x86",         // 4-byte: 😆 (U+1F606)
        "\xF0\x9F\x90\x8D",         // 4-byte: 🐍 (U+1F40D)
        "hi \xC3\xA9 \xE2\x80\x94 \xE4\xB8\xAD \xF0\x9F\xA5\xB0\xF0\x9F\x91\x8B\xF0\x9F\x98\x86\xF0\x9F\x90\x8D!"
    };

    // Split every sample at EVERY possible 1-byte and 2-byte chunk boundary (including shifted offset)
    for (const auto& s : samples) {
        assert(is_valid_utf8_rfc3629(s));
        // json_escape preserves complete valid UTF-8 verbatim
        std::string esc = json_escape(s);
        assert(esc == s);
        std::string roundtrip;
        size_t qp = 0;
        std::string wrapped = "\"" + esc + "\"";
        assert(BpeTokenizer::parse_json_str(wrapped, qp, roundtrip));
        assert(roundtrip == s);

        // 1-byte boundary streaming
        {
            Utf8StreamBuffer buf;
            std::string acc;
            for (size_t i = 0; i < s.size(); ++i) {
                std::string out = buf.push(s.substr(i, 1));
                assert(is_valid_utf8_rfc3629(out));
                acc += out;
            }
            assert(!buf.has_pending());
            std::string fin = buf.finish();
            assert(fin.empty());
            assert(acc == s);
        }

        // 2-byte chunking at offsets 0 and 1
        for (size_t first_len : {size_t(1), size_t(2)}) {
            Utf8StreamBuffer buf;
            std::string acc;
            if (first_len <= s.size()) {
                std::string out = buf.push(s.substr(0, first_len));
                assert(is_valid_utf8_rfc3629(out));
                acc += out;
            }
            for (size_t i = first_len; i < s.size(); i += 2) {
                std::string out = buf.push(s.substr(i, std::min<size_t>(2, s.size() - i)));
                assert(is_valid_utf8_rfc3629(out));
                acc += out;
            }
            assert(!buf.has_pending());
            assert(buf.finish().empty());
            assert(acc == s);
        }

        // Every single 2-way split (0..s.size())
        for (size_t cut = 0; cut <= s.size(); ++cut) {
            Utf8StreamBuffer buf;
            std::string o1 = buf.push(s.substr(0, cut));
            std::string o2 = buf.push(s.substr(cut));
            std::string o3 = buf.finish();
            assert(is_valid_utf8_rfc3629(o1));
            assert(is_valid_utf8_rfc3629(o2));
            assert(is_valid_utf8_rfc3629(o3));
            assert(o1 + o2 + o3 == s);
        }
    }

    // Immediate emission verification: 4-byte emoji holds bytes 1..3, emits all 4 on byte 4
    {
        Utf8StreamBuffer buf;
        assert(buf.push("\xF0").empty() && buf.has_pending());
        assert(buf.push("\x9F").empty() && buf.has_pending());
        assert(buf.push("\xA5").empty() && buf.has_pending());
        assert(buf.push("\xB0") == "\xF0\x9F\xA5\xB0" && !buf.has_pending());
    }

    // Invalid, orphaned, overlong, surrogate, >U+10FFFF & truncated sequences never hang/crash
    const std::string fffd = "\xEF\xBF\xBD";
    const std::vector<std::pair<std::string, std::string>> bad_cases = {
        {std::string("\x80", 1), fffd},                               // orphan continuation
        {std::string("\xBF", 1), fffd},                               // orphan continuation
        {std::string("\xC0\xAF", 2), fffd + fffd},                    // overlong 2-byte '/'
        {std::string("\xC1\xBF", 2), fffd + fffd},                    // overlong 2-byte
        {std::string("\xE0\x80\xAF", 3), fffd + fffd + fffd},         // overlong 3-byte
        {std::string("\xED\xA0\x80", 3), fffd + fffd + fffd},         // UTF-16 high surrogate
        {std::string("\xED\xBF\xBF", 3), fffd + fffd + fffd},         // UTF-16 low surrogate
        {std::string("\xF0\x80\x80\xAF", 4), fffd + fffd + fffd + fffd}, // overlong 4-byte
        {std::string("\xF4\x90\x80\x80", 4), fffd + fffd + fffd + fffd}, // > U+10FFFF
        {std::string("\xF5\x80\x80\x80", 4), fffd + fffd + fffd + fffd}, // invalid lead
        {std::string("\xFF", 1), fffd},                               // invalid byte 0xFF
        {std::string("A\xE2" "B", 3), std::string("A") + fffd + "B"}, // truncated 3-byte before ASCII
        {std::string("\xF0\x9F\xA5", 3), fffd},                       // truncated 4-byte at EOF -> 1 U+FFFD
        {std::string("ok\xC3", 3), std::string("ok") + fffd},         // truncated 2-byte at EOF
        {std::string("\xFF\xF0\x9F\x90\x8D", 5), fffd + "\xF0\x9F\x90\x8D"}, // valid emoji right after bad byte
    };
    for (const auto& bc : bad_cases) {
        Utf8StreamBuffer buf_full;
        std::string full_out = buf_full.push(bc.first);
        full_out += buf_full.finish();
        assert(is_valid_utf8_rfc3629(full_out));
        assert(full_out == bc.second);

        Utf8StreamBuffer buf_1b;
        std::string acc_1b;
        for (size_t i = 0; i < bc.first.size(); ++i) {
            std::string p = buf_1b.push(bc.first.substr(i, 1));
            assert(is_valid_utf8_rfc3629(p));
            acc_1b += p;
        }
        std::string fin = buf_1b.finish();
        assert(is_valid_utf8_rfc3629(fin));
        acc_1b += fin;
        assert(acc_1b == bc.second);
    }

    printf("[PASS] Suite 1: Utf8StreamBuffer RFC-3629 (2/3/4-byte splits, invalid bytes, json_escape)\n");
}

static void check_muse_both(const std::string& raw,
                            const std::string& exp_reason,
                            const std::string& exp_content,
                            size_t exp_calls,
                            const std::string& started_recip = "") {
    auto ns = parse_muse_assistant_output(raw, {}, started_recip);
    if (ns.reasoning != exp_reason || ns.content != exp_content || ns.tool_calls.size() != exp_calls) {
        fprintf(stderr, "[FAIL] Muse non-stream mismatch on '%s'\n  got r='%s' c='%s' tc=%zu\n  exp r='%s' c='%s' tc=%zu\n",
                raw.c_str(), ns.reasoning.c_str(), ns.content.c_str(), ns.tool_calls.size(),
                exp_reason.c_str(), exp_content.c_str(), exp_calls);
        std::abort();
    }
    for (size_t step : {size_t(1), size_t(2), size_t(3), size_t(7), std::max<size_t>(1, raw.size())}) {
        ChatStreamParser sp(true, true, false, {}, started_recip);
        std::string ar, ac;
        size_t atc = 0;
        for (size_t i = 0; i < raw.size(); i += step) {
            auto d = sp.push(raw.substr(i, std::min(step, raw.size() - i)));
            ar += d.reasoning;
            ac += d.content;
            atc += d.tool_calls.size();
        }
        auto fin = sp.finish();
        ar += fin.reasoning;
        ac += fin.content;
        atc += fin.tool_calls.size();
        if (trim_ws(ar) != exp_reason || trim_ws(ac) != exp_content || atc != exp_calls) {
            fprintf(stderr, "[FAIL] Muse stream (step=%zu) mismatch on '%s'\n  got r='%s' c='%s' tc=%zu\n  exp r='%s' c='%s' tc=%zu\n",
                    step, raw.c_str(), ar.c_str(), ac.c_str(), atc,
                    exp_reason.c_str(), exp_content.c_str(), exp_calls);
            std::abort();
        }
    }
}

static void test_muse_bare_headers_and_effort() {
    // Bare Harmony header directives MUST be suppressed in both stream & non-stream
    check_muse_both("to=user", "", "", 0);
    check_muse_both("  to=user  \n", "", "", 0);
    check_muse_both("to=self", "", "", 0);
    check_muse_both("to=commentary", "", "", 0);
    check_muse_both("to=my_tool:v1.2-beta", "", "", 0);
    check_muse_both("<|start|>assistant to=user", "", "", 0);
    check_muse_both("<|start|> assistant  to=user<|eot|>", "", "", 0);
    check_muse_both("<|start|>assistant<|eot|>", "", "", 0);
    check_muse_both("<|start|>assistant", "", "", 0);
    check_muse_both("to=user<|eot|>", "", "", 0);
    check_muse_both("to=user<|eom|><|start|>assistant to=user<|message|>Hello<|eot|>", "", "Hello", 0);
    check_muse_both("<|start|>assistant to=self<|eom|><|start|>assistant to=user<|message|>Hi!<|eot|>", "", "Hi!", 0);
    check_muse_both("<|start|>assistant to=user<|message|>Done!<|eom|><|start|>assistant to=user<|eot|>", "", "Done!", 0);
    check_muse_both("<|start|>assistant to=self<|message|>thought<|eom|><|start|>assistant to=user<|message|>Hello \xF0\x9F\xA5\xB0<|eot|>",
                    "thought", "Hello \xF0\x9F\xA5\xB0", 0);

    // Non-header prose starting with "to=user" MUST NOT be swallowed
    check_muse_both("to=user is a header", "", "to=user is a header", 0);
    check_muse_both("to=user\nhello world", "", "to=user\nhello world", 0);
    // Already inside started_recipient="self": literal "to=user" is reasoning content
    check_muse_both("to=user", "to=user", "", 0, "self");

    // Verify reasoning_effort -> "Reasoning strength: N." mapping in both non-tool and tool paths
    BpeTokenizer muse = make_synth_muse_tok();
    ModelConfig C;
    auto tools = parse_tools_array(R"([{"type":"function","function":{"name":"read","description":"r","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");
    const std::pair<const char*, int> levels[] = {
        {"none", 0}, {"minimal", 2}, {"low", 4}, {"medium", 6}, {"high", 8}, {"xhigh", 10}
    };
    for (const auto& lv : levels) {
        bool th = false; int rs = -1;
        parse_reasoning_params(std::string("{\"reasoning_effort\":\"") + lv.first + "\"}", th, rs);
        assert(rs == lv.second);
        assert(th == (lv.second > 0));
        std::string needle = "Reasoning strength: " + std::to_string(lv.second) + ".";
        std::string p_plain = format_chat_msgs(muse, C, {{"user", "hi"}}, th, rs);
        std::string p_tools = format_chat_msgs_ex(muse, C, {{"user", "hi", "", "", "", {}}}, tools,
                                                  ToolChoiceSpec{ToolChoiceMode::Auto, ""}, th, rs);
        assert(p_plain.find(needle) != std::string::npos);
        assert(p_tools.find(needle) != std::string::npos);
    }

    printf("[PASS] Suite 2: Muse bare to=user header suppression (stream + non-stream) & reasoning_effort 0/2/4/6/8/10\n");
}

static void check_xml_parse(const std::vector<ToolDef>& tools,
                            const std::string& raw,
                            size_t exp_calls,
                            const std::string& exp_content = "") {
    auto ns = parse_qwen_assistant_output(raw, tools, false);
    assert(ns.tool_calls.size() == exp_calls);
    if (exp_calls == 0) assert(ns.content == exp_content);
    for (size_t step : {size_t(1), size_t(3), size_t(7), std::max<size_t>(1, raw.size())}) {
        ChatStreamParser sp(false, true, false, tools);
        std::string ac;
        std::vector<ToolCall> tc;
        for (size_t i = 0; i < raw.size(); i += step) {
            auto d = sp.push(raw.substr(i, std::min(step, raw.size() - i)));
            ac += d.content;
            for (auto& c : d.tool_calls) tc.push_back(std::move(c));
        }
        auto fin = sp.finish();
        ac += fin.content;
        for (auto& c : fin.tool_calls) tc.push_back(std::move(c));
        assert(tc.size() == exp_calls);
        for (size_t k = 0; k < exp_calls; ++k) {
            assert(tc[k].name == ns.tool_calls[k].name);
            assert(tc[k].arguments == ns.tool_calls[k].arguments);
        }
        if (exp_calls == 0) assert(trim_ws(ac) == exp_content);
    }
}

static void test_nemotron_xml_hardening() {
    auto tools = parse_tools_array(R"([
        {"type":"function","function":{"name":"read","description":"r","parameters":{"type":"object","properties":{"path":{"type":"string"},"i":{"type":"string"}},"required":["path","i"]}}},
        {"type":"function","function":{"name":"write_file","description":"w","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}
    ])");

    // 1. Quoted & spaced function/parameter names
    {
        std::string raw = "<tool_call>\n<function = \"read\">\n<parameter=\"path\">\n/etc/hosts\n</parameter>\n<parameter = 'i' >\nread hosts\n</parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string path, intent;
        assert(p.tool_calls[0].name == "read");
        assert(parse_json_string_field(p.tool_calls[0].arguments, "path", path) && path == "/etc/hosts");
        assert(parse_json_string_field(p.tool_calls[0].arguments, "i", intent) && intent == "read hosts");
    }
    // 1b. Whitespace inside closing XML tags (e.g. </ function>, </ parameter>)
    {
        std::string raw = "<tool_call>\n<function=read>\n<parameter=path>\n/etc/hosts\n</ parameter>\n</ function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string path;
        assert(p.tool_calls[0].name == "read");
        assert(parse_json_string_field(p.tool_calls[0].arguments, "path", path) && path == "/etc/hosts");
    }

    // 2. Unclosed </parameter> right before </function>
    {
        std::string raw = "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/a\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string path;
        assert(parse_json_string_field(p.tool_calls[0].arguments, "path", path) && path == "/tmp/a");
    }

    // 3. Unclosed </parameter> right before next <parameter=...> (which IS closed)
    {
        std::string raw = "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/b\n<parameter=i>\ncheck b\n</parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string path, intent;
        assert(parse_json_string_field(p.tool_calls[0].arguments, "path", path) && path == "/tmp/b");
        assert(parse_json_string_field(p.tool_calls[0].arguments, "i", intent) && intent == "check b");
    }

    // 4. Unclosed </parameter> on BOTH parameters before </function>
    {
        std::string raw = "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/c\n<parameter=i>\ncheck c\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string path, intent;
        assert(parse_json_string_field(p.tool_calls[0].arguments, "path", path) && path == "/tmp/c");
        assert(parse_json_string_field(p.tool_calls[0].arguments, "i", intent) && intent == "check c");
    }

    // 5. Literal <parameter=example> inside properly closed <parameter=content> is preserved verbatim
    {
        std::string raw = "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/doc.xml\n</parameter>\n"
                          "<parameter=content>\n<parameter=example>\nval\n</parameter>\n</parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 1);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string content;
        assert(parse_json_string_field(p.tool_calls[0].arguments, "content", content));
        assert(content == "<parameter=example>\nval\n</parameter>");
    }

    // 6. Exact Turn 2 [22] wire shape (model emitted 'i' instead of 'path' + empty second read call)
    {
        std::string raw =
            "<tool_call>\n<function=read>\n<parameter=i>\nmemory://root/memory_summary.md\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=read>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw, 2);
        auto p = parse_qwen_assistant_output(raw, tools, false);
        std::string iv;
        assert(p.tool_calls[0].name == "read" && parse_json_string_field(p.tool_calls[0].arguments, "i", iv) &&
               iv == "memory://root/memory_summary.md");
        assert(p.tool_calls[1].name == "read" && p.tool_calls[1].arguments == "{}");
    }

    // 7. Truly malformed XML (no </function>, or missing '>') preserves raw text with 0 calls
    {
        std::string bad1 = "Oops <tool_call>\n<function=read>\n<parameter=path>\n/tmp/x\n</tool_call>";
        check_xml_parse(tools, bad1, 0, bad1);
        std::string bad2 = "Oops <tool_call>\n<function=read\n</function>\n</tool_call>";
        check_xml_parse(tools, bad2, 0, bad2);
        std::string bad3 = "Halfway <tool_call>\n<function=read>\n<parameter=path>\n/tmp/x";
        check_xml_parse(tools, bad3, 0, bad3);
    }

    // 8. Indented closing </parameter> (trailing spaces/tabs after wrapper \n — Cascade T@20..T@55)
    //    must strip wrapper line indentation while preserving interior indentation & single-line inline spaces.
    {
        std::string raw1 =
            "<tool_call>\n<function=read>\n<parameter=path>\n/work/dir_8.3.11\n        </parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw1, 1);
        auto p1 = parse_qwen_assistant_output(raw1, tools, false);
        std::string path;
        assert(parse_json_string_field(p1.tool_calls[0].arguments, "path", path) && path == "/work/dir_8.3.11");

        std::string raw2 =
            "<tool_call>\n<function=write_file>\n<parameter=path>  \r\n/tmp/indented.py\r\n\t  </parameter>\n"
            "<parameter=content>\n    def f():\n        return 1\n    </parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw2, 1);
        auto p2 = parse_qwen_assistant_output(raw2, tools, false);
        std::string wp, wc;
        assert(parse_json_string_field(p2.tool_calls[0].arguments, "path", wp) && wp == "/tmp/indented.py");
        assert(parse_json_string_field(p2.tool_calls[0].arguments, "content", wc) && wc == "    def f():\n        return 1");

        // Single-line inline spaces without wrapper newlines stay untouched
        std::string raw3 =
            "<tool_call>\n<function=read>\n<parameter=i>  keep spaces  </parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw3, 1);
        auto p3 = parse_qwen_assistant_output(raw3, tools, false);
        std::string iv;
        assert(parse_json_string_field(p3.tool_calls[0].arguments, "i", iv) && iv == "  keep spaces  ");
    }

    // 9. Abbreviated </func> and </fn> close tags (Cascade T@06), while preserving literal </func> inside content
    {
        std::string raw_func =
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/t06\n</parameter>\n</func>\n</tool_call>";
        check_xml_parse(tools, raw_func, 1);
        auto pf = parse_qwen_assistant_output(raw_func, tools, false);
        std::string path;
        assert(pf.tool_calls[0].name == "read" &&
               parse_json_string_field(pf.tool_calls[0].arguments, "path", path) && path == "/tmp/t06");

        std::string raw_fn =
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/fn1\n</parameter>\n</fn>\n"
            "<function=read>\n<parameter=path>\n/tmp/fn2\n</parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw_fn, 2);
        auto pfn = parse_qwen_assistant_output(raw_fn, tools, false);
        std::string p1, p2;
        assert(parse_json_string_field(pfn.tool_calls[0].arguments, "path", p1) && p1 == "/tmp/fn1");
        assert(parse_json_string_field(pfn.tool_calls[1].arguments, "path", p2) && p2 == "/tmp/fn2");

        // Literal </func> inside a properly closed </function> parameter value stays intact
        std::string raw_lit =
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/x.xml\n</parameter>\n"
            "<parameter=content>\n<func>body</func>\n</parameter>\n</function>\n</tool_call>";
        check_xml_parse(tools, raw_lit, 1);
        auto pl = parse_qwen_assistant_output(raw_lit, tools, false);
        std::string content;
        assert(parse_json_string_field(pl.tool_calls[0].arguments, "content", content) && content == "<func>body</func>");
    }

    // 10. Missing </tool_call> at EOF when inner </function> is complete (Cascade T@19)
    {
        std::string raw_eof =
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/t19\n </parameter>\n</function><|im_end|>";
        check_xml_parse(tools, raw_eof, 1);
        auto pe = parse_qwen_assistant_output(raw_eof, tools, false);
        std::string path;
        assert(pe.tool_calls[0].name == "read" &&
               parse_json_string_field(pe.tool_calls[0].arguments, "path", path) && path == "/tmp/t19");
    }

    printf("[PASS] Suite 3: Nemotron XML hardening (quotes/spaces, indented </parameter>, </func>, unclosed </tool_call> at EOF, Turn 2 [22])\n");
}

static void test_cache_replay_matching() {
    std::vector<ChatMessage> cached = {
        {"system", "sys", "", "", "", {}},
        {"user", "hi", "", "", "", {}},
        {"assistant", "Calling.", "let me think", "", "", {
            {"call_1", "read", "{\"path\":\"/tmp/a\",\"i\":\"read a\"}"}
        }},
    };

    // Omitted reasoning_content + reformatted tool_call JSON whitespace -> HIT
    {
        std::vector<ChatMessage> req = cached;
        req[2].reasoning_content.clear();
        req[2].tool_calls[0].arguments = "{ \"path\": \"/tmp/a\", \"i\": \"read a\" }";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(chat_messages_match_for_cache(req, cached));
    }

    // Whitespace-only replayed reasoning_content -> HIT
    {
        std::vector<ChatMessage> req = cached;
        req[2].reasoning_content = "   \n\t ";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(chat_messages_match_for_cache(req, cached));
    }

    // Exact reasoning_content with surrounding whitespace -> HIT
    {
        std::vector<ChatMessage> req = cached;
        req[2].reasoning_content = "  let me think\n";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(chat_messages_match_for_cache(req, cached));
    }

    // Different reasoning_content -> MISS
    {
        std::vector<ChatMessage> req = cached;
        req[2].reasoning_content = "different thought";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(!chat_messages_match_for_cache(req, cached));
    }

    // Client injects reasoning_content when cached had none -> MISS
    {
        std::vector<ChatMessage> cached_no_r = cached;
        cached_no_r[2].reasoning_content.clear();
        std::vector<ChatMessage> req = cached_no_r;
        req[2].reasoning_content = "added thought";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(!chat_messages_match_for_cache(req, cached_no_r));
    }

    // Different tool_call arg value -> MISS
    {
        std::vector<ChatMessage> req = cached;
        req[2].tool_calls[0].arguments = "{\"path\":\"/tmp/b\",\"i\":\"read a\"}";
        req.push_back({"tool", "data", "", "read", "call_1", {}});
        assert(!chat_messages_match_for_cache(req, cached));
    }

    // Pretty vs minified tools JSON equivalence via cf_minify_json_ws
    assert(cf_minify_json_ws("[ { \"name\" : \"a\" , \"x\" : \"keep  spaces\" } ]") ==
           cf_minify_json_ws("[{\"name\":\"a\",\"x\":\"keep  spaces\"}]"));
    assert(cf_minify_json_ws("{\"x\":\"a  b\"}") != cf_minify_json_ws("{\"x\":\"a b\"}"));

    printf("[PASS] Suite 4: chat_messages_match_for_cache (omitted/ws reasoning_content & JSON ws)\n");
}

int main() {
    test_utf8_stream_buffer();
    test_muse_bare_headers_and_effort();
    test_nemotron_xml_hardening();
    test_cache_replay_matching();
    printf("\nALL v2.3.1 UTF-8 + MUSE + NEMOTRON XML + CACHE REPLAY TESTS PASSED (ASan+UBSan clean)!\n");
    return 0;
}
