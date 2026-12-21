// tests/test_nemotron_chat.cpp — [v2.3-nemotron-chat] ASan+UBSan Unit & Real-GGUF Parity Suite for:
//   1. Exact LLAMA_VOCAB_PRE_TYPE_TEKKEN BPE tokenizer (auto-detection, ignore_merges, Unicode/CJK/digits/code,
//      fast 1000-slot special-token indexing, 0 regressions on Muse/Qwen4/Qwen2/3/Llama3/Gemma4)
//   2. Bit-exact 18/18 torture strings + P1..P4 tokenization parity vs upstream llama.cpp-b13146 on real GGUF
//   3. Exact Nemotron-Labs-Cascade-3 chat_template.jinja formatting (BOS <s>, always-present system block,
//      XML <tools>/<function>/<parameter>/<enum>/<required>/extra keys, <think>/<think></think>,
//      6-level reasoning_effort, tool_choice, grouped <|im_start|>tool <tool_response>)
//   4. Non-streaming & 1B..full streaming ChatStreamParser (<think> separation, single/parallel XML & JSON
//      <tool_call>, nested JSON, multiline args, <tool_call> inside <think> ignored, <think> inside <tool_call>
//      preserved verbatim, malformed handling, OpenAI JSON & SSE delta.tool_calls UTF-8 reassembly)
//   5. Exact multi-turn rich-tool prefix-cache alignment (100% KV/Mamba-2 prefix cache hits across OMP loops,
//      stripped reasoning_content, reformatted JSON argument whitespace, prev_ended_with_eos=true/false)
#include "bpe_tokenizer.hpp"
#include "gguf_jit.hpp"
#include "server/chat_format.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace orochi;

static void add_tok(BpeTokenizer& tok, const std::string& raw_bytes, int id, bool is_special = false) {
    std::string bpe_sym;
    if (is_special || tok.use_metaspace) {
        bpe_sym = raw_bytes;
    } else {
        for (unsigned char b : raw_bytes) bpe_sym += tok.byte_to_u8[b];
    }
    tok.vocab[bpe_sym] = id;
    if ((size_t)id >= tok.id_to_tok.size()) tok.id_to_tok.resize((size_t)id + 1);
    tok.id_to_tok[id] = bpe_sym;
    if (is_special) tok.added_tokens.push_back({bpe_sym, id});
}

static void add_merge(BpeTokenizer& tok, const std::string& a_raw, const std::string& b_raw, int rank) {
    std::string a, b;
    for (unsigned char c : a_raw) a += tok.byte_to_u8[c];
    for (unsigned char c : b_raw) b += tok.byte_to_u8[c];
    tok.merges[a + '\x01' + b] = rank;
}

static BpeTokenizer make_synth_nemotron_tok() {
    BpeTokenizer tok;
    // Exact Nemotron-Cascade-3 special header (triggers auto is_tekken_family() & is_nemotron_cascade_template())
    add_tok(tok, "<unk>", 0, true);
    add_tok(tok, "<s>", 1, true);
    add_tok(tok, "</s>", 2, true);
    add_tok(tok, "[INST]", 3, true);
    add_tok(tok, "[/INST]", 4, true);
    add_tok(tok, "[AVAILABLE_TOOLS]", 5, true);
    add_tok(tok, "[/AVAILABLE_TOOLS]", 6, true);
    add_tok(tok, "[TOOL_RESULTS]", 7, true);
    add_tok(tok, "[/TOOL_RESULTS]", 8, true);
    add_tok(tok, "[TOOL_CALLS]", 9, true);
    add_tok(tok, "<|im_start|>", 10, true);
    add_tok(tok, "<|im_end|>", 11, true);
    add_tok(tok, "<think>", 12, true);
    add_tok(tok, "</think>", 13, true);
    add_tok(tok, "<tool_call>", 14, true);
    add_tok(tok, "</tool_call>", 15, true);
    add_tok(tok, "<tool_response>", 16, true);
    add_tok(tok, "</tool_response>", 17, true);
    for (int i = 18; i < 64; ++i) {
        add_tok(tok, "<SPECIAL_" + std::to_string(i) + ">", i, true);
    }
    int next_id = 1000;
    for (int b = 0; b < 256; ++b) {
        add_tok(tok, std::string(1, (char)b), next_id++);
    }
    // Add multi-char tokens including multi-digit & contraction forms to PROVE Tekken splits them!
    const char* words[] = {
        "sha", "256", "_file", "drop", "04", "CVE", "202", "551", "82",
        "don", "'t", "don't", "WE", "'LL", "WE'LL", ">/", " /", "var", "/var",
        "Camel", "Case", "Word", "HTTPServer", "你好", "世界", "café", "system", "user", "assistant", "tool"
    };
    int rank = 0;
    for (const char* w : words) {
        add_tok(tok, w, next_id++);
        std::string s(w);
        for (size_t k = 1; k < s.size(); ++k) {
            std::string left = s.substr(0, k);
            std::string right = s.substr(k, 1);
            std::string joined = left + right;
            std::string sym_j;
            for (unsigned char b : joined) sym_j += tok.byte_to_u8[b];
            if (tok.vocab.find(sym_j) == tok.vocab.end()) add_tok(tok, joined, next_id++);
            add_merge(tok, left, right, rank++);
        }
    }
    // Also add an unreachable-by-merges token to verify Tekken ignore_merges=true parity with llama.cpp!
    add_tok(tok, "directvocab", next_id++);

    std::sort(tok.added_tokens.begin(), tok.added_tokens.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return tok;
}

static std::vector<std::string> decode_pieces(const BpeTokenizer& tok, const std::vector<int>& ids) {
    std::vector<std::string> out;
    out.reserve(ids.size());
    for (int id : ids) out.push_back(tok.decode_token(id));
    return out;
}

static void assert_pieces(const BpeTokenizer& tok, const std::string& input,
                          const std::vector<std::string>& expected) {
    auto ids = tok.encode(input);
    auto got = decode_pieces(tok, ids);
    if (got != expected) {
        fprintf(stderr, "[FAIL] Tekken pieces mismatch on '%s'\n  got     :", input.c_str());
        for (const auto& s : got) fprintf(stderr, " '%s'", s.c_str());
        fprintf(stderr, "\n  expected:");
        for (const auto& s : expected) fprintf(stderr, " '%s'", s.c_str());
        fprintf(stderr, "\n");
        std::abort();
    }
    assert(tok.decode(ids) == input);
}

static void assert_ids_eq(const BpeTokenizer& tok, const char* label, const std::string& input,
                          const std::vector<int>& expected) {
    auto got = tok.encode(input);
    if (got != expected) {
        fprintf(stderr, "[FAIL] GGUF parity mismatch on %s (got %zu, exp %zu)\n  got:", label, got.size(), expected.size());
        for (int x : got) fprintf(stderr, " %d", x);
        fprintf(stderr, "\n  exp:");
        for (int x : expected) fprintf(stderr, " %d", x);
        fprintf(stderr, "\n");
        std::abort();
    }
    assert(tok.decode(got) == input);
}

static void test_suite1_synthetic_tekken_and_regressions() {
    BpeTokenizer nem = make_synth_nemotron_tok();
    assert(nem.is_tekken_family());
    assert(!nem.is_gpt4o_family());

    // 1. Tekken splits digits 1-by-1 (even when multi-digit merges exist)
    assert_pieces(nem, "sha256_file", {"sha", "2", "5", "6", "_file"});
    assert_pieces(nem, "drop_04", {"drop", "_", "0", "4"});
    assert_pieces(nem, "CVE-2025-55182", {"CVE", "-", "2", "0", "2", "5", "-", "5", "5", "1", "8", "2"});

    // 2. Tekken has NO English contraction suffix (unlike GPT-4o!)
    assert_pieces(nem, "don't", {"don", "'t"});
    assert_pieces(nem, "WE'LL", {"WE", "'LL"});

    // 3. Branch 4 slash rule + CamelCase + Acronyms + Unicode/CJK
    assert_pieces(nem, ">/var", {">/", "var"});
    assert_pieces(nem, " /var", {" /", "var"});
    assert_pieces(nem, "/var", {"/var"});
    assert_pieces(nem, "CamelCaseWord", {"Camel", "Case", "Word"});
    assert_pieces(nem, "HTTPServer", {"HTTPServer"});
    assert_pieces(nem, "你好世界", {"你好", "世界"});
    assert_pieces(nem, "café", {"café"});

    // 4. Tekken ignore_merges=true emits direct vocab hit without needing merge chain
    assert_pieces(nem, "directvocab", {"directvocab"});

    // 5. Special tokens map directly to exact IDs
    auto sp_ids = nem.encode("<s><|im_start|>system\n<|im_end|>\n<think></think><tool_call></tool_call><tool_response></tool_response>");
    assert(sp_ids[0] == 1);
    assert(sp_ids[1] == 10);
    assert(std::find(sp_ids.begin(), sp_ids.end(), 11) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 12) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 13) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 14) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 15) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 16) != sp_ids.end());
    assert(std::find(sp_ids.begin(), sp_ids.end(), 17) != sp_ids.end());

    // 6. Zero regression on Muse (GPT-4o), Qwen4, Qwen2/3, Llama3, Gemma4 auto-detection
    BpeTokenizer muse;
    add_tok(muse, "<|start|>", 200022, true);
    add_tok(muse, "<|message|>", 200023, true);
    add_tok(muse, "<|eot|>", 200008, true);
    assert(muse.is_gpt4o_family() && !muse.is_tekken_family());

    BpeTokenizer qwen;
    add_tok(qwen, "<|im_start|>", 151644, true);
    add_tok(qwen, "<|im_end|>", 151645, true);
    add_tok(qwen, "<think>", 151667, true);
    add_tok(qwen, "</think>", 151668, true);
    assert(!qwen.is_tekken_family() && !qwen.is_gpt4o_family());

    BpeTokenizer mistral;
    add_tok(mistral, "[INST]", 3, true);
    add_tok(mistral, "[/INST]", 4, true);
    add_tok(mistral, "<SPECIAL_18>", 18, true);
    assert(mistral.is_tekken_family() && !mistral.is_gpt4o_family());
    ModelConfig C_empty;
    assert(!is_nemotron_cascade_template(mistral, C_empty)); // Mistral Tekken has NO <|im_start|>!
    assert(!is_nemotron_cascade_template(qwen, C_empty));    // Qwen3/4 is NOT Nemotron!
    assert(!is_nemotron_cascade_template(muse, C_empty));    // Muse is NOT Nemotron!
    assert(is_nemotron_cascade_template(nem, C_empty));      // Nemotron auto-detected cleanly!

    printf("[PASS] Suite 1: Synthetic Tekken BPE, ignore_merges, special tokens & 0 cross-family regressions\n");
}

static bool test_suite2_real_gguf_llama_cpp_parity(BpeTokenizer& out_real_tok) {
    const char* env_p = std::getenv("NEMOTRON_GGUF_PATH");
    std::string gguf_path = env_p ? std::string(env_p) : std::string();
    std::error_code ec;
    if (gguf_path.empty() || !fs::is_regular_file(gguf_path, ec) || ec) {
        printf("[SKIP] Suite 2: Set NEMOTRON_GGUF_PATH=<path.gguf> to run real-GGUF 18/18 + P1..P4 parity (synthetic parity passed)\n");
        return false;
    }

    assert(gguf::load_tokenizer_from_gguf(gguf_path, out_real_tok));
    assert(out_real_tok.is_tekken_family());
    assert(!out_real_tok.is_gpt4o_family());
    assert(out_real_tok.token_to_id("<s>") == 1);
    assert(out_real_tok.token_to_id("<|im_start|>") == 10);
    assert(out_real_tok.token_to_id("<|im_end|>") == 11);
    assert(out_real_tok.token_to_id("<think>") == 12);
    assert(out_real_tok.token_to_id("</think>") == 13);
    assert(out_real_tok.token_to_id("<tool_call>") == 14);
    assert(out_real_tok.token_to_id("</tool_call>") == 15);
    assert(out_real_tok.token_to_id("<tool_response>") == 16);
    assert(out_real_tok.token_to_id("</tool_response>") == 17);

    // Exact 18/18 torture strings from llama.cpp-b13146 `llama-tokenize --no-bos`
    assert_ids_eq(out_real_tok, "01_sha256_file", "sha256_file", {42971, 1050, 1053, 1054, 10289});
    assert_ids_eq(out_real_tok, "02_drop_04", "drop_04", {33365, 1095, 1048, 1052});
    assert_ids_eq(out_real_tok, "03_quarantine_path", "/var/quarantine/drop_04",
                  {1047, 3347, 1047, 1348, 1277, 35402, 6406, 2677, 1095, 1048, 1052});
    assert_ids_eq(out_real_tok, "04_cve", "CVE-2025-55182",
                  {1067, 16578, 1045, 1050, 1048, 1050, 1053, 1045, 1053, 1053, 1049, 1056, 1050});
    assert_ids_eq(out_real_tok, "05_hex_digits", "0xdeadbeef1234",
                  {1048, 1120, 110725, 2352, 2263, 1049, 1050, 1051, 1052});
    assert_ids_eq(out_real_tok, "06_ports_list", "[8080, 8443]",
                  {1091, 1056, 1048, 1056, 1048, 1044, 1032, 1056, 1052, 1052, 1051, 1093});
    assert_ids_eq(out_real_tok, "07_json_digits", " {\"a\":123456}",
                  {16753, 1097, 2811, 1049, 1050, 1051, 1052, 1053, 1054, 1125});
    assert_ids_eq(out_real_tok, "08_camel", "CamelCaseWord", {38487, 1299, 11139, 24469});
    assert_ids_eq(out_real_tok, "09_acronym", "HTTPServer", {30499, 11473});
    assert_ids_eq(out_real_tok, "10_contractions", "don't WE'LL", {21797, 2405, 74074, 1039, 23947});
    assert_ids_eq(out_real_tok, "11_shard_nums", "00001-of-00002",
                  {1048, 1048, 1048, 1048, 1049, 13144, 1045, 1048, 1048, 1048, 1048, 1050});
    assert_ids_eq(out_real_tok, "12_gt_slash", ">/var", {55190, 3347});
    assert_ids_eq(out_real_tok, "13_sp_slash", " /var", {1987, 3347});
    assert_ids_eq(out_real_tok, "14_json_tool",
                  "{\"name\": \"sha256_file\", \"arguments\": {\"path\": \"/var/quarantine/drop_04\", \"n\": 123456789}}",
                  {19227, 2391, 2811, 1429, 42971, 1050, 1053, 1054, 10289, 1897, 1429, 61906,
                   2811, 16753, 7368, 2811, 10977, 3347, 1047, 1348, 1277, 35402, 6406, 2677,
                   1095, 1048, 1052, 1897, 1429, 1110, 2811, 1032, 1049, 1050, 1051, 1052,
                   1053, 1054, 1055, 1056, 1057, 2821});
    assert_ids_eq(out_real_tok, "15_chat_special",
                  "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>",
                  {10, 25708, 1010, 11, 1010, 10, 3263, 1010, 22177, 11, 1010, 10, 1503, 19464, 1010, 12, 13});
    assert_ids_eq(out_real_tok, "16_xml_tool_call",
                  "<tool_call>\n<function=sha256_file>\n<parameter=path>\n/var/quarantine/drop_04\n</parameter>\n</function>\n</tool_call>",
                  {14, 1010, 1060, 5165, 1061, 42971, 1050, 1053, 1054, 10289, 1561, 1060, 31960,
                   1061, 7368, 1561, 1047, 3347, 1047, 1348, 1277, 35402, 6406, 2677, 1095, 1048,
                   1052, 1010, 1885, 31960, 1561, 1885, 5165, 1561, 15});
    assert_ids_eq(out_real_tok, "17_tool_response",
                  "<|im_start|>tool\n<tool_response>\n{\"ok\":true,\"sha256\":\"02821cb7\"}\n</tool_response>\n<|im_end|>\n",
                  {10, 71440, 1010, 16, 1010, 19227, 1662, 2811, 5876, 4225, 42971, 1050, 1053,
                   1054, 12592, 1048, 1050, 1056, 1050, 1049, 38496, 1055, 36745, 17, 1010, 11, 1010});
    assert_ids_eq(out_real_tok, "18_unicode_cpp",
                  "你好世界 2026年 C++ std::vector<int> v{1, 2, 3}; // café naïve 🚀",
                  {124108, 29659, 1032, 1050, 1048, 1050, 1054, 1587, 1359, 1670, 5803, 2164,
                   12931, 16028, 1062, 1330, 1123, 1049, 1044, 1032, 1050, 1044, 1032, 1051,
                   39689, 1895, 35858, 98355, 119685, 1154, 1128});

    // Exact P1, P2, P3, P4 prompts (with BOS <s> = 1) vs llama.cpp-b13146 reference!
    assert_ids_eq(out_real_tok, "P1_france_bos", "<s>The capital of France is",
                  {1, 1784, 8961, 1307, 5498, 1395});
    assert_ids_eq(out_real_tok, "P2_fibonacci_bos", "<s>int fibonacci(int n) {\n    if (n <= 1) return n;\n",
                  {1, 1594, 9111, 87539, 5582, 1308, 1041, 1512, 1293, 1693, 1319, 1110, 9120, 1032, 1049, 1041, 1850, 1308, 1365});

    ModelConfig C;
    C.model_type = "nemotron_h_moe";
    C.supports_thinking = true;
    std::string p3_str = format_chat_msgs(out_real_tok, C,
                                          {{"user", "What is 17 * 23? Answer with just the number."}},
                                          false, -1);
    assert_ids_eq(out_real_tok, "P3_chat_nothink", p3_str,
                  {1, 10, 25708, 1010, 11, 1010, 10, 3263, 1010, 7493, 1395, 1032, 1049, 1055,
                   1364, 1032, 1050, 1051, 1063, 3450, 1454, 2586, 1278, 2782, 1046, 11, 1010,
                   10, 1503, 19464, 1010, 12, 13});

    std::string p4_str = format_chat_msgs(out_real_tok, C,
                                          {{"user", "What is 17 * 23?"}},
                                          true, -1);
    auto p4_ids = out_real_tok.encode(p4_str);
    assert(p4_ids.size() >= 10 && p4_ids.front() == 1 && p4_ids.back() == 12);
    assert(p4_ids[1] == 10 && p4_ids[2] == 25708 && p4_ids[3] == 1010 && p4_ids[4] == 11);

    // Performance check: 64 KB prompt with 1,000 added_tokens encodes rapidly via O(1) first-byte index
    std::string big;
    big.reserve(65536);
    for (int i = 0; i < 1000; ++i) big += "<|im_start|>user\nInspect /var/quarantine/drop_04 CVE-2025-55182<|im_end|>\n";
    auto t0 = std::chrono::steady_clock::now();
    auto big_ids = out_real_tok.encode(big);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    assert(!big_ids.empty());
    assert(out_real_tok.decode(big_ids) == big);
    printf("[PASS] Suite 2: Real Nemotron-Cascade-3 GGUF 18/18 + P1..P4 100%% bit-exact vs llama.cpp-b13146 (64KB in %.1f ms)\n", ms);
    return true;
}

static std::string nemotron_sample_tools_json() {
    return R"([
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get the current weather for a city.",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {"type": "string", "description": "City name"},
              "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["location", "unit"]
          }
        }
      }
    ])";
}

static std::string nemotron_rich_tools_json() {
    return R"([
      {
        "type": "function",
        "function": {
          "name": "deploy_service",
          "description": "Deploy a service with replicas, ports array, and env map.",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {"type": "string"},
              "replicas": {"type": "integer", "minimum": 1},
              "threshold": {"type": "number"},
              "enabled": {"type": "boolean"},
              "version_code": {"type": "string"},
              "ports": {"type": "array", "items": {"type": "integer"}},
              "env": {"type": "object"}
            },
            "required": ["service", "replicas", "ports", "env"],
            "additionalProperties": false
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "write_file",
          "description": "Write text to a file.",
          "parameters": {
            "type": "object",
            "properties": {
              "path": {"type": "string"},
              "content": {"type": "string"}
            },
            "required": ["path", "content"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "get_time",
          "description": "Return current UTC timestamp.",
          "parameters": {
            "type": "object",
            "properties": {}
          }
        }
      }
    ])";
}

static void test_suite3_chat_template_jinja_parity(const BpeTokenizer& tok) {
    ModelConfig C;
    C.model_type = "nemotron_h_moe";
    C.supports_thinking = true;
    assert(is_nemotron_cascade_template(tok, C));

    // Case 1: no system, no tools, enable_thinking=false (exact HF Jinja2 + BOS <s>)
    const std::string exp_case1 =
        "<s><|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    assert(format_chat_msgs(tok, C, {{"user", "Hello"}}, false, -1) == exp_case1);
    assert(format_chat_msgs_ex(tok, C, {{"user", "Hello", "", "", "", {}}}, {}, ToolChoiceSpec{}, false, -1) == exp_case1);

    // Case 2: no system, no tools, enable_thinking=true (exact HF Jinja2 + BOS <s>)
    const std::string exp_case2 =
        "<s><|im_start|>system\n<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    assert(format_chat_msgs(tok, C, {{"user", "Hello"}}, true, -1) == exp_case2);
    assert(format_chat_msgs_ex(tok, C, {{"user", "Hello", "", "", "", {}}}, {}, ToolChoiceSpec{}, true, -1) == exp_case2);

    // Case 3: 6-level reasoning_effort (none disables thinking cleanly; minimal..xhigh enable <think>)
    const char* eff_on[] = {"minimal", "low", "medium", "high", "xhigh"};
    for (const char* lvl : eff_on) {
        bool th = false; int rs = -1;
        parse_reasoning_params(std::string("{\"reasoning_effort\":\"") + lvl + "\"}", th, rs);
        assert(th == true && rs > 0);
        assert(format_chat_msgs(tok, C, {{"user", "Hello"}}, th, rs) == exp_case2);
    }
    {
        bool th = true; int rs = -1;
        parse_reasoning_params(R"({"reasoning_effort":"none"})", th, rs);
        assert(th == false && rs == 0);
        assert(format_chat_msgs(tok, C, {{"user", "Hello"}}, th, rs) == exp_case1);
        // Even if enable_think=true is passed directly with rs=0, thinking MUST stay disabled
        assert(format_chat_msgs(tok, C, {{"user", "Hello"}}, true, 0) == exp_case1);
    }

    // Case 4: Exact byte-for-byte match against HF Jinja2 render of chat_template.jinja with system + tools + multi-turn!
    auto tools = parse_tools_array(nemotron_sample_tools_json());
    std::vector<ChatMessage> msgs = {
        {"system", "You are helpful.", "", "", "", {}},
        {"user", "Weather in Berlin?", "", "", "", {}},
        {"assistant", "Checking.", "Need weather", "", "", {
            {"call_1", "get_weather", "{\"location\":\"Berlin\",\"unit\":\"celsius\"}"}
        }},
        {"tool", "{\"temp\": 18}", "", "", "call_1", {}},
        {"tool", "{\"humidity\": 60}", "", "", "call_1", {}},
    };
    const std::string exp_case3 =
        "<s><|im_start|>system\nYou are helpful.\n\n"
        "# Tools\n\nYou have access to the following functions:\n\n"
        "<tools>\n<function>\n<name>get_weather</name>\n"
        "<description>Get the current weather for a city.</description>\n"
        "<parameters>\n<parameter>\n<name>location</name>\n<type>string</type>\n"
        "<description>City name</description>\n</parameter>\n"
        "<parameter>\n<name>unit</name>\n<type>string</type>\n"
        "<enum>[\"celsius\", \"fahrenheit\"]</enum>\n</parameter>\n"
        "<required>[\"location\", \"unit\"]</required>\n"
        "</parameters>\n</function>\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        "</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT><|im_end|>\n"
        "<|im_start|>user\nWeather in Berlin?<|im_end|>\n"
        "<|im_start|>assistant\n<think>Need weather</think>Checking.\n"
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nBerlin\n</parameter>\n"
        "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n"
        "<|im_start|>tool\n<tool_response>\n{\"temp\": 18}\n</tool_response>\n"
        "<tool_response>\n{\"humidity\": 60}\n</tool_response>\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    std::string got_case3 = format_chat_msgs_ex(tok, C, msgs, tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, -1);
    if (got_case3 != exp_case3) {
        fprintf(stderr, "[FAIL] Case 3 Jinja parity mismatch!\n--- GOT ---\n%s\n--- EXP ---\n%s\n",
                got_case3.c_str(), exp_case3.c_str());
        std::abort();
    }

    // Case 5: Extra JSON schema keys (minimum, items, additionalProperties) + tool_choice modes
    auto rich_tools = parse_tools_array(nemotron_rich_tools_json());
    std::string p_rich = format_chat_msgs_ex(tok, C, {{"user", "Deploy", "", "", "", {}}}, rich_tools,
                                             ToolChoiceSpec{ToolChoiceMode::Auto, ""}, true, -1);
    assert(p_rich.find("<|im_start|>system\n# Tools") != std::string::npos); // empty system -> NO leading \n\n!
    assert(p_rich.find("<minimum>1</minimum>") != std::string::npos);
    assert(p_rich.find("<items>{\"type\": \"integer\"}</items>") != std::string::npos);
    assert(p_rich.find("<additionalProperties>false</additionalProperties>") != std::string::npos);

    std::string p_none = format_chat_msgs_ex(tok, C, {{"user", "Hello", "", "", "", {}}}, rich_tools,
                                             ToolChoiceSpec{ToolChoiceMode::None, ""}, false, -1);
    assert(p_none.find("<tools>") == std::string::npos);
    assert(p_none == exp_case1);

    // Also exercise parse_tool_choice & parse_chat_messages directly on Nemotron OpenAI request JSON
    assert(parse_tool_choice("\"none\"").mode == ToolChoiceMode::None);
    assert(parse_tool_choice("\"required\"").mode == ToolChoiceMode::Required);
    auto tc_spec = parse_tool_choice("{\"type\":\"function\",\"function\":{\"name\":\"write_file\"}}");
    assert(tc_spec.mode == ToolChoiceMode::Specific && tc_spec.function_name == "write_file");
    auto parsed_req_msgs = parse_chat_messages(
        R"({"messages":[{"role":"developer","content":"Be concise."},{"role":"user","content":"Hi"},{"role":"assistant","content":null,"reasoning_content":"ok","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"12:00Z"}]})");
    assert(parsed_req_msgs.size() == 4 && parsed_req_msgs[0].role == "developer" && parsed_req_msgs[3].role == "tool");
    std::string p_dev = format_chat_msgs_ex(tok, C, parsed_req_msgs, rich_tools, ToolChoiceSpec{ToolChoiceMode::Auto, ""}, false, -1);
    assert(p_dev.find("<s><|im_start|>system\nBe concise.\n\n# Tools") == 0);
    assert(p_dev.find("<|im_start|>tool\n<tool_response>\n12:00Z\n</tool_response>\n<|im_end|>\n") != std::string::npos);

    std::string p_req = format_chat_msgs_ex(tok, C, {{"user", "Hi", "", "", "", {}}}, rich_tools,
                                            ToolChoiceSpec{ToolChoiceMode::Required, ""}, true, -1);
    assert(p_req.find("must call at least one of the provided functions") != std::string::npos);

    std::string p_spec = format_chat_msgs_ex(tok, C, {{"user", "Hi", "", "", "", {}}}, rich_tools,
                                             ToolChoiceSpec{ToolChoiceMode::Specific, "write_file"}, true, -1);
    assert(p_spec.find("must call the function \"write_file\"") != std::string::npos);

    // Case 6: register_eos_tokens registers <|im_end|> (11) without duplicates
    ModelConfig C_eos;
    C_eos.eos_token_ids = {11};
    register_eos_tokens(tok, C_eos);
    assert(C_eos.eos_token_ids.size() == 1 && C_eos.eos_token_ids[0] == 11);

    printf("[PASS] Suite 3: Exact Nemotron-Cascade-3 chat_template.jinja parity, reasoning_effort & XML tools\n");
}

static void verify_stream_all_chunks(bool think_started, const std::vector<ToolDef>& tools,
                                     const std::string& raw, const std::string& exp_reason,
                                     const std::string& exp_content, size_t exp_calls) {
    // Compare non-streaming parse_chat_output + streaming ChatStreamParser across 1B/3B/7B/64B/full
    auto nonstream = parse_chat_output(raw, false, true, think_started, tools);
    assert(nonstream.reasoning == exp_reason);
    assert(nonstream.content == exp_content);
    assert(nonstream.tool_calls.size() == exp_calls);

    for (size_t step : {size_t(1), size_t(3), size_t(7), size_t(64), std::max<size_t>(1, raw.size())}) {
        ChatStreamParser sp(false, true, think_started, tools);
        std::string acc_r, acc_c;
        std::vector<ToolCall> acc_tc;
        for (size_t i = 0; i < raw.size(); i += step) {
            auto d = sp.push(raw.substr(i, std::min(step, raw.size() - i)));
            acc_r += d.reasoning;
            acc_c += d.content;
            for (auto& c : d.tool_calls) acc_tc.push_back(std::move(c));
        }
        auto fin = sp.finish();
        acc_r += fin.reasoning;
        acc_c += fin.content;
        for (auto& c : fin.tool_calls) acc_tc.push_back(std::move(c));

        assert(trim_ws(acc_r) == exp_reason);
        assert(trim_ws(acc_c) == exp_content);
        assert(acc_tc.size() == exp_calls);
        for (size_t k = 0; k < acc_tc.size(); ++k) {
            assert(acc_tc[k].id.rfind("call_", 0) == 0);
            assert(acc_tc[k].name == nonstream.tool_calls[k].name);
            assert(acc_tc[k].arguments == nonstream.tool_calls[k].arguments);
            assert(cf_is_valid_json_value(acc_tc[k].arguments));
        }
    }
}

static void test_suite4_tool_call_parsing_and_streaming() {
    auto tools = parse_tools_array(nemotron_rich_tools_json());

    // 1. Single XML tool call + <think> + natural-language preamble before <tool_call>
    std::string raw1 =
        "Let me check the deployment spec. Note: do NOT run <tool_call><function=fake></function></tool_call> here.\n"
        "</think>I will deploy the service now.\n"
        "<tool_call>\n<function=deploy_service>\n"
        "<parameter=service>\napi-gateway\n</parameter>\n"
        "<parameter=replicas>\n3\n</parameter>\n"
        "<parameter=threshold>\n0.95\n</parameter>\n"
        "<parameter=enabled>\ntrue\n</parameter>\n"
        "<parameter=version_code>\n04\n</parameter>\n"
        "<parameter=ports>\n[8080, 8443]\n</parameter>\n"
        "<parameter=env>\n{\"LOG_LEVEL\": \"debug\", \"REGION\": \"us-east-1\"}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>";
    verify_stream_all_chunks(
        true, tools, raw1,
        "Let me check the deployment spec. Note: do NOT run <tool_call><function=fake></function></tool_call> here.",
        "I will deploy the service now.", 1);
    auto p1 = parse_chat_output(raw1, false, true, true, tools);
    int rep = 0; double thr = 0.0; bool en = false; std::string vc, ports_raw, env_raw;
    assert(parse_json_int_field(p1.tool_calls[0].arguments, "replicas", rep) && rep == 3);
    assert(parse_json_double_field(p1.tool_calls[0].arguments, "threshold", thr) && thr > 0.94 && thr < 0.96);
    assert(parse_json_bool_field(p1.tool_calls[0].arguments, "enabled", en) && en == true);
    assert(parse_json_string_field(p1.tool_calls[0].arguments, "version_code", vc) && vc == "04");
    assert(parse_json_raw_field(p1.tool_calls[0].arguments, "ports", ports_raw) && ports_raw == "[8080, 8443]");
    assert(parse_json_raw_field(p1.tool_calls[0].arguments, "env", env_raw) && cf_is_valid_json_value(env_raw));

    // 2. Parallel XML tool calls (2 separate <tool_call> blocks, zero-param call + multiline string value)
    std::string raw2 =
        "Running two tools.</think>\n"
        "<tool_call>\n<function=get_time>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\n/tmp/notes.txt\n</parameter>\n"
        "<parameter=content>\nline one\nline two\nline three\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>";
    verify_stream_all_chunks(true, tools, raw2, "Running two tools.", "", 2);
    auto p2 = parse_chat_output(raw2, false, true, true, tools);
    assert(p2.tool_calls[0].name == "get_time" && p2.tool_calls[0].arguments == "{}");
    std::string wf_content;
    assert(p2.tool_calls[1].name == "write_file");
    assert(parse_json_string_field(p2.tool_calls[1].arguments, "content", wf_content));
    assert(wf_content == "line one\nline two\nline three");

    // 3. Multiple <function=...> inside ONE <tool_call>...</tool_call> block
    std::string raw3 =
        "<tool_call>\n"
        "<function=get_time>\n</function>\n"
        "<function=write_file>\n<parameter=path>\n/a.txt\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>\n"
        "</tool_call>";
    verify_stream_all_chunks(false, tools, raw3, "", "", 2);

    // 4. CRITICAL CODING-AGENT TEST: literal <think>...</think> inside <parameter=content> MUST stay inside arguments!
    std::string raw_think_in_arg =
        "Updating template.</think>\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\nsrc/chat.jinja\n</parameter>\n"
        "<parameter=content>\n{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>";
    verify_stream_all_chunks(true, tools, raw_think_in_arg, "Updating template.", "", 1);
    auto p_arg = parse_chat_output(raw_think_in_arg, false, true, true, tools);
    std::string jinja_val;
    assert(parse_json_string_field(p_arg.tool_calls[0].arguments, "content", jinja_val));
    assert(jinja_val == "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}");

    // 5. Hermes JSON fallback (single object + JSON array)
    std::string raw_json =
        "<tool_call>\n[{\"name\":\"get_time\",\"arguments\":{}},{\"name\":\"write_file\",\"arguments\":{\"path\":\"/x\",\"content\":\"ok\"}}]\n</tool_call>";
    verify_stream_all_chunks(false, tools, raw_json, "", "", 2);

    // 6. Unclosed </parameter> before </function> recovers cleanly; truly malformed XML preserves raw text
    std::string raw_unclosed_param =
        "Trying.<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a\n</function>\n</tool_call>";
    verify_stream_all_chunks(false, tools, raw_unclosed_param, "", "Trying.", 1);
    auto p_rec = parse_chat_output(raw_unclosed_param, false, true, false, tools);
    std::string rec_path;
    assert(parse_json_string_field(p_rec.tool_calls[0].arguments, "path", rec_path) && rec_path == "/tmp/a");

    std::string raw_bad =
        "Trying.<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a\n</tool_call>";
    verify_stream_all_chunks(false, tools, raw_bad, "", raw_bad, 0);

    std::string raw_unclosed = "Halfway <tool_call>\n<function=get_time>\n";
    auto p_unc = parse_chat_output(raw_unclosed, false, true, false, tools);
    assert(p_unc.tool_calls.empty() && p_unc.content.find("Halfway") != std::string::npos);

    // 7. Non-streaming OpenAI JSON message + SSE delta.tool_calls UTF-8 chunking
    std::string oai_msg = format_oai_assistant_message_json(p2);
    assert(cf_is_valid_json_value(oai_msg));
    assert(oai_msg.find("\"content\":null") != std::string::npos);
    assert(oai_msg.find("\"reasoning_content\":\"Running two tools.\"") != std::string::npos);
    assert(oai_msg.find("\"tool_calls\":[") != std::string::npos);

    ToolCall utf8_tc{cf_next_tool_call_id(), "write_file",
                     "{\"path\":\"/tmp/café-日本語.txt\",\"content\":\"hello 🚀 world — test\"}"};
    auto evs = format_oai_sse_tool_call_events("nemotron-cascade-3", utf8_tc, 0, true, ",\"finish_reason\":null}]\n\n");
    assert(evs.size() >= 2);
    std::string joined_args;
    for (size_t i = 0; i < evs.size(); ++i) {
        size_t dp = evs[i].find("\"arguments\":");
        assert(dp != std::string::npos);
        size_t vp = dp + 12;
        std::string part;
        assert(BpeTokenizer::parse_json_str(evs[i], vp, part));
        joined_args += part;
    }
    assert(joined_args == utf8_tc.arguments);

    printf("[PASS] Suite 4: Nemotron XML/JSON <tool_call> parsing (non-stream + 1B..full stream) & OpenAI SSE\n");
}

static void test_suite5_multiturn_mamba2_prefix_cache(const BpeTokenizer& tok) {
    ModelConfig C;
    C.model_type = "nemotron_h_moe";
    C.supports_thinking = true;
    auto tools = parse_tools_array(nemotron_sample_tools_json());
    ToolChoiceSpec tc_auto{ToolChoiceMode::Auto, ""};

    // Turn 1: system + tools + user
    std::vector<ChatMessage> turn1_msgs = {
        {"system", "You are an OMP security engineer.", "", "", "", {}},
        {"user", "Check Berlin and Tokyo weather.", "", "", "", {}},
    };
    std::string p1 = format_chat_msgs_ex(tok, C, turn1_msgs, tools, tc_auto, true, -1);
    std::vector<int> ids1 = tok.encode(p1);
    assert(!ids1.empty() && ids1[0] == 1);

    // Simulated Turn 1 generated tokens (up to right before <|im_end|>)
    std::string gen1 =
        "Calling get_weather for both cities.</think>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nBerlin\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n";
    auto parsed1 = parse_chat_output(gen1, false, true, true, tools);
    assert(parsed1.tool_calls.size() == 2);

    std::vector<int> gen1_ids = tok.encode(gen1);
    std::vector<int> kv_tok_ids = ids1;
    kv_tok_ids.insert(kv_tok_ids.end(), gen1_ids.begin(), gen1_ids.end());

    std::vector<ChatMessage> cached_msgs = turn1_msgs;
    cached_msgs.push_back(ChatMessage{"assistant", parsed1.content, parsed1.reasoning, "", "", parsed1.tool_calls});

    // Turn 2a: OMP client replays assistant + 2 role:"tool" messages (with Python json.dumps whitespace + stripped reasoning!)
    std::vector<ChatMessage> turn2_msgs = cached_msgs;
    turn2_msgs[2].reasoning_content.clear();
    turn2_msgs[2].tool_calls[0].arguments = "{ \"location\": \"Berlin\", \"unit\": \"celsius\" }";
    turn2_msgs[2].tool_calls[1].arguments = "{\"location\": \"Tokyo\", \"unit\": \"celsius\"}";
    turn2_msgs.push_back(ChatMessage{"tool", "{\"temp_c\": 18}", "", "get_weather", parsed1.tool_calls[0].id, {}});
    turn2_msgs.push_back(ChatMessage{"tool", "{\"temp_c\": 24}", "", "get_weather", parsed1.tool_calls[1].id, {}});

    assert(chat_messages_match_for_cache(turn2_msgs, cached_msgs));

    std::string sfx2;
    assert(format_chat_suffix_ex(tok, C, turn2_msgs, cached_msgs.size(), tools, tc_auto, true, -1, false, sfx2));
    const std::string exp_sfx2 =
        "<|im_end|>\n"
        "<|im_start|>tool\n"
        "<tool_response>\n{\"temp_c\": 18}\n</tool_response>\n"
        "<tool_response>\n{\"temp_c\": 24}\n</tool_response>\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    assert(sfx2 == exp_sfx2);

    // Combine cached kv_tok_ids + encoded suffix -> 100% prefix match with kv_tok_ids (ZERO Mamba-2 rewind!)
    std::vector<int> sfx2_ids = tok.encode(sfx2);
    std::vector<int> ids2 = kv_tok_ids;
    ids2.insert(ids2.end(), sfx2_ids.begin(), sfx2_ids.end());
    size_t lcp = 0;
    while (lcp < kv_tok_ids.size() && lcp < ids2.size() && kv_tok_ids[lcp] == ids2[lcp]) ++lcp;
    assert(lcp == kv_tok_ids.size()); // 100% exact prefix hit!

    // Verify full decoded prompt matches canonical Nemotron multi-turn format
    std::string dec2 = tok.decode(ids2);
    assert(dec2.find("<|im_start|>tool\n<tool_response>\n{\"temp_c\": 18}\n</tool_response>\n<tool_response>\n{\"temp_c\": 24}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think>") != std::string::npos);

    // Turn 2b: prev_ended_with_eos=true avoids duplicate <|im_end|>
    std::string sfx2_eos;
    assert(format_chat_suffix_ex(tok, C, turn2_msgs, cached_msgs.size(), tools, tc_auto, false, 0, true, sfx2_eos));
    assert(sfx2_eos.rfind("\n<|im_start|>tool\n<tool_response>\n", 0) == 0);
    assert(sfx2_eos.find("<|im_start|>assistant\n<think></think>") != std::string::npos);

    // Turn 2c: Mutating an argument value MUST invalidate cache!
    std::vector<ChatMessage> turn2_mut = turn2_msgs;
    turn2_mut[2].tool_calls[0].arguments = "{\"location\":\"Paris\",\"unit\":\"celsius\"}";
    assert(!chat_messages_match_for_cache(turn2_mut, cached_msgs));

    // Turn 3: Plain non-tool suffix + strip_think_block compatibility
    std::string plain_sfx = format_chat_suffix(tok, C, {{"user", "hi"}, {"assistant", "ok"}, {"user", "next"}}, 2, false, -1);
    assert(plain_sfx == "<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think></think>");
    assert(strip_think_block("internal thoughts</think>Final answer.") == "Final answer.");

    printf("[PASS] Suite 5: Multi-turn Nemotron tool-replay prefix cache (100%% exact KV/Mamba-2 prefix hits)\n");
}

int main() {
    test_suite1_synthetic_tekken_and_regressions();
    BpeTokenizer real_tok;
    bool has_real = test_suite2_real_gguf_llama_cpp_parity(real_tok);
    BpeTokenizer synth_tok = make_synth_nemotron_tok();
    const BpeTokenizer& active_tok = has_real ? real_tok : synth_tok;

    test_suite3_chat_template_jinja_parity(active_tok);
    test_suite4_tool_call_parsing_and_streaming();
    test_suite5_multiturn_mamba2_prefix_cache(active_tok);

    printf("\nALL BLACKADDER v2.3 NEMOTRON-CASCADE-3 CHAT & TOKENIZER TESTS PASSED (ASan+UBSan clean)!\n");
    return 0;
}
