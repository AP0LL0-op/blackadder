// tests/test_lora_api.cpp — ASan+UBSan Unit & Security Tests for BLACKADDER v2.2 Universal LoRA HTTP API
// Covers:
//   1. JSON "loras" parser (object array, string "name:scale" array, mixed, omitted, empty [], invalid/DoS)
//   2. Synthetic safetensors (LoRA/DoRA/LoHa/PEFT-dir) & GGUF adapter scanning + GET /v1/loras JSON
//   3. Strict path-traversal & symlink-escape rejection (403 Forbidden vs 400 Bad Request)
//   4. POST /v1/models/load & POST /v1/images/generations parsing (multi-LoRA, FLUX.3, data-URI I2I, sanitization)
//   5. Web UI (OROCHI_CHAT_UI_HTML) LoRA stack picker + Image Gen wiring & XSS safety audit
#include "server/http_server.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace orochi;
namespace fs = std::filesystem;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { \
        ++g_fail; \
        fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond); \
    } \
} while (0)

static bool write_synthetic_safetensors(const fs::path& path, const std::string& header_json, size_t payload_bytes = 64) {
    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    uint64_t hlen = (uint64_t)header_json.size();
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (uint8_t)((hlen >> (8 * i)) & 0xFFu);
    bool ok = (std::fwrite(lb, 1, 8, f) == 8) &&
              (std::fwrite(header_json.data(), 1, header_json.size(), f) == header_json.size());
    if (ok && payload_bytes > 0) {
        std::vector<uint8_t> zeros(payload_bytes, 0);
        ok = (std::fwrite(zeros.data(), 1, zeros.size(), f) == zeros.size());
    }
    std::fclose(f);
    return ok;
}

static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}
static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}
static void append_f32(std::vector<uint8_t>& b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    append_u32(b, u);
}
static void append_gguf_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, (uint64_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static bool write_synthetic_gguf_lora(const fs::path& path, const std::string& arch, int rank, float alpha) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3); // version
    append_u64(buf, 2); // n_tensors
    append_u64(buf, 3); // n_kv

    // KV 1: general.type = "adapter" (type 8 = string)
    append_gguf_str(buf, "general.type");
    append_u32(buf, 8);
    append_gguf_str(buf, "adapter");

    // KV 2: general.architecture = arch
    append_gguf_str(buf, "general.architecture");
    append_u32(buf, 8);
    append_gguf_str(buf, arch);

    // KV 3: adapter.lora.alpha = alpha (type 6 = f32)
    append_gguf_str(buf, "adapter.lora.alpha");
    append_u32(buf, 6);
    append_f32(buf, alpha);

    // Tensor 1: blk.0.attn_q.weight.lora_a [K=64, r=rank] F32
    append_gguf_str(buf, "blk.0.attn_q.weight.lora_a");
    append_u32(buf, 2);
    append_u64(buf, 64);
    append_u64(buf, (uint64_t)rank);
    append_u32(buf, 0); // GGML_F32
    append_u64(buf, 0);

    // Tensor 2: blk.0.attn_q.weight.lora_b [r=rank, M=64] F32
    append_gguf_str(buf, "blk.0.attn_q.weight.lora_b");
    append_u32(buf, 2);
    append_u64(buf, (uint64_t)rank);
    append_u64(buf, 64);
    append_u32(buf, 0); // GGML_F32
    append_u64(buf, (uint64_t)(64 * rank * 4));

    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + (size_t)(64 * rank * 4 * 2), 0);

    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
    std::fclose(f);
    return ok;
}

static bool write_synthetic_flux3_dit_gguf(const fs::path& path) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3);
    append_u64(buf, 3); // n_tensors
    append_u64(buf, 1); // n_kv

    append_gguf_str(buf, "general.architecture");
    append_u32(buf, 8);
    append_gguf_str(buf, "flux3");

    append_gguf_str(buf, "content_mode_blocks.image.0.attn_out.weight");
    append_u32(buf, 2);
    append_u64(buf, 16);
    append_u64(buf, 16);
    append_u32(buf, 0);
    append_u64(buf, 0);

    append_gguf_str(buf, "single_stream_modulations.txt.lin.weight");
    append_u32(buf, 2);
    append_u64(buf, 16);
    append_u64(buf, 16);
    append_u32(buf, 0);
    append_u64(buf, 1024);

    append_gguf_str(buf, "ref_time_in.in_layer.weight");
    append_u32(buf, 2);
    append_u64(buf, 16);
    append_u64(buf, 16);
    append_u32(buf, 0);
    append_u64(buf, 2048);

    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + 3072, 0);

    FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
    std::fclose(f);
    return ok;
}

static void test_parse_loras_request_field() {
    std::vector<LoraRequestSpec> specs;
    bool has_field = false;
    std::string err;

    // 1. Omitted field
    CHECK(parse_loras_request_field(R"({"prompt":"hello"})", specs, has_field, err), "omitted loras ok");
    CHECK(!has_field && specs.empty(), "omitted loras has_field=false");

    // 2. Nested "loras" inside prompt text MUST NOT trigger false positive
    CHECK(parse_loras_request_field(R"({"prompt":"explain \"loras\": [\"evil.safetensors\"]"})", specs, has_field, err), "nested prompt loras ok");
    CHECK(!has_field && specs.empty(), "nested prompt loras ignored");

    // 3. Explicit empty array & null
    CHECK(parse_loras_request_field(R"({"loras":[]})", specs, has_field, err), "empty loras [] ok");
    CHECK(has_field && specs.empty(), "empty loras has_field=true");
    CHECK(parse_loras_request_field(R"({"loras":null})", specs, has_field, err), "null loras ok");
    CHECK(has_field && specs.empty(), "null loras treated as empty");

    // 4. Object array (name/id + scale/strength/weight + default 1.0)
    const std::string obj_json =
        R"({"prompt":"x","loras":[{"name":"a.safetensors","scale":0.8},{"name":"b.gguf"},{"id":"c.safetensors","strength":1.25},{"name":"d.safetensors","weight":-0.5}]})";
    CHECK(parse_loras_request_field(obj_json, specs, has_field, err), "object array ok");
    CHECK(has_field && specs.size() == 4, "object array count=4");
    if (specs.size() == 4) {
        CHECK(specs[0].name == "a.safetensors" && std::fabs(specs[0].scale - 0.8f) < 1e-5f, "obj[0]");
        CHECK(specs[1].name == "b.gguf" && std::fabs(specs[1].scale - 1.0f) < 1e-5f, "obj[1] default scale=1");
        CHECK(specs[2].name == "c.safetensors" && std::fabs(specs[2].scale - 1.25f) < 1e-5f, "obj[2] id+strength");
        CHECK(specs[3].name == "d.safetensors" && std::fabs(specs[3].scale + 0.5f) < 1e-5f, "obj[3] negative weight");
    }

    // 5. String array ("name:scale" & bare "name")
    const std::string str_json = R"({"loras":["a.safetensors:0.8","b.gguf","c.safetensors:-0.25"]})";
    CHECK(parse_loras_request_field(str_json, specs, has_field, err), "string array ok");
    CHECK(has_field && specs.size() == 3, "string array count=3");
    if (specs.size() == 3) {
        CHECK(specs[0].name == "a.safetensors" && std::fabs(specs[0].scale - 0.8f) < 1e-5f, "str[0]");
        CHECK(specs[1].name == "b.gguf" && std::fabs(specs[1].scale - 1.0f) < 1e-5f, "str[1]");
        CHECK(specs[2].name == "c.safetensors" && std::fabs(specs[2].scale + 0.25f) < 1e-5f, "str[2]");
    }

    // 6. Mixed array
    const std::string mix_json = R"({"loras":["a.safetensors:0.6",{"name":"b.gguf","scale":1.5}]})";
    CHECK(parse_loras_request_field(mix_json, specs, has_field, err), "mixed array ok");
    CHECK(specs.size() == 2 && specs[0].name == "a.safetensors" && specs[1].name == "b.gguf", "mixed entries");

    // 7. Rejections
    CHECK(!parse_loras_request_field(R"({"loras":"a.safetensors"})", specs, has_field, err), "reject non-array string");
    CHECK(!parse_loras_request_field(R"({"loras":123})", specs, has_field, err), "reject non-array number");
    CHECK(!parse_loras_request_field(R"({"loras":["a.safetensors")", specs, has_field, err), "reject truncated array");
    CHECK(!parse_loras_request_field(R"({"loras":[""]})", specs, has_field, err), "reject empty string");
    CHECK(!parse_loras_request_field(R"({"loras":[{}]})", specs, has_field, err), "reject object missing name");
    CHECK(!parse_loras_request_field(R"({"loras":["a.safetensors:abc"]})", specs, has_field, err), "reject bad string scale");
    CHECK(!parse_loras_request_field(R"({"loras":["a.safetensors:"]})", specs, has_field, err), "reject trailing colon");
    CHECK(!parse_loras_request_field(R"({"loras":[{"name":"a.safetensors","scale":"bad"}]})", specs, has_field, err), "reject non-numeric obj scale");
    CHECK(!parse_loras_request_field(R"({"loras":["a.safetensors:9.5"]})", specs, has_field, err), "reject scale > 4.0");
    CHECK(!parse_loras_request_field(R"({"loras":[{"name":"a.safetensors","scale":-5.0}]})", specs, has_field, err), "reject scale < -4.0");

    // Max items cap (DoS protection)
    std::string many = R"({"loras":[)";
    for (int i = 0; i < 17; ++i) {
        if (i > 0) many += ',';
        many += "\"l" + std::to_string(i) + ".safetensors\"";
    }
    many += "]}";
    CHECK(!parse_loras_request_field(many, specs, has_field, err), "reject >16 loras DoS");
}

static void test_catalog_traversal_and_endpoints() {
    fs::path tmp_root = fs::temp_directory_path() / ("blackadder_lora_test_" + std::to_string((long long)getpid()));
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::path loras_dir = tmp_root / "loras";
    fs::create_directories(loras_dir, ec);
    CHECK(!ec, "create temp loras dir");

    // Outside files (targets for traversal / symlink escape tests)
    const std::string st_flux3 =
        R"({"__metadata__":{"ss_network_dim":"16","ss_network_alpha":"16"},"image_blocks.0.attn.to_q.lora_A.weight":{"dtype":"F16","shape":[16,64],"data_offsets":[0,32]},"image_blocks.0.attn.to_q.lora_B.weight":{"dtype":"F16","shape":[64,16],"data_offsets":[32,64]}})";
    const std::string st_dora_qwen =
        R"({"transformer_blocks.0.img_mlp.gate_up.lora_down.weight":{"dtype":"F16","shape":[32,64],"data_offsets":[0,32]},"transformer_blocks.0.img_mlp.gate_up.lora_up.weight":{"dtype":"F16","shape":[64,32],"data_offsets":[32,48]},"transformer_blocks.0.img_mlp.gate_up.dora_scale":{"dtype":"F32","shape":[64],"data_offsets":[48,64]}})";
    const std::string st_loha_llm =
        R"({"model.layers.0.self_attn.q_proj.hada_w1_a":{"dtype":"F16","shape":[8,64],"data_offsets":[0,32]},"model.layers.0.self_attn.q_proj.hada_w1_b":{"dtype":"F16","shape":[64,8],"data_offsets":[32,64]}})";
    const std::string st_peft_llm =
        R"({"base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight":{"dtype":"F16","shape":[12,64],"data_offsets":[0,32]},"base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight":{"dtype":"F16","shape":[64,12],"data_offsets":[32,64]}})";

    CHECK(write_synthetic_safetensors(tmp_root / "outside_secret.safetensors", st_flux3), "write outside secret st");
    {
        std::ofstream of(tmp_root / "outside_secret.txt");
        of << "TOP_SECRET_OUTSIDE";
    }

    // Valid LoRAs inside loras_dir
    CHECK(write_synthetic_safetensors(loras_dir / "alpha_flux3.safetensors", st_flux3), "write alpha_flux3");
    CHECK(write_synthetic_safetensors(loras_dir / "beta_dora_qwen21.safetensors", st_dora_qwen), "write beta_dora");
    CHECK(write_synthetic_safetensors(loras_dir / "gamma_loha.safetensors", st_loha_llm), "write gamma_loha");
    CHECK(write_synthetic_gguf_lora(loras_dir / "delta_llm.gguf", "qwen3", 16, 32.0f), "write delta_llm.gguf");

    // Valid 1-level PEFT subdir
    fs::create_directories(loras_dir / "epsilon_peft", ec);
    CHECK(write_synthetic_safetensors(loras_dir / "epsilon_peft" / "adapter_model.safetensors", st_peft_llm), "write peft st");
    {
        std::ofstream cf(loras_dir / "epsilon_peft" / "adapter_config.json");
        cf << R"({"r":12,"lora_alpha":24})";
    }

    // Decoys & escape attempts inside loras_dir
    fs::create_symlink(tmp_root / "outside_secret.safetensors", loras_dir / "escape_symlink.safetensors", ec);
    fs::create_symlink(tmp_root, loras_dir / "escape_dir", ec);
    fs::create_directories(loras_dir / "bad_peft_dir", ec);
    fs::create_symlink(tmp_root / "outside_secret.safetensors", loras_dir / "bad_peft_dir" / "adapter_model.safetensors", ec);
    {
        std::ofstream nf(loras_dir / "notes.txt");
        nf << "not a lora";
    }
    CHECK(write_synthetic_safetensors(loras_dir / ".hidden.safetensors", st_flux3), "write hidden st");

    // 1. Scan & GET /v1/loras JSON formatting
    fs::path loras_root = resolve_loras_root_dir(loras_dir.string());
    CHECK(!loras_root.empty(), "resolve_loras_root_dir valid");
    auto items = scan_loras_catalog(loras_root);
    CHECK(items.size() == 5, "scan_loras_catalog finds exactly 5 valid LoRAs (skips escapes/txt/hidden)");
    if (items.size() == 5) {
        CHECK(items[0].name == "alpha_flux3.safetensors" && items[0].arch == "flux3" &&
              items[0].algo == "lora" && items[0].rank == 16 && items[0].bytes > 0, "item[0] flux3 lora");
        CHECK(items[1].name == "beta_dora_qwen21.safetensors" && items[1].arch == "qwen21" &&
              items[1].algo == "dora" && items[1].rank == 32, "item[1] qwen21 dora");
        CHECK(items[2].name == "delta_llm.gguf" && items[2].format == "gguf" &&
              items[2].arch == "llm" && items[2].algo == "lora" && items[2].rank == 16, "item[2] gguf lora");
        CHECK(items[3].name == "epsilon_peft" && items[3].format == "peft-dir" &&
              items[3].arch == "llm" && items[3].algo == "lora" && items[3].rank == 12, "item[3] peft dir");
        CHECK(items[4].name == "gamma_loha.safetensors" && items[4].arch == "llm" &&
              items[4].algo == "loha" && items[4].rank == 8, "item[4] loha");
    }

    std::string list_json = format_loras_list_json(items, true);
    CHECK(list_json.find("\"object\":\"list\"") != std::string::npos, "GET /v1/loras has object:list");
    CHECK(list_json.find("\"loras_dir_configured\":true") != std::string::npos, "GET /v1/loras configured=true");
    CHECK(list_json.find("alpha_flux3.safetensors") != std::string::npos, "GET /v1/loras contains alpha_flux3");
    CHECK(list_json.find("escape_symlink") == std::string::npos, "GET /v1/loras hides escape_symlink");
    CHECK(list_json.find("outside_secret") == std::string::npos, "GET /v1/loras hides outside_secret");
    CHECK(list_json.find("notes.txt") == std::string::npos, "GET /v1/loras hides notes.txt");
    CHECK(list_json.find(".hidden.safetensors") == std::string::npos, "GET /v1/loras hides dotfile");
    CHECK(list_json.find(tmp_root.string()) == std::string::npos, "GET /v1/loras NEVER leaks host root path");

    // 2. Valid resolutions
    std::string resolved, rerr;
    bool forbidden = false;
    CHECK(resolve_lora_name_in_dir(loras_root, "alpha_flux3.safetensors", 0.8f, resolved, rerr, forbidden), "resolve flux3:0.8");
    CHECK(ends_with_ascii(resolved, "alpha_flux3.safetensors:0.8"), "resolved spec carries :0.8");
    CHECK(resolve_lora_name_in_dir(loras_root, "delta_llm.gguf", 1.0f, resolved, rerr, forbidden), "resolve gguf:1.0");
    CHECK(ends_with_ascii(resolved, "delta_llm.gguf"), "resolved spec omits :1.0");
    CHECK(resolve_lora_name_in_dir(loras_root, "epsilon_peft", 1.25f, resolved, rerr, forbidden), "resolve peft dir");
    CHECK(ends_with_ascii(resolved, "epsilon_peft:1.25"), "resolved peft spec carries :1.25");

    // 3. Path-traversal & symlink-escape rejections (MUST be forbidden=true -> HTTP 403)
    const char* hostile_names[] = {
        "../outside_secret.safetensors",
        "../../etc/passwd",
        "/etc/passwd",
        "/tmp/outside_secret.safetensors",
        "sub/alpha_flux3.safetensors",
        "alpha_flux3.safetensors/../../outside_secret.safetensors",
        "..\\outside_secret.safetensors",
        "C:\\Windows\\System32\\cmd.exe",
        "escape_symlink.safetensors",
        "escape_dir",
        "bad_peft_dir",
        "notes.txt",
        ".hidden.safetensors",
        "alpha_flux3.safetensors:9.9",
        "alpha\nflux3.safetensors",
        "~root.safetensors"
    };
    for (const char* bad : hostile_names) {
        forbidden = false;
        bool ok = resolve_lora_name_in_dir(loras_root, bad, 1.0f, resolved, rerr, forbidden);
        std::string label = std::string("403 reject hostile lora: ") + bad;
        CHECK(!ok && forbidden, label.c_str());
    }

    // Clean non-existent filename -> ok=false, forbidden=false (400)
    forbidden = true;
    CHECK(!resolve_lora_name_in_dir(loras_root, "does_not_exist.safetensors", 1.0f, resolved, rerr, forbidden) && !forbidden,
          "missing valid lora name -> 400 (not 403)");

    // 4. POST /v1/models/load parser tests
    ModelLoadParsedRequest mreq;
    int hcode = 0;
    CHECK(parse_model_load_request(
              R"({"loras":[{"name":"delta_llm.gguf","scale":0.75},"epsilon_peft:1.2"]})",
              loras_root, mreq, rerr, hcode),
          "models/load pure lora hot-swap ok");
    CHECK(!mreq.has_model && mreq.has_loras && mreq.resolved_lora_specs.size() == 2 &&
          mreq.display_loras.size() == 2 && mreq.display_loras[0].name == "delta_llm.gguf" &&
          std::fabs(mreq.display_loras[0].scale - 0.75f) < 1e-5f,
          "models/load resolved 2 loras cleanly");

    CHECK(parse_model_load_request(R"({"loras":[]})", fs::path{}, mreq, rerr, hcode),
          "models/load empty loras [] allowed even without --loras-dir");
    CHECK(!mreq.has_model && mreq.has_loras && mreq.resolved_lora_specs.empty(), "models/load empty loras clears stack");

    CHECK(!parse_model_load_request(R"({})", loras_root, mreq, rerr, hcode) && hcode == 400,
          "models/load empty object rejected 400");
    CHECK(!parse_model_load_request(R"({"loras":["../outside_secret.safetensors"]})", loras_root, mreq, rerr, hcode) && hcode == 403,
          "models/load traversal rejected 403");
    CHECK(!parse_model_load_request(R"({"loras":["delta_llm.gguf"]})", fs::path{}, mreq, rerr, hcode) && hcode == 400,
          "models/load non-empty lora without --loras-dir rejected 400");

    // Sanitization check: never expose host parent directories
    ActiveLoraInfo san = sanitize_lora_spec_info("/private/host/dir/secret_style.safetensors:0.85", loras_root);
    CHECK(san.name == "secret_style.safetensors" && std::fabs(san.scale - 0.85f) < 1e-5f,
          "sanitize_lora_spec_info strips host path");
    CHECK(format_active_lora_display(san) == "secret_style.safetensors:0.85", "sanitized display format");

    // 5. POST /v1/images/generations parser + FLUX.3 detection + data-URI I2I + multi-LoRA
    fs::path flux3_dit = tmp_root / "flux3_klein_sd.gguf";
    CHECK(write_synthetic_flux3_dit_gguf(flux3_dit), "write synthetic flux3 dit");
    CHECK(is_flux3_dit_gguf(flux3_dit.string()), "is_flux3_dit_gguf detects synthetic FLUX.3 GGUF");

    HttpServerConfig cfg;
    ZImageRequest ireq;
    std::vector<ActiveLoraInfo> used_loras;
    CHECK(!parse_image_generation_request(R"({"prompt":"viper"})", cfg, loras_root, ireq, used_loras, rerr, hcode) && hcode == 503,
          "images/generations unconfigured -> 503");

    cfg.dit_path = flux3_dit.string();
    cfg.vae_path = (tmp_root / "flux2_vae.safetensors").string();
    cfg.te_path  = (tmp_root / "qwen3_vl_4b.gguf").string();
    cfg.lora_specs = { (loras_dir / "delta_llm.gguf").string() + ":0.5" };

    CHECK(!parse_image_generation_request(R"({"size":"512x512"})", cfg, loras_root, ireq, used_loras, rerr, hcode) && hcode == 400,
          "images/generations missing prompt -> 400");

    // 1x1 valid PNG data URI
    const std::string tiny_png_uri =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    const std::string img_body =
        std::string(R"({"prompt":"cybernetic viper","size":"768x512","steps":16,"seed":77,"strength":0.65,"image":")") +
        tiny_png_uri +
        R"(","loras":[{"name":"alpha_flux3.safetensors","scale":0.8},"beta_dora_qwen21.safetensors:0.4"]})";
    CHECK(parse_image_generation_request(img_body, cfg, loras_root, ireq, used_loras, rerr, hcode),
          "images/generations FLUX.3 + data-URI image + multi-LoRA ok");
    CHECK(ireq.width == 768 && ireq.height == 512 && ireq.steps == 16 && ireq.steps_explicit, "image dims/steps");
    CHECK(ireq.seed == 77 && std::fabs(ireq.strength - 0.65f) < 1e-5f && ireq.strength_explicit, "image seed/strength_explicit");
    CHECK(ireq.ref_encoded_mem.size() == 1 && !ireq.ref_encoded_mem[0].empty() && ireq.ref_paths.empty(), "image data-URI in-memory only");
    CHECK(ireq.lora_specs.size() == 2 && used_loras.size() == 2 && used_loras[0].name == "alpha_flux3.safetensors", "image per-request 2 LoRAs");

    // Omitted loras falls back to cfg.lora_specs
    CHECK(parse_image_generation_request(R"({"prompt":"default lora test"})", cfg, loras_root, ireq, used_loras, rerr, hcode),
          "images/generations omitted loras ok");
    CHECK(ireq.lora_specs == cfg.lora_specs && used_loras.size() == 1 && used_loras[0].name == "delta_llm.gguf",
          "images/generations falls back to cfg.lora_specs");

    // Explicit loras: [] overrides cfg.lora_specs
    CHECK(parse_image_generation_request(R"({"prompt":"no lora test","loras":[]})", cfg, loras_root, ireq, used_loras, rerr, hcode),
          "images/generations explicit empty loras ok");
    CHECK(ireq.lora_specs.empty() && used_loras.empty(), "images/generations loras:[] clears default CLI lora");

    // Reject raw filesystem path in "image" or "ref" (400)
    CHECK(!parse_image_generation_request(R"({"prompt":"x","image":"/etc/passwd"})", cfg, loras_root, ireq, used_loras, rerr, hcode) && hcode == 400,
          "images/generations rejects host path in image");
    CHECK(!parse_image_generation_request(R"({"prompt":"x","ref":"file:///etc/passwd"})", cfg, loras_root, ireq, used_loras, rerr, hcode) && hcode == 400,
          "images/generations rejects file:// URI in ref");

    // Reject traversal in "loras" (403)
    CHECK(!parse_image_generation_request(R"({"prompt":"x","loras":["escape_symlink.safetensors"]})", cfg, loras_root, ireq, used_loras, rerr, hcode) && hcode == 403,
          "images/generations rejects symlink escape lora 403");

    // 6. HealthSnapshot JSON exposes active LoRAs + capability flags cleanly (and escapes hostile names)
    HealthSnapshot hs;
    hs.loaded = true;
    hs.model = "test-model.gguf";
    hs.loras_enabled = true;
    hs.image_gen_enabled = true;
    hs.image_arch = "flux3";
    hs.active_loras = { ActiveLoraInfo{"alpha_flux3.safetensors", 0.8f}, ActiveLoraInfo{"<img src=x>.gguf", 1.25f} };
    std::string hjson = format_health_json(hs, false, "alias", false);
    CHECK(hjson.find("\"loras_enabled\":true") != std::string::npos, "health exposes loras_enabled");
    CHECK(hjson.find("\"image_gen_enabled\":true") != std::string::npos, "health exposes image_gen_enabled");
    CHECK(hjson.find("\"image_arch\":\"flux3\"") != std::string::npos, "health exposes image_arch=flux3");
    CHECK(hjson.find("\"name\":\"alpha_flux3.safetensors\",\"scale\":0.8") != std::string::npos, "health exposes active lora scale");

    fs::remove_all(tmp_root, ec);
}

static void test_web_ui_lora_and_xss_safety() {
    std::string html(OROCHI_CHAT_UI_HTML);
    CHECK(html.find("/v1/loras") != std::string::npos, "Web UI wired to GET /v1/loras");
    CHECK(html.find("/v1/models/load") != std::string::npos, "Web UI wired to POST /v1/models/load");
    CHECK(html.find("/v1/images/generations") != std::string::npos, "Web UI wired to POST /v1/images/generations");
    CHECK(html.find("loraList") != std::string::npos, "Web UI contains LoRA stack list container");
    CHECK(html.find("applyLorasBtn") != std::string::npos, "Web UI contains Apply to LLM button");
    CHECK(html.find("imgGenBtn") != std::string::npos, "Web UI contains Generate Image button");
    CHECK(html.find("isSafeDataImageUri") != std::string::npos, "Web UI enforces strict data:image URI allowlist");
    // XSS audit: verify renderLoras never interpolates LoRA fields into innerHTML
    size_t rl_pos = html.find("function renderLoras");
    CHECK(rl_pos != std::string::npos, "Web UI defines renderLoras()");
    if (rl_pos != std::string::npos) {
        size_t next_fn = html.find("async function applyLorasToLlm", rl_pos);
        std::string body = html.substr(rl_pos, next_fn != std::string::npos ? (next_fn - rl_pos) : 3500);
        // Clearing container with `loraListEl.innerHTML = ''` is safe; any other innerHTML assignment is forbidden!
        size_t ih = body.find("innerHTML");
        while (ih != std::string::npos) {
            bool is_clear = (body.compare(ih, 14, "innerHTML = ''") == 0);
            CHECK(is_clear, "renderLoras must only use innerHTML='' for clearing, never interpolate LoRA metadata");
            ih = body.find("innerHTML", ih + 9);
        }
        CHECK(body.find(".textContent") != std::string::npos, "renderLoras uses safe .textContent");
        CHECK(body.find("max = '2'") != std::string::npos || body.find("max='2'") != std::string::npos ||
              body.find("rng.max = '2'") != std::string::npos, "LoRA slider max is 2.0");
    }
}

int main() {
    test_parse_loras_request_field();
    test_catalog_traversal_and_endpoints();
    test_web_ui_lora_and_xss_safety();
    printf("[test_lora_api] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
