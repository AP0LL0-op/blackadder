# BLACKADDER v2.2 — Phoenix Bouncer Drop-In Contract & 256K QSA Guide

This document specifies the verified drop-in contract between **BLACKADDER v2.2** (`orochi`) and **Phoenix Bouncer** (`$HOME/.phoenix/bin/bouncer.py` + `phoenix-models`) without modifying live Bouncer, plus the verified 64K / 128K / 256K VRAM scaling budgets on a 16 GiB AMD RX 6800 XT (`15.52 GiB` usable VRAM).

---

## 1. Verified Phoenix Bouncer Contract

Audited read-only against `bouncer.py` and `phoenix-models`:

| Contract Area | Exact Bouncer Behavior | BLACKADDER v2.2 Requirement / Status |
|---|---|---|
| **Process Discovery** | Scans `/proc/<pid>/exe` via `Path(...).resolve().name == "llama-server"`. Symlinks are dereferenced by `.resolve()`! | Install or **hardlink** the compiled binary as `llama-server` (e.g. `ln build/orochi <BIN_DIR>/llama-server` or `cp`), **never** a symlink to `orochi`. |
| **Cmdline Matching** | Parses `/proc/<pid>/cmdline` for space-separated `-m <path>` and `--port <N>`. Matches running model by exact path or **GGUF basename** (`Path(cfg["model"]).name == Path(arg).name`). | Always pass space-separated `-m <model.gguf>` and `--port <N>`. If launched via a wrapper script, use `exec` so the child PID owns the process group (`PGID == PID`). |
| **GPU Selection** | Passes `--main-gpu 0` alongside environment `GGML_VK_VISIBLE_DEVICES=1` (where physical GPU `0` is an iGPU and `1` is the discrete RX 6800 XT). | `orochi::bouncer::resolve_vk_device_index(...)` maps `--main-gpu K` through `GGML_VK_VISIBLE_DEVICES` (so `GGML_VK_VISIBLE_DEVICES=1` + `--main-gpu 0` resolves to physical device **`1`**, avoiding the iGPU trap). Explicit `--gpu` / `OROCHI_GPU` overrides directly. |
| **CLI Compatibility** | Passes llama-server flags: `-m`, `--port`, `--host`, `--alias`, `-c`/`--ctx-size`, `-t`, `-tb`, `-ngl`, `-ctk`, `-ctv`, `-fa`, `-np`, `-ncmoe`, `-b`, `-ub`, `-fit`, `-ot`, `--jinja`, `--kv-unified`, `--load-mode`, `--lazy-mode`, `--spec-draft-n-max`, `--reasoning`, `--reasoning-budget`, `--mmproj`, `--no-mmproj`, `--no-mmproj-offload`, `--image-min-tokens`, `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--repeat-penalty`. | All flags parsed cleanly by `orochi::bouncer::parse_bouncer_cli_flag(...)` in `src/server/bouncer_compat.hpp` (including both `--flag val` and `--flag=val` forms). |
| **Readiness Probe** | `port_up(port)` polls `GET http://127.0.0.1:<port>/v1/models` expecting HTTP `200`; `phoenix-models` additionally checks `"model" in body.lower() or "gguf" in body.lower()`. | `GET /v1/models` returns HTTP `200` with `{"object":"list","data":[{"id":...,"object":"model",...}]}` (deduplicated, with `meta.n_ctx_train`). |
| **Health / Props / Slots** | `GET /health` -> `200 {"status":"ok",...}` when loaded, `503 {"status":"loading model",...}` while loading/switching. `GET /props` and `GET /slots` follow llama-server JSON schema. | Implemented in `http_server.hpp` and mirrored as pure testable formatters in `src/server/bouncer_compat.hpp`. |
| **Identity Priming** | `prime_identity()` sends `POST /v1/chat/completions` **without** a `"model"` field in the JSON body. | Already handled cleanly by `http_server.hpp` (defaults to the active loaded model). |
| **Graceful Shutdown** | `kill_tree()` sends `SIGTERM` to the process group (`os.killpg(pgid, SIGTERM)`), waits up to `25s` (`STOP_GRACE_S`), checks `!port_up(port)` (`10s`), then waits for VRAM settle (`30s`). | `orochi::bouncer::install_signal_handlers()` + `wait_socket_readable(srv, 200)` break out of the accept loop immediately on `SIGTERM`/`SIGINT`, cancel any active generation job, close the listening socket, and invoke `teardown_vulkan_engine(*eng_ptr)` (`<0.2s`, `0.0000 GiB` VRAM leak). |

---

## 2. Zero-Edit Drop-In Launch Invocation

To test or run BLACKADDER v2.2 as a drop-in replacement for `llama-server` without modifying `bouncer.py`:

```bash
# 1. Stage binary as a real file or hardlink named `llama-server` (NOT a symlink!)
mkdir -p "$HOME/blackadder-vk"
cp -f build/orochi "$HOME/blackadder-vk/llama-server"

# 2. Example drop-in launch matching Bouncer's exact env + flag surface (256K QSA + MTP)
GGML_VK_VISIBLE_DEVICES=1 \
  "$HOME/blackadder-vk/llama-server" \
  -m "<MODEL_DIR>/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --alias "qwen4-35b-a3b" \
  --host 0.0.0.0 --port 8099 \
  -c 262144 \
  -ngl 99 --main-gpu 0 \
  -fa on -ctk q4_0 -ctv q4_0 \
  -np 1 -t 8 -tb 8 \
  --jinja --kv-unified \
  --spec-draft-n-max 2 \
  --temp 0.6 --top-p 0.95 --top-k 20
```

> **Note for wrapper scripts:** If invoking through a shell wrapper, always terminate with `exec "$HOME/blackadder-vk/llama-server" "$@"` so `SIGTERM` sent to the process group reaches `llama-server` directly and `/proc/<pid>/exe` resolves to `llama-server`.

---

## 3. Coordinator Merge Hookup (`src/main.cpp` + `src/server/http_server.hpp`)

All Bouncer helpers are isolated in `src/server/bouncer_compat.hpp` to avoid merge collisions across parallel lanes. Wire them in 2 tiny edits during final integration:

### A) `src/main.cpp`
```cpp
#include "server/bouncer_compat.hpp"
// 1. Replace `if (!has_explicit_gpu && main_gpu_idx >= 0) cli_gpu_idx = main_gpu_idx;` with:
cli_gpu_idx = orochi::bouncer::resolve_vk_device_index(
    cli_gpu_idx, has_explicit_gpu, main_gpu_idx, std::getenv("GGML_VK_VISIBLE_DEVICES"));
// 2. Declare `orochi::bouncer::CompatCliOptions bouncer_opt;` before the CLI loop, and add final `else if`:
else if (orochi::bouncer::parse_bouncer_cli_flag(argc, argv, i, bouncer_opt)) {
    compat_ignored = bouncer_opt.compat_accepted;
}
// 3. After the CLI loop:
if (bouncer_opt.no_mmproj) mmproj_path.clear();
if (bouncer_opt.has_mtp_draft) { mtp_draft = bouncer_opt.mtp_draft_max; if (mtp_draft == 0) no_mtp = true; }
if (bouncer_opt.has_reasoning && !has_cli_reasoning) { has_cli_reasoning = true; default_think = bouncer_opt.default_think; }
```

### B) `src/server/http_server.hpp` (`run_http_server_managed`)
```cpp
#include "bouncer_compat.hpp"
// 1. After `signal(SIGPIPE, SIG_IGN);`:
orochi::bouncer::install_signal_handlers();
// 2. Replace `while (true) { oro_sock_t cli = accept(srv, nullptr, nullptr);` with:
while (!orochi::bouncer::shutdown_requested()) {
    int rdy = orochi::bouncer::wait_socket_readable(srv, 200);
    if (rdy == 0) continue;
    if (rdy < 0) break;
    oro_sock_t cli = accept(srv, nullptr, nullptr);
// 3. After the accept loop exits:
if (bg_worker.joinable()) { bg.cancel_req.store(true); bg_worker.join(); }
oro_close_sock(srv);
if (eng_ptr) { teardown_vulkan_engine(*eng_ptr); eng_ptr.reset(); }
```

---

## 4. Verified 64K / 128K / 256K VRAM Budgets (RX 6800 XT · `15.52 GiB` Usable)

Computed by `KvVault::plan_context_vram(...)` and `KvVault::estimate_moe_hot_experts(...)` (verified in `tests/test_qsa_256k.cpp`):

### Qwen4-35B-A3B (QSA + MTP Active: 30 DeltaNet + 11 FullAttn, `D=256`, `n_kv=2`, `kpool=4`, `top_pools=512`, S8 Backbone)

| Context (`max_ctx`) | QSA Pools | 4-bit S4 KV (11L) | QSA `pool_k` + Scratch | VRAM Reserve | Weight Budget | Hot Experts / Layer (of 256) | MTP Hot Experts | Est. Peak VRAM | Headroom |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **65,536 (64K)** | 16,384 | `396.0 MiB` | `44.3 MiB` | `1,007.3 MiB` | `14,848 MiB` | **192 / 256** | 256 / 256 | `~14.77 GiB` | `0.75 GiB` |
| **131,072 (128K)** | 32,768 | `792.0 MiB` | `88.4 MiB` | `1,447.4 MiB` | `14,400 MiB` | **185 / 256** | 256 / 256 | `~14.78 GiB` | `0.74 GiB` |
| **262,144 (256K)** | 65,536 | `1,584.0 MiB` | `176.5 MiB` | `2,327.5 MiB` | `13,504 MiB` | **170 / 256** | 256 / 256 | `~14.78 GiB` | `0.74 GiB` |
| **262,144 + mmproj** | 65,536 | `1,584.0 MiB` | `176.5 MiB` | `2,967.5 MiB` | `12,864 MiB` | **160 / 256** | 256 / 256 | `~14.80 GiB` | `0.72 GiB` |

- **QSA / KV-Vault Safety**: QSA sparse pools index absolute KV positions (`p * 4`). `plan_context_vram` strictly forbids activating `kv_vault` on QSA models (even if `OROCHI_KV_VAULT=1` is set); at `>= 512K` or on 8 GiB GPUs, KV cleanly offloads to contiguous Zero-Copy host memory (`kv_on_host=true`) while preserving exact QSA pool indexing and Vulkan `maxStorageBufferRange` (`<= 3800 MiB`) / `uint32_t` bounds.
- **64K Zero-Regression Guarantee**: `weight_budget` at 64K matches the baseline `14,848 MiB` (`14,656 MiB` at `15.30 GiB`) so existing `.cache` blobs hit with zero rebuild and zero throughput regression.

### Muse-Glimmer-1.5-30B (Dense Hybrid: 39 SWA `win=2048` + 13 Global, `D=128`, `n_kv=2`, 4-bit S4)

| Context (`max_ctx`) | SWA KV (39L) | Global KV (13L) | Total 4-bit S4 KV | 4-bit Weights + GPU LM | Est. Peak VRAM | Residency |
|---:|---:|---:|---:|---:|---:|---|
| **65,536 (64K)** | `22.6 MiB` | `234.0 MiB` | `256.6 MiB` (`0.25 GiB`) | `12.73 GiB` | `~13.02 GiB` | **52 / 52 layers 100% GPU** |
| **131,072 (128K)** | `22.6 MiB` | `468.0 MiB` | `490.6 MiB` (`0.48 GiB`) | `12.73 GiB` | `~13.25 GiB` | **52 / 52 layers 100% GPU** |
| **262,144 (256K)** | `22.6 MiB` | `936.0 MiB` | `958.6 MiB` (`0.94 GiB`) | `12.73 GiB` | `~13.72 GiB` | **52 / 52 layers 100% GPU** (`1.80 GiB` headroom) |
