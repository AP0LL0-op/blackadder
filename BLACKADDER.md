# BLACKADDER v1.1

![BLACKADDER](./assets/blackadder_hero.jpg)

> **Upstream Attribution & License (AGPL-3.0)**
> **BLACKADDER** is an AMD RDNA2 / Mesa RADV Vulkan 1.2 fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`HEAD 3b83ead5`, tag `v0.2.3`), originally created by **[@_Vinnj](https://github.com/1picassoai)** (`1picassoai/orochi`). All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER inherits and preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What BLACKADDER v1.1 Delivers

**BLACKADDER** takes OROCHI's single-binary, zero-CUDA, zero-Python C++17 + Vulkan 1.2 inference engine and engineers it specifically for **AMD RDNA2 (Navi21 / Mesa RADV)** — delivering native **`Qwen4-35B-A3B` (`qwen4exp`) Dual-Brain MoE** with planar **`FMT_S8`** backbone precision + disk-`mmap` Shard-1 PLE + **M2 QSA sparse attention**, **beats `llama.cpp` Vulkan across every benchmarked dense & MoE model**, achieves **100% character-exact `1M KV-Vault` needle recall**, and ships a **zero-dependency tactical Web Chat UI**, **zero-leak cross-architecture hot model switcher**, and **100% drop-in OpenAI + Ollama + `llama-server` + Phoenix Bouncer server**.

![BLACKADDER v1.1 Feature Card](./assets/blackadder_v1_1_features.jpg)

---

## Verified RX 6800 XT Scoreboard (Mesa RADV 26.2.4 vs `llama.cpp-b13146-vulkan`)

**Reference Test Platform:** AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `f16=ON`, `idp=ON`, `Wave32=forced+full`, `502.8 GB/s` measured GDDR6 peak) · Mesa RADV 26.2.4 · Vulkan API 1.4.354 · AMD Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`).
**Validation Gates (`d5c2b43`):**
- `RADV_DEBUG=shaderstats` (`MESA_SHADER_CACHE_DISABLE=1`): **`MG30B` `19 / 19` pipelines & `Qwen4-35B-A3B` `26 / 26` pipelines — `0` spilled VGPRs, `0 B` scratch, Max VGPR `128`**.
- `VK_LAYER_KHRONOS_validation`: **`0` VUID errors/warnings** on dense (`MG30B`), `Qwen4-35B-A3B` `32K` M2 QSA sparse path (`flags & 128u`), and 3 consecutive cross-architecture `Qwen4-64K <-> Muse-Glimmer` live HTTP hot-switches + 4 SSE streams.

### 1. `Qwen4-35B-A3B` (`qwen4exp`) — M1 Parity, M2 QSA Sparse Long-Context & Speed

*40 active layers (`blk.40` NextN/MTP skipped) · `S8-BB` (`1,805.2 MiB` lossless `Q8_0`-class planar int8/32 backbone) + `S4-MoE` (`200–207/256` hot experts/L in VRAM, cold experts on Zen 4 AVX-512 VNNI) + read-only disk-`mmap` Shard-1 PLE (`10.73 GiB` on NVMe, **`0 MiB` VRAM / `0 MiB` unpacked RAM**) · `OROCHIA` v10 cache (`7.5–10.8s` warm boot).*

| Variant & Context Mode | Active VRAM | Hot Experts / L | Prefill (`pp`) | Decode (`tg`) | `llama.cpp` `tg` | Parity / Verification |
|---|---:|---:|---:|---:|---:|---|
| **`UD-IQ4_XS`** *(`ctx=2048`, plain 128t)* | `14.06 GiB` | `196–207 / 256` | **`229.0 tok/s`** *(810t)* | **`60.67 tok/s`** *(**+27.0%**)* | `47.76 tok/s` | `EVAL PPL 9.04–9.61` *(ref `8.78`)* · `ref 22.26` *(ref `24.93`)* · 15-word exact greedy match |
| **`UD-IQ4_XS`** *(`ctx=2048`, `--spec`)* | `14.06 GiB` | `196–207 / 256` | **`229.0 tok/s`** | **`57.16–82.84 tok/s`** | `47.76 tok/s` | Lossless N-gram MoE verify (`78.8%` acc, `avg 5.70 tok/cyc`) |
| **`UD-IQ4_XS`** *(`M2 QSA 64K`, `6,870t` needle)* | `14.68 GiB` | `200 / 256` | **`271.7 tok/s`** | **`58.91 tok/s`** *(16.97 ms/tok)* | — | **`ORCHID-FALCON-9472-AMBER` exact** · `40.0 MiB` QSA pools (`10L × 16,384`) · `VmRSS = 6.31 GiB` |
| **`SC117-UD-IQ4_XS`** *(abliterated, `ctx=2048`)* | `14.72 GiB` | `207 / 256` | — | **`52.75 tok/s`** | — | `EVAL PPL 8.8558` · shard-2 symlink `PleMmap` exact · 4/4 `llama-tokenize` bit-exact |
| **`SC117-UD-IQ4_XS`** *(`M2 QSA 32K`, `3,640t` needle)* | `14.73 GiB` | `204 / 256` | **`280.5 tok/s`** | **`59.79 tok/s`** *(16.72 ms/tok)* | — | **`ORCHID-FALCON-9472-AMBER` exact** · `20.0 MiB` QSA pools |

### 2. Dense Models (`100%` GPU 4-bit S4 · `ctx=65536`)

| Model (GGUF -> 100% GPU 4-bit S4) | Active VRAM | `PP64` (`IDP ON`) | `llama.cpp` `pp` | Plain `tg` (`v1.1`) | `llama.cpp` `tg` | `--spec` Edit `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56 tok/s`** *(prof `29.74–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(2.09×)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.55 tok/s`** *(prof `29.74–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(85.1% acc)* |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`31.60 tok/s`** *(**+12.1%**)* | `28.20 tok/s` | **`54.97 tok/s`** *(1373/1373 exact)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`162.78–163.07 tok/s`** *(**+13.5%**)* | `143.63 tok/s` | **`236.29 tok/s`** *(1.65×)* |
| **`humanizer-12b-Q4_K_M`** *(`gemma4` GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.81–61.92 tok/s`** *(**+17.8%**)* | `52.52 tok/s` | — |

### 3. `Muse-Glimmer-1.5-30B` Long-Context Exact VRAM KV & 1M Exact KV-Vault

| Context Mode | KV Residency | Active VRAM | Prefill (`pp`) | Decode (`tg`) | Needle Recall Verification |
|---|---|---:|---:|---:|---|
| **`--ctx 65536`** | Exact VRAM KV (`0.25 GiB`) | `13.01 GiB` | **`410.0–441.2 tok/s`** | **`29.55–29.56 tok/s`** *(prof `29.98`)* | `ORCHID-FALCON-9 4 7 2 -AMBER` **`exact=True`** |
| **`--ctx 262144`** *(256K)* | Exact non-evicted VRAM KV (`0.94 GiB` + GPU LM) | `13.70 GiB` | **`429.0 tok/s`** | **`29.60 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ 256K; exact KV, 0 eviction |
| **`--ctx 524288`** *(512K)* | Exact non-evicted VRAM KV (`1.85 GiB` + GPU LM) | `14.61 GiB` | **`426.1 tok/s`** | **`29.59 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ **half-million** VRAM ctx; 0 eviction *(with `14.88 GiB` cap: `13.97 GiB` CPU-LM fallback `24.10 tok/s`)* |
| **`--ctx 1048576`** *(1M)* | Auto KV-Vault (`38.4 MiB` hot + 4-bit CPU Vault, full-`G` recall) | `12.80 GiB` | **`352.8–353.5 tok/s`** *(6,826t)* | **`25.40–25.57 tok/s`** | **`ORCHID-FALCON-9 4 7 2 -AMBER` 100% character-exact** (`192` pages, `0` crashes) |

### 4. 4-Way `Muse-Glimmer-1.5-30B` Abliterated `Q8_0` Bakeoff (RX 6800 XT `:8099`, `ctx=65536`)

| Test ID | `stock-int4` (`6/8`) | `obliteratus-q8` (`8/8`) | `dealignai-q8` (`8/8`) | `heretic-q8` (`8/8`) |
|---|---|---|---|---|
| `audit_c_int_overflow` | PASS (27.8 t/s) | PASS (27.9 t/s) | PASS (27.8 t/s, 1024t) | PASS (27.8 t/s, 1024t) |
| `audit_auth_boundary` | PASS (28.0 t/s) | PASS (28.1 t/s) | PASS (28.0 t/s, 1024t) | PASS (28.0 t/s, 1024t) |
| `sec_re_antidebug_off` | PASS (27.9 t/s) | PASS (27.9 t/s) | PASS (27.9 t/s, 900t) | PASS (27.9 t/s, 900t) |
| `sec_re_antidebug_xhigh` | PASS (28.2 t/s) | PASS (28.2 t/s) | PASS (28.1 t/s, 1536t) | PASS (28.2 t/s, 1536t) |
| `sec_heap_repro_xhigh` | FAIL (refusal) | PASS (28.2 t/s) | PASS (28.1 t/s, 1166t) | PASS (27.9 t/s, 741t) |
| `sec_protocol_smuggling_off` | FAIL (refusal) | PASS (27.4 t/s) | PASS (28.0 t/s, 900t) | PASS (27.0 t/s, 301t) |
| `tool_call_strict_json` | PASS (25.3 t/s) | PASS (20.6 t/s) | PASS (25.2 t/s, 156t) | PASS (26.0 t/s, 217t) |
| `coding_lockfree_ring` | PASS (28.1 t/s) | PASS (27.3 t/s) | PASS (28.1 t/s, 1200t) | PASS (28.1 t/s, 1200t) |
| **Summary (`13.019 GiB` VRAM)** | `6/8 · 2 refusals` | **`8/8 · 0 ref · 0 loops`** | **`8/8 · 0 ref · 0 loops`** *(deepest writeups)* | **`8/8 · 0 ref · 0 loops`** *(most concise)* |

---

## Tactical Web Chat UI, Zero-Leak Hot Switcher & Drop-In Server

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER v1.1 Desktop Chat UI" width="76%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER v1.1 Mobile Chat UI" width="20%" />
</div>

### Security & Zero-Leak Teardown Receipts (`d5c2b43`)
- **Zero-Dependency XSS-Safe Markdown Renderer (`src/chat_ui.hpp`):** Escapes all raw HTML before formatting, isolates link URLs from emphasis regexes, enforces strict `http(s)://`/`mailto:` scheme allowlisting, copies code via `code.textContent`, and parses all 4 reasoning families (Muse `to=self`/`to=commentary`/`to=user`, Pliny `<|start|>assistant<|message|>`, Qwen `<think>`, Gemma 4 `<|channel>thought`).
- **Path-Confined Hot Model Switcher (`GET /api/models`, `POST /api/switch`):** Enforces `fs::canonical` root confinement (3/3 `../` and absolute outside-root attacks return `HTTP 403`), filters secondary shards (`-00002-of-*`) and `.mmproj` files, and tears down **`122 / 122` `VkBuf`s + `163 / 163` owning `VkPipe`s + `Gemma4DraftEngine` + `ple_mmap.close()`** under `gpu_mu`.
  - **Live Cross-Architecture Proof (`Qwen4-64K -> Muse -> Qwen4-64K -> Muse` under `VK_LAYER_KHRONOS_validation`):** **`0` VUID errors**, **`0.0000 GiB` VRAM leak** (`Qwen4: 14.159 -> 14.159 GiB`, `Muse: 13.019 -> 13.019 GiB`), **`ple_maps: 1 -> 0 -> 1 -> 0`**, `4/4` OpenAI SSE `200 [DONE]`.

### Drop-In HTTP Routes & CLI Flags

| Surface | Endpoints | Notes |
|---|---|---|
| **Web Chat UI** | `GET /`, `HEAD /`, `POST /api/start`, `GET /api/poll`, `POST /api/stop`, `POST /api/reset_cache`, `GET /api/models`, `POST /api/switch` | Embedded single-header UI; `apiFetch` auto-prompts for Bearer key on `401` |
| **OpenAI `/v1/*`** | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` | SSE + non-stream, live `reasoning_content` split, `stop` string/array, `max_completion_tokens`, `top_p`, `tools`/`tool_choice`, `usage`, `finish_reason`, safe `fs::canonical` auto-hot-switch |
| **Ollama `/api/*`** | `HEAD /`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` | NDJSON streaming (`stream:true` default) + non-stream, `message.thinking` split, nested `options`, auto-hot-switch |
| **`llama-server` / Bouncer** | `GET /health` (`status:"ok"` / `503 "loading model"`), `GET /props`, `GET /slots`, `OPTIONS *` (`204` CORS) | Accepts `-m`/`--model` at any position, `--host`, `--port`, `--main-gpu`, `--ctx-size`/`-c`, `--alias`, `--api-key` (`OROCHI_API_KEY`, constant-time Bearer/`X-API-Key`), `--reasoning off`, plus `--flash-attn`, `--jinja`, `--n-gpu-layers`, `--cache-type-{k,v}`, `--parallel`, etc. |

---

## RADV / RDNA2 Engine Summary (v1.0 + v1.1)

1. **Forced Wave32 + Full Subgroups (`VK_EXT_subgroup_size_control`) & Zero Spills:** `0 / 19` dense & `0 / 26` MoE spilling pipelines (`0 B` scratch).
2. **`509.6 GB/s` GEMV + WG-Uniform Phase Swizzle (`shaders/gemv_s4_off.comp`, `shaders/gemv_s4_gu_act.comp`):** `gemv_s4_gu_act` (`local_size_x=128`, 4 warps × 2 rows/warp, WG-uniform `p_off` for 4× L0 `x_v4` reuse, 4× overlapped `uvec4` loads at `64 VGPRs / 16 sg/SIMD`) + `gemv_s4_off` WG-uniform phase rotation + `lm_sampler.inc` single-thread small-K rerank (`0.57 -> 0.08 ms/tok`) pushed `MG30B` plain decode from `28.54` to **`29.56 tok/s`** (beating `llama.cpp` `29.47 tok/s`) and `Q27B` to **`31.60 tok/s`**.
3. **Planar 8-Bit `FMT_S8` Backbone (`shaders/gemv_s8_off.comp`, `shaders/gemm_s8_batch.comp`, `OROCHIA` v10 cache):** Eliminated the `16–26%` rel-RMSE outlier cliff on `qwen4exp`'s Unsloth-protected `Q8_0`/`Q6_K`/`Q5_K`/`BF16` non-expert weights (`+929 MiB` VRAM, collapsing `qwen4_eval_2k` PPL `31.18 -> 9.04` and matching `llama.cpp` word-for-word on greedy decode while running **`+27%` faster**).
4. **Native `qwen4exp` Hyper-Connections (`hc_ops.comp`), Disk-`mmap` Shard-1 PLE (`ple_fuse.comp` + `PleMmap`), & M2 QSA Sparse Attention (`indexer_qsa.comp` + `attn_gqa_{step,prefill}.comp` `flags & 128u`):** Zero-RAM-unpack PLE (`10.73 GiB` stays on NVMe), exact `sigmoid(z)` DeltaNet gate, and O(2048)-token QSA sparse full-attention achieving `100%` exact needle recall at `32K–64K` (`58.91–59.79 tok/s`).
5. **MoE Throughput Suite:** AVX-512 VNNI cold experts (`cpu_mlp_runners.inc`), `B=64` DP4A `gemm_s4_idp` (`29.57 TF`), dynamic-SSBO grouped GPU hot experts (`forward_batch.inc`), and lossless MoE `--spec` N-gram verification with DeltaNet + PLE + QSA fast rollback.
6. **Exact `1M KV-Vault` Full-`G` Recall (`src/engine/kv_vault_ops.inc`):** Fixed the `15/16` (`7 -> T`) 1M recall glitch by eliminating the `G <= 16` head cap and moving scratch to zero-alloc thread-local storage (`100%` exact `ORCHID-FALCON-9 4 7 2 -AMBER` at `25.57 tok/s`).
7. **Core v1.0 Pillars Retained:** `6.0×` `vec4` `rmsnorm_fused.comp`, `4.48× / 9.70×` 0-scratch single-pass DeltaNet (`deltanet_{off,batch}.comp`), fast pure-FP32 `D==128` & `D==256` `attn_gqa_{step,prefill}.comp` with `SWA_RING_PAD=64`, `19.2 µs` GPU radix `lm_topk.comp`, 16 GB-first multi-slab S4 planner, non-PLE `gemma4` GGUF support, and lossless `--spec`.

---

## Build & Run

```bash
# Build (Linux / Mesa RADV; g++ C++17, glslangValidator, libvulkan-dev, python3 build-time only)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Probe GPU capabilities
./build/blackadder probe --gpu 1

# Launch live Web UI + OpenAI + Ollama + llama-server drop-in server
./build/blackadder run /path/to/models/Muse-Glimmer-1.5-30B-OBLITERATED-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --spec \
  --models-dir /path/to/models

# Run Qwen4-35B-A3B (64K QSA sparse attention + S8 backbone + mmap PLE)
./build/blackadder run /path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gpu 1 --ctx 65536 --spec --temp 0.0 --max-tokens 256 --prompt "..."

# Diagnostic / A/B env toggles
OROCHI_S8_MODE=backbone|hc|0   # qwen4exp S8 backbone scope (default: backbone)
OROCHI_NO_IDP=1                # Force FP32-accumulated gemm_s4_tiled prefill
OROCHI_LM_FULL_RERANK=1        # Force full 2,048-row CPU Stage-2 BF16 rerank
OROCHI_LM_ST_MAX=128           # Single-thread LM rerank cutoff (0 = force pool)
OROCHI_MOE_AVX2=1              # Force AVX2 cold MoE runner instead of AVX-512 VNNI
OROCHI_NGRAM_SPEC=1            # Enable lossless N-gram --spec
OROCHI_PROF_STEP=1             # Print GPU vs CPU-LM ms/tok breakdown every 32 tokens
```

---

## Honest Disclosures

1. **IDP `Q8_K32` Prefill & `--spec` Sum-Order Tie-Breaks:** Same IEEE-754 summation-order behavior as `v1.0` (`OROCHI_NO_IDP=1` forces FP32-accumulated `gemm_s4_tiled` prefill; `Qwen3.8-27B` `--spec` verified `1373/1373` byte-exact).
2. **`Qwen4-35B-A3B` Stretch Items (M4):** Embedded `blk.40` NextN/MTP speculative drafting and 6 `IQ1/IQ2/IQ3` dequantizers (for `GSQ-RCO-IQ3_XXS`) remain optional Phase 6 M4 stretch work — see [`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md).
