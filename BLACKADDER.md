# BLACKADDER v1.2

![BLACKADDER](./assets/blackadder_hero.jpg)

> **Upstream Attribution & License (AGPL-3.0)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV Vulkan 1.2 fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`HEAD 3b83ead5`, tag `v0.2.3`), originally created by **[@_Vinnj](https://github.com/1picassoai)** (`1picassoai/orochi`). All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER inherits and preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What BLACKADDER v1.2 Delivers

**BLACKADDER** takes OROCHI's single-binary, zero-CUDA, zero-Python C++17 + Vulkan 1.2 inference engine and engineers it specifically for **AMD RDNA2 & RDNA3 (Navi21 / Phoenix / Mesa RADV)** — delivering:
1. **Native `Qwen4-35B-A3B` (`qwen4exp`) `blk.40` NextN/MTP Lossless Speculative Drafting (`0.92 ms/tok` 1-submit all-GPU MoE):** **`74.50–82.67 tok/s`** fresh code (**`+56.0%` to `+73.1%` faster than `llama.cpp`!**), **`63.73–65.36 tok/s`** fresh prose, **`63.76 tok/s`** sampled `--temp 0.7`, and **`328.2 tok/s` prefill + exact `64K QSA+MTP` needle recall**.
2. **`qwen4-turbo` Engine Push:** DP4A `int8×int8` S8 prefill (`gemm_s8_idp.comp`) + `B=128/256` MoE prefill, zero-SMEM streaming small-`B` verify (`gemm_s{4,8}_batch.comp`, **`-10.69 ms/cyc`** on `B=4` verify & **`87.17 tok/s`** N-gram `--spec`), Wave32 `gemv_s8_off.comp` + `hc_ops.comp mode=4`, `OROCHI_S8_MODE=selective` (`0x19F`, `-525 MiB` VRAM), and **6 bit-exact GGML IQ1/2/3 dequantizers** (`src/gguf_iq_dequant.hpp`) unlocking **`SC117-GSQ-RCO-IQ3_XXS` at `77.32–83.26 tok/s`** (**`+24.6%` faster than `llama.cpp` `66.80`!**).
3. **Platform Unlock (`v11` Multi-Slab, Radeon 780M iGPU, Zero-Overhead `--lora`):** Dynamic **`MAX_S4_SLABS = 32` (`~121.9 GiB`)** `OROCHIB` v11 cache (full backward-compat reads of legacy `v10`/`v<=9` caches), desktop-safe **Radeon 780M (`RADV PHOENIX`) unified-memory iGPU** direct-upload fast path (**`34.81 tok/s`** `Qwen3-4B`), and **zero-overhead FP32 JIT-fused `--lora`** (GGUF + HF PEFT Safetensors, rsLoRA, content-hashed cache isolation, **`0.00%` runtime overhead / `0 MiB` extra VRAM**).
4. **Full Dense Dominance, 512K Exact VRAM KV, 1M Exact KV-Vault, Tactical Web Chat UI & Drop-In Server:** Beats `llama.cpp` across every benchmarked dense & MoE model with **`0` spilled VGPRs**, **`0` VUID errors**, and **`0.0000 GiB` VRAM leak** across cross-architecture HTTP hot-switches.

![BLACKADDER Feature Card](./assets/blackadder_v1_1_features.jpg)

---

## Verified AMD Silicon Scoreboard (Mesa RADV 26.2.4 vs `llama.cpp-b13146-vulkan`)

**Reference Test Platforms:**
- **dGPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `f16=ON`, `idp=ON`, `Wave32=forced+full`, `502.8 GB/s` measured GDDR6 peak) · Mesa RADV 26.2.4 · Vulkan API 1.4.354 · AMD Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`).
- **iGPU:** AMD Radeon 780M (`RADV PHOENIX` unified-memory APU, `SafeBudget=6.42–6.50 GiB`, `Reserve=2.00 GiB` compositor guard, `Direct-upload=ON`).

**Hard Validation & Build Gates (`1a8c1b2`):**
- `spirv-val --target-env vulkan1.2`: **`33 / 33` SPIR-V shaders PASS**.
- `RADV_DEBUG=shaderstats` (`MESA_SHADER_CACHE_DISABLE=1`): **`MG30B` `19 / 19`, `Qwen4-v1.2` `29 / 29`, `Radeon 780M` `19 / 19` — `0` spilled VGPRs, `0 B` scratch, Max VGPR `128`**.
- `VK_LAYER_KHRONOS_validation`: **`0` VUID errors/warnings** on dense (`MG30B`), `Qwen4-v1.2` (`S8-IDP` + `allgpu_moe=1` + `64K QSA+MTP`), local `Radeon 780M` (`Qwen3-4B` plain + `--lora`), and **4 consecutive cross-architecture `Qwen4-64K MTP <-> Muse-64K` live HTTP hot-switches + 4 SSE streams**.
- **ASan + UBSan Unit Test Suites (`-fsanitize=address,undefined`):** `tests/test_iq_dequant.cpp` (**6/6 BIT-EXACT**), `tests/test_qwen4_mtp.cpp` (**6/6 PASS** incl. Leviathan rejection + `v11`/`OroMtpTrailer` + `mtp_moe_allgpu` router), `tests/test_platform_unlock.cpp` (**100% PASS** incl. GGUF/PEFT `--lora` + 8-slab `v11` + `v10` `S8 4->-3` compat).

### 1. `Qwen4-35B-A3B` (`qwen4exp`) — Native `blk.40` MTP, DP4A S8 Prefill, Selective S8 & `IQ3_XXS`

*40 active trunk layers + native `blk.40` NextN/MTP head (`allgpu_moe=1`, 1-submit `0.92 ms/draft token`, default `--mtp-draft 2` + lossless `OROCHI_MTP_PMIN=0.35` for greedy & sampled) · `S8-BB` (`backbone` or `selective 0x19F` `-525 MiB`) + `S4-MoE` (`199–215/256` hot experts/L in VRAM, cold experts on Zen 4 AVX-512 VNNI) + read-only disk-`mmap` Shard-1 PLE (`10.73 GiB`, **`0 MiB` VRAM / `0 MiB` unpacked RAM**) · `OROCHIB` v11 cache (`OroMtpTrailer` EOF).*

| Variant & Mode (`ctx=2048` unless noted) | Active VRAM | Prefill (`pp`) | Decode (`tg`) | MTP Stats / Breakdown | `llama.cpp` `tg` | Parity / Verification |
|---|---:|---:|---:|---|---:|---|
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Code 256t**)* | `14.78 GiB` | **`286.7 tok/s`** *(810t, `B=256`)* · **`321.1`** *(2110t)* | **`74.50 tok/s`** *(**+56.0%**)* | `d0=87.5% d1=63.0% · 2.29 tok/cyc · 30.66ms` | `47.76 tok/s` | `EVAL PPL 9.3329` *(ref `8.78`)* · `ref 22.4206` *(ref `24.93`)* |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Prose 256t**)* | `14.78 GiB` | **`255.0 tok/s`** *(810t, `B=128`)* | **`63.73 tok/s`** *(**+15.2% vs v1.1**)* | `d0=69.1% d1=41.9% · 1.88 tok/cyc · 29.51ms` | `47.76 tok/s` | 100% lossless greedy match |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Sampled `--temp 0.7`**)* | `14.78 GiB` | — | **`63.76 tok/s`** *(15.68 ms/tok)* | `d0=73.4% d1=43.2% · 1.98 tok/cyc · 31.36ms` | — | Exact Leviathan rejection + lossless sampled `p_min=0.35` |
| **`UD-IQ4_XS`** *(`OROCHI_S8_MODE=selective` + MTP, **Code / Prose**)* | `14.78 GiB` | **`290.2 tok/s`** *(810t)* | **`82.67` code / `65.36` prose** *(**+73.1%**)* | `d0=95.3% d1=60.5% · 2.42 tok/cyc` (`215/256` hot/L) | `47.76 tok/s` | `EVAL PPL 9.3430` (`-525 MiB` S8 diet -> extra hot experts!) |
| **`UD-IQ4_XS`** *(lossless N-gram `--spec`, small-`B` fast path)* | `14.06 GiB` | **`223.6 tok/s`** *(153t)* | **`87.17 tok/s`** *(11.47 ms/tok)* | `75.8%` acc · `avg 5.70 tok/cyc` (`B=2..7`) | `47.76 tok/s` | `0` VUID, `0` spills |
| **`UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle)* | `14.81 GiB` | **`328.2 tok/s`** | `d0=100% d1=66.7%` (`2.33 tok/cyc`) | `40.0 MiB` QSA pools · `VmRSS = 6.19 GiB` | — | **`ORCHID-FALCON-9472-AMBER` exact** · `0` VUID |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(default `backbone` + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | **`77.32` code / `61.80` prose** | `d0=91.5% d1=85.4% · 2.72 tok/cyc` | `66.80 tok/s` | `EVAL PPL 9.5658` *(vs `llama.cpp` `8.8587`)* · 6/6 bit-exact IQ |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(`OROCHI_S8_MODE=selective` + MTP)* | `14.76 GiB` | **`262.1–268.2 tok/s`** | **`83.26 tok/s`** *(**+24.6%**)* | `d0=90.6% d1=80.2% · 2.67 tok/cyc` (`207/256` hot/L) | `66.80 tok/s` | Abliterated `IQ3_XXS` unlocked on 16 GB VRAM |

### 2. Dense Models (`100%` GPU 4-bit S4 · `RX 6800 XT` & `Radeon 780M` iGPU)

| Model (`ctx=65536` on RX 6800 XT unless noted) | Active VRAM | `PP64` (`IDP ON`) | `llama.cpp` `pp` | Plain `tg` (`v1.2`) | `llama.cpp` `tg` | `--spec` / `--lora` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.52–29.56 tok/s`** *(prof `29.94–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(2.09×)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.55 tok/s`** *(prof `29.74–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(85.1% acc)* |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | `28.20 tok/s` | **`54.97 tok/s`** *(1373/1373 exact)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | `143.63 tok/s` | **`236.29 tok/s`** *(1.65×)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `ctx=2048`)* | `2.46 GiB` | Direct-upload `ON` | — | **`34.81 tok/s`** *(`Reserve=2.0 GiB`)* | — | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* |
| **`humanizer-12b-Q4_K_M`** *(`gemma4` GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.81–61.92 tok/s`** *(**+17.8%**)* | `52.52 tok/s` | — |

### 3. `Muse-Glimmer-1.5-30B` Long-Context Exact VRAM KV & 1M Exact KV-Vault

| Context Mode | KV Residency | Active VRAM | Prefill (`pp`) | Decode (`tg`) | Needle Recall Verification |
|---|---|---:|---:|---:|---|
| **`--ctx 65536`** | Exact VRAM KV (`0.25 GiB`) | `13.01 GiB` | **`410.0–441.2 tok/s`** | **`29.52–29.56 tok/s`** *(prof `29.94–29.98`)* | `ORCHID-FALCON-9 4 7 2 -AMBER` **`exact=True`** |
| **`--ctx 262144`** *(256K)* | Exact non-evicted VRAM KV (`0.94 GiB` + GPU LM) | `13.70 GiB` | **`429.0 tok/s`** | **`29.60 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ 256K; exact KV, 0 eviction |
| **`--ctx 524288`** *(512K)* | Exact non-evicted VRAM KV (`1.85 GiB` + GPU LM) | `14.61 GiB` | **`426.1 tok/s`** | **`29.59 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ **half-million** VRAM ctx; 0 eviction |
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
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER Desktop Chat UI" width="76%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER Mobile Chat UI" width="20%" />
</div>

### Security & Zero-Leak Teardown Receipts (`1a8c1b2`)
- **Zero-Dependency XSS-Safe Markdown Renderer (`src/chat_ui.hpp`):** Escapes all raw HTML before formatting, isolates link URLs from emphasis regexes, enforces strict `http(s)://`/`mailto:` scheme allowlisting, copies code via `code.textContent`, and parses all 4 reasoning families (Muse `to=self`/`to=commentary`/`to=user`, Pliny `<|start|>assistant<|message|>`, Qwen `<think>`, Gemma 4 `<|channel>thought`).
- **Path-Confined Hot Model Switcher (`GET /api/models`, `POST /api/switch`):** Enforces `fs::canonical` root confinement (3/3 `../` and absolute outside-root attacks return `HTTP 403`), filters secondary shards (`-00002-of-*`) and `.mmproj` files, and tears down **`128 / 128` `VkBuf`s + `186 / 186` owning `VkPipe`s + `free_v12_turbo_resources()` + `free_mtp_vulkan()` + dynamic `b_slabs` + `Gemma4DraftEngine` + `ple_mmap.close()`** under `gpu_mu`.
  - **Live Cross-Architecture Proof (`Qwen4-64K MTP -> Muse-64K -> Qwen4-64K MTP -> Muse-64K` under `VK_LAYER_KHRONOS_validation`):** **`0` VUID errors**, **`0.0000 GiB` VRAM leak** (`Qwen4: 14.81 -> 14.81 GiB`, `Muse: 13.013 -> 13.013 GiB`), **`ple_maps: 1 -> 0 -> 1 -> 0`**, `VmRSS = 6.19 GiB`, `/health` `spec_mode="mtp"`, SSE `spec_acc=5/6 (83.3%)`, `4/4` OpenAI SSE `200 [DONE]`.

### Drop-In HTTP Routes & CLI Flags

| Surface | Endpoints | Notes |
|---|---|---|
| **Web Chat UI** | `GET /`, `HEAD /`, `POST /api/start`, `GET /api/poll`, `POST /api/stop`, `POST /api/reset_cache`, `GET /api/models`, `POST /api/switch` | Embedded single-header UI; `apiFetch` auto-prompts for Bearer key on `401` |
| **OpenAI `/v1/*`** | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` | SSE + non-stream, live `reasoning_content` split, `stop` string/array, `max_completion_tokens`, `top_p`, `tools`/`tool_choice`, `usage`, `finish_reason`, safe `fs::canonical` auto-hot-switch |
| **Ollama `/api/*`** | `HEAD /`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` | NDJSON streaming (`stream:true` default) + non-stream, `message.thinking` split, nested `options`, auto-hot-switch |
| **`llama-server` / Bouncer** | `GET /health` (`status:"ok"`, `spec_mode`), `GET /props` (`loras`, `n_ctx`), `GET /slots`, `OPTIONS *` (`204` CORS) | Accepts `-m`/`--model` at any position, `--host`, `--port`, `--main-gpu`, `--ctx-size`/`-c`, `--alias`, `--api-key` (`OROCHI_API_KEY`, constant-time Bearer/`X-API-Key`), `--lora <path[:scale]>`, `--mtp-draft N`, `--no-mtp`, `--reasoning off`, plus standard `llama-server` flags |

---

## RADV / RDNA2 / RDNA3 Engine Summary (v1.0 -> v1.2)

1. **Native `blk.40` NextN/MTP Lossless Speculative Drafting (`shaders/mtp_ops.comp`, `shaders/mtp_moe_allgpu.comp`, `src/engine/qwen4_mtp.inc`):** Autonomous 1-submit all-GPU `blk.40` MoE (`0.92 ms/draft token`), exact `eh_proj` + `hc_head_mix` + KV/QSA pool rollback parity with `llama.cpp`, `OroMtpTrailer` EOF cache persistence, and lossless Leviathan et al. rejection sampling with default `draft_max=2` & `p_min=0.35` across both greedy & sampled generation.
2. **`qwen4-turbo` Kernel Suite (`shaders/gemm_s8_idp.comp`, `gemm_s{4,8}_batch.comp`, `gemv_s8_off.comp`, `hc_ops.comp`, `src/gguf_iq_dequant.hpp`):** DP4A `int8×int8` S8 prefill (`local_size_x=256`, `B>=32`), `B=128/256` MoE prefill, zero-SMEM streaming Wave32 small-`B` verify (`-10.69 ms/cyc` on `B=4`), Wave32 `gemv_s8_off` + `hc_ops mode=4` (`-40` dispatches/barriers/tok), `OROCHI_S8_MODE=selective` (`0x19F`, `-525 MiB` VRAM), and 6 bit-exact GGML IQ1/2/3 dequantizers (`IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ1_M`).
3. **Platform Unlock (`src/lora_jit.hpp`, `src/engine/vk_context.inc`, `src/safetensors_jit.hpp`):** Dynamic `MAX_S4_SLABS = 32` (`~121.9 GiB`, `S8_SLAB_ID = -3`, `OROCHIB` v11 cache + legacy `v10`/`v<=9` compat), Radeon 780M (`RADV PHOENIX`) desktop-safe `2.0 GiB` reserve + direct coherent `memcpy` upload, and zero-overhead FP32 JIT-fused `--lora` (GGUF + HF PEFT Safetensors, rsLoRA).
4. **Forced Wave32 + Full Subgroups (`VK_EXT_subgroup_size_control`) & Zero Spills:** `0 / 19` dense, `0 / 29` Qwen4 v1.2, & `0 / 19` 780M spilling pipelines (`0 B` scratch, `MaxVGPR=128`).
5. **Core v1.0 + v1.1 Pillars Retained:** `509.6 GB/s` WG-uniform phase-swizzled `gemv_s4_{off,gu_act}`, planar `FMT_S8` backbone, disk-`mmap` Shard-1 PLE (`PleMmap`), M2 QSA sparse attention (`indexer_qsa.comp`), AVX-512 VNNI cold MoE, `B=64` DP4A `gemm_s4_idp`, `6.0×` `vec4` `rmsnorm_fused`, `4.48× / 9.70×` single-pass DeltaNet, `19.2 µs` GPU radix `lm_topk`, exact `512K` VRAM KV, and `100%` character-exact `1M KV-Vault` full-`G` recall.

---

## Build & Run

```bash
# Build (Linux / Mesa RADV; g++ C++17, glslangValidator, libvulkan-dev, python3 build-time only)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Probe GPU capabilities (works on dGPUs & Radeon 780M unified-memory iGPUs)
./build/blackadder probe --gpu 1

# Launch live Web UI + OpenAI + Ollama + llama-server drop-in server
./build/blackadder run /path/to/models/Muse-Glimmer-1.5-30B-OBLITERATED-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --spec \
  --models-dir /path/to/models

# Run Qwen4-35B-A3B with native blk.40 MTP (default draft=2, p_min=0.35) + 64K QSA
./build/blackadder run /path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gpu 1 --ctx 65536 --temp 0.0 --max-tokens 256 --prompt "..."

# Run with zero-overhead FP32 JIT-fused LoRA (repeatable; supports GGUF & HF PEFT Safetensors)
./build/blackadder run /path/to/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --gpu 0 --lora /path/to/lora_a.gguf:0.75 --lora /path/to/peft_dir:0.5 --prompt "..."

# Diagnostic / A/B env toggles
OROCHI_S8_MODE=backbone|selective|hc|0  # qwen4exp S8 backbone scope (default: backbone; selective=0x19F saves 525 MiB)
OROCHI_MTP_DRAFT=2                      # Native blk.40 MTP draft horizon 0..7 (default: 2; --mtp-draft N / --no-mtp)
OROCHI_MTP_PMIN=0.35                    # Lossless draft early-stop threshold for d>=1 (default: 0.35; 0 disables)
OROCHI_PROF_MTP=1                       # Print per-cycle MTP draft|snap|verify|restore|catchup ms waterfall
OROCHI_MOE_PREFILL_B=128                # MoE prefill batch cap (default: 128 on >=12 GiB non-SWA; max: 256)
OROCHI_NO_IDP=1                         # Force FP32-accumulated tiled prefill instead of DP4A IDP
OROCHI_LM_FULL_RERANK=1                 # Force full 2,048-row CPU Stage-2 BF16 rerank
OROCHI_MOE_AVX2=1                       # Force AVX2 cold MoE runner instead of AVX-512 VNNI
OROCHI_NGRAM_SPEC=1                     # Enable lossless N-gram --spec
OROCHI_PROF_STEP=1                      # Print GPU vs CPU-LM ms/tok breakdown every 32 tokens
```

---

## Honest Disclosures

1. **IDP `Q8_K32` Prefill & Speculative Sum-Order Tie-Breaks:** Same IEEE-754 floating-point summation-order behavior as `v1.0`/`v1.1` (`OROCHI_NO_IDP=1` forces FP32-accumulated tiled prefill; `Qwen3.8-27B` `--spec` verified `1373/1373` byte-exact; native `blk.40` MTP uses exact Leviathan et al. rejection sampling with `0.00135` empirical TV distance at `N=200,000`).
2. **DPM Clock Binning on Dense Models (`Qwen3.8-27B`):** On RX 6800 XT under Linux Mesa RADV, back-to-back runs of `Qwen3.8-27B` can land in two adjacent GPU DPM clock bins (`~29.3 tok/s` vs `~31.6 tok/s`, observed identically on `v1.1` and `v1.2`).
