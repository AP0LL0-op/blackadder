<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER v1.2</h1>

  <p><strong>Bare-Metal C++17 + Vulkan 1.2 LLM Inference Engine &amp; Drop-In Server for AMD RDNA2 / RDNA3 / Mesa RADV</strong><br />
  Run <strong><code>Qwen4-35B-A3B</code></strong> (<code>qwen4exp</code>, stock <code>UD-IQ4_XS</code> &amp; abliterated <code>SC117-GSQ-RCO-IQ3_XXS</code>) at <strong>74.5–83.3 tok/s lossless native <code>blk.40</code> MTP (+56% to +73% over <code>llama.cpp</code>!)</strong>, <strong>328 tok/s DP4A S8 prefill</strong>, &amp; <strong>64K QSA+MTP exact recall</strong>;<br />
  Meta <strong><code>Muse-Glimmer-1.5-30B</code></strong> at <strong>29.56–29.60 tok/s up to 512K exact VRAM KV</strong> &amp; <strong>1M exact KV-Vault</strong>;<br />
  plus <strong>dynamic 32-slab <code>~121.9 GiB</code> multi-slab scaling</strong>, <strong>Radeon 780M iGPU fast path</strong>, and <strong>zero-overhead JIT-fused <code>--lora</code></strong> (GGUF + HF PEFT Safetensors).<br />
  Zero CUDA &middot; Zero Python &middot; Zero Spilled Registers &middot; Zero VUID Errors &middot; Drop-In OpenAI + Ollama + <code>llama-server</code> + Built-In Web Chat UI.</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-Zero%20CUDA%20%7C%20Zero%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Full%20v1.2%20Dossier-Read%20Receipts-215440?style=for-the-badge" alt="Full v1.2 Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v1.2

- **Native `Qwen4-35B-A3B` `blk.40` NextN/MTP Lossless Speculative Drafting (`0.92 ms/draft token`, 1-Submit All-GPU MoE):** Autonomous `shaders/mtp_moe_allgpu.comp` executes `blk.40` top-K routing + fused S4 Gate/Up/Act + fused S4 Down/Reduce + shared expert in **one single Vulkan submit**, paired with lossless Leviathan et al. rejection sampling (both greedy `temp=0` and sampled `temp>0`) and optimal default horizon (`--mtp-draft 2`, `OROCHI_MTP_PMIN=0.35`). Pushes fresh-code decode to **`74.50 tok/s`** default (`+56.0%` vs `llama.cpp`) / **`82.67 tok/s`** `selective` (`+73.1%` vs `llama.cpp`!), fresh prose to **`63.73–65.36 tok/s`**, sampled `--temp 0.7` to **`63.76 tok/s`**, and `64K QSA+MTP` (`6,870t` needle) to **`328.2 tok/s` prefill + exact recall**!
- **`qwen4-turbo` Engine Push — DP4A `int8×int8` S8 Prefill, Streaming Small-`B` Verify, Selective S8 Diet & 6 Bit-Exact IQ1/2/3 Dequantizers:**
  - New `shaders/gemm_s8_idp.comp` DP4A `int8×int8` prefill + `B=128/256` MoE prefill (`2110t` **`321.1 tok/s`**, `6,870t` **`328.2 tok/s`**).
  - Zero-SMEM, zero-barrier Wave32 streaming small-`B` fast paths in `gemm_s8_batch.comp` (`B<=8`) and `gemm_s4_batch.comp` (`B<=4`) cut `B=4` verify by **`-10.69 ms/cyc` (`-23.0%`)** and push `--spec` N-gram decode to a new **`87.17 tok/s`** record!
  - Wave32 `gemv_s8_off.comp` + `hc_ops.comp mode=4` (`-40` dispatches & barriers/tok), `OROCHI_S8_MODE=selective` (`0x19F`, saves `525 MiB` VRAM for `207–215/256` hot experts/L), and **6 bit-exact GGML IQ dequantizers** (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M` in `src/gguf_iq_dequant.hpp`), unlocking **`SC117-GSQ-RCO-IQ3_XXS`** at **`77.32–83.26 tok/s`** (`+24.6%` faster than `llama.cpp` `66.80 tok/s`!).
- **Platform Unlock — `~121.9 GiB` Dynamic Multi-Slab (`v11`), Radeon 780M Unified-Memory iGPU, & Zero-Overhead JIT-Fused `--lora`:**
  - Removes the 4-slab (`15.2 GiB`) ceiling with dynamic `MAX_S4_SLABS = 32` (`~121.9 GiB` S4 weights across 24–128 GB GPUs/APUs), `OROCHIB` v11 cache + full backward-compatible reads of legacy `v10` / `v<=9` caches.
  - **Radeon 780M (`RADV PHOENIX`) Unified-Memory iGPU Fast Path:** Desktop-safe `2.0 GiB` compositor reserve + direct `HOST_VISIBLE | HOST_COHERENT` `memcpy` weight upload (**`34.81 tok/s`** on `Qwen3-4B`, `0` spills, `0` VUID).
  - **Zero-Overhead JIT-Fused `--lora <path[:scale]>` (repeatable, GGUF + HF PEFT Safetensors, rsLoRA supported):** Fuses `W + s*(alpha/r)*B@A` in FP32 prior to S4/S8 quantization with **0.00% runtime overhead, 0 MiB extra VRAM**, and content-hashed `.lora_<hex>` v11 cache isolation (**`34.52 tok/s`** live PEFT `--lora` vs `34.81 tok/s` base on Radeon 780M!).
- **Tactical Web Chat UI, Zero-Leak Cross-Arch Hot Switcher & Drop-In Server (`v1.1` + `v1.2`):** Zero-CDN dark tactical UI (`GET /`), XSS-safe Markdown + 4 reasoning parsers, `0.0000 GiB` VRAM leak (`128/128` `VkBuf` + `186/186` owning `VkPipe` teardown verified under `VK_LAYER_KHRONOS_validation` across `Qwen4-64K MTP <-> Muse-64K` hot-switches!), and full OpenAI + Ollama + `llama-server` / Bouncer compatibility.

<div align="center">
  <img src="./assets/blackadder_v1_1_features.jpg" alt="BLACKADDER Feature Card — Qwen4-35B-A3B, RDNA2 Perf, 1M KV-Vault, Tactical Web UI & Drop-In Server" width="100%" />
</div>

<br />

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER Tactical Web Chat UI (Desktop)" width="78%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER Tactical Web Chat UI (Mobile)" width="19%" />
</div>

---

## Live-Verified AMD Silicon Scoreboard (Mesa RADV 26.2.4 vs `llama.cpp` Vulkan)

*Primary dGPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `502.8 GB/s` peak probe) + Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`). Local iGPU: AMD Radeon 780M (`RADV PHOENIX`, `SafeBudget=6.5 GiB`, `Reserve=2.0 GiB`, `Direct-upload=ON`). Verified with `VK_LAYER_KHRONOS_validation` (**0 VUID errors/warnings**) and `RADV_DEBUG=shaderstats` (**0 / 19** dense, **0 / 29** Qwen4 v1.2, & **0 / 19** 780M spilling pipelines; **`0 B` scratch**, `MaxVGPR=128`).*

| Model & Mode (`RX 6800 XT` unless noted) | Active VRAM | Prefill (`pp`) | `llama.cpp` `pp` | Decode (`tg`, plain / MTP) | `--spec` / Selective `tg` | `llama.cpp` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`ctx=2048`, native `blk.40` MTP)* | `14.78 GiB` | **`286.7 tok/s`** *(810t)* · **`321.1`** *(2110t)* | — | **Code `74.50`** *(**+56.0%**)* · **Prose `63.73`** · **Temp 0.7 `63.76`** | **`82.67` code / `65.36` prose** *(`selective`+MTP, **+73.1%**)* · **`87.17`** *(`--spec`)* | `47.76 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle exact)* | `14.81 GiB` | **`328.2 tok/s`** | — | **Exact `ORCHID-FALCON-9472-AMBER`** *(`d0=100% d1=66.7%`, `2.33 tok/cyc`)* | `VmRSS = 6.19 GiB` · `0` VUID | — |
| **`Qwen4-35B-A3B-SC117-GSQ-RCO-IQ3_XXS`** *(6 new IQ dequants + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | — | **Code `77.32`** · **Prose `61.80`** · `PPL 9.5658` | **`83.26 tok/s`** *(`selective`+MTP, **+24.6%**)* | `66.80 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L, `ctx=65536`)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56 tok/s`** *(prof `29.94–29.98`)* | **`61.47 tok/s`** *(2.09×)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(`512K` exact VRAM KV)* | `14.61 GiB` | **`426.1 tok/s`** | — | **`29.59 tok/s`** *(prof `29.95`)* | — | `29.47 tok/s` *(64K)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(`1M` KV-Vault, needle **exact**)* | `12.80 GiB` | **`353.5 tok/s`** *(6,826t)* | — | **`25.57 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn, 100% GPU S4)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | **`54.97 tok/s`** *(1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | **`236.29 tok/s`** *(1.65×)* | `143.63 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `--lora`)* | `2.46 GiB` | Direct-upload `ON` | — | **`34.81 tok/s`** *(base)* | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* | — |
| **`Gemma-4 12B`** *(`humanizer-12b-Q4_K_M`, GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.92 tok/s`** *(**+17.8%**)* | — | `52.52 tok/s` |

---

## Build & Run in 30 Seconds (Linux / Mesa RADV)

**Prerequisites:** `g++` (C++17), `glslangValidator`, Vulkan headers (`vulkan-headers` / `libvulkan-dev`), `python3` (build-time `.spv` embedding only; runtime binary is 0% Python).

```bash
git clone https://github.com/darkfibr/blackadder.git
cd blackadder

# Host-tuned build (unlocks AVX-512 VNNI on Zen 4 / Ryzen 7000+ for MoE cold experts, LM rerank & KV-Vault)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Inspect GPU VRAM budget, ReBAR, Wave32 control, FP16, DP4A (idp), and live GDDR6/unified-RAM bandwidth
./build/blackadder probe
```

### Launch Drop-In Server, Qwen4 Native MTP, or Zero-Overhead `--lora`

```bash
# Serve Meta Muse-Glimmer-1.5-30B with Web UI, hot switcher, OpenAI + Ollama APIs, and --spec
./build/blackadder run /path/to/models/Muse-Glimmer-1.5-30B-OBLITERATED-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --spec \
  --models-dir /path/to/models

# Run Qwen4-35B-A3B with native blk.40 MTP (default --mtp-draft 2, OROCHI_MTP_PMIN=0.35) + selective S8 diet
OROCHI_S8_MODE=selective ./build/blackadder run /path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --gpu 1 --ctx 65536 --temp 0.0 --max-tokens 256 --prompt "..."

# Fuse one or more GGUF / HF PEFT Safetensors LoRA adapters at JIT load time (0% runtime overhead, 0 MiB extra VRAM)
./build/blackadder run /path/to/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --gpu 0 --lora /path/to/adapter_dir:0.8 --prompt "..."

# Or drop-in llama-server / Bouncer syntax (supports -m/--model anywhere, --main-gpu, --alias, --api-key, --jinja, etc.)
./build/blackadder --host 0.0.0.0 --port 8080 --main-gpu 1 \
  -m /path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx-size 65536 --alias qwen4-35b --api-key "$SECRET" --models-dir /path/to/models
```

- **Web Chat UI & Hot Switcher:** `http://127.0.0.1:8099/`
- **OpenAI Clients (`Open WebUI`, `Cline`, `Roo Code`, `Continue`, `Aider`, `Cursor`):** `http://127.0.0.1:8099/v1`
- **Ollama Clients:** `http://127.0.0.1:8099` (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/version`)
- **`llama-server` / Bouncer Health & Introspection:** `/health` (`status:"ok"`, `spec_mode:"mtp"|"ngram"|"off"`), `/props` (includes active `loras`), `/slots`

---

## Documentation & Roadmaps

- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full v1.2 technical dossier, live RX 6800 XT + Radeon 780M receipts (`blk.40` MTP waterfalls, `gemm_s8_idp` + `selective` S8 + `IQ3_XXS`, `--lora` & `OROCHIB` v11 multi-slab, 4-way Muse-Glimmer bakeoff, cross-arch hot-switch teardown proof, and drop-in API/CLI reference).
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — `Qwen4-35B-A3B` (`qwen4exp`) architecture & completed **M1–M4** receipts (including M4 `blk.40` NextN/MTP & 6 bit-exact `IQ1/IQ2/IQ3` dequantizers).
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
