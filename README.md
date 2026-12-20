<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER v1.1</h1>

  <p><strong>Bare-Metal C++17 + Vulkan 1.2 LLM Inference Engine &amp; Drop-In Server for AMD RDNA2 / Mesa RADV</strong><br />
  Run <strong><code>Qwen4-35B-A3B</code></strong> (<code>qwen4exp</code>, stock &amp; abliterated) at <strong>60.7 tok/s plain (+27% over <code>llama.cpp</code>)</strong> &amp; <strong>64K QSA sparse exact recall</strong>,<br />
  and Meta <strong><code>Muse-Glimmer-1.5-30B</code></strong> (100% 4-bit S4) at <strong>29.56–29.60 tok/s plain (beating <code>llama.cpp</code> all the way to 512K exact VRAM KV!)</strong>, <strong>441 tok/s prefill</strong>, <strong>61.5 tok/s (<code>--spec</code>)</strong>, and <strong>1M exact KV-Vault</strong> — all on a single 16 GB RX 6800 XT.<br />
  Zero CUDA &middot; Zero Python &middot; Zero Spilled Registers &middot; Zero VUID Errors &middot; Drop-In OpenAI + Ollama + <code>llama-server</code> + Built-In Web Chat UI.</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-Zero%20CUDA%20%7C%20Zero%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Full%20v1.1%20Dossier-Read%20Receipts-215440?style=for-the-badge" alt="Full v1.1 Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v1.1

<div align="center">
  <img src="./assets/blackadder_v1_1_features.jpg" alt="BLACKADDER v1.1 Feature Card — Qwen4-35B-A3B, RDNA2 Perf, 1M KV-Vault, Tactical Web UI & Drop-In Server" width="100%" />
</div>

<br />

- **Native `Qwen4-35B-A3B` (`qwen4exp`) Dual-Brain MoE on 16 GB VRAM:** Full Hyper-Connections (`n_hc=4, low_rank=256`), read-only disk-`mmap` Shard-1 PLE (`10.73 GiB`, **`0 MiB` VRAM / `0 MiB` unpacked RAM**), planar **`FMT_S8`** (`Q8_0`-class int8/32 backbone, `OROCHIA` v10 cache), **M2 QSA Sparse Attention Indexer** (`64K` exact needle recall at `58.91 tok/s`), `B=64` DP4A + grouped GPU hot experts + AVX-512 VNNI cold experts, and lossless MoE `--spec` (**`60.67 tok/s`** plain = **`+27.0%` faster than `llama.cpp` `47.76 tok/s`**, **`82.8 tok/s`** `--spec`). Tested on both stock `UD-IQ4_XS` and abliterated `SC117-UD-IQ4_XS`!
- **RDNA2 Perf Push #2 — Beats `llama.cpp` Across Every Benchmarked Model (up to `512K` Exact VRAM KV!):** `Muse-Glimmer-1.5-30B` plain decode reaches **`29.55–29.60 tok/s`** overall (`29.74–29.98 tok/s` steady windows — **beating `llama.cpp` `29.47 tok/s` even at `--ctx 262144` (`29.60 tok/s`) and `--ctx 524288` (`29.59 tok/s`, 100% VRAM KV)!**), `Qwen3.8-27B` hits **`31.60 tok/s`**, and **`1M KV-Vault` (`--ctx 1048576`)** achieves **100% character-exact needle recall** (`ORCHID-FALCON-9 4 7 2 -AMBER`) at **`25.40–25.57 tok/s`**.
- **Built-In Tactical Web Chat UI & Zero-Leak Hot Model Switcher:** Zero-CDN dark tactical UI embedded directly in the binary (`GET /`), featuring a 6-tile live HUD, XSS-safe zero-dependency Markdown + syntax highlighting, multi-family channel/reasoning drawers (Muse `to=self`/`to=commentary`/`to=user`, Pliny, Qwen `<think>`, Gemma 4 `<|channel>thought`), Tactical Controls drawer (`off/low/med/high/xhigh`), multi-chat history, and **zero-leak hot model switching** (`0.0000 GiB` VRAM leak and `0` VUID errors across cross-architecture `Qwen4-64K <-> Muse-Glimmer` swaps!).
- **100% Drop-In Server Compatibility (OpenAI + Ollama + `llama-server` + Phoenix Bouncer):** Single-binary drop-in replacement for Open WebUI, Cline, Roo Code, Continue, Aider, Ollama clients, and `llama-server` launchers (`-m`/`--model` at any position, `--host`, `--port`, `--main-gpu`, `--alias`, `--api-key` constant-time Bearer/`X-API-Key`, CORS, `/health`, `/props`, `/slots`, `/v1/models`, `/v1/chat/completions` streaming `reasoning_content` + `stop` + `tools` + auto-switch, `/v1/completions`, and Ollama `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate` NDJSON).

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER v1.1 Tactical Web Chat UI (Desktop)" width="78%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER v1.1 Tactical Web Chat UI (Mobile)" width="19%" />
</div>

---

## Live-Verified AMD RX 6800 XT Scoreboard (Mesa RADV 26.2.4 vs `llama.cpp` Vulkan)

*Measured on an AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `502.8 GB/s` peak probe) + Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`). Verified with `VK_LAYER_KHRONOS_validation` (**0 VUID errors/warnings**) and `RADV_DEBUG=shaderstats` (**0 / 19** dense & **0 / 26** MoE spilling pipelines, **`0 B` scratch**).*

| Model (`ctx=65536` unless noted) | Active VRAM | Prefill (`pp`) | `llama.cpp` `pp` | Plain Decode (`tg`) | `--spec` (`tg`) | `llama.cpp` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(40L `S8-BB` + `S4-MoE`, `ctx=2048`)* | `14.06 GiB` | **`229.0 tok/s`** *(810t)* | — | **`60.67 tok/s`** *(**+27.0%**)* | **`57.2–82.8 tok/s`** | `47.76 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`M2 QSA 64K`, `6,870t` needle exact)* | `14.68 GiB` | **`271.7 tok/s`** | — | **`58.91 tok/s`** *(200/256 hot/L)* | — | — |
| **`Qwen4-35B-A3B-SC117-UD-IQ4_XS`** *(abliterated, `M2 QSA 32K` exact)* | `14.73 GiB` | **`280.5 tok/s`** *(3,640t)* | — | **`59.79 tok/s`** *(204/256 hot/L)* | — | — |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L, 100% GPU S4)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56 tok/s`** *(prof `29.98`)* | **`61.47 tok/s`** *(2.09×)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(`512K` exact VRAM KV)* | `14.61 GiB` | **`426.1 tok/s`** | — | **`29.59 tok/s`** *(prof `29.95`)* | — | `29.47 tok/s` *(64K)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(`1M` KV-Vault, needle **exact**)* | `12.80 GiB` | **`353.5 tok/s`** *(6,826t)* | — | **`25.57 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn, 100% GPU S4)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`31.60 tok/s`** *(**+12.1%**)* | **`54.97 tok/s`** *(1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, 100% GPU S4)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`163.07 tok/s`** *(**+13.5%**)* | **`236.29 tok/s`** *(1.65×)* | `143.63 tok/s` |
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

# Inspect GPU VRAM budget, ReBAR, Wave32 control, FP16, DP4A (idp), and live GDDR6 bandwidth
./build/blackadder probe
```

### Launch Drop-In Server + Tactical Web Chat UI

```bash
# Serve Meta Muse-Glimmer-1.5-30B with Web UI, hot switcher, OpenAI + Ollama APIs, and --spec
./build/blackadder run /path/to/models/Muse-Glimmer-1.5-30B-OBLITERATED-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --spec \
  --models-dir /path/to/models

# Or drop-in llama-server / Bouncer syntax (supports -m/--model anywhere, --main-gpu, --alias, --api-key, --jinja, etc.)
./build/blackadder --host 0.0.0.0 --port 8080 --main-gpu 1 \
  -m /path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx-size 65536 --alias qwen4-35b --api-key "$SECRET" --models-dir /path/to/models --spec
```

- **Web Chat UI & Hot Switcher:** `http://127.0.0.1:8099/`
- **OpenAI Clients (`Open WebUI`, `Cline`, `Roo Code`, `Continue`, `Aider`, `Cursor`):** `http://127.0.0.1:8099/v1`
- **Ollama Clients:** `http://127.0.0.1:8099` (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/version`)
- **`llama-server` / Bouncer Health & Introspection:** `/health` (`status:"ok"` / `503` while switching), `/props`, `/slots`

---

## Documentation & Roadmaps

- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full v1.1 technical dossier, live RX 6800 XT receipts (including the 4-way Muse-Glimmer `Q8_0` abliterated bakeoff, `Qwen4-35B-A3B` M1/M2 QSA numbers, cross-arch hot-switch teardown proof, and drop-in API/CLI reference).
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — `Qwen4-35B-A3B` (`qwen4exp`) architecture & completed M1–M3 receipts (plus M4 stretch roadmap for `blk.40` NextN/MTP & `IQ3_XXS`).
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
