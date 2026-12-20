<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER v2.0</h1>

  <p><strong>The 4.0 MB Zero-ROCm Omnimodal Bare-Metal C++17 + Vulkan 1.2 Engine for AMD RDNA2 / RDNA3 / Mesa RADV</strong><br />
  <strong>4 Modalities · 1 Static Binary · 38 Validated SPIR-V Shaders · 0% CUDA · 0% ROCm · 0% Python</strong><br />
  <strong>Text LLMs:</strong> <code>Qwen4-35B-A3B</code> at <strong>74.5–83.3 tok/s lossless native <code>blk.40</code> MTP (+56% to +73% vs <code>llama.cpp</code>)</strong> &amp; <code>Muse-Glimmer-1.5-30B</code> up to <strong>512K exact VRAM KV</strong> / <strong>1M exact KV-Vault</strong> · <strong>Radeon 780M iGPU</strong> · <strong>0%-overhead <code>--lora</code></strong><br />
  <strong>Native Vision (<code>--mmproj</code>):</strong> GPU 27L Qwen3-VL/Qwen4 ViT w/ Wave32 Flash-Attention 2 (<strong>1.02 s</strong> for 1,008 HD tokens, exact OCR, OpenAI <code>image_url</code> &amp; XSS-safe Web UI upload)<br />
  <strong>Native Image Gen (<code>imagine</code>):</strong> <code>Z-Image-Turbo</code> S3-DiT + Vulkan Flux 2D VAE (<strong>6.80 s</strong> @ 512&times;512 <strong>[1.36&times; vs <code>sd-cli</code>]</strong> · <strong>36.03 s</strong> @ 1024&times;1024 <strong>[+11.5% vs <code>sd-cli</code>, 0 OOM, 3.88 GiB VRAM]</strong> + <code>POST /v1/images/generations</code>)<br />
  <strong>Native 48 kHz Stereo Music (<code>compose</code>):</strong> <code>ACE-Step v1.5 Turbo</code> DiT + Vulkan 1D Oobleck VAE (<strong>749.2 ms</strong> DiT+VAE for 15.04 s stereo = <strong>20.1&times; realtime</strong>, <strong>12% faster than <code>ace-synth</code></strong>, <strong>1.60 GiB VRAM</strong>)</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-0%25%20CUDA%20%7C%200%25%20ROCm%20%7C%200%25%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Full%20v2.0%20Dossier-Read%20Receipts-215440?style=for-the-badge" alt="Full v2.0 Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v2.0 (Omnimodal AMD Engine)

Everything compiles into **one 4.0 MB native C++17 + Vulkan 1.2 binary** (`38 / 38` `spirv-val` Vulkan 1.2 shaders, **`0` spilled VGPRs**, **`0` VUID errors**, **`0.0000 GiB` VRAM leak** across all 4 modalities):

1. **Native GPU Vision (`--mmproj` · `--image` · OpenAI `image_url` · Web UI Drag-and-Drop):**
   - Pure Vulkan 1.2 `27L` Qwen3-VL / Qwen4 ViT (`shaders/vit_ops.comp`, `src/vision_encoder.hpp`, `src/engine/vision_mmproj.inc`) with **Wave32 LDS-tiled Flash-Attention 2** (`BK=32` packed FP16 `K_T[36][33] + V[32][36]` in `10.06 KiB` LDS -> 6 WGs/CU = 24 waves/CU, 1 lane = 1 key zero-shuffle `Q@K^T`, tile-level online softmax), 2×2 `qwen3vl_merger`, 3-axis `IMRoPE` `[11,11,10,0]` + `mrope_delta`, and `PLE` image token reset.
   - **Live RX 6800 XT:** `mmproj-BF16.gguf` (`597.8 MiB`) runs alongside `Qwen4-35B-A3B-UD-IQ4_XS` (`14.78 / 15.52 GiB` VRAM): **`1,025.2 ms`** ViT encode for `1344×756` HD (`4,032` patches -> `1,008` image tokens — **`3.0×` faster** via FA2), **`266.1 tok/s`** multimodal prefill, **`57.65 tok/s`** decode, **100% letter-for-letter HD OCR**, plus XSS-safe Web UI image upload (`data:image/{png,jpeg,webp,gif}` allowlist only, SVG/JS blocked) and OpenAI `POST /v1/chat/completions` `image_url`.
2. **Native Image Generation (`blackadder imagine` · `POST /v1/images/generations`):**
   - Pure Vulkan 1.2 **`Z-Image-Turbo` S3-DiT** (`z_image_turbo-Q4_K.gguf`, 30L + refiners, 3-axis M-RoPE `theta=256 {32,48,48}`, DiscreteFlow Euler `shift=3.0`) + built-in `Qwen3-4B` penultimate-layer (`li=34`) Text Encoder + native Vulkan **Flux 2D VAE** (`ae.safetensors`) + pure-C++ PNG encoder + `--lora` JIT fusion (`src/dit_image_engine.hpp`, `src/vae_flux_2d.hpp`, `shaders/dit_ops.comp`, `shaders/vae_conv2d.comp`).
   - Upgraded `dit_ops.comp` **Wave32 Flash-Attention 2** (`BQ=16`, `BK=32` FP16-packed KV LDS, `BT=4` deferred online softmax) beats `stable-diffusion.cpp` (`sd-cli` Vulkan) at **BOTH** `512×512` (**`6.80 s` vs `9.27 s` — `1.36×` faster, `44%` less VRAM**) and `1024×1024` (**`36.03 s` vs `40.18 s` — `+11.5%` faster, `4.55×` faster VAE `2.60 s` vs `11.84 s`, `3.88 GiB` VRAM, ZERO OOM!**).
3. **Native 48 kHz Stereo Music & Audio Synthesis (`blackadder compose`):**
   - Pure Vulkan 1.2 **`ACE-Step v1.5 Turbo` DiT** (`acestep-v15-turbo-Q8_0.gguf`, 24L `S8`) + built-in `Qwen3-Embedding-0.6B` TE + CondEncoder (`Lyric 8L` + `Timbre 4L` + `TextProj`) + native Vulkan **1D Oobleck 48 kHz Stereo VAE** (`vae-BF16.gguf`, exact `SnakeBeta`, gather-form `ConvTranspose1d`, default `vae_chunk=1024` auto-clamping to `256` on `<4 GiB` GPUs) + pure-C++ `.wav` writer + `--lora` JIT fusion (`src/dit_audio_engine.hpp`, `src/vae_oobleck_1d.hpp`, `shaders/audio_dit_ops.comp`, `shaders/vae_conv1d.comp`).
   - **Live RX 6800 XT:** `15.04 s` stereo 48 kHz (`8` steps, `seed=42`) synthesizes in **`749.2 ms` DiT+VAE compute (`350.1 ms` DiT + `399.2 ms` VAE = `20.1×` realtime!)** — **`12%` faster than `ace-synth` (`852.1 ms` / `17.6×` RT)** at **`1.60 GiB` peak VRAM**, **`r = 0.9884`** 100 ms RMS envelope parity, `0` NaN, `0.000%` clipping.
4. **All v1.1 + v1.2 LLM Milestones Retained:** Native `Qwen4-35B-A3B` `blk.40` NextN/MTP lossless speculative drafting (`74.5–83.3 tok/s`, `+56%` to `+73%` vs `llama.cpp`), `64K QSA+MTP`, 6 bit-exact `IQ1/2/3` dequantizers (`SC117-GSQ-RCO-IQ3_XXS`), `Muse-Glimmer-1.5-30B` up to `512K` exact VRAM KV & `1M` exact KV-Vault, dynamic 32-slab `~121.9 GiB` `OROCHIB` v11 scaling, Radeon 780M desktop-safe iGPU fast path (`35.27 tok/s`), zero-overhead FP32 JIT-fused `--lora`, and Tactical Dark Web Chat UI.

<div align="center">
  <img src="./assets/blackadder_v2_0_zimage_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER v2.0 (Z-Image-Turbo S3-DiT + Flux 2D VAE on RX 6800 XT, 36.03s, 3.88 GiB VRAM)" width="62%" />
  <br />
  <sub><em>Generated natively by <code>./build/blackadder imagine</code> (<code>Z-Image-Turbo Q4_K</code> + Vulkan Flux 2D VAE, <code>1024&times;1024</code>, 8 steps, <code>seed=42</code>) on an AMD RX 6800 XT in <strong>36.03 s</strong> (<code>3.88 GiB</code> VRAM, <code>0</code> spills, <code>0</code> VUID, 0% ROCm / 0% Python).</em></sub>
</div>

---

## Live-Verified v2.0 Omnimodal AMD Silicon Scoreboard (Mesa RADV 26.2.4)

*Primary dGPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `15.52 / 15.98 GiB` avail VRAM, `ReBAR=ON`, `502.8 GB/s` probe) + Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`). Local iGPU: AMD Radeon 780M (`RADV PHOENIX`, `Reserve=2.00 GiB`, `Direct-upload=ON`). All rows verified with `RADV_DEBUG=shaderstats` (**`0` spills, `0 B` scratch**) and `VK_LAYER_KHRONOS_validation` (**`0` VUID errors**).*

### Omnimodal Generative & Vision Head-to-Head (`RX 6800 XT`, Unified `v2.0` Binary)

| Modality & Workload | BLACKADDER v2.0 (`Vulkan 1.2`) | Reference Vulkan Engine | Peak VRAM | Validation & Fidelity |
|---|---|---|---:|---|
| **Image Gen `512×512`** *(`Z-Image-Turbo Q4_K`, 8 steps, `seed=42`)* | **TE `25.7 ms` · DiT `6.27 s` · VAE `504.8 ms` · Compute `6.80 s`** (**`1.36×` faster**) | `sd-cli`: TE `1.19 s` · DiT `7.53 s` · VAE `0.55 s` · **`9.27 s`** | **`3.47 GiB`** *(`-44%` vs `6.22 GiB`)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · razor-sharp PNG |
| **Image Gen `1024×1024`** *(`Z-Image-Turbo Q4_K`, 8 steps, `seed=42`)* | **TE `25.6 ms` · DiT `33.40 s` · VAE `2.60 s` · Compute `36.03 s`** (**`+11.5%` faster**) | `sd-cli`: TE `0.87 s` · DiT `27.46 s` · VAE `11.84 s` *(OOM)* · **`40.18 s`** | **`3.88 GiB`** *(ZERO OOM!)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · VAE **`4.55×`** faster |
| **Music Gen `15.04 s` 48 kHz Stereo** *(`ACE-Step v1.5 Turbo Q8_0`, 8 steps)* | **DiT `350.1 ms` · VAE `399.2 ms` · Compute `749.2 ms` (`20.1×` RT!)** (**`+12%` faster**) | `ace-synth`: DiT `334.2 ms` · VAE `508.4 ms` · **`852.1 ms` (`17.6×` RT)** | **`1.60 GiB`** | `15/15` `0` spills (`MaxVGPR=112`) · `0` VUID · **`r = 0.9884`** parity |
| **HD Vision + 35B MoE** *(`Qwen4-35B-A3B` + `mmproj-BF16`, `1344×756` = `1,008` tok)* | **ViT `1,025.2 ms`** *(3.0× FA2)* · **Prefill `266.1 tok/s`** · **Decode `57.65 tok/s`** | `llama-mtmd-cli`: ViT `612 ms` | **`14.78 GiB`** *(`+597.8 MiB` ViT)* | `30/30` `0` spills (`MaxVGPR=128`) · `0` VUID · **exact HD OCR** |

### LLM Inference Scoreboard (`RX 6800 XT` & `Radeon 780M` vs `llama.cpp` Vulkan)

| Model & Mode (`RX 6800 XT` unless noted) | Active VRAM | Prefill (`pp`) | `llama.cpp` `pp` | Decode (`tg`, plain / MTP) | `--spec` / Selective `tg` | `llama.cpp` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`ctx=2048`, native `blk.40` MTP)* | `14.78–14.83 GiB` | **`286.7 tok/s`** *(810t)* · **`321.1`** *(2110t)* | — | **Code `74.50–82.50`** *(**+56% to +73%**)* · **Prose `63.73`** · **Temp 0.7 `63.76`** | **`82.67` code / `65.36` prose** *(`selective`+MTP, **+73.1%**)* · **`87.17`** *(`--spec`)* | `47.76 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle exact)* | `14.81 GiB` | **`328.2 tok/s`** | — | **Exact `ORCHID-FALCON-9472-AMBER`** *(`d0=100% d1=66.7%`, `2.33 tok/cyc`)* | `VmRSS = 6.19 GiB` · `0` VUID | — |
| **`Qwen4-35B-A3B-SC117-GSQ-RCO-IQ3_XXS`** *(6 IQ dequants + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | — | **Code `77.32`** · **Prose `61.80`** · `PPL 9.5658` | **`83.26 tok/s`** *(`selective`+MTP, **+24.6%**)* | `66.80 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L, `ctx=65536`)* | `12.80–13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56–29.68 tok/s`** *(prof `29.94–29.98`)* | **`61.47 tok/s`** *(2.09×)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(`512K` exact VRAM KV)* | `14.61 GiB` | **`426.1 tok/s`** | — | **`29.59 tok/s`** *(prof `29.95`)* | — | `29.47 tok/s` *(64K)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(`1M` KV-Vault, needle **exact**)* | `12.80 GiB` | **`353.5 tok/s`** *(6,826t)* | — | **`25.57 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn, 100% GPU S4)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | **`54.97 tok/s`** *(1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | **`236.29 tok/s`** *(1.65×)* | `143.63 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `--lora`)* | `2.11–2.46 GiB` | Direct-upload `ON` | — | **`35.27 tok/s`** *(v2.0 `ctx=4096`)* · `34.81` *(base)* | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* | — |
| **`Gemma-4 12B`** *(`humanizer-12b-Q4_K_M`, GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.92 tok/s`** *(**+17.8%**)* | — | `52.52 tok/s` |

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER Tactical Web Chat UI (Desktop)" width="78%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER Tactical Web Chat UI (Mobile)" width="19%" />
</div>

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

### Run All 4 Modalities From One Single 4.0 MB Binary

```bash
# 1. Native Vision + Qwen4-35B-A3B (CLI HD OCR / multimodal reasoning)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --image /path/to/image.jpg \
  --gpu 1 --ctx 8192 --temp 0.0 --max-tokens 256 --prompt "Read all text in this image."

# 2. Native 1024x1024 Image Generation (Z-Image-Turbo S3-DiT + Vulkan Flux 2D VAE -> PNG)
./build/blackadder imagine \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "A photorealistic cybernetic black viper coiled around an AMD graphics card on a dark workbench, neon emerald accents" \
  --width 1024 --height 1024 --steps 8 --seed 42 --gpu 1 -o out.png

# 3. Native 48 kHz Stereo Music Generation (ACE-Step v1.5 Turbo DiT + Vulkan Oobleck 1D VAE -> WAV, 20.1x realtime!)
./build/blackadder compose \
  --dit /path/to/acestep-v15-turbo-Q8_0.gguf --vae /path/to/vae-BF16.gguf --te /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --caption "dark cinematic synthwave, pulsing analog bassline, crisp arpeggios, 118 bpm" \
  --duration 15 --steps 8 --seed 42 --gpu 1 -o out.wav

# 4. Drop-In Omnimodal Server (Web UI + Vision image_url + /v1/images/generations + OpenAI + Ollama + llama-server)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --models-dir /path/to/models

# Zero-overhead FP32 JIT-fused --lora (works on LLMs, Z-Image-Turbo imagine, and ACE-Step compose!)
./build/blackadder run /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --gpu 0 --lora /path/to/adapter_dir:0.8 --prompt "..."
```

- **Web Chat UI (with Vision drag-and-drop/paste & Hot Switcher):** `http://127.0.0.1:8099/`
- **OpenAI Clients (`Open WebUI`, `Cline`, `Roo Code`, `Continue`, `Aider`, `Cursor`):** `http://127.0.0.1:8099/v1` (`/v1/chat/completions` incl. `image_url`, `/v1/images/generations`, `/v1/completions`, `/v1/models`)
- **Ollama Clients:** `http://127.0.0.1:8099` (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/version`)
- **`llama-server` / Bouncer Health & Introspection:** `/health` (`status:"ok"`, `vision:true|false`, `spec_mode:"mtp"|"ngram"|"off"`), `/props` (`vision`, `loras`, `build_info`), `/slots`

---

## Documentation & Roadmaps

- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full v2.0 technical dossier, live RX 6800 XT + Radeon 780M omnimodal receipts (Vision FA2, Image DiT `512`/`1024` vs `sd-cli`, Audio DiT `20.1×` RT vs `ace-synth`, `blk.40` MTP, `IQ3_XXS`, `--lora` & `OROCHIB` v11 multi-slab, 4-way Muse-Glimmer bakeoff, cross-arch teardown proof, and drop-in API/CLI reference).
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — `Qwen4-35B-A3B` (`qwen4exp`) architecture & completed **M1–M4 + v2.0 Vision** receipts.
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
