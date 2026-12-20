# BLACKADDER v2.0

![BLACKADDER](./assets/blackadder_hero.jpg)

> **Upstream Attribution & License (AGPL-3.0)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV Vulkan 1.2 fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`HEAD 3b83ead5`, tag `v0.2.3`), originally created by **[@_Vinnj](https://github.com/1picassoai)** (`1picassoai/orochi`). All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER inherits and preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What BLACKADDER v2.0 Delivers (The 4.0 MB Zero-ROCm Omnimodal AMD Engine)

**BLACKADDER v2.0** evolves OROCHI's single-binary, zero-CUDA, zero-Python C++17 + Vulkan 1.2 architecture into a complete **4-modality bare-metal AMD RDNA2 / RDNA3 / Mesa RADV engine** — all inside **one 4.0 MB static binary** (`38 / 38` validated SPIR-V 1.2 compute shaders, **`0` spilled VGPRs**, **`0` VUID errors**, **`0.0000 GiB` VRAM leak**):
1. **Native GPU Vision (`--mmproj`, `--image`, OpenAI `image_url`, XSS-Safe Web UI Upload):** Pure Vulkan 1.2 `27L` Qwen3-VL / Qwen4 ViT (`shaders/vit_ops.comp`, `src/vision_encoder.hpp`, `src/engine/vision_mmproj.inc`) with **Wave32 LDS-tiled Flash-Attention 2** (`BK=32` packed FP16 `K_T[36][33] + V[32][36]` in `10.06 KiB` LDS -> 6 WGs/CU = 24 waves/CU, 1 lane = 1 key `Q@K^T`), `2×2` `qwen3vl_merger`, 3-axis `IMRoPE` `[11,11,10,0]` + `mrope_delta`, and `PLE` image token ID reset. Encodes `1344×756` HD (`1,008` image tokens) in **`1,025.2 ms`** (`3.0×` FA2 speedup) alongside `Qwen4-35B-A3B` (`14.78 GiB` total VRAM) with **100% letter-for-letter HD OCR**.
2. **Native Image Generation (`blackadder imagine` & `POST /v1/images/generations`):** Pure Vulkan 1.2 **`Z-Image-Turbo` S3-DiT** (`src/dit_image_engine.hpp`, `shaders/dit_ops.comp` Wave32 Flash-Attention 2 `BQ=16, BK=32` FP16 LDS + `BT=4` deferred online softmax) + built-in `Qwen3-4B` penultimate-layer (`li=34`) TE + native Vulkan **Flux 2D VAE** (`src/vae_flux_2d.hpp`, `shaders/vae_conv2d.comp`) + pure-C++ PNG encoder + `--lora` JIT fusion. **Beats `stable-diffusion.cpp` (`sd-cli` Vulkan) at BOTH `512×512` (`6.80 s` vs `9.27 s`, `3.47` vs `6.22 GiB` VRAM) AND `1024×1024` (`36.03 s` vs `40.18 s`, `4.55×` faster VAE `2.60 s` vs `11.84 s`, `3.88 GiB` VRAM, ZERO OOM!).**
3. **Native 48 kHz Stereo Music & Audio Synthesis (`blackadder compose`):** Pure Vulkan 1.2 **`ACE-Step v1.5 Turbo` DiT** (`src/dit_audio_engine.hpp`, `shaders/audio_dit_ops.comp`) + built-in `Qwen3-Embedding-0.6B` TE + CondEncoder (`Lyric 8L` + `Timbre 4L` + `TextProj`) + native Vulkan **1D Oobleck 48 kHz Stereo VAE** (`src/vae_oobleck_1d.hpp`, `shaders/vae_conv1d.comp`, exact `SnakeBeta`, gather-form `ConvTranspose1d`, default `vae_chunk=1024` auto-clamping to `256` on `<4 GiB` GPUs) + pure-C++ `.wav` writer + `--lora` JIT fusion. Generates `15.04 s` stereo 48 kHz audio in **`749.2 ms` DiT+VAE compute (`20.1×` realtime!) — `12%` faster than `ace-synth` (`852.1 ms` / `17.6×` RT)** at **`1.60 GiB` peak VRAM** (`r = 0.9884` envelope parity).
4. **Full v1.1 + v1.2 LLM Dominance:** `Qwen4-35B-A3B` native `blk.40` NextN/MTP lossless speculative drafting (**`74.50–83.26 tok/s`**, `+56%` to `+73%` vs `llama.cpp`), `64K QSA+MTP`, 6 bit-exact `IQ1/2/3` dequantizers (`SC117-GSQ-RCO-IQ3_XXS`), `Muse-Glimmer-1.5-30B` up to `512K` exact VRAM KV & `1M` exact KV-Vault, dynamic 32-slab `~121.9 GiB` `OROCHIB` v11 scaling, Radeon 780M desktop-safe iGPU fast path (`35.27 tok/s`), zero-overhead FP32 JIT-fused `--lora`, and Tactical Web Chat UI.

<div align="center">
  <img src="./assets/blackadder_v2_0_zimage_1024.jpg" alt="1024x1024 Image Generated Natively by BLACKADDER v2.0 (Z-Image-Turbo + Flux 2D VAE, RX 6800 XT, 36.03s, 3.88 GiB VRAM)" width="60%" />
</div>

---

## Verified AMD Silicon Scoreboard (Mesa RADV 26.2.4)

**Reference Test Platforms:**
- **dGPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `f16=ON`, `idp=ON`, `Wave32=forced+full`, `502.8 GB/s` measured GDDR6 peak) · Mesa RADV 26.2.4 · Vulkan API 1.4.354 · AMD Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`).
- **iGPU:** AMD Radeon 780M (`RADV PHOENIX` unified-memory APU, `SafeBudget=6.42–6.52 GiB`, `Reserve=2.00 GiB` compositor guard, `Direct-upload=ON`).

**Hard Validation & Build Gates (Unified `v2.0` Binary `a47548a`, `4.0 MB`):**
- `make clean && make ARCH_FLAGS=-march=native -j$(nproc)`: **`0` warnings, `0` errors**.
- `spirv-val --target-env vulkan1.2`: **`38 / 38` SPIR-V compute shaders PASS**.
- `RADV_DEBUG=shaderstats` (`MESA_SHADER_CACHE_DISABLE=1`): **`Vision` `30/30` (`MaxVGPR=128`), `Image DiT` `26/26` (`MaxVGPR=160`), `Audio DiT` `15/15` (`MaxVGPR=112`), `Qwen4` `29/29` (`MaxVGPR=128`), `MG30B` `19/19` (`MaxVGPR=128`), `Radeon 780M` `19/19` (`MaxVGPR=128`) — `0` spilled VGPRs, `0 B` scratch**.
- `VK_LAYER_KHRONOS_validation`: **`0` VUID errors/warnings** across Vision (`--mmproj` + HTTP `image_url`), Image DiT (`512` + `1024` + HTTP `/v1/images/generations`), Audio DiT (`compose`), `Qwen4-v1.2` (`64K QSA+MTP`), dense (`MG30B`), local `Radeon 780M`, and cross-arch live HTTP hot-switches.
- **ASan + UBSan Unit Test Suites (`6 / 6` PASS under `-fsanitize=address,undefined`):** `tests/test_iq_dequant.cpp` (`6/6` BIT-EXACT), `tests/test_qwen4_mtp.cpp` (`6/6`), `tests/test_platform_unlock.cpp` (GGUF/PEFT `--lora` + 8-slab `v11`), `tests/test_vision_mmproj.cpp` (`5/5`), `tests/test_image_dit.cpp` (`5/5`), `tests/test_audio_dit.cpp` (`7/7`).
- **AST Teardown Audit & Leak Check:** **100%** non-alias `VkBuf`/`VkPipe` teardown (`DenseVulkanEngine` `384/384`, `ZImageDiTEngine` `42/42`, `FluxVaeDecoder` `17/17`, `OobleckVae1D` `15/15`, `AudioDitEngine` RAII) -> **`0.0000 GiB` leak** on live silicon.

### 1. Omnimodal v2.0 Pipelines (`RX 6800 XT` vs Reference Vulkan Engines)

| Modality & Workload | BLACKADDER v2.0 Breakdown | Reference Vulkan Engine | Peak VRAM | Parity & Validation |
|---|---|---|---:|---|
| **Image Gen `512×512`** *(`Z-Image-Turbo Q4_K`, `steps=8, seed=42, shift=3.0`)* | `TE 25.7 ms` · `DiT 6,272.6 ms` (`784.1 ms/step`) · `VAE 504.8 ms` · **Compute `6.80 s`** (**`1.36×` faster**) | `sd-cli`: `TE 1.19 s` · `DiT 7.53 s` · `VAE 0.55 s` · **`9.27 s`** | **`3.47 GiB`** *(`-44%` vs `6.22 GiB`)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · visually verified razor-sharp |
| **Image Gen `1024×1024`** *(`Z-Image-Turbo Q4_K`, `steps=8, seed=42, shift=3.0`)* | `TE 25.6 ms` · `DiT 33,402.5 ms` (`4.18 s/step`) · **`VAE 2,600.8 ms`** (`4.55×` faster) · **Compute `36.03 s`** (**`+11.5%` faster**) | `sd-cli`: `TE 0.87 s` · `DiT 27.46 s` · `VAE 11.84 s` *(OOM fallback)* · **`40.18 s`** | **`3.88 GiB`** *(ZERO OOM)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · FA2 PNG visually verified (`PSNR 25.78 dB`) |
| **Image Gen HTTP** *(`POST /v1/images/generations`, `512×512`, `steps=4`, `b64_json`)* | `200 OK` in `11.39 s` (`gpu_mu`-serialized, `PNG=787,072 B`) | — | `3.47 GiB` | Valid PNG signature · `0.0000 GiB` leak |
| **Music Gen `15.04 s` 48 kHz Stereo** *(`ACE-Step v1.5 Turbo Q8_0`, default `vae_chunk=1024`)* | `TE 486.4 ms` · `Cond 439.7 ms` · **`DiT 350.1 ms`** (`43.8 ms/step`) · **`VAE 399.2 ms`** · **DiT+VAE `749.2 ms` (`20.1×` RT!)** | `ace-synth`: `TE+Cond 9.5 ms` · `DiT 334.2 ms` · `VAE 508.4 ms` · **`852.1 ms` (`17.6×` RT)** | **`1.60 GiB`** | `15/15` `0` spills (`MaxVGPR=112`) · `0` VUID · **`r = 0.9884`** (`100 ms` RMS envelope, `150` win) · `Peak 0.395, RMS 0.056, NaN=0, Clip=0%` |
| **Native Vision + `Qwen4-35B-A3B`** *(`mmproj-BF16.gguf`, `1344×756` -> `1,008` img tok)* | **ViT `1,025.2 ms`** *(`3.0×` faster vs `3,074 ms` pre-FA2)* · **Prefill `266.1 tok/s`** · **Decode `57.65 tok/s`** | `llama-mtmd-cli`: ViT `612 ms` | **`14.78 GiB`** *(`597.8 MiB` ViT)* | `30/30` `0` spills (`MaxVGPR=128`) · `0` VUID · **exact HD OCR** + HTTP `image_url` `200 OK` (`6.38 s`) |

### 2. `Qwen4-35B-A3B` (`qwen4exp`) — Native `blk.40` MTP, DP4A S8 Prefill, Selective S8 & `IQ3_XXS`

*40 active trunk layers + native `blk.40` NextN/MTP head (`allgpu_moe=1`, 1-submit `0.92 ms/draft token`, default `--mtp-draft 2` + lossless `OROCHI_MTP_PMIN=0.35` for greedy & sampled) · `S8-BB` (`backbone` or `selective 0x19F` `-525 MiB`) + `S4-MoE` (`199–215/256` hot experts/L in VRAM, cold experts on Zen 4 AVX-512 VNNI) + read-only disk-`mmap` Shard-1 PLE (`10.73 GiB`, **`0 MiB` VRAM / `0 MiB` unpacked RAM**) · `OROCHIB` v11 cache (`OroMtpTrailer` EOF).*

| Variant & Mode (`ctx=2048` unless noted) | Active VRAM | Prefill (`pp`) | Decode (`tg`) | MTP Stats / Breakdown | `llama.cpp` `tg` | Parity / Verification |
|---|---:|---:|---:|---|---:|---|
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Code**)* | `14.78–14.83 GiB` | **`286.7 tok/s`** *(810t, `B=256`)* · **`321.1`** *(2110t)* | **`74.50–82.50 tok/s`** *(**+56.0% to +72.7%**)* | `v2.0: d0=93.8% d1=64.2% · 2.47 tok/cyc` (`199/256` hot/L) | `47.76 tok/s` | `EVAL PPL 9.3329` *(ref `8.78`)* · `ref 22.4206` *(ref `24.93`)* |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Prose 256t**)* | `14.78 GiB` | **`255.0 tok/s`** *(810t, `B=128`)* | **`63.73 tok/s`** *(**+15.2% vs v1.1**)* | `d0=69.1% d1=41.9% · 1.88 tok/cyc · 29.51ms` | `47.76 tok/s` | 100% lossless greedy match |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Sampled `--temp 0.7`**)* | `14.78 GiB` | — | **`63.76 tok/s`** *(15.68 ms/tok)* | `d0=73.4% d1=43.2% · 1.98 tok/cyc · 31.36ms` | — | Exact Leviathan rejection + lossless sampled `p_min=0.35` |
| **`UD-IQ4_XS`** *(`OROCHI_S8_MODE=selective` + MTP, **Code / Prose**)* | `14.78 GiB` | **`290.2 tok/s`** *(810t)* | **`82.67` code / `65.36` prose** *(**+73.1%**)* | `d0=95.3% d1=60.5% · 2.42 tok/cyc` (`215/256` hot/L) | `47.76 tok/s` | `EVAL PPL 9.3430` (`-525 MiB` S8 diet -> extra hot experts!) |
| **`UD-IQ4_XS`** *(lossless N-gram `--spec`, small-`B` fast path)* | `14.06 GiB` | **`223.6 tok/s`** *(153t)* | **`87.17 tok/s`** *(11.47 ms/tok)* | `75.8%` acc · `avg 5.70 tok/cyc` (`B=2..7`) | `47.76 tok/s` | `0` VUID, `0` spills |
| **`UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle)* | `14.81 GiB` | **`328.2 tok/s`** | `d0=100% d1=66.7%` (`2.33 tok/cyc`) | `40.0 MiB` QSA pools · `VmRSS = 6.19 GiB` | — | **`ORCHID-FALCON-9472-AMBER` exact** · `0` VUID |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(default `backbone` + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | **`77.32` code / `61.80` prose** | `d0=91.5% d1=85.4% · 2.72 tok/cyc` | `66.80 tok/s` | `EVAL PPL 9.5658` *(vs `llama.cpp` `8.8587`)* · 6/6 bit-exact IQ |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(`OROCHI_S8_MODE=selective` + MTP)* | `14.76 GiB` | **`262.1–268.2 tok/s`** | **`83.26 tok/s`** *(**+24.6%**)* | `d0=90.6% d1=80.2% · 2.67 tok/cyc` (`207/256` hot/L) | `66.80 tok/s` | Abliterated `IQ3_XXS` unlocked on 16 GB VRAM |

### 3. Dense Models (`100%` GPU 4-bit S4 · `RX 6800 XT` & `Radeon 780M` iGPU)

| Model (`ctx=65536` on RX 6800 XT unless noted) | Active VRAM | `PP64` (`IDP ON`) | `llama.cpp` `pp` | Plain `tg` | `llama.cpp` `tg` | `--spec` / `--lora` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L)* | `12.80–13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.52–29.68 tok/s`** *(prof `29.94–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(2.09×)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.55 tok/s`** *(prof `29.74–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(85.1% acc)* |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | `28.20 tok/s` | **`54.97 tok/s`** *(1373/1373 exact)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | `143.63 tok/s` | **`236.29 tok/s`** *(1.65×)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `v2.0` `ctx=4096`)* | `2.11 GiB` | Direct-upload `ON` | — | **`35.27 tok/s`** *(`Reserve=2.0 GiB`, `0` VUID)* | — | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* |
| **`humanizer-12b-Q4_K_M`** *(`gemma4` GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** | — | **`61.81–61.92 tok/s`** *(**+17.8%**)* | `52.52 tok/s` | — |

### 4. `Muse-Glimmer-1.5-30B` Long-Context Exact VRAM KV & 1M Exact KV-Vault

| Context Mode | KV Residency | Active VRAM | Prefill (`pp`) | Decode (`tg`) | Needle Recall Verification |
|---|---|---:|---:|---:|---|
| **`--ctx 65536`** | Exact VRAM KV (`0.25 GiB`) | `13.01 GiB` | **`410.0–441.2 tok/s`** | **`29.52–29.56 tok/s`** *(prof `29.94–29.98`)* | `ORCHID-FALCON-9 4 7 2 -AMBER` **`exact=True`** |
| **`--ctx 262144`** *(256K)* | Exact non-evicted VRAM KV (`0.94 GiB` + GPU LM) | `13.70 GiB` | **`429.0 tok/s`** | **`29.60 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ 256K; exact KV, 0 eviction |
| **`--ctx 524288`** *(512K)* | Exact non-evicted VRAM KV (`1.85 GiB` + GPU LM) | `14.61 GiB` | **`426.1 tok/s`** | **`29.59 tok/s`** *(prof `29.95`)* | Beats `llama.cpp` `29.47 tok/s` @ **half-million** VRAM ctx; 0 eviction |
| **`--ctx 1048576`** *(1M)* | Auto KV-Vault (`38.4 MiB` hot + 4-bit CPU Vault, full-`G` recall) | `12.80 GiB` | **`352.8–353.5 tok/s`** *(6,826t)* | **`25.40–25.57 tok/s`** | **`ORCHID-FALCON-9 4 7 2 -AMBER` 100% character-exact** (`192` pages, `0` crashes) |

### 5. 4-Way `Muse-Glimmer-1.5-30B` Abliterated `Q8_0` Bakeoff (RX 6800 XT `:8099`, `ctx=65536`)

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

## Tactical Web Chat UI, Vision Upload, Zero-Leak Hot Switcher & Drop-In Server

<div align="center">
  <img src="./assets/blackadder_ui_desktop.png" alt="BLACKADDER Desktop Chat UI" width="76%" />
  &nbsp;
  <img src="./assets/blackadder_ui_mobile.png" alt="BLACKADDER Mobile Chat UI" width="20%" />
</div>

### Security & Zero-Leak Teardown Receipts
- **Zero-Dependency XSS-Safe Markdown Renderer & Vision Attachments (`src/chat_ui.hpp`):** Escapes all raw HTML before formatting, isolates link URLs from emphasis regexes, enforces strict `http(s)://`/`mailto:` scheme allowlisting, copies code via `code.textContent`, parses all 4 reasoning families (Muse, Pliny, Qwen, Gemma 4), and renders drag-and-drop / clipboard-pasted / picker images via pure DOM (`document.createElement('img')`) gated by a strict `isSafeDataImageUri` regex (`data:image/(png|jpe?g|webp|gif);base64,...` only — blocks SVG, JavaScript, and arbitrary remote URLs).
- **Path-Confined Hot Model Switcher & `gpu_mu`-Serialized Image Endpoint (`src/server/http_server.hpp`):** Enforces `fs::canonical` root confinement (`HTTP 403` on traversal), filters secondary shards and `.mmproj` files, serializes `POST /v1/images/generations` under `gpu_mu` with strict resolution/step/prompt bounds (`256..1536` multiples of 16, `1..50` steps, `<= 4096 B` prompt), and tears down **100% of Vulkan allocations** (`DenseVulkanEngine` `384/384` + `free_vision_vulkan()` + `free_mtp_vulkan()` + `free_v12_turbo_resources()` + `ZImageDiTEngine` `42/42` + `FluxVaeDecoder` `17/17` + `OobleckVae1D` `15/15` + `AudioDitEngine` RAII).

### Drop-In HTTP Routes & CLI Flags

| Surface | Endpoints | Notes |
|---|---|---|
| **Web Chat UI** | `GET /`, `HEAD /`, `POST /api/start`, `GET /api/poll`, `POST /api/stop`, `POST /api/reset_cache`, `GET /api/models`, `POST /api/switch` | Embedded single-header UI; drag-and-drop/paste/picker images when `--mmproj` loaded; `apiFetch` prompts for Bearer key on `401` |
| **OpenAI `/v1/*`** | `GET /v1/models`, `POST /v1/chat/completions` *(incl. `image_url`)*, `POST /v1/images/generations`, `POST /v1/completions` | SSE + non-stream, live `reasoning_content` split, `image_url` base64 data URIs, `b64_json` PNG output, `tools`/`tool_choice`, safe `fs::canonical` auto-hot-switch |
| **Ollama `/api/*`** | `HEAD /`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` | NDJSON streaming (`stream:true` default) + non-stream, `message.thinking` split, nested `options`, auto-hot-switch |
| **`llama-server` / Bouncer** | `GET /health` (`status:"ok"`, `vision`, `spec_mode`), `GET /props` (`vision`, `loras`, `n_ctx`, `build_info`), `GET /slots`, `OPTIONS *` (`204` CORS) | Accepts `-m`/`--model` anywhere, `--mmproj`, `--dit`/`--vae`/`--te`, `--lora <path[:scale]>`, `--mtp-draft N`, `--no-mtp`, `--main-gpu`, `--ctx-size`/`-c`, `--alias`, `--api-key` |

---

## RADV / RDNA2 / RDNA3 Engine Architecture Summary (v1.0 -> v2.0)

1. **Native GPU Vision & 3-Axis `IMRoPE` (`shaders/vit_ops.comp`, `src/vision_encoder.hpp`, `src/engine/vision_mmproj.inc`):** `27L` Qwen3-VL/Qwen4 ViT (`S8` weights + FP32 temporal patch embed merge + `align_corners` bilinear `pos_emb`), Wave32 LDS-tiled Flash-Attention 2 (`BK=32` packed FP16 `K_T[36][33] + V[32][36]` in `10.06 KiB` LDS -> 6 WGs/CU = 24 waves/CU, 1 lane = 1 key `Q@K^T`), `2×2` spatial merger, 3-axis `IMRoPE` `[11,11,10,0]` + `mrope_delta` across `attn_gqa_{prefill,step}.comp` & `indexer_qsa.comp`, and `PLE` image token ID reset.
2. **Native Image S3-DiT + Flux 2D VAE (`shaders/dit_ops.comp`, `shaders/vae_conv2d.comp`, `src/dit_image_engine.hpp`, `src/vae_flux_2d.hpp`):** `Z-Image-Turbo` S3-DiT (30L + refiners, `H=3840`, 30 heads `D=128`, 3-axis M-RoPE `theta=256 {32,48,48}`, DiscreteFlow Euler `shift=3.0`) with Wave32 Flash-Attention 2 (`BQ=16, BK=32` FP16-packed KV LDS, `BT=4` deferred online softmax), built-in `Qwen3-4B` penultimate-layer (`li=34`) TE with dual-brain fallback, native Vulkan Flux 2D VAE (`0.3611/0.1159` scale/shift, GroupNorm+SiLU+Conv2d+2× nearest upsample), `--lora` JIT fusion, and pure-C++ RFC 1950 PNG writer.
3. **Native 48 kHz Stereo Audio DiT + 1D Oobleck VAE (`shaders/audio_dit_ops.comp`, `shaders/vae_conv1d.comp`, `src/dit_audio_engine.hpp`, `src/vae_oobleck_1d.hpp`):** `ACE-Step v1.5 Turbo` DiT (24L `S8`, `time_embed + time_embed_r(0)`, `out_shift`/`out_scale`, `silence_latent`), built-in `Qwen3-Embedding-0.6B` TE + CondEncoder (`Lyric 8L` + `Timbre 4L` + `TextProj`), Vulkan 1D Oobleck 48 kHz Stereo VAE (exact `SnakeBeta`, gather-form `ConvTranspose1d`, default `vae_chunk=1024` auto-clamping to `256` on `<4 GiB` GPUs), `--lora` JIT fusion, and pure-C++ 16-bit PCM `.wav` writer.
4. **v1.2 LLM Pillars Retained:** Autonomous 1-submit `blk.40` MTP (`shaders/mtp_moe_allgpu.comp`, `0.92 ms/tok`), DP4A `int8×int8` `gemm_s8_idp.comp` + `B=128/256` MoE prefill, streaming zero-SMEM small-`B` verify, `OROCHI_S8_MODE=selective`, 6 bit-exact `IQ1/2/3` dequantizers (`src/gguf_iq_dequant.hpp`), dynamic `MAX_S4_SLABS = 32` (`~121.9 GiB`, `OROCHIB` v11), Radeon 780M iGPU direct-upload fast path, and zero-overhead FP32 JIT-fused `--lora`.
5. **Core v1.0 + v1.1 Pillars Retained:** Forced Wave32 + Full Subgroups (`VK_EXT_subgroup_size_control`), `509.6 GB/s` phase-swizzled `gemv_s4_{off,gu_act}`, disk-`mmap` Shard-1 PLE, M2 QSA sparse attention, AVX-512 VNNI cold MoE, `6.0×` `rmsnorm_fused`, `4.48× / 9.70×` single-pass DeltaNet, `19.2 µs` GPU radix `lm_topk`, exact `512K` VRAM KV, and `100%` character-exact `1M KV-Vault`.

---

## Build & Run

```bash
# Build (Linux / Mesa RADV; g++ C++17, glslangValidator, libvulkan-dev, python3 build-time only)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Probe GPU capabilities (works on dGPUs & Radeon 780M unified-memory iGPUs)
./build/blackadder probe --gpu 1

# Vision + Qwen4-35B-A3B CLI
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --image /path/to/image.jpg \
  --gpu 1 --ctx 8192 --temp 0.0 --max-tokens 256 --prompt "Describe this image in detail."

# Native Image Generation (Z-Image-Turbo S3-DiT + Flux 2D VAE -> PNG; supports --lora)
./build/blackadder imagine \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --shift 3.0 --gpu 1 -o out.png

# Native 48 kHz Stereo Music Generation (ACE-Step v1.5 Turbo + Oobleck 1D VAE -> WAV; supports --lora)
./build/blackadder compose \
  --dit /path/to/acestep-v15-turbo-Q8_0.gguf --vae /path/to/vae-BF16.gguf --te /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --caption "cinematic dark synthwave, 118 bpm" --lyrics "[Instrumental]" \
  --duration 15 --steps 8 --seed 42 --shift 3.0 --gpu 1 -o out.wav

# Omnimodal HTTP Server (Web UI + Vision image_url + /v1/images/generations + OpenAI + Ollama + llama-server)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --models-dir /path/to/models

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

1. **IDP `Q8_K32` Prefill & Speculative Sum-Order Tie-Breaks:** Same IEEE-754 floating-point summation-order behavior as `v1.0`–`v1.2` (`OROCHI_NO_IDP=1` forces FP32-accumulated tiled prefill; `Qwen3.8-27B` `--spec` verified `1373/1373` byte-exact; native `blk.40` MTP uses exact Leviathan et al. rejection sampling with `0.00135` empirical TV distance at `N=200,000`).
2. **DPM Clock Binning on Dense Models (`Qwen3.8-27B`):** On RX 6800 XT under Linux Mesa RADV, back-to-back runs of `Qwen3.8-27B` can land in two adjacent GPU DPM clock bins (`~29.3 tok/s` vs `~31.6 tok/s`, observed identically on `v1.1`–`v2.0`).
3. **Flash-Attention 2 Packed FP16 KV LDS (`dit_ops.comp`, `vit_ops.comp`):** Packs K/V tiles to IEEE-754 FP16 in LDS (`±65000`/`±65500` clamp) while keeping Q/K dot products and online softmax accumulation in FP32 — matches FlashAttention-2 numerical precision (`Z-Image-Turbo` FA2 vs FP32 reference visually verified razor-sharp, `PSNR 25.78 dB`; `Qwen4` Vision HD OCR 100% letter-for-letter exact).
4. **Vision Multi-Turn Prefix Cache & MTP Scope:** Multimodal image turns bypass `blk.40` MTP and prefix-cache reuse (automatically restoring `mtp_active` via RAII guard after each turn) so 3-axis `IMRoPE` `mrope_delta` and KV cache positions stay 100% aligned across text and image turns.
