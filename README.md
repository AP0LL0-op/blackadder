<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER v2.2</h1>

  <p><strong>The 4.8 MB Zero-ROCm Omnimodal Bare-Metal C++17 + Vulkan 1.2 Engine for AMD RDNA2 / RDNA3 / Mesa RADV</strong><br />
  <strong>4 Modalities · 1 Static Binary · 42 Validated SPIR-V Shaders · 14 ASan+UBSan Suites · 0% CUDA · 0% ROCm · 0% Python</strong><br />
  <strong>Agent-Ready LLMs &amp; 256K QSA:</strong> Native OpenAI <code>tools</code> / <code>tool_calls</code> (streaming SSE + multi-turn <code>role:"tool"</code> for <strong>Muse Harmony/Atem</strong> &amp; <strong>Qwen3/Qwen4</strong>) · <strong><code>14/14</code> bit-exact GPT-4o BPE</strong> (<code>heretic-q8</code> <strong>15/16</strong> bakeoff) · <code>Qwen4-35B-A3B</code> at <strong>74.5–83.3 tok/s native <code>blk.40</code> MTP</strong> &amp; <strong>256K QSA (`103K` dual-needle exact, `14.83 GiB`)</strong> · <code>Muse-Glimmer-1.5-30B</code> up to <strong>512K exact VRAM KV</strong> / <strong>1M KV-Vault</strong> · <strong>Phoenix Bouncer Drop-In (`199 ms` SIGTERM teardown)</strong><br />
  <strong>Native Vision (<code>--mmproj</code>):</strong> GPU 27L Qwen3-VL/Qwen4 ViT w/ Wave32 Flash-Attention 2 (<strong>1.03 s</strong> for 1,008 HD tokens, exact OCR, OpenAI <code>image_url</code> &amp; XSS-safe Web UI upload)<br />
  <strong>Native Image Gen &amp; I2I (<code>imagine</code>):</strong> <strong><code>FLUX.3-Image-Klein</code> + Flux2/MOSS VAE</strong> (<strong>2.35 s</strong> DiT @ 512&times;512 4-step <code>2.86 GiB</code> · <strong>44.22 s</strong> DiT @ 1024&times;1024 16-step <code>3.42 GiB</code> · Diffusers+Comfy <code>--lora</code> · <code>--ref</code> I2I) <strong>+ <code>Qwen-Image-2.1</code> + 64-ch RGBA VAE</strong> (<strong>16.90 s</strong> @ 512&times;512 · <strong>97.53 s</strong> @ 1024&times;1024 · DoRA <code>--lora</code>) <strong>+ <code>Z-Image-Turbo</code></strong> (<strong>6.80 s</strong> / <strong>36.03 s</strong>, all auto-detected)<br />
  <strong>Native 48 kHz Stereo Music (<code>compose</code>):</strong> <code>ACE-Step v1.5 Turbo</code> DiT + Vulkan 1D Oobleck VAE (<strong>749.2 ms</strong> DiT+VAE for 15.04 s stereo = <strong>20.1&times; realtime</strong>, <strong>12% faster than <code>ace-synth</code></strong>, <strong>1.60 GiB VRAM</strong>)</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-0%25%20CUDA%20%7C%200%25%20ROCm%20%7C%200%25%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Full%20v2.2%20Dossier-Read%20Receipts-215440?style=for-the-badge" alt="Full v2.2 Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v2.2 (Agent-Ready Tool Calling + 256K QSA & Bouncer Drop-In + `FLUX.3-Image-Klein` + Universal C++ LoRA)

Everything compiles into **one 4.8 MB native C++17 + Vulkan 1.2 binary** (`42 / 42` `spirv-val` Vulkan 1.2 shaders, **`14 / 14` ASan+UBSan unit test suites**, **`0` warnings**, **`MaxVGPR=128`**, **`0` spilled VGPRs / `0 B` scratch**, **`0` VUID errors**, **`0.0000 GiB` VRAM leak** across all modalities):

1. **Agent-Ready Native OpenAI `tools`/`tool_calls`, Muse GPT-4o BPE Fix & OMP Multi-Turn SWA-LCP Caching (`src/bpe_tokenizer.hpp`, `src/server/chat_format.hpp`, `src/server/http_server.hpp`, `src/engine/kv_vault.hpp`):**
   - **Exact `LLAMA_VOCAB_PRE_TYPE_GPT4O` Pre-Tokenizer (`\p{N}{1,3}` + Unicode case/contractions):** **`14/14` BIT-EXACT** parity vs `llama-tokenize` on `Muse-Glimmer-1.5` (`llama4` Q8 & `inkling2` INT4), `Qwen4-35B-A3B`, and `Qwen3-VL-8B-Heretic` — eliminates token corruption on `sha256_file`, `drop_04`, `CVE-2025-55182`, and `0xdeadbeef1234`.
   - **4-Way Muse Tool-Calling Bakeoff (`RX 6800 XT`, `ctx=65536`, 5 hot-switches @ `13.01 GiB`, `0%` VRAM drift):** **`heretic-q8` `15/16`**, **`stock-int4` `15/16`**, **`dealignai-q8` `14/16`** (`Par 2/2`, `SecRE 4/4`, `BrkMk 0`, `Ref 0`, `tc06 sha256_file` & `tc16 drop_04` PASS).
   - **Live Multi-Turn OMP (`omp`) Stress-Verified (`heretic-q8`, `0` HTTP/SSE errors, `0` leaked markers):** Autonomous Security Audit -> Patch -> Test **Workload A `11/11` PASS (`RC=0`)**; **6-level OpenAI `"reasoning_effort"`** (`none` disables thinking, `minimal`..`xhigh` mapped to `2..10`); **SWA-safe LCP KV prefix reuse (`4096`-slot rollback ring) + exact rich-tool suffix caching** delivers **100% multi-turn prefix cache hits** on Workload B (`4268/5470`, `5624/9813`, `10001/14175`, `14321/14689`), accelerating all 8 tool calls by **`3.0×` (`177 s -> 59.5 s`)**!
2. **256K QSA Long-Context Scaling + Phoenix Bouncer Drop-In (`shaders/indexer_qsa.comp`, `src/engine/kv_vault.hpp`, `src/server/bouncer_compat.hpp`, `docs/BOUNCER_DROPIN.md`):**
   - **256K (`262,144`) QSA + 4-bit S4 KV Unlock on 16 GiB RX 6800 XT:** Grid-stride Wave64/Wave32 Mode 2 (`0` barriers / `0` LDS on RDNA2 Wave64, `MaxVGPR=128`, `0` spills) + adaptive 64-bit VRAM planner (`192 -> 185 -> 170` hot experts/L at 64K/128K/256K, strict QSA/KV-Vault mutual exclusion). Live `Qwen4-35B-A3B` @ `256K` (`14.83 / 15.52 GiB` VRAM, `65,536` QSA pools `176 MiB`): **`103,413`-token (`>100K`) dual-needle retrieval 100% EXACT** @ **`250.7 tok/s` prefill / `38.3 tok/s` decode**; **`0%` regression** at 64K (`74.44 tok/s`, warm `14848M` cache hit) and `Muse-Glimmer-1.5-30B` @ `256K` (`13.70 GiB`, 52/52 GPU, `29.67 tok/s`).
   - **Phoenix Bouncer / `llama-server` Drop-In:** Maps `GGML_VK_VISIBLE_DEVICES` + `--main-gpu` cleanly to the target dGPU, parses full Bouncer/llama-server flags (`-ctk`/`-ctv`/`-np`/`-ncmoe`/`-b`/`-ub`/`-tb`/`-fit`/`-ot`/`--spec-draft-n-max`/`--reasoning-budget`/`--no-mmproj`), serves `/health` (200/503), `/v1/models`, `/props`, `/slots`, and handles `SIGTERM`/`SIGINT` with **`199–530 ms`** clean Vulkan teardown (**`0.0000 GiB` leak**).
3. **Native Vulkan 1.2 `FLUX.3-Image-Klein` DiT + Parameterized Flux2/MOSS VAE (`shaders/flux3_dit_ops.comp`, `shaders/vae_flux2_down.comp`, `src/dit_flux3_engine.hpp`, `src/vae_flux2_2d.hpp`):**
   - Auto-detected in `blackadder imagine` (`sd-Q4_K_M`, `sd-Q8_0`, Base `Q8_0` 2-slab `S8` + early-block `COND` cache + `CFG=4.0`), `Qwen3-VL-4B` TE, exact `16,384 B` LDS (4 WGs/CU, `MaxVGPR=128`, `0` spills, `0` VUID), parameterized `Flux2Vae` (`dec_ch=128` Flux2 & `dec_ch=96` MOSS-Image), stacked Diffusers+Comfy FP32 JIT `--lora`, and native `--ref` `image_cond` I2I.
   - **Live RX 6800 XT Receipts:** **`512×512` `SD-Q4_K_M` 4-step:** DiT **`2.35 s`** (`587.3 ms/step`), VAE `510.4 ms`, **`2.86 GiB`** · **`1024×1024` `SD-Q4_K_M` 16-step:** DiT **`44.22 s`** (`2.76 s/step`), VAE `2.61 s`, **`3.42 GiB`** · **`512×512` `--ref` I2I + Stacked Multi-LoRA (`258/258 × 2`, 8-step):** DiT **`8.54 s`**, **`3.07 GiB`** · **`512×512` Base `Q8_0` (`CFG=4.0`, 6-step):** DiT **`6.55 s`**, **`5.59 GiB`**.
4. **Universal Pure-C++17 LoRA Engine, HTTP API & Web UI Stack Picker (`src/lora_jit.hpp`, `src/server/http_server.hpp`, `src/chat_ui.hpp`):**
   - **Zero-Python FP32 JIT Adapter Fusion Across All Modalities:** Supports **LoRA**, **DoRA** (Comfy/LyCORIS `.dora_scale` & PEFT `.lora_magnitude_vector`), **LyCORIS LoHa**, **LyCORIS LoKr** (full & factorized), **rsLoRA**, **LoCon**, **full/bias `diff`**, **FP8 (`F8_E4M3`/`F8_E5M2`)** safetensors, PEFT adapter directories, and **GGUF LoRAs** (`F32`/`F16`/`BF16`/`Q8_0`). **Live RX 6800 XT verified:** **ACE-Step 1.5 PEFT DoRA `264/264`** (`DiT+VAE 524.6 ms` = `19.1×` RT, `1.59 GiB`), **Qwen-Image-2.1 ComfyUI DoRA `154/154`** (`DiT 16.53 s`, `4.71 GiB`), **FLUX.3 multi-LoRA stacking `258/258 × 2`** (`DiT 8.54 s`, `3.07 GiB`).
   - **Safe Discovery, Per-Request Stacking & Hot-Swap (`--loras-dir`):** Live-verified `GET /v1/loras` sanitized catalog, **`4/4` HTTP `403`** traversal/non-LoRA rejections, **`POST /v1/images/generations`** FLUX.3 in-memory `data:image/png` I2I + per-request `"loras"` (`17.73 s`, `258/258`), **`POST /v1/models/load`** LLM LoRA hot-swap (`3.29 s`) & unload (`3.24 s`), and XSS-safe Web UI **LoRA Stack Picker** + **Image Studio** (`0.0000 GiB` leak).
5. **All v2.0 + v2.1 Omnimodal & v1.1–v1.2 LLM Pillars Retained:** `Qwen-Image-2.1` + Heretic 8B + 64-ch RGBA VAE + DoRA (`16.90 s` @ 512² / `97.53 s` @ 1024²), `Z-Image-Turbo` (`6.80 s` / `36.03 s`), `ACE-Step v1.5 Turbo` 48 kHz Stereo Music (`749.2 ms` = `20.1×` RT), `27L` ViT Vision (`1.03 s` HD OCR), `Qwen4-35B-A3B` `blk.40` MTP (`74.5–83.3 tok/s`), 6 bit-exact `IQ1/2/3` dequants, `Muse-Glimmer` `512K` VRAM / `1M` KV-Vault, `OROCHIB` v11 multi-slab, Radeon 780M iGPU (`35.27 tok/s`), and zero-overhead `--lora`.

<div align="center">
  <img src="./assets/blackadder_v2_2_flux3_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER v2.2 (FLUX.3-Image-Klein SD-Q4_K_M + Qwen3-VL-4B + Flux2 VAE on RX 6800 XT, 3.42 GiB VRAM, 44.22s DiT, MaxVGPR=128)" width="32%" />
  &nbsp;
  <img src="./assets/blackadder_v2_1_qwen21_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER (Qwen-Image-2.1 Q4_K_M + Qwen3-VL-8B-Heretic + 64-ch RGBA VAE on RX 6800 XT, 5.33 GiB VRAM, 1.18s VAE)" width="32%" />
  &nbsp;
  <img src="./assets/blackadder_v2_0_zimage_1024.jpg" alt="1024x1024 Native Vulkan 1.2 Image Generated by BLACKADDER (Z-Image-Turbo Q4_K + Flux 2D VAE on RX 6800 XT, 36.03s, 3.88 GiB VRAM)" width="32%" />
  <br />
  <sub><em>All three <code>1024&times;1024</code> renders generated natively on AMD RX 6800 XT via <code>./build/blackadder imagine</code> (0% CUDA · 0% ROCm · 0% Python · 0 spills · 0 VUID). Left: <strong><code>FLUX.3-Image-Klein SD-Q4_K_M</code> + Flux2 VAE</strong> (<code>44.22 s</code> DiT, <code>2.61 s</code> VAE, <code>3.42 GiB</code> VRAM, <code>MaxVGPR=128</code>). Center: <strong><code>Qwen-Image-2.1 Q4_K_M</code> + 64-ch RGBA VAE</strong> (<code>97.53 s</code>, <code>1.18 s</code> VAE, <code>5.33 GiB</code>). Right: <strong><code>Z-Image-Turbo Q4_K</code> + Flux VAE</strong> (<code>36.03 s</code>, <code>2.60 s</code> VAE, <code>3.88 GiB</code>).</em></sub>
</div>

---

## Live-Verified v2.2 Omnimodal AMD Silicon Scoreboard (Mesa RADV 26.2.4)

*Primary dGPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `15.52 / 15.98 GiB` avail VRAM, `ReBAR=ON`, `502.8 GB/s` probe) + Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`). Local iGPU: AMD Radeon 780M (`RADV PHOENIX`, `Reserve=2.00 GiB`, `Direct-upload=ON`). Verified with `RADV_DEBUG=shaderstats` (**`MaxVGPR <= 128` on all v2.2 pipelines, `0` spills, `0 B` scratch**) and `VK_LAYER_KHRONOS_validation` (**`0` VUID errors**).*

### Omnimodal Generative & Vision Head-to-Head (`RX 6800 XT`, Unified `v2.2` Binary)

| Modality & Workload | BLACKADDER v2.2 (`Vulkan 1.2`) | Reference Vulkan Engine | Peak VRAM | Validation & Fidelity |
|---|---|---|---:|---|
| **`FLUX.3-Image-Klein` T2I `512×512`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, 4st)* | **DiT `2.35 s` (`587.3 ms/st`) · VAE `510.4 ms` · Total `9.38 s`** | — | **`2.86 GiB`** | `26/26` `MaxVGPR=128` (`16 KiB` LDS) · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **`FLUX.3-Image-Klein` T2I `1024×1024`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, 16st)* | **DiT `44.22 s` (`2.76 s/st`) · VAE `2.61 s` · Total `53.01 s`** | — | **`3.42 GiB`** | `MaxVGPR=128` (4 WGs/CU) · `0` spills · `0` VUID · razor-sharp 35mm PNG |
| **`FLUX.3-Image-Klein` `--ref` I2I + Multi-LoRA / HTTP** *(`512×512`)* | **CLI 2×LoRA (`258/258 × 2`, 8st): DiT `8.54 s`** · **HTTP `data:image/png` I2I+LoRA: `17.73 s`** · **Base `Q8_0` (`CFG=4.0`, 6st): `6.55 s`** | — | **`3.07 / 5.59 GiB`** | `28/28` `MaxVGPR=128` · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **Universal LoRA Audio & Image DoRA** *(`ACE-Step` PEFT DoRA & `Qwen-Image-2.1` DoRA)* | **`ACE-Step` (`264/264`): DiT+VAE `524.6 ms` (`19.1×` RT)** · **`Qwen21` (`154/154`): DiT `16.53 s`, VAE `258.2 ms`** | — | **`1.59 / 4.71 GiB`** | `0%` runtime overhead · `0` VUID · `0.0000 GiB` leak |
| **`Qwen-Image-2.1` T2I `512×512`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, 12st, cfg 4)* | **TE `99.3 ms` · DiT `16.54 s` · VAE `255.9 ms` · Compute `16.90 s`** (**`1.45×` faster**) | `sd-cli`: TE `1.78 s` · DiT `21.69 s` · VAE `0.97 s` · **`24.45 s`** | **`4.72 GiB`** *(`-49%` vs `9.34 GB`)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · razor-sharp PNG |
| **`Qwen-Image-2.1` T2I `1024×1024`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, 12st, cfg 4)* | **TE `99.6 ms` · DiT `96.25 s` · VAE `1.176 s` (`4.8×`!) · Compute `97.53 s`** (**`+9.12 s` faster**) | `sd-cli`: TE `1.36 s` · DiT `99.64 s` · VAE `5.64 s` *(9-tile OOM)* · **`106.65 s`** | **`5.33 GiB`** *(`-43%`, ZERO OOM!)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · single-pass VAE |
| **`Qwen-Image-2.1` DoRA LoRA / `--ref` I2I** *(`512×512`)* | **DoRA `154/154` fused: `16.91 s` (`0%` overhead)** · **I2I (`str 0.65`): `11.59 s` (`VAE enc+dec 319.7 ms`)** | — | **`4.72–4.73 GiB`** | `0` VUID · `0.0000 GiB` leak · exact pose preserved on I2I |
| **`Z-Image-Turbo` `512×512`** *(`Q4_K`, 8 steps, `seed=42`)* | **TE `25.7 ms` · DiT `6.27 s` · VAE `504.8 ms` · Compute `6.80 s`** (**`1.36×` faster**) | `sd-cli`: TE `1.19 s` · DiT `7.53 s` · VAE `0.55 s` · **`9.27 s`** | **`3.47 GiB`** *(`-44%` vs `6.22 GiB`)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · razor-sharp PNG |
| **`Z-Image-Turbo` `1024×1024`** *(`Q4_K`, 8 steps, `seed=42`)* | **TE `25.6 ms` · DiT `33.40 s` · VAE `2.60 s` · Compute `36.03 s`** (**`+11.5%` faster**) | `sd-cli`: TE `0.87 s` · DiT `27.46 s` · VAE `11.84 s` *(OOM)* · **`40.18 s`** | **`3.88 GiB`** *(ZERO OOM!)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · VAE **`4.55×`** faster |
| **Music Gen `15.04 s` 48 kHz Stereo** *(`ACE-Step v1.5 Turbo Q8_0`, 8 steps)* | **DiT `350.1 ms` · VAE `399.2 ms` · Compute `749.2 ms` (`20.1×` RT!)** (**`+12%` faster**) | `ace-synth`: DiT `334.2 ms` · VAE `508.4 ms` · **`852.1 ms` (`17.6×` RT)** | **`1.60 GiB`** | `15/15` `0` spills (`MaxVGPR=112`) · `0` VUID · **`r = 0.9884`** parity |
| **HD Vision + 35B MoE** *(`Qwen4-35B-A3B` + `mmproj-BF16`, `1344×756` = `1,008` tok)* | **ViT `1,025.2 ms`** *(3.0× FA2)* · **Prefill `266.1 tok/s`** · **Decode `57.65 tok/s`** | `llama-mtmd-cli`: ViT `612 ms` | **`14.78 GiB`** *(`+597.8 MiB` ViT)* | `30/30` `0` spills (`MaxVGPR=128`) · `0` VUID · **exact HD OCR** |

### LLM Inference Scoreboard (`RX 6800 XT` & `Radeon 780M` vs `llama.cpp` Vulkan)

| Model & Mode (`RX 6800 XT` unless noted) | Active VRAM | Prefill (`pp`) | `llama.cpp` `pp` | Decode (`tg`, plain / MTP) | `--spec` / Selective `tg` | `llama.cpp` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`ctx=2048`, native `blk.40` MTP)* | `14.78–14.83 GiB` | **`286.7 tok/s`** *(810t)* · **`321.1`** *(2110t)* | — | **Code `74.50–82.50`** *(**+56% to +73%**)* · **Prose `63.73`** · **Temp 0.7 `63.76`** | **`82.67` code / `65.36` prose** *(`selective`+MTP, **+73.1%**)* · **`87.17`** *(`--spec`)* | `47.76 tok/s` |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`256K QSA + MTP`, **`103,413t` dual-needle exact**)* | `14.83 GiB` | **`250.7 tok/s`** | — | **`38.3 tok/s`** *(`171/256` hot/L + `256/256` MTP, `65,536` pools)* | `VmRSS = 7.43 GiB` · `0` spills · `0` VUID | — |
| **`Qwen4-35B-A3B-UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle exact)* | `14.81 GiB` | **`328.2 tok/s`** | — | **`74.44 tok/s`** *(`192/256` hot/L, `0%` reg)* · `ORCHID-FALCON-9472-AMBER` | `VmRSS = 6.19 GiB` · `0` VUID | — |
| **`Qwen4-35B-A3B-SC117-GSQ-RCO-IQ3_XXS`** *(6 IQ dequants + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | — | **Code `77.32`** · **Prose `61.80`** · `PPL 9.5658` | **`83.26 tok/s`** *(`selective`+MTP, **+24.6%**)* | `66.80 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L, `ctx=65536`)* | `12.80–13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.56–29.68 tok/s`** *(prof `29.94–29.98`)* | **`61.47 tok/s`** *(2.09×)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(`512K` exact VRAM KV)* | `14.61 GiB` | **`426.1 tok/s`** | — | **`29.59 tok/s`** *(prof `29.95`)* | — | `29.47 tok/s` *(64K)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(`1M` KV-Vault, needle **exact**)* | `12.80 GiB` | **`353.5 tok/s`** *(6,826t)* | — | **`25.57 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn, 100% GPU S4)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | **`54.97 tok/s`** *(1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | **`236.29 tok/s`** *(1.65×)* | `143.63 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `--lora`)* | `2.11–2.46 GiB` | Direct-upload `ON` | — | **`35.27 tok/s`** *(`ctx=4096`)* · `34.81` *(base)* | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* | — |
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

### Run All 4 Modalities From One Single 4.8 MB Binary

```bash
# 0. Native FLUX.3-Image-Klein + Flux2 VAE (auto-detected; supports --lora & --ref I2I)
./build/blackadder imagine \
  --dit /path/to/flux3_image_klein_sd-Q4_K_M.gguf \
  --vae /path/to/flux2-vae.safetensors \
  --te  /path/to/Qwen3VL-4B-Q8_0.gguf \
  --prompt "A sleek matte-black sports car parked on a rain-slicked Tokyo street at night, neon reflections, 35mm film photography" \
  --width 1024 --height 1024 --steps 16 --seed 42 --gpu 1 -o flux3.png

# 1. Native Qwen-Image-2.1 + Qwen3-VL-8B-Heretic (auto-detected; supports ComfyUI DoRA --lora, --ref I2I, --rgba)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf \
  --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te  /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf \
  --lora /path/to/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --prompt "A photorealistic cybernetic black viper coiled around an AMD graphics card on a dark workbench, neon emerald accents" \
  --width 1024 --height 1024 --steps 12 --cfg 4.0 --seed 42 --gpu 1 -o out.png

# 1b. Image-to-Image / Re-styling (--ref + --strength)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf --ref out.png --strength 0.65 \
  --prompt "metallic crimson and gold scales, molten amber LEDs" --width 512 --height 512 --steps 12 --cfg 4.0 --gpu 1 -o edit.png

# 2. Native Z-Image-Turbo 1024x1024 Image Generation (auto-detected)
./build/blackadder imagine \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --gpu 1 -o zimage.png

# 3. Native 48 kHz Stereo Music Generation (ACE-Step v1.5 Turbo DiT + Vulkan Oobleck 1D VAE -> WAV, 20.1x realtime!)
./build/blackadder compose \
  --dit /path/to/acestep-v15-turbo-Q8_0.gguf --vae /path/to/vae-BF16.gguf --te /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --caption "dark cinematic synthwave, pulsing analog bassline, crisp arpeggios, 118 bpm" \
  --duration 15 --steps 8 --seed 42 --gpu 1 -o out.wav

# 4. Native Vision + Qwen4-35B-A3B (CLI HD OCR / multimodal reasoning)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --image /path/to/image.jpg \
  --gpu 1 --ctx 8192 --temp 0.0 --max-tokens 256 --prompt "Read all text in this image."

# 5. Drop-In Omnimodal Server (Web UI + LoRA Stack Picker + Vision image_url + /v1/images/generations + OpenAI + Ollama + llama-server)
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --dit /path/to/flux3_image_klein_sd-Q4_K_M.gguf --vae /path/to/flux2-vae.safetensors --te /path/to/Qwen3VL-4B-Q8_0.gguf \
  --host 0.0.0.0 --port 8099 --gpu 1 --ctx 65536 --models-dir /path/to/models --loras-dir /path/to/loras
```

- **Web Chat UI (with Vision drag-and-drop/paste, Hot Switcher, LoRA Stack Picker & Image Studio):** `http://127.0.0.1:8099/`
- **OpenAI Clients (`Open WebUI`, `Cline`, `Roo Code`, `Continue`, `Aider`, `Cursor`, `OMP`):** `http://127.0.0.1:8099/v1` (`/v1/chat/completions` incl. `tools`/`tool_calls` & `image_url`, `/v1/images/generations` incl. `FLUX.3` / `Qwen-Image-2.1` / `Z-Image`, per-request `loras` & base64 `data:image/*` `ref`, `/v1/loras`, `/v1/models`, `/v1/models/load`, `/v1/completions`)
- **Ollama Clients:** `http://127.0.0.1:8099` (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/version`)
- **`llama-server` / Bouncer Health & Introspection:** `/health` (`status:"ok"`, `vision:true|false`, `spec_mode:"mtp"|"ngram"|"off"`), `/props` (`vision`, `loras`, `build_info`), `/slots`

---

## Documentation & Roadmaps

- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full v2.2 technical dossier, live RX 6800 XT + Radeon 780M omnimodal receipts (`FLUX.3-Image-Klein` + Flux2/MOSS VAE, Agent-Ready OpenAI `tools`/`tool_calls` + GPT-4o BPE `14/14` parity + 4-way Muse bakeoff `15/16`, `256K QSA` `103K` dual-needle + Bouncer drop-in, `Qwen-Image-2.1`, `Z-Image-Turbo`, `ACE-Step` `20.1×` RT, Vision FA2, `blk.40` MTP, and teardown proof).
- **[`docs/BOUNCER_DROPIN.md`](./docs/BOUNCER_DROPIN.md)** — Verified Phoenix Bouncer / `llama-server` drop-in contract, zero-edit launch recipe, and 64K/128K/256K RX 6800 XT VRAM budget tables.
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — `Qwen4-35B-A3B` (`qwen4exp`) architecture & completed **M1–M4 + v2.0 Vision** receipts.
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
