# BLACKADDER v2.3.3

![BLACKADDER](./assets/blackadder_hero.jpg)

> **Upstream Attribution & License (AGPL-3.0)**
> **BLACKADDER** is an AMD RDNA2 / RDNA3 / Mesa RADV Vulkan 1.2 fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`HEAD 3b83ead5`, tag `v0.2.3`), originally created by **[@_Vinnj](https://github.com/1picassoai)** (`1picassoai/orochi`). All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER inherits and preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What's New in BLACKADDER v2.3.3

- **Immediate HTTP/SSE/Non-Streaming Client-Disconnect Abort & Slot/KV Hygiene** (`src/server/http_server.hpp`, `src/engine/{forward_step,forward_batch}.inc`, `src/engine/qwen4_mtp.inc`, `tests/test_disconnect_abort.cpp`): POSIX `poll(POLLIN | POLLRDHUP, 0)` + `MSG_PEEK | MSG_DONTWAIT` (handles `FIN` incl. unread trailing bytes, `RST`/`POLLERR`/`POLLHUP`, `POLLNVAL`, shutdown), `MSG_NOSIGNAL` `send_all()` + `bool reply_raw()`/`reply_http()`, silent-buffer polling during UTF-8 / `StopSeqFilter` / `<think>` / `<tool_call>` buffering, abort checks across all 4 streaming and 4 non-streaming decode paths, decoupled HTTP cancel probe (`extra_cancel=nullptr`), `thread_local ScopedCancelProbe` mid-layer cancel hooks (incl. `step_mtp_speculative` bailout), `HttpSlotGuard`, and conservative `attempted_end` SWA-safe recovery (`decide_cancel_kv_action`). Verified **`148 / 148`** ASan+UBSan assertions (`test_disconnect_abort`) and live **AMD RX 6800 XT (RDNA2, Mesa RADV Vulkan 1.2)** **`50 ms` GPU release (`91% -> 0%`, `slot_idle=50ms`, verbatim parity PASS)**.
- **Exact-FP32 `shaders/gemm_s8_tiled.comp` & Grouped MoE Tiled Dispatch**: `BM=64xBN=64xBK=32` planar S8 GEMM (`int8 [-128..127]` lossless in `float16_t s_W[32][68]`, exact FP32 activations/accum, K-phase rotation; `64` VGPRs vs `128` in `gemm_s8_batch`, `0` spills, `13,312 B` LDS, `16` sg/SIMD, **`1.77-2.07x`** vs `gemm_s8_batch` on Radeon 780M `B=256`, worst FP64 err `1.436e-03`), preserving exact-FP32 Nemotron-H `wdown` prefill when `!nemotron_idp`, plus `gemm_s4_tiled_spv` reuse for grouped MoE (`grp.nh >= 32`).
- **`shaders/mtp_moe_allgpu.comp` 2->4 Rows/Warp & Zero-Bounce GPU MTP Router**: `local_size_x` `128 -> 64` (keeps existing dispatch grid; `80` VGPRs, `0` spills, `3,072 B` LDS, `12` sg/SIMD, FP64 parity `<= 5.005e-04`), plus `p_mtp_router_gpu` writing directly to VRAM `b_mtp_rlog` (flag bit 7 `rlog_off_H`) and `thread_local` vector reuse in `mtp_compute_dist()`.
- **Persistent `VkPipelineCache`, Queue Guard & `OROCHI_CPU_SPIN`**: Atomic temp+rename disk cache under `~/.cache/blackadder/` (`64 MiB` cap, corrupt fail-open, `OROCHI_NO_PIPELINE_CACHE=1`; **`328,544 B`** live on RX 6800 XT), explicit graphics+compute queue preference (`OROCHI_COMPUTE_QUEUE=1` fallback), and `OROCHI_CPU_SPIN` (default `80000`, clamped `0..5000000`).
- **Combined Verification:** `0` `-Wall -Wextra` warnings, **`46 / 46`** `spirv-val --target-env vulkan1.2`, ASan+UBSan suites green (`test_disconnect_abort` `148/148`, `test_v231_ckpt_cache` `95/95`, `test_qwen4_mtp`, `test_utf8_chat_fixes` `4/4`), live AMD RX 6800 XT (`nemotron_h_moe`, `kv_mode=gpu_vram_8bit`, `ctx=262144`, `15.243 / 15.481 GiB` VRAM) `770.3 pp / 90.1 tg tok/s` end-to-end streaming TTFT/decode (cold `110/128` + PCIe slab), `0.50 GiB` idle after stop. Ranked v2.4+ roadmap in [`docs/SPECULATIVE_ROADMAP_V24.md`](./docs/SPECULATIVE_ROADMAP_V24.md).

---

## What BLACKADDER v2.3 Delivers (The 5.0 MB Zero-ROCm Hybrid Mamba-2 + Agent-Ready Omnimodal AMD Engine)

**BLACKADDER v2.3** adds full native Vulkan 1.2 **Nemotron-H Mamba-2 SSM + Non-Gated `ReLU²` MoE + Pure NoPE 1M-Context** execution alongside BLACKADDER's agent-ready, 256K QSA, universal-LoRA, 4-modality bare-metal AMD RDNA2 / RDNA3 / Mesa RADV engine — all inside **one 5.0 MB static binary** (`45 / 45` validated SPIR-V 1.2 compute shaders, **`16 / 16` ASan+UBSan unit test suites**, **`0` warnings**, **`MaxVGPR=64` Mamba-2 / `128` overall**, **`0` spilled VGPRs / `0 B` scratch**, **`0` VUID errors**, **`0.0000 GiB` VRAM leak**):
0. **Native Vulkan 1.2 `nemotron_h_moe` Engine (`Nemotron-Labs-Cascade-3-30B-A3B-Heretic`, `shaders/mamba2_{step,batch}.comp`, `shaders/relu2_moe_ops.comp`, `shaders/mtp_moe_allgpu.comp`, `src/gguf_jit.hpp`, `src/bpe_tokenizer.hpp`, `src/server/chat_format.hpp`):**
   - **52-Layer Hybrid Architecture (`23` Mamba-2 SSM + `23` Non-Gated `ReLU²` MoE + `6` Pure NoPE GQA Attention):** Register-resident Wave32 Mamba-2 scan (`64 × 64 × 128`, `MaxVGPR=64`, `MaxLDS=1024 B`, `0` spills, `17,049,773` GPU checks in `test_mamba2_nemotron`), pure NoPE attention (`rot_dim=0`, `32Q / 2KV × 128D`), 2-matrix non-gated `ReLU²` MoE (`MI 1856 -> 1920` zero-padded, sigmoid+bias top-6 router with unbiased `2.5` norm floor `6.103515625e-5`), and exact FP32-activation AVX-512/AVX2 S4 cold kernels.
   - **Layer-Packed `128/128` All-GPU Zero-Stall Decode + Zero-Copy PCIe Cold Prefill:** `4000 MiB` slab packing fits 6 full `128/128` MoE layers per slab (`21/23` full GPU in `S8-BB`, `22/23` full GPU in `OROCHI_S8_MODE=off`), eliminating per-layer CPU router stalls via 4-wave autonomous GPU dispatch (`mtp_moe_allgpu.comp` `act_mode=5`), while wrapping the cold tail in a `0.00 GiB`-VRAM host-pinned PCIe SSBO for `B_cap=256` GPU prefill.
   - **Live RX 6800 XT Receipts (`0` VUID, `0` spills, `+0.0000 GiB` leak):** **`148.84 tok/s` `tg128`** (`OROCHI_S8_MODE=off`, **`+37.2%` vs hand-tuned peak `llama.cpp-b13146-vulkan` `108.49 tok/s`**), **`108.95 tok/s`** (`S8-BB` CPU tail) / **`105.25 tok/s`** (`S8-BB` default PCIe) & **`972.7–1,057.7 tok/s` `pp2048`** (`15.33 GiB` VRAM); **`64K` needle (`65,280` tok) EXACT (`749281`, `0.11 GiB` KV)**, **`256K` needle (`261,888` tok) EXACT (`381645`, `0.42 GiB` KV)**, **`512K` live `93.65 tok/s` (`0.84 GiB` KV)**, and **`1M` (`1,048,576`) live `78.14 tok/s` (`1.69 GiB` KV + `46 MiB` Mamba-2 state in `15.32 GiB` VRAM)**.
   - **Tekken BPE (`18/18` + `P1..P4` Bit-Exact), Jinja Template, Parallel XML `tool_calls` & Mamba-2 Prefix Cache:** Exact `LLAMA_VOCAB_PRE_TYPE_TEKKEN` pre-tokenizer (`64 KB` in `45.3 ms`), exact `chat_template.jinja` parity with `enable_thinking` & `reasoning_effort`, non-streaming & streaming SSE parallel `<tool_call><function=...>` parsing (`sha256_file` + `lookup_cve`), and Mamba-2-safe full-prefix cache reuse (`537/633` cached multi-turn `role:"tool"` tokens reused at `0s` re-prefill).
1. **Agent-Ready Native OpenAI `tools`/`tool_calls`, Muse GPT-4o BPE Fix & OMP Multi-Turn SWA-LCP Prefix Caching (`src/bpe_tokenizer.hpp`, `src/server/chat_format.hpp`, `src/server/http_server.hpp`, `src/engine/kv_vault.hpp`):**
   - Exact `LLAMA_VOCAB_PRE_TYPE_GPT4O` pre-tokenizer (`\p{N}{1,3}` + Unicode case/contractions) with **`14/14` BIT-EXACT** parity vs `llama-tokenize` on `Muse-Glimmer-1.5` (`llama4` Q8 & `inkling2` INT4), `Qwen4-35B-A3B`, and `Qwen3-VL-8B-Heretic` — fixes `sha256_file`, `drop_04`, `CVE-2025-55182`, `0xdeadbeef1234`.
   - Native OpenAI `tools`, `tool_choice` (`auto`/`none`/`required`/specific function), structured messages (`content:null`, assistant `tool_calls`, `role:"tool"` + `tool_call_id`), **6-level `"reasoning_effort"`** (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`), non-streaming `message.tool_calls` + 1B-chunk-safe SSE `delta.tool_calls` + `finish_reason:"tool_calls"` across **Muse Harmony/Atem** (`<atem:function_calls>`) and **Qwen3/Qwen4** (Hermes JSON + Qwen4 XML `<function=...>` + `<think>` separation).
   - **Live 4-Way Muse Bakeoff & Real-World OMP Stress Receipts (`RX 6800 XT`, `ctx=65536`):** Bakeoff **`heretic-q8` `15/16`**, **`stock-int4` `15/16`**, **`dealignai-q8` `14/16`** (`Par 2/2`, `SecRE 4/4`, `BrkMk 0`, `Ref 0`). Live OMP multi-turn stress on `heretic-q8`: Workload A autonomous security audit->patch->test **`11/11` PASS (`RC=0`)**; Workload B (C++17 `bouncer_compat.hpp` audit) achieved **100% multi-turn KV prefix cache hits** (`4268/5470`, `5624/9813`, `10001/14175`, `14321/14689`) via SWA-safe LCP (`4096`-slot rollback ring) + exact rich-tool suffix caching, cutting 8-tool-call runtime **`3.0×` (`177 s -> 59.5 s`)** with `0` HTTP/SSE errors and `0` leaked markers.
2. **256K QSA Long-Context Scaling + Phoenix Bouncer Drop-In (`shaders/indexer_qsa.comp`, `src/engine/kv_vault.hpp`, `src/server/bouncer_compat.hpp`, `docs/BOUNCER_DROPIN.md`):**
   - Grid-stride Wave64/Wave32 Mode 2 QSA indexer (`0` barriers / `0` LDS on RDNA2 Wave64, `MaxVGPR=128`, `0` spills) + shared 64-bit VRAM/SSBO/pool layout planner (`plan_context_vram`) with strict QSA/KV-Vault mutual exclusion and adaptive MoE hot-expert budgeting (`192 -> 185 -> 170` hot/L at 64K/128K/256K).
   - **Live `Qwen4-35B-A3B` @ `256K` (`ctx=262144`):** `14.83 / 15.52 GiB` VRAM (`171/256` hot/L + `256/256` MTP + `65,536` QSA pools `176.0 MiB` + `1.55 GiB` S4 KV, `7.43 GiB` host RSS), **`103,413`-token (`>100K`) dual-needle retrieval 100% EXACT** (`COBALT-LYNX-4819` + `OBSIDIAN-VIPER-7391` past `95K`) @ **`250.7 tok/s` prefill / `38.3 tok/s` decode**; `0%` regression at 64K (`74.44 tok/s`, `14848M` cache hit) and `Muse-Glimmer-1.5-30B` @ `256K` (`13.70 GiB`, 52/52 GPU, `29.67 tok/s`).
   - **Phoenix Bouncer / `llama-server` Drop-In:** `resolve_vk_device_index` (`GGML_VK_VISIBLE_DEVICES` + `--main-gpu`), full Bouncer CLI flags, `/health` (200/503) + `/v1/models` + `/props` + `/slots`, and async-signal-safe `SIGTERM`/`SIGINT` Vulkan teardown in **`199 ms`** (`0.0000 GiB` leak).
3. **Native Vulkan 1.2 `FLUX.3-Image-Klein` DiT + Parameterized Flux2/MOSS VAE (`shaders/flux3_dit_ops.comp`, `shaders/vae_flux2_down.comp`, `src/dit_flux3_engine.hpp`, `src/vae_flux2_2d.hpp`):**
   - Auto-detected in `blackadder imagine` (`sd-Q4_K_M`, `sd-Q8_0`, Base `Q8_0` 2-slab `S8` + early-block `COND` cache + `CFG=4.0`), `Qwen3-VL-4B` TE, exact `16,384 B` LDS (4 WGs/CU, `MaxVGPR=128`, `0` spills / `0 B` scratch), parameterized `Flux2Vae` encoder+decoder (`dec_ch=128` Flux2 & `dec_ch=96` MOSS-Image), stacked Diffusers+Comfy FP32 JIT `--lora`, and native `--ref` `image_cond` I2I.
   - **Live RX 6800 XT Receipts (`0` VUID, `0.0000 GiB` leak):** `512×512` `SD-Q4_K_M` 4-step DiT **`2.35 s`** (`587.3 ms/st`, `2.86 GiB`) · `1024×1024` `SD-Q4_K_M` 16-step DiT **`44.22 s`** (`2.76 s/st`, VAE `2.61 s`, `3.42 GiB`) · `512×512` `--ref` I2I + LoRA (`258t` fused, 8-step) DiT **`8.73 s`** (`3.07 GiB`) · `512×512` Base `Q8_0` (`CFG=4.0`, 6-step) DiT **`6.55 s`** (`5.59 GiB`).
4. **Universal Pure-C++17 LoRA Engine, `--loras-dir` HTTP API & Web UI Stack Picker (`src/lora_jit.hpp`, `src/server/http_server.hpp`, `src/chat_ui.hpp`):**
   - Pure-C++17 FP32 JIT fusion supporting **LoRA**, **DoRA** (`.dora_scale` & PEFT `.lora_magnitude_vector`), **LyCORIS LoHa**, **LyCORIS LoKr** (full & factorized), **rsLoRA**, **LoCon**, **full/bias `diff`**, **FP8 (`F8_E4M3`/`F8_E5M2`)** safetensors, PEFT adapter directories, and **GGUF LoRAs** (`F32`/`F16`/`BF16`/`Q8_0`) with cross-arch key canonicalization, fused projection slicing, and per-adapter fusion telemetry (`test_universal_lora`: `140/140` ASan+UBSan PASS). **Live RX 6800 XT verified:** **ACE-Step 1.5 PEFT DoRA `264/264`** (`DiT+VAE 524.6 ms`, `19.1×` RT, `1.59 GiB`), **Qwen-Image-2.1 ComfyUI DoRA `154/154`** (`DiT 16.53 s`, `4.71 GiB`), **FLUX.3 multi-LoRA stack `258/258 × 2`** (`DiT 8.54 s`, `3.07 GiB`).
   - Safe `--loras-dir` discovery (`GET /v1/loras` sanitized catalog, **`4/4` HTTP `403`** traversal/non-LoRA rejections), per-request stacked `"loras"` + **`FLUX.3-Image-Klein`** & in-memory `data:image/png` I2I in `POST /v1/images/generations` (`200 OK` in `17.73 s`, `258/258`), hot-swap LLM multi-LoRA stacking in `POST /v1/models/load` (load `3.29 s` / unload `3.24 s`), and an XSS-safe Web UI **LoRA Stack Picker** + **Image Studio** (`test_lora_api`: `118/118` ASan+UBSan PASS, `0.0000 GiB` leak).
5. **All v2.0 + v2.1 Omnimodal Pillars Retained (`Qwen-Image-2.1`, `Z-Image-Turbo`, `ACE-Step v1.5 Turbo` Music, `27L` ViT Vision):**
   - `Qwen-Image-2.1` + Heretic 8B + 64-ch RGBA VAE + DoRA (`16.90 s` @ 512² `1.45×` vs `sd-cli` / `97.53 s` @ 1024² `4.8×` faster VAE, `5.33 GiB`), `Z-Image-Turbo` (`6.80 s` / `36.03 s`), `ACE-Step v1.5 Turbo` (`749.2 ms` = `20.1×` RT, `1.60 GiB`), and `27L` ViT Vision (`1,025.2 ms` HD OCR).
6. **Full v1.1 + v1.2 LLM Dominance Retained:** `Qwen4-35B-A3B` native `blk.40` NextN/MTP (**`74.50–83.26 tok/s`**, `+56%` to `+73%` vs `llama.cpp`), 6 bit-exact `IQ1/2/3` dequantizers (`SC117-GSQ-RCO-IQ3_XXS`), `Muse-Glimmer-1.5-30B` up to `512K` exact VRAM KV & `1M` exact KV-Vault, dynamic 32-slab `~121.9 GiB` `OROCHIB` v11 scaling, Radeon 780M iGPU (`35.27 tok/s`), and zero-overhead `--lora`.

<div align="center">
  <img src="./assets/blackadder_v2_2_flux3_1024.jpg" alt="1024x1024 FLUX.3-Image-Klein Native Vulkan 1.2 Render" width="31%" />
  &nbsp;
  <img src="./assets/blackadder_v2_1_qwen21_1024.jpg" alt="1024x1024 Qwen-Image-2.1 + Heretic Native Vulkan 1.2 Render" width="31%" />
  &nbsp;
  <img src="./assets/blackadder_v2_0_zimage_1024.jpg" alt="1024x1024 Z-Image-Turbo Native Vulkan 1.2 Render" width="31%" />
</div>

---

## Verified AMD Silicon Scoreboard (Mesa RADV 26.2.4)

**Reference Test Platforms:**
- **dGPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.52 / 15.98 GiB avail VRAM, `ReBAR=ON`, `f16=ON`, `idp=ON`, `Wave32=forced+full`, `502.8 GB/s` measured GDDR6 peak) · Mesa RADV 26.2.4 · Vulkan API 1.4.354 · AMD Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`).
- **iGPU:** AMD Radeon 780M (`RADV PHOENIX` unified-memory APU, `SafeBudget=6.42–6.52 GiB`, `Reserve=2.00 GiB` compositor guard, `Direct-upload=ON`).

**Hard Validation & Build Gates (Unified `v2.3.0` Binary, `5.0 MB`):**
- `make clean && make ARCH_FLAGS=-march=native -j$(nproc)`: **`0` warnings, `0` errors**.
- `spirv-val --target-env vulkan1.2`: **`45 / 45` SPIR-V compute shaders PASS**.
- `RADV_DEBUG=shaderstats` (`MESA_SHADER_CACHE_DISABLE=1`): **`Nemotron-Cascade-3` Mamba-2/ReLU² `30/30` (`MaxVGPR=64`, `MaxLDS=1024 B`) & live `248/248` (`MaxVGPR=128`, `MaxLDS=16384 B`), `FLUX.3-Image-Klein` Multi-LoRA+I2I `28/28` (`MaxVGPR=128`, `MaxLDS=16384 B`, 4 WGs/CU), `256K QSA` `66/66` (`MaxVGPR=128`), `Qwen-Image-2.1` `27/27` (`MaxVGPR=160`, `vae_qwen21` `VGPR=96`), `Vision` `30/30` (`MaxVGPR=128`), `Z-Image` `26/26` (`MaxVGPR=160`), `Audio DiT` `15/15` (`MaxVGPR=112`), `Qwen4` `29/29` (`MaxVGPR=128`), `MG30B` `19/19` (`MaxVGPR=128`), `Radeon 780M` `19/19` (`MaxVGPR=128`) — `0` spilled VGPRs, `0 B` scratch**.
- `VK_LAYER_KHRONOS_validation`: **`0` VUID errors/warnings** across `Nemotron-Cascade-3` (`test_mamba2_nemotron` + live 52L engine), `FLUX.3-Image-Klein` T2I + `--ref` I2I + Multi-LoRA, `ACE-Step` PEFT DoRA, `Qwen-Image-2.1` DoRA + I2I, `Qwen4` `256K` QSA+MTP, `Muse-Glimmer` OMP `tools`/`tool_calls`, `Z-Image-Turbo`, Vision (`--mmproj`/HTTP), local `Radeon 780M`, and cross-arch live HTTP hot-switches.
- **ASan + UBSan Unit Test Suites (`16 / 16` PASS under `-fsanitize=address,undefined` via `make test_all`):** `test_mamba2_nemotron` (`17,049,773` GPU checks / `0 B` leak), `test_nemotron_chat` (`18/18` + `P1..P4` real GGUF bit-exact vs `llama.cpp-b13146` + XML tools + Mamba-2 prefix cache), `test_agent_tools` (`6/6`), `test_lora_api` (`118/118`), `test_universal_lora` (`140/140`), `test_qsa_256k` (`394,105/394,105` incl. SWA 4096-slot ring proof), `test_flux3_dit` (`332/332`), `test_vae_flux2` (`17/17`), `test_qwen21_dit` (`216/216`), `test_vae_qwen21` (CPU+GPU), `test_iq_dequant` (`6/6`), `test_qwen4_mtp` (`6/6`), `test_platform_unlock`, `test_vision_mmproj` (`5/5`), `test_image_dit` (`5/5`), `test_audio_dit` (`7/7`).
- **AST Teardown Audit & Leak Check:** **100%** non-alias `VkBuf`/`VkPipe` teardown + async-signal-safe `SIGTERM` shutdown (`199–530 ms`) -> **`0.0000 GiB` leak** on live silicon (verified across `Nemotron-Cascade-3` up to `1M` ctx, `Qwen4-35B-A3B` `95.27 tok/s`, `Muse-Glimmer-1.5-30B` `29.73 tok/s`, and `FLUX.3-Image-Klein` `512×512`).

### 0. `Nemotron-Labs-Cascade-3-30B-A3B` (`nemotron_h_moe`, `IQ4_NL` `16.74 GiB`) — RX 6800 XT Head-to-Head & 1M Context Scaling

| Engine / Config (`RX 6800 XT` `16 GiB`) | Active VRAM | GPU Residency / KV | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Parity & Verification |
|---|---:|---|---:|---:|---:|---|
| Upstream `llama.cpp-b13146-vulkan` `-ngl 99` *(ReBAR spill)* | `15.93 GiB` | all GPU *(GTT spill)* | `701.7` | — | `80.51` | `0.0000 GiB` leak |
| Upstream `llama.cpp-b13146-vulkan` `llama-fit-params` | `14.87 GiB` | 19.5/23L GPU | `1,087.7` | `1,090.3` | `95.52` | `0.0000 GiB` leak |
| Upstream `llama.cpp-b13146-vulkan` PEAK *(`-ot blk.(49\|51)=CPU`)* | `15.88 GiB` | 21/23L GPU, 2L CPU | `1,399.7` | `1,395.1` | `108.49` | `2K PPL 6.4884 ± 0.25` · `0.0000 GiB` leak |
| **BLACKADDER v2.3 `S8-BB` + PCIe Zero-Copy (default)** | **`15.33 GiB`** | `21` full + `1` partial(`29`) + `1` PCIe | `867.6` | **`972.7`** | **`105.25`** (`9.50 ms`) | `0` VUID · `0` spills · `P3` exact · `P4` 32/32 exact |
| **BLACKADDER v2.3 `S8-BB` + `OROCHI_NO_PCIE_MOE=1`** | **`15.33 GiB`** | `21` full + `1` partial(`29`) + `1` CPU | — | `627.6` | **`108.95`** (`9.18 ms`) | Beats peak `llama.cpp` `tg` · `NLL 2.6212` bit-exact |
| **BLACKADDER v2.3 `OROCHI_S8_MODE=off` (All-S4 + PCIe)** | **`15.33 GiB`** | `22` full + `1` partial(`54`) + `0` tail | — | **`1,057.7`** | **`148.84`** (**`+37.2%` vs PEAK `llama.cpp`!**) | `0` VUID · `0` spills · `0.0000 GiB` leak |
| **Live `64K` Needle (`65,280` tok, 50% depth)** | **`15.37 GiB`** | `0.11 GiB` 4-bit S4 KV (100% VRAM) | `687.3` *(eff)* | — | **EXACT (`749281`)** (`94.98 s`) | `0` eviction · `0.0000 GiB` leak |
| **Live `256K` Needle (`261,888` tok, 50% depth)** | **`15.31 GiB`** | `0.42 GiB` 4-bit S4 KV (100% VRAM) | `346.4` *(eff)* | — | **EXACT (`381645`)** (`755.99 s`) | `0` eviction · `0.0000 GiB` leak |
| **Live `512K` (`ctx=524288`) Context** | **`15.36 GiB`** | `0.84 GiB` 4-bit S4 KV (`19` full + `1` partial) | — | — | **`93.65 tok/s`** | `17 × 23 = 391` exact · `0.0000 GiB` leak |
| **Live `1M` (`ctx=1048576`) Context** | **`15.32 GiB`** | `1.69 GiB` 4-bit S4 KV + `46 MiB` Mamba-2 (`18` full + `1` partial) | — | — | **`78.14 tok/s`** | `17 × 23 = 391` exact · `0.0000 GiB` leak |

- **Live OpenAI Parallel XML `tool_calls` & Mamba-2 Prefix Cache (`RX 6800 XT`):** Non-streaming (`1.28 s`) & streaming SSE (`1.26 s`) both returned `finish_reason="tool_calls"` with exact parallel `sha256_file` + `lookup_cve`; multi-turn `role:"tool"` achieved exact **`537/633`** prefix-cache reuse (`0s` re-prefill, `1.69 s` synthesis, hot-expert swap cut `730 ms -> 51 ms`); clean `enable_thinking:true` `reasoning_content` split and C++17 `parse_tlv` bounds-check patch (`193` tok in `2.01 s`).

### 1. Omnimodal v2.0 + v2.1 + v2.2 Pipelines (`RX 6800 XT` vs Reference Vulkan Engines)

| Modality & Workload | BLACKADDER v2.2 Breakdown | Reference Vulkan Engine | Peak VRAM | Parity & Validation |
|---|---|---|---:|---|
| **`FLUX.3-Image-Klein` T2I `512×512`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, `steps=4, seed=42`)* | `DiT 2,349.2 ms` (`587.3 ms/st`) · `VAE 510.4 ms` · **Total `9.38 s`** | — | **`2.86 GiB`** | `26/26` `MaxVGPR=128` (`16 KiB` LDS) · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **`FLUX.3-Image-Klein` T2I `1024×1024`** *(`SD-Q4_K_M` + Qwen3-VL-4B + Flux2 VAE, `steps=16`)* | `DiT 44.22 s` (`2,763.5 ms/st`) · `VAE 2.61 s` · **Total `53.01 s`** | — | **`3.42 GiB`** | `MaxVGPR=128` (4 WGs/CU) · `0` spills · `0` VUID · crisp 35mm photorealism |
| **`FLUX.3-Image-Klein` Multi-LoRA + `--ref` I2I `512×512`** *(CLI `2×LoRA` 8st + HTTP `data:image/png` I2I)* | **CLI `2×LoRA`: DiT `8.54 s` (`258/258 × 2`)** · **HTTP I2I+LoRA: `200 OK` in `17.73 s` (`258/258`)** | — | **`3.07 GiB`** | `28/28` `MaxVGPR=128` · `0` spills · `0` VUID · `0.0000 GiB` leak |
| **Universal LoRA Audio & Image DoRA** *(`ACE-Step` PEFT DoRA & `Qwen-Image-2.1` ComfyUI DoRA)* | **`ACE-Step` (`264/264`): DiT+VAE `524.6 ms` (`19.1×` RT, `10 s` stereo)** · **`Qwen21` (`154/154`): DiT `16.53 s`, VAE `258.2 ms`** | — | **`1.59 / 4.71 GiB`** | `0%` runtime overhead · `0` VUID · `0.0000 GiB` leak · valid WAV & crisp PNG |
| **Universal LoRA HTTP `--loras-dir` & Hot-Swap** *(`GET /v1/loras` + `POST /v1/models/load`)* | `GET /v1/loras` `200` (`6` classified, `4/4` `403` security blocks) · LLM LoRA load **`3.29 s`** / unload **`3.24 s`** | — | — | Sanitized catalog (0 host paths) · XSS-safe Web UI Stack Picker · `0.0000 GiB` leak |
| **`FLUX.3-Image-Klein` Base `Q8_0` `512×512`** *(2-slab S8 + `COND` cache + `CFG=4.0`, `steps=6`)* | `DiT 6.55 s` (2-slab `< 3.5 GiB` SSBO split) | — | **`5.59 GiB`** | `0` VUID · `0.0000 GiB` leak · crisp oil-painting coherence |
| **`Qwen-Image-2.1` T2I `512×512`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, `steps=12, cfg=4.0, seed=42`)* | `TE 99.3 ms` (`18×`) · `DiT 16.54 s` (`1,378 ms/st`, `pfx_cache=FP16`) · `VAE 255.9 ms` (`3.8×`) · **Compute `16.90 s`** (**`1.45×` faster**) | `sd-cli`: `TE 1.78 s` · `DiT 21.69 s` · `VAE 0.97 s` · **`24.45 s`** | **`4.72 GiB`** *(`-49%` vs `9.34 GB`)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · visually verified razor-sharp |
| **`Qwen-Image-2.1` T2I `1024×1024`** *(`Q4_K_M` + Heretic 8B + 64-ch VAE, `steps=12, cfg=4.0, seed=42`)* | `TE 99.6 ms` (`13.7×`) · `DiT 96.25 s` (`8,021 ms/st`) · **`VAE 1.176 s`** (`4.8×` faster, ZERO OOM!) · **Compute `97.53 s`** (**`+9.12 s` faster**) | `sd-cli`: `TE 1.36 s` · `DiT 99.64 s` · `VAE 5.64 s` *(9-tile OOM)* · **`106.65 s`** | **`5.33 GiB`** *(`-43%`, ZERO OOM)* | `27/27` `0` spills · `0` VUID · `0.0000 GiB` leak · single-pass VAE |
| **`Qwen-Image-2.1` DoRA LoRA `512×512`** *(`qwen-image-2.1-fix-1.0-comfy.safetensors`)* | `TE 100.0 ms` · `DiT 16.55 s` (`1,380 ms/st`) · `VAE 255.5 ms` · **Compute `16.91 s`** | — | **`4.72 GiB`** | **`LoRAFused=154/154`** (`100%` fused, `0%` runtime overhead, `0 MiB` extra VRAM) |
| **`Qwen-Image-2.1` `--ref` I2I `512×512`** *(`--strength 0.65`, encode + decode round-trip)* | `TE 100.1 ms` · `DiT 11.17 s` · **`VAE 319.7 ms`** (`enc ~64 ms + dec ~256 ms`) · **Compute `11.59 s`** | — | **`4.73 GiB`** | `0` VUID · `0.0000 GiB` leak · exact pose/silhouette preserved |
| **`Z-Image-Turbo` `512×512`** *(`Q4_K`, `steps=8, seed=42, shift=3.0`)* | `TE 25.7 ms` · `DiT 6,272.6 ms` (`784.1 ms/st`) · `VAE 504.8 ms` · **Compute `6.80 s`** (**`1.36×` faster**) | `sd-cli`: `TE 1.19 s` · `DiT 7.53 s` · `VAE 0.55 s` · **`9.27 s`** | **`3.47 GiB`** *(`-44%` vs `6.22 GiB`)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · auto-detected |
| **`Z-Image-Turbo` `1024×1024`** *(`Q4_K`, `steps=8, seed=42, shift=3.0`)* | `TE 25.6 ms` · `DiT 33,402.5 ms` (`4.18 s/st`) · **`VAE 2,600.8 ms`** (`4.55×` faster) · **Compute `36.03 s`** (**`+11.5%` faster**) | `sd-cli`: `TE 0.87 s` · `DiT 27.46 s` · `VAE 11.84 s` *(OOM fallback)* · **`40.18 s`** | **`3.88 GiB`** *(ZERO OOM)* | `26/26` `0` spills · `0` VUID · `0.0000 GiB` leak · `PSNR 25.78 dB` |
| **Image Gen HTTP** *(`POST /v1/images/generations`, `512×512`, `b64_json`)* | `200 OK` in `11.39 s` (`gpu_mu`-serialized, `PNG=787,072 B`) | — | `3.47 GiB` | Valid PNG · strict `data:image/*` ref confinement · `0.0000 GiB` leak |
| **Music Gen `15.04 s` 48 kHz Stereo** *(`ACE-Step v1.5 Turbo Q8_0`, default `vae_chunk=1024`)* | `TE 486.4 ms` · `Cond 439.7 ms` · **`DiT 350.1 ms`** (`43.8 ms/st`) · **`VAE 399.2 ms`** · **DiT+VAE `749.2 ms` (`20.1×` RT!)** | `ace-synth`: `TE+Cond 9.5 ms` · `DiT 334.2 ms` · `VAE 508.4 ms` · **`852.1 ms` (`17.6×` RT)** | **`1.60 GiB`** | `15/15` `0` spills (`MaxVGPR=112`) · `0` VUID · **`r = 0.9884`** parity · `NaN=0, Clip=0%` |
| **Native Vision + `Qwen4-35B-A3B`** *(`mmproj-BF16.gguf`, `1344×756` -> `1,008` img tok)* | **ViT `1,025.2 ms`** *(`3.0×` faster vs `3,074 ms` pre-FA2)* · **Prefill `266.1 tok/s`** · **Decode `57.65 tok/s`** | `llama-mtmd-cli`: ViT `612 ms` | **`14.78 GiB`** *(`597.8 MiB` ViT)* | `30/30` `0` spills (`MaxVGPR=128`) · `0` VUID · **exact HD OCR** + HTTP `image_url` `200 OK` |

### 2. `Qwen4-35B-A3B` (`qwen4exp`) — Native `blk.40` MTP, DP4A S8 Prefill, Selective S8 & `IQ3_XXS`

*40 active trunk layers + native `blk.40` NextN/MTP head (`allgpu_moe=1`, 1-submit `0.92 ms/draft token`, default `--mtp-draft 2` + lossless `OROCHI_MTP_PMIN=0.35` for greedy & sampled) · `S8-BB` (`backbone` or `selective 0x19F` `-525 MiB`) + `S4-MoE` (`199–215/256` hot experts/L in VRAM, cold experts on Zen 4 AVX-512 VNNI) + read-only disk-`mmap` Shard-1 PLE (`10.73 GiB`, **`0 MiB` VRAM / `0 MiB` unpacked RAM**) · `OROCHIB` v11 cache (`OroMtpTrailer` EOF).*

| Variant & Mode (`ctx=2048` unless noted) | Active VRAM | Prefill (`pp`) | Decode (`tg`) | MTP Stats / Breakdown | `llama.cpp` `tg` | Parity / Verification |
|---|---:|---:|---:|---|---:|---|
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Code**)* | `14.78–14.83 GiB` | **`286.7 tok/s`** *(810t, `B=256`)* · **`321.1`** *(2110t)* | **`74.50–82.50 tok/s`** *(**+56.0% to +72.7%**)* | `d0=93.8% d1=64.2% · 2.47 tok/cyc` (`199/256` hot/L) | `47.76 tok/s` | `EVAL PPL 9.3329` *(ref `8.78`)* · `ref 22.4206` *(ref `24.93`)* |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Prose 256t**)* | `14.78 GiB` | **`255.0 tok/s`** *(810t, `B=128`)* | **`63.73 tok/s`** *(**+15.2% vs v1.1**)* | `d0=69.1% d1=41.9% · 1.88 tok/cyc · 29.51ms` | `47.76 tok/s` | 100% lossless greedy match |
| **`UD-IQ4_XS`** *(default `backbone` + MTP, **Sampled `--temp 0.7`**)* | `14.78 GiB` | — | **`63.76 tok/s`** *(15.68 ms/tok)* | `d0=73.4% d1=43.2% · 1.98 tok/cyc · 31.36ms` | — | Exact Leviathan rejection + lossless sampled `p_min=0.35` |
| **`UD-IQ4_XS`** *(`OROCHI_S8_MODE=selective` + MTP, **Code / Prose**)* | `14.78 GiB` | **`290.2 tok/s`** *(810t)* | **`82.67` code / `65.36` prose** *(**+73.1%**)* | `d0=95.3% d1=60.5% · 2.42 tok/cyc` (`215/256` hot/L) | `47.76 tok/s` | `EVAL PPL 9.3430` (`-525 MiB` S8 diet -> extra hot experts!) |
| **`UD-IQ4_XS`** *(lossless N-gram `--spec`, small-`B` fast path)* | `14.06 GiB` | **`223.6 tok/s`** *(153t)* | **`87.17 tok/s`** *(11.47 ms/tok)* | `75.8%` acc · `avg 5.70 tok/cyc` (`B=2..7`) | `47.76 tok/s` | `0` VUID, `0` spills |
| **`UD-IQ4_XS`** *(`256K QSA + MTP`, **`103,413t` dual-needle**)* | `14.83 GiB` | **`250.7 tok/s`** | **`38.3 tok/s`** | `176.0 MiB` QSA (`65,536` pools) · `171/256` hot/L · `VmRSS 7.43 GiB` | — | **`COBALT-LYNX-4819` + `OBSIDIAN-VIPER-7391` (>95K) 100% exact** · `0` VUID |
| **`UD-IQ4_XS`** *(`64K QSA + MTP`, `6,870t` needle)* | `14.81 GiB` | **`328.2 tok/s`** | **`74.44 tok/s`** (`0%` reg) | `44.3 MiB` QSA (`16,384` pools) · `192/256` hot/L · `VmRSS = 6.19 GiB` | — | **`ORCHID-FALCON-9472-AMBER` exact** · `0` VUID |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(default `backbone` + MTP)* | `14.76 GiB` | **`268.2 tok/s`** *(810t)* | **`77.32` code / `61.80` prose** | `d0=91.5% d1=85.4% · 2.72 tok/cyc` | `66.80 tok/s` | `EVAL PPL 9.5658` *(vs `llama.cpp` `8.8587`)* · 6/6 bit-exact IQ |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(`OROCHI_S8_MODE=selective` + MTP)* | `14.76 GiB` | **`262.1–268.2 tok/s`** | **`83.26 tok/s`** *(**+24.6%**)* | `d0=90.6% d1=80.2% · 2.67 tok/cyc` (`207/256` hot/L) | `66.80 tok/s` | Abliterated `IQ3_XXS` unlocked on 16 GB VRAM |

### 3. Dense Models (`100%` GPU 4-bit S4 · `RX 6800 XT` & `Radeon 780M` iGPU)

| Model (`ctx=65536` on RX 6800 XT unless noted) | Active VRAM | `PP64` (`IDP ON`) | `llama.cpp` `pp` | Plain `tg` | `llama.cpp` `tg` | `--spec` / `--lora` `tg` |
|---|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-OBLITERATED-Q8`** *(52/52 L)* | `12.80–13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.52–29.68 tok/s`** *(prof `29.94–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(2.09×)* |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** | `440.79 tok/s` | **`29.55 tok/s`** *(prof `29.74–29.98`)* | `29.47 tok/s` | **`61.47 tok/s`** *(85.1% acc)* |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.70 GiB` | **`372.7 tok/s`** | `436.67 tok/s` | **`29.3–31.60 tok/s`** *(**+12.1%**)* | `28.20 tok/s` | **`54.97 tok/s`** *(1373/1373 exact)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L, RX 6800 XT)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`167.20 tok/s`** *(**+16.4%**)* | `143.63 tok/s` | **`236.29 tok/s`** *(1.65×)* |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(**Radeon 780M iGPU**, `ctx=4096`)* | `2.11 GiB` | Direct-upload `ON` | — | **`35.27 tok/s`** *(`Reserve=2.0 GiB`, `0` VUID)* | — | **`34.52 tok/s`** *(live PEFT `--lora`, **0.00% overhead**)* |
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
- **Path-Confined Hot Model Switcher & Hardened `POST /v1/images/generations` (`src/server/http_server.hpp`):** Enforces `fs::canonical` root confinement (`HTTP 403` on traversal), filters secondary shards and `.mmproj` files, serializes `POST /v1/images/generations` under `gpu_mu` with strict resolution/step/prompt bounds, locks `mmproj` to server CLI config (never parsed from HTTP JSON), and restricts HTTP `"ref"` / `"ref_images"` strictly to in-memory decoded `data:image/(png|jpe?g|webp|gif);base64,...` URIs (`HTTP 400` on any filesystem path or disallowed MIME). Tears down **100% of Vulkan allocations** (`DenseVulkanEngine` `384/384`, `QwenImage21Engine` `50/50`, `Qwen21Vae` `23/23`, `ZImageDiTEngine` `42/42`, `FluxVaeDecoder` `17/17`, `OobleckVae1D` `15/15`, `AudioDitEngine` RAII).

### Drop-In HTTP Routes & CLI Flags

| Surface | Endpoints | Notes |
|---|---|---|
| **Web Chat UI** | `GET /`, `HEAD /`, `POST /api/start`, `GET /api/poll`, `POST /api/stop`, `POST /api/reset_cache`, `GET /api/models`, `POST /api/switch` | Embedded single-header UI; drag-and-drop/paste/picker images when `--mmproj` loaded; `apiFetch` prompts for Bearer key on `401` |
| **OpenAI `/v1/*`** | `GET /v1/models`, `POST /v1/models/load` *(LLM + multi-LoRA hot-swap)*, `GET /v1/loras` *(sanitized `--loras-dir` catalog)*, `POST /v1/chat/completions` *(incl. `tools`/`tool_calls` & `image_url`)*, `POST /v1/images/generations` *(auto-detects `FLUX.3-Klein` / `Qwen-Image-2.1` / `Z-Image-Turbo`, per-request `loras`, `cfg_scale`, `negative_prompt`, base64 `ref`, `strength`, `rgba`)*, `POST /v1/completions` | SSE + non-stream, live `reasoning_content` split, `b64_json` PNG output, native `tools`/`tool_calls`, strict canonical `--loras-dir` / `--models-dir` containment |
| **Ollama `/api/*`** | `HEAD /`, `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` | NDJSON streaming (`stream:true` default) + non-stream, `message.thinking` split, nested `options`, auto-hot-switch |
| **`llama-server` / Bouncer** | `GET /health` (`status:"ok"`, `vision`, `spec_mode`), `GET /props` (`vision`, `loras`, `n_ctx`, `build_info`), `GET /slots`, `OPTIONS *` (`204` CORS) | Accepts `-m`/`--model` anywhere, `GGML_VK_VISIBLE_DEVICES`+`--main-gpu` GPU mapping, full Bouncer flags (`-ctk`/`-ctv`/`-np`/`-ncmoe`/`-b`/`-ub`/`-tb`/`-fit`/`-ot`/`--spec-draft-n-max`/`--reasoning-budget`/`--no-mmproj`), `199 ms` `SIGTERM` teardown (see [`docs/BOUNCER_DROPIN.md`](./docs/BOUNCER_DROPIN.md)) |

---

## RADV / RDNA2 / RDNA3 Engine Architecture Summary (v1.0 -> v2.3)

- **v2.3 Native `nemotron_h_moe` Mamba-2 + Non-Gated `ReLU²` MoE + 1M NoPE:** Register-resident Wave32 Mamba-2 SSM (`mamba2_step.comp`, `mamba2_batch.comp`, `MaxVGPR=64`, `0` spills), non-gated `ReLU²` MoE (`relu2_moe_ops.comp`, `mtp_moe_allgpu.comp` `act_mode=5` 4-wave zero-stall all-GPU decode), `4000 MiB` layer-packed `128/128` slab allocation + `0.00 GiB`-VRAM host-pinned PCIe zero-copy cold tail (`B_cap=256`), exact FP32-activation AVX-512/AVX2 S4 cold kernels, Tekken BPE (`18/18` parity), Cascade-3 Jinja template + XML `<tool_call>` parser, and non-rewindable Mamba-2 prefix-cache locking.
0. **v2.2 Agent-Ready Tool Calling, 256K QSA + Bouncer Drop-In, & `FLUX.3-Image-Klein`:** Exact `LLAMA_VOCAB_PRE_TYPE_GPT4O` BPE (`14/14` bit-exact parity), native OpenAI `tools`/`tool_calls` (streaming SSE + non-streaming + multi-turn `role:"tool"` for Muse Harmony/Atem & Qwen3/Qwen4), grid-stride Wave64/Wave32 256K QSA (`65,536` pools, `plan_context_vram` adaptive hot-expert scaling + QSA/KV-Vault mutual exclusion), `bouncer_compat.hpp` (`GGML_VK_VISIBLE_DEVICES` mapping + `SIGTERM` `poll()` teardown), and native Vulkan 1.2 `FLUX.3-Image-Klein` DiT (`flux3_dit_ops.comp`, `16,384 B` LDS, `MaxVGPR=128`) + parameterized `Flux2Vae` (`vae_flux2_down.comp`, `dec_ch=128` & `96`).

1. **Native `Qwen-Image-2.1` DiT + 64-ch RGBA VAE + DoRA (`shaders/qwen21_dit_ops.comp`, `shaders/vae_qwen21.comp`, `src/dit_qwen21_engine.hpp`, `src/vae_qwen21.hpp`, `src/lora_jit.hpp`):** 32L single-stream DiT (`H=4096, F=12288, 32×D=128`), Wave32 FA2 (`BQ=16, BK=32` FP16 LDS, `BT=4` deferred softmax) with segment-causal text + split FP16 prefix-cached KV, dual-row `[t, 0]` shared `modulation.1`, exact 3-axis RoPE `{16,56,56}` `theta=10000`, `FluxScheduler`, `qwen3vl` TE alias (`qwen3vl_8b_heretic`, layer-35 pre-norm capture), direct `16×8×32` packed-FP16 64-ch RGBA VAE decoder+encoder (`VGPR=96`, fused `DupUp3D`/`AvgDown3D` skipping the `1.15 GiB` upsample buffer!), exact ComfyUI `.dora_scale` + `gate_up` split fusion, and `--ref` I2I.
2. **Native GPU Vision & 3-Axis `IMRoPE` (`shaders/vit_ops.comp`, `src/vision_encoder.hpp`, `src/engine/vision_mmproj.inc`):** `27L` Qwen3-VL/Qwen4 ViT (`S8` weights + FP32 temporal patch embed merge + `align_corners` bilinear `pos_emb`), Wave32 LDS-tiled Flash-Attention 2 (`BK=32` packed FP16 `K_T[36][33] + V[32][36]` in `10.06 KiB` LDS -> 6 WGs/CU = 24 waves/CU), `2×2` spatial merger, 3-axis `IMRoPE` `[11,11,10,0]` + `mrope_delta`, and `PLE` image token ID reset.
3. **Native `Z-Image-Turbo` S3-DiT + Flux 2D VAE (`shaders/dit_ops.comp`, `shaders/vae_conv2d.comp`, `src/dit_image_engine.hpp`, `src/vae_flux_2d.hpp`):** 30L + refiners, Wave32 FA2 (`BQ=16, BK=32` FP16 LDS, `BT=4` deferred softmax), built-in `Qwen3-4B` penultimate-layer (`li=34`) TE, native Vulkan Flux 2D VAE, `--lora` JIT fusion, pure-C++ PNG writer.
4. **Native 48 kHz Stereo Audio DiT + 1D Oobleck VAE (`shaders/audio_dit_ops.comp`, `shaders/vae_conv1d.comp`, `src/dit_audio_engine.hpp`, `src/vae_oobleck_1d.hpp`):** `ACE-Step v1.5 Turbo` DiT (24L `S8`), `Qwen3-Embedding-0.6B` TE + CondEncoder, Vulkan 1D Oobleck 48 kHz Stereo VAE (exact `SnakeBeta`, gather-form `ConvTranspose1d`, default `vae_chunk=1024` auto-clamping to `256` on `<4 GiB` GPUs), `--lora` JIT fusion, pure-C++ `.wav` writer.
5. **v1.0–v1.2 LLM Pillars Retained:** Autonomous 1-submit `blk.40` MTP (`0.92 ms/tok`), DP4A `int8×int8` `gemm_s8_idp.comp` + `B=128/256` MoE prefill, streaming zero-SMEM small-`B` verify, `OROCHI_S8_MODE=selective`, 6 bit-exact `IQ1/2/3` dequantizers, dynamic `MAX_S4_SLABS = 32` (`~121.9 GiB`, `OROCHIB` v11), Radeon 780M iGPU direct-upload fast path, zero-overhead FP32 JIT-fused `--lora`, `509.6 GB/s` phase-swizzled `gemv_s4`, disk-`mmap` Shard-1 PLE, M2 QSA, AVX-512 VNNI cold MoE, `512K` exact VRAM KV, and `1M` character-exact KV-Vault.

---

## Build & Run

```bash
# Build (Linux / Mesa RADV; g++ C++17, glslangValidator, libvulkan-dev, python3 build-time only)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Probe GPU capabilities (works on dGPUs & Radeon 780M unified-memory iGPUs)
./build/blackadder probe --gpu 1

# Qwen-Image-2.1 + Qwen3-VL-8B-Heretic T2I (supports ComfyUI DoRA --lora, --rgba, --no-prefix-cache)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf --lora /path/to/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --prompt "..." --width 1024 --height 1024 --steps 12 --cfg 4.0 --seed 42 --gpu 1 -o out.png

# Qwen-Image-2.1 Image-to-Image (--ref + --strength)
./build/blackadder imagine \
  --dit /path/to/qwen-image-2.1-Q4_K_M.gguf --vae /path/to/qwen_image_2.1_vae_bf16.safetensors \
  --te /path/to/qwen3vl_8b_heretic-Q4_K_M.gguf --ref input.png --strength 0.65 \
  --prompt "..." --width 512 --height 512 --steps 12 --cfg 4.0 --seed 42 --gpu 1 -o edit.png

# Z-Image-Turbo S3-DiT + Flux 2D VAE (auto-detected)
./build/blackadder imagine \
  --dit /path/to/z_image_turbo-Q4_K.gguf --vae /path/to/ae.safetensors --te /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "..." --width 1024 --height 1024 --steps 8 --seed 42 --shift 3.0 --gpu 1 -o zimage.png

# ACE-Step v1.5 Turbo 48 kHz Stereo Music -> WAV
./build/blackadder compose \
  --dit /path/to/acestep-v15-turbo-Q8_0.gguf --vae /path/to/vae-BF16.gguf --te /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
  --caption "cinematic dark synthwave, 118 bpm" --lyrics "[Instrumental]" \
  --duration 15 --steps 8 --seed 42 --shift 3.0 --gpu 1 -o out.wav

# Vision + Qwen4-35B-A3B CLI
./build/blackadder run /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-BF16.gguf --image /path/to/image.jpg \
  --gpu 1 --ctx 8192 --temp 0.0 --max-tokens 256 --prompt "Describe this image in detail."

# Diagnostic / A/B env toggles
OROCHI_NO_PREFIX_CACHE=1                # Disable Qwen-Image-2.1 FP16 KV prefix cache (force full recompute every step)
OROCHI_S8_MODE=backbone|selective|hc|off|0  # S8 backbone scope (default: backbone; off/0 enables 148.84 tok/s All-S4 on Nemotron-Cascade-3)
OROCHI_NO_PCIE_MOE=1                        # Disable zero-copy host-pinned PCIe cold slab on Nemotron-H (forces CPU cold tail)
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

1. **IDP `Q8_K32` Prefill & Speculative Sum-Order Tie-Breaks:** Same IEEE-754 floating-point summation-order behavior as `v1.0`–`v2.0` (`OROCHI_NO_IDP=1` forces FP32-accumulated tiled prefill; `Qwen3.8-27B` `--spec` verified `1373/1373` byte-exact; native `blk.40` MTP uses exact Leviathan et al. rejection sampling with `0.00135` empirical TV distance at `N=200,000`).
2. **DPM Clock Binning on Dense Models (`Qwen3.8-27B`):** On RX 6800 XT under Linux Mesa RADV, back-to-back runs of `Qwen3.8-27B` can land in two adjacent GPU DPM clock bins (`~29.3 tok/s` vs `~31.6 tok/s`).
3. **Flash-Attention 2 Packed FP16 KV LDS & Packed-FP16 VAE Weights (`dit_ops.comp`, `qwen21_dit_ops.comp`, `vit_ops.comp`, `vae_qwen21.comp`):** Packs K/V tiles (and Qwen-Image-2.1 VAE Conv weights) to IEEE-754 FP16 while accumulating dot products, online softmax, and conv tile sums in FP32 — matches reference quality (`Qwen-Image-2.1` `512`/`1024`/DoRA/`--ref` and `Z-Image-Turbo` visually verified razor-sharp; `Qwen4` Vision HD OCR 100% letter-for-letter exact).
4. **Qwen-Image-2.1 `--ref` Mode Scope:** `--ref` executes full native GPU `Qwen21Vae::encode` + flow-matching img2img (`--strength`, default `0.75`) + `Qwen21Vae::decode` round-trip. Full VLM vision-slot multi-reference editing additionally requires a standalone `Qwen3-VL-8B` `mmproj` GGUF paired with raw-layer multimodal capture.
5. **Vision Multi-Turn Prefix Cache & MTP Scope:** Multimodal image turns bypass `blk.40` MTP and prefix-cache reuse (automatically restoring `mtp_active` via RAII guard after each turn) so 3-axis `IMRoPE` `mrope_delta` and KV cache positions stay 100% aligned across text and image turns.
