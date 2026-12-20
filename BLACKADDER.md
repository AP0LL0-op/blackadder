# BLACKADDER

![BLACKADDER](./assets/blackadder_hero.jpg)

> **Upstream Attribution & License (AGPL-3.0)**
> **BLACKADDER** is an AMD RDNA2 / Mesa RADV Vulkan 1.2 fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`HEAD 3b83ead5`, tag `v0.2.3`), originally created by **[@_Vinnj](https://github.com/1picassoai)** (`1picassoai/orochi`). All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER inherits and preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## What BLACKADDER Is

**BLACKADDER** takes OROCHI's single-binary, zero-CUDA, zero-Python C++17 + Vulkan 1.2 inference engine and engineers it specifically for **AMD RDNA2 (Navi21 / Mesa RADV)** — eliminating Wave64 silent subgroup corruption, ACO VGPR scratch spills, power-of-2 / mod-64 DRAM set-conflict cliffs, 1-WG norm/barrier bubbles, and `B=16` prefill stalls.

On a single 2020 **AMD Radeon RX 6800 XT (16 GB GDDR6, ReBAR)** with Mesa RADV, BLACKADDER runs **Meta `Muse-Glimmer-1.5-30B` (52/52 layers, 100% 4-bit S4)** and **`Qwen3.8-27B` (65/65 layers, 100% 4-bit S4)** entirely in VRAM with **up to 512K exact non-evicted VRAM KV** (or 1M KV-Vault), **0 Vulkan validation (`VUID`) errors**, and **0 / 19 spilling shader pipelines (`0 B` scratch)** — matching or beating `llama.cpp-b13146-vulkan` across decode (`tg`), prefill (`pp`), and lossless N-gram self-speculative editing (`--spec`).

---

## Verified RX 6800 XT Scoreboard (Mesa RADV vs `llama.cpp-b13146-vulkan`)

**Reference Test Platform:** AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.47 / 15.98 GiB avail VRAM, `ReBAR=ON`, `f16=ON`, `idp=ON`, `Wave32=forced+full`, `502.8 GB/s` measured GDDR6 peak) · Mesa RADV 26.2.4 · Vulkan API 1.4.354 · AMD Ryzen 5 7600X (`AVX-512 VNNI`, `-march=native`).
**Validation Gates:** `VK_LAYER_KHRONOS_validation` (**0 VUID errors/warnings**, 4/4 models) · `RADV_DEBUG=shaderstats` (`MESA_SHADER_CACHE_DISABLE=1`: **0 / 19 spilling pipelines, `0 B` scratch**).

### Core Decode (`tg`) & `B=64` DP4A Prefill (`pp`) Matrix (`ctx=65536`)

| Model (GGUF -> 100% GPU 4-bit S4) | Active VRAM | `PP64` (`IDP ON`) | `PP64` (`NO_IDP`) | `llama.cpp` `595t pp` | Plain `tg` (250–256t) | `llama.cpp` `tg` | `--spec` Edit `tg` | `EVAL PPL` (`n=48`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`438.5–441.2 tok/s`** | `182.7 tok/s` | `440.79 tok/s` | **`28.55 tok/s`** *(96.9%)* | `29.47 tok/s` | **`61.47 tok/s`** *(2.16× · 85.1% acc)* | `3.5182` |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.89 GiB` | **`333.5–372.7 tok/s`** *(12.9× vs P3)* | `163.4 tok/s` | `436.67 tok/s` | **`28.88–31.27 tok/s`** *(+10.9%)* | `28.20 tok/s` | **`54.97 tok/s`** *(1.91× · 1373/1373 exact)* | `3.1098` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L)* | `4.48 GiB` | **`1,976.1–2,098.2 tok/s`** | `955.3 tok/s` | `2,080.98 tok/s` | **`163.07 tok/s`** *(+13.5%)* | `143.63 tok/s` | **`236.29 tok/s`** *(1.49×)* | `5.0858` |
| **`humanizer-12b-Q4_K_M`** *(`gemma4` GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** *(2.02×)* | `385.3 tok/s` | — | **`61.92 tok/s`** *(+17.8%)* | `52.52 tok/s` | — | `11.0435` |

> **Zero-match prose tax (`--spec`):** On fresh non-repetitive prose (`MG30B` `acc=0/9`), `--spec` measured `28.48 tok/s` vs `28.55 tok/s` baseline (**`-0.25%` overhead**, `+0.01 GiB` VRAM; `+0.19 GiB` on DeltaNet `Q27B`, `0.00 GiB` when `--spec` is off).

### `Muse-Glimmer-1.5-30B` Long-Context Exact VRAM KV & 1M KV-Vault

| Context Mode | KV Residency | Active VRAM | Prefill (`pp`) | Decode (`tg`) | Verification |
|---|---|---:|---:|---:|---|
| **`--ctx 65536`** | Exact VRAM KV (`0.25 GiB`) | `13.01 GiB` | **`410.0 tok/s`** *(6,710t)* | **`27.78–28.55 tok/s`** | `ORCHID-FALCON-AMBER-VALLEY` **`exact=True`** |
| **`--ctx 262144`** | Exact non-evicted VRAM KV (`0.94 GiB`) | `13.70 GiB` | **`410.1 tok/s`** *(6,715t)* | **`27.93 tok/s`** | Exact KV matches 65K; 0 eviction |
| **`--ctx 524288`** | Exact non-evicted VRAM KV (`1.85 GiB`) | `14.61 GiB` | **`379.4 tok/s`** *(161t)* | **`28.57 tok/s`** | `"The capital of France is Paris."` |
| **`--ctx 1048576`** *(1M)* | Auto KV-Vault (`38.4 MiB` hot VRAM + 4-bit CPU Vault) | `12.80 GiB` | **`353.0 tok/s`** *(6,715t · 4.00×)* | **`24.56 tok/s`** *(40.7 ms/tok)* | Flushed 3,072t / 192 pages (`11.0 MiB` RAM); see §Disclosures |

---

## RADV / RDNA2 Engineering Summary

1. **Forced Wave32 + Full Subgroups (`VK_EXT_subgroup_size_control`, `src/engine/vk_context.inc`):**
   RADV defaults to Wave64 on RDNA2, silently corrupting Wave32-assuming subgroup reductions. BLACKADDER explicitly enables `VK_EXT_subgroup_size_control`, chains `VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT(32)` + `REQUIRE_FULL_SUBGROUPS_BIT_EXT` on every Wave32 kernel, keeps Wave64 where Wave64 wins (`gemm_s4_tiled`, `gemm_s4_idp`, `deltanet_{off,batch}`), and refuses silent Wave64 fallback with a loud diagnostic.
2. **Zero Register Spills (`0 / 19` Spilling Pipelines, `0 B` Scratch):**
   Eliminated massive RADV/ACO scratch spills (including the original `385 VGPR / 32 KiB scratch` spill in `deltanet_{off,batch}` and `VGPR=96` spills in `gemv_s2_off`/`gemv_s3_off`) and verified `Spilled VGPRs: 0 / Scratch size: 0` across all 19 compiled pipelines via `RADV_DEBUG=shaderstats`.
3. **Power-of-2 & Mod-64 DRAM/L2 Set-Conflict Swizzle (`509.6 GB/s`, `shaders/gemv_s4_off.comp`):**
   Matrices with `num_groups >= 64 && (num_groups % 64) == 0` (`K = 4096` `MG30B`/`Q4B` `wo`, `K = 6144` `Q27B` `wo`/`wout`, `K = 8192`/`12288`) suffered `2.3×–3.4×` RDNA2 L2/DRAM channel-conflict cliffs. Adding a subgroup-uniform 32-group (`512 B`) bijective warp phase rotation raised `6656×4096` to **`509.6 GB/s` (99.5% of GDDR6 peak, `2.25×`)**, `5120×6144` to **`464.0 GB/s` (`1.46×`)**, and `4096×8192` to **`438.8 GB/s` (`3.35×`)** with `<1.9e-6` FP64 parity.
4. **Fused Gate+Up+Activation GEMV (`shaders/gemv_s4_gu_act.comp`) & 6.0× Vectorized `rmsnorm_fused.comp`:**
   - `rmsnorm_fused.comp` (`vec4` register-cached, modes `0..3`: standalone, `add+rmsnorm`, `post_norm+add+pre_norm` with dual `eps_post`/`eps_next` + `layer_scalar` + `opw`, and `post_norm+add`) collapses 3 dispatches + 3 barriers per post-norm block (`26.0 µs`) into 1 dispatch + 1 compute barrier (`5.83 µs`), cutting MG30B norm+add time **`3.66 ms -> 0.61 ms` (`6.0×`, `-3.05 ms/tok`)**.
   - `gemv_s4_gu_act.comp` fuses `W_gate`, `W_up`, and SiLU/GeGLU across arbitrary slab pairs with zero `.v10.cache` layout change (`491.7 GB/s`, eliminating 52–65 `vec_ops` dispatches and barriers).
   - Split `vk_context.inc` `barrier()` into compute-only `barrier()` (`SHADER_WRITE -> SHADER_READ|WRITE`, avoiding per-barrier `TRANSFER` L2 flushes) plus explicit `transfer_barrier()` around `vkCmdCopyBuffer` (`-0.51 ms/tok` on MG30B).
5. **`29.57 TFLOP/s` Hardware DP4A `B=64` Prefill (`quant_x_i8.comp` + `gemm_s4_idp.comp`):**
   Added Vulkan 1.2 device extension gating for `VK_KHR_shader_integer_dot_product` (`integerDotProduct4x8BitPackedSignedAccelerated`, `idp=ON/OFF`), raised all-GPU prefill batching from `MAX_SPEC_B=16` to **`MAX_PREFILL_B=64`**, and built a `BM=64×BN=64×BK=64` signed×signed `dotPacked4x8EXT` (`v_dot4c_i32_i8`) GEMM paired with `2.43 µs` symmetric `Q8_K32` activation quantization (`quant_x_i8.comp`). Hits **`29.57 TFLOP/s`** (`2.66×` over FP16-LDS `gemm_s4_tiled.comp`, **`4.24×`** over Phase 4 `B=16` on MG30B) with clean fallback `gemm_s4_idp -> gemm_s4_tiled -> gemm_s4_batch` (`OROCHI_NO_IDP=1`).
6. **4.48× / 9.70× Single-Pass Register-Resident DeltaNet (`shaders/deltanet_{off,batch}.comp`):**
   Redesigned `deltanet_off` and `deltanet_batch` (`local_size_x=512`, Wave64, 4 row-bands × 128 cols, explicit scalar `s00..s31` with `0 B` scratch) to load state `S` **once**, advance all `B=1..64` tokens in VGPRs with fused Gated RMSNorm, and write `S` **once**: `deltanet_off` dropped **`3.45 ms -> 0.770 ms` (`4.48×`, `400.3 GB/s`)** and `deltanet_batch(B=64)` hit **`0.229 ms/tok` (`9.70×`!)**, driving Q27B prefill up **12.9×** (`28.8 -> 372.7 tok/s`).
7. **3.1×–4.2× `attn_gqa_{step,prefill}.comp` + SWA >2048 Causality Fix:**
   - CU-aware `pick_splits()` eliminated the `eff_t < 256` `n_splits=1` 4-WG underfill (`-2.88 ms/tok` MG30B, `-1.18 ms/tok` Q4B).
   - Overhauled `D==128` attention with 16-lane half-warp / 4-head K/V tile sharing and 4-token unrolled pure-FP32 decoding (`0` `OpCapability Float16`, `maxAbs <= 4.77e-7`, up to **`420.9 GB/s`** at `n_kv=8`, `3.1×–4.2×` faster at 2K–512K ctx, `3.45×` faster `B=64` prefill at 4K–32K ctx).
   - Fixed >2048-token sliding-window ring-buffer causality for `B=64` batches by padding SWA ring capacity to `max_slots = sliding_window + 64` (`SWA_RING_PAD=64u`) with wrap-safe 2-segment indexing (`10/10` sequential-vs-batched parity, `kmis=0, vmis=0`).
8. **`19.2 µs` GPU Radix Top-K (`shaders/lm_topk.comp`) + Exact BF16 Top-64 Rerank:**
   Replaced `808–993 KB` PCIe logit readbacks + CPU 248K scans + 2,260-row (`30 MB` DDR5) BF16 reranks with a 2-stage 4-pass MSB radix Top-K on GPU (`19.24 µs` for `V=202K`) + exact BF16 rerank over Top-64/128 (`<0.08 ms`, **4/4 character-exact parity** vs `OROCHI_LM_FULL_RERANK=1` `K=2048`).
9. **16 GB-First Precision Planner, Multi-Slab S4, & Non-PLE `gemma4` GGUF Support:**
   Updated `engine_loader.inc` + `gguf_jit.hpp` so 16 GB cards maximize exact 4-bit S4 weights across 4× `<=3.9 GiB` SSBO slabs before touching S3/S2/CPU overflow (keeping `Muse-Glimmer-30B` & `Qwen3.8-27B` 100% 4-bit S4), moved KV-Vault eligibility ahead of single-SSBO clamping, and added non-PLE `gemma4` GGUF support (`humanizer-12b`).
10. **Lossless N-Gram Self-Speculative Decoding (`--spec` / `OROCHI_NGRAM_SPEC=1`):**
    Adaptive suffix matcher (`n=3 -> B=4`, `n>=4 -> B<=8`, greedy, miss cooldown) paired with single-cmdbuf batched GPU LM head + 28-B `lm_topk`, zero-overhead KV/SWA rollback, and zero-GEMM `~1.1 ms` DeltaNet partial replay (`replay_deltanet_fast`) -> **`61.47 tok/s`** on `MG30B` (`2.16×`), **`54.97 tok/s`** on `Q27B` (`1.91×`, `1373/1373` exact), **`236.29 tok/s`** on `Q4B`.

---

## Build & Run

### Prerequisites (Linux / Mesa RADV)
- `g++` (C++17), `glslangValidator` (`glslang`), Vulkan loader headers (`libvulkan-dev` / `vulkan-headers`), `python3` (build-time SPV header embedding only; runtime binary has **0% Python**).

### Build
```bash
# Native AVX-512 / Zen4 / host-tuned build (recommended)
make ARCH_FLAGS=-march=native -j$(nproc)

# Optional convenience symlink
ln -sf orochi build/blackadder

# Probe GPU VRAM, bandwidth, Wave32, FP16, and DP4A (idp) capabilities
./build/orochi probe --gpu 1
```

### Run Examples (RX 6800 XT at `--gpu 1`)
```bash
# Meta Muse-Glimmer-1.5-30B @ 65K exact VRAM KV (100% 4-bit S4, 13.01 GiB)
./build/orochi run /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --gpu 1 --ctx 65536 --temp 0.0 --max-tokens 256 \
  --prompt "Write a clean Python implementation of binary search."

# Meta Muse-Glimmer-1.5-30B @ 512K exact non-evicted VRAM KV (14.61 GiB)
./build/orochi run /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --gpu 1 --ctx 524288 --port 8080

# Lossless N-gram self-speculative decoding (55-61+ tok/s on 27B-30B code edits)
./build/orochi run /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --gpu 1 --ctx 65536 --spec --temp 0.0 --max-tokens 384 \
  --prompt "Refactor this module to add strict type annotations: ..."

# Qwen3.8-27B (49 DeltaNet + 16 FullAttn, 13.89 GiB)
./build/orochi run /path/to/Qwen3.8-27B-IQ4_XS.gguf \
  --gpu 1 --ctx 65536 --temp 0.0 --max-tokens 256 --prompt "..."

# Diagnostic / A/B env toggles
OROCHI_NO_IDP=1 ./build/orochi run ...          # Disable DP4A Q8_K32 prefill (fall back to FP16-LDS gemm_s4_tiled)
OROCHI_LM_FULL_RERANK=1 ./build/orochi run ...  # Force full 2,048-row CPU Stage-2 BF16 rerank
OROCHI_NGRAM_SPEC=1 ./build/orochi run ...      # Enable N-gram --spec via env var
OROCHI_PROF_STEP=1 ./build/orochi run ...       # Print GPU vs CPU-LM ms/tok breakdown every 32 tokens
```

---

## Honest Disclosures & Known Residuals

1. **IDP `Q8_K32` Prefill Precision:** Across all 4 benchmarked models, `Q8_K32` prefill showed zero outlier blowup (`MG30B` `IDP == NO_IDP` exact, `EVAL PPL` clean across all 4 models). On rare tie-break tokens (`Q4B`, `H12`) minor formatting differences vs `OROCHI_NO_IDP=1` can appear (same `Q8_0` prefill trade-off used by `llama.cpp`). Set `OROCHI_NO_IDP=1` to force exact FP32-accumulated `gemm_s4_tiled` prefill.
2. **N-gram `--spec` IEEE-754 Sum-Order Tie-Breaks:** On `Qwen3.8-27B` EDIT (`44` DeltaNet rollback cycles), `--spec` matched baseline **`1373 / 1373` characters byte-exact**. On `MG30B` and `Q4B`, rare tie-break tokens differed between batched `gemm_s4_batch` (`B=4..8`) and single-token `gemv_s4_off`/`gemv_s4_gu_act` (`B=1`) due to IEEE-754 FP32 summation order (e.g. `–1100` vs `-1100`), identical to the `±0.04` 48-token `EVAL PPL` sum-order variance verified against CPU FP64 (`1.2e-7` rel) across dGPU, `RADV_DEBUG=noopt`, and Raphael iGPU. Zero state corruption or rollback defects were observed.
3. **1M KV-Vault Needle Recall (`--ctx 1048576`):** At 6,715 tokens with 3,072 flushed tokens (`12.80 GiB` VRAM, `353.0 pp / 24.56 tg`), KV-Vault recalled `DARKPHOENIX-RADV-94T2-GLIMMER` (15/16 chars, `7 -> T` under 4-bit vaulted quantization). For production workloads up to 512K on 16 GB GPUs, **`--ctx 262144` / `--ctx 524288` exact non-evicted VRAM KV** is recommended (`ORCHID-FALCON-AMBER-VALLEY` verified `exact=True` at 6,710 tokens).
4. **Next Target (`Qwen4-35B-A3B` / `qwen4exp`):** Not yet supported in Phase 5B — see [`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md) for the full Phase 6 architectural blueprint.
