<div align="center">
  <img src="./assets/blackadder_patch.jpg" alt="BLACKADDER Tactical Patch" width="148" />

  <h1>BLACKADDER</h1>

  <p><strong>Bare-Metal C++17 + Vulkan 1.2 LLM Inference Engine for AMD RDNA2 / Mesa RADV</strong><br />
  Run Meta <code>Muse-Glimmer-1.5-30B</code> (100% 4-bit S4) at <strong>441 tok/s prefill</strong>, <strong>61.5 tok/s (<code>--spec</code>)</strong>, and <strong>512K exact VRAM KV</strong> (or 1M KV-Vault) on a single 16 GB RX 6800 XT.<br />
  Zero CUDA &middot; Zero Python &middot; Zero Spilled Registers &middot; Zero VUID Errors.</p>

  <p>
    <img src="https://img.shields.io/badge/Vulkan-1.2%20%7C%20Mesa%20RADV-E53935?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan 1.2 Mesa RADV" />
    <img src="https://img.shields.io/badge/C%2B%2B17-Zero%20CUDA%20%7C%20Zero%20Python-1B1916?style=for-the-badge" alt="Pure C++17" />
    <img src="https://img.shields.io/badge/License-AGPL--3.0-FF6B00?style=for-the-badge" alt="AGPL-3.0" />
    <a href="./BLACKADDER.md"><img src="https://img.shields.io/badge/Full%20RADV%20Dossier-Read%20Receipts-215440?style=for-the-badge" alt="Full RADV Dossier" /></a>
  </p>

  <br />
  <img src="./assets/blackadder_hero.jpg" alt="BLACKADDER — Vulkan 1.2 AMD RDNA2 / RADV Hero Banner" width="100%" />
</div>

---

> **Upstream Attribution & License (`AGPL-3.0`)**
> **BLACKADDER** is an AMD RDNA2 / Mesa RADV fork of **[`1picassoai/orochi`](https://github.com/1picassoai/orochi)** (`v0.2.3`, commit `3b83ead5`) by **[@_Vinnj](https://github.com/1picassoai)**. All original engine architecture, 4-bit S4 quantization, Dual-Brain execution, and KV-Vault concepts belong to upstream OROCHI. BLACKADDER preserves the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [`LICENSE`](./LICENSE).

---

## Why BLACKADDER Exists

> *"It was never the AMD silicon's fault. It was always the code."*

A 2020 **AMD Radeon RX 6800 XT** ships **512 GB/s GDDR6**, **128 MB Infinity Cache**, and **16 GB ReBAR VRAM** — more raw memory bandwidth and double the VRAM of an 8 GB RTX 3070. Yet upstream NVIDIA-tuned Vulkan engines silently broke across 17+ shaders on RADV's default Wave64, spilled **33 KiB/lane** to VRAM scratch on DeltaNet, slammed into RDNA2's power-of-2 DRAM channel conflict cliff (`212 GB/s` on `K=4096`), and needlessly downgraded 16 GB cards into 2-bit weights.

**BLACKADDER** fixes all of it from the bare metal up — verified with `VK_LAYER_KHRONOS_validation` (**0 VUID errors/warnings**), `RADV_DEBUG=shaderstats` (**0 / 19 spilling pipelines, 0 B scratch**), and head-to-head parity against `llama.cpp` Vulkan.

---

## Build & Run in 30 Seconds (Linux / Mesa RADV)

**Prerequisites:** `g++` (C++17), `glslangValidator`, Vulkan headers (`vulkan-headers` / `libvulkan-dev`), `python3` (build-time `.spv` embedding only; runtime binary is 0% Python).

```bash
git clone https://github.com/darkfibr/blackadder.git
cd blackadder

# Host-tuned build (unlocks AVX-512 on Zen 4 / Ryzen 7000+ for CPU LM rerank & KV-Vault)
make ARCH_FLAGS=-march=native -j$(nproc)
ln -sf orochi build/blackadder

# Inspect GPU VRAM budget, ReBAR, Wave32 control, FP16, DP4A (idp), and live GDDR6 bandwidth
./build/blackadder probe
```

### Run Meta `Muse-Glimmer-1.5-30B` (100% 4-bit S4 · 52/52 GPU Layers · 256K–512K Exact VRAM KV)

```bash
# 256K exact non-evicted VRAM KV (13.70 GiB VRAM) + lossless N-gram --spec + OpenAI API on :8080
./build/blackadder run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 262144 --spec --port 8080

# 512K exact non-evicted VRAM KV (14.61 GiB VRAM)
./build/blackadder run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 524288 --spec --port 8080

# 1M (1,048,576) context via automatic Tiered KV-Vault (12.80 GiB VRAM)
./build/blackadder run ./Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 1048576 --port 8080
```

Point **Cline, Roo Code, Aider, Cursor, or Open WebUI** at `http://127.0.0.1:8080/v1` (any API key, model `orochi`). Use `--gpu <idx>` (or `OROCHI_GPU=<idx>`) on multi-GPU / APU+dGPU rigs.

---

## Live-Verified AMD RX 6800 XT Scoreboard (Mesa RADV 26.2.4 vs `llama.cpp` Vulkan)

*Measured on an AMD Radeon RX 6800 XT (`RADV NAVI21`, 15.47 / 15.98 GiB avail VRAM, `ReBAR=ON`, `502.8 GB/s` peak probe) + Ryzen 5 7600X (`-march=native`). All 4 models ran **100% GPU 4-bit S4** (0% 2-bit/3-bit crush, 0% CPU offload), **0 VUID errors**, and **0 / 19 spilling pipelines**.*

| Model (`ctx=65536` unless noted) | Active VRAM | `B=64` Prefill (`v_dot4` DP4A) | `llama.cpp` `pp` | Plain Decode (`tg`) | `--spec` Code Edit (`tg`) | `llama.cpp` `tg` (`4K`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** *(52/52 L)* | `13.01 GiB` | **`441.2 tok/s`** *(exact vs `NO_IDP`)* | `440.79 tok/s` | **`28.55 tok/s`** *(`28.57` @ **512K**!)* | **`61.47 tok/s`** *(**2.09×** · 85.1% acc)* | `29.47 tok/s` |
| **`Muse-Glimmer-1.5-30B`** *(`1M` KV-Vault)* | `12.80 GiB` | **`353.0 tok/s`** | — | **`24.56 tok/s`** | — | — |
| **`Qwen3.8-27B-IQ4_XS`** *(49 DeltaNet + 16 Attn)* | `13.89 GiB` | **`372.7 tok/s`** *(12.9× vs baseline)* | `436.67 tok/s` | **`31.27 tok/s`** *(**+10.9%**)* | **`54.97 tok/s`** *(**1.95×** · 1373/1373 exact)* | `28.20 tok/s` |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** *(36/36 L)* | `4.48 GiB` | **`2,098.2 tok/s`** | `2,080.98 tok/s` | **`163.07 tok/s`** *(**+13.5%**)* | **`236.29 tok/s`** *(**1.65×**)* | `143.63 tok/s` |
| **`Gemma-4 12B`** *(`humanizer-12b-Q4_K_M`, GeGLU)* | `6.12 GiB` | **`778.7 tok/s`** *(2.02×)* | — | **`61.92 tok/s`** *(**+17.8%**)* | — | `52.52 tok/s` |

> **`--spec` zero-match prose overhead:** `-0.25%` (`28.48` vs `28.55 tok/s` on `Muse-Glimmer-30B` with `0%` match rate) and `+0.01 GiB` VRAM (`0.00 GiB` when `--spec` is off).

---

## Key Bare-Metal RADV / RDNA2 Upgrades

1. **Forced Wave32 + Full Subgroups (`VK_EXT_subgroup_size_control`):** Enforces Wave32 on all Wave32-dependent compute kernels, retains Wave64 where Wave64 wins (`deltanet_*`, `gemm_s4_tiled`, `gemm_s4_idp`), flattens 2D workgroups to spec-clean 1D, and eliminates 17+ Wave64 silent-corruption & barrier-divergence bugs.
2. **`509.6 GB/s` GEMV via 1-Cycle DRAM/L2 Phase Swizzle (`shaders/gemv_s4_off.comp`):** Fixes a `2.25×–3.35×` RDNA2 power-of-2 / mod-64 DRAM channel bank-conflict cliff (`K=4096`: `212 -> 509.6 GB/s` = **99.5%** of GDDR6 peak; `K=6144`: `310 -> 464.0 GB/s`; `K=8192`: `131 -> 438.8 GB/s`).
3. **`29.57 TFLOP/s` Hardware DP4A `B=64` Prefill (`quant_x_i8.comp` + `gemm_s4_idp.comp`):** Uses native RDNA2 `v_dot4c_i32_i8` via Vulkan 1.2 `VK_KHR_shader_integer_dot_product` (`idp=ON/OFF`, `0 B` scratch) — beating the RX 6800 XT's `20.7 TF` FP32 ceiling by nearly 50% with clean automatic fallback (`OROCHI_NO_IDP=1`).
4. **0-Scratch Single-Pass Register-Resident DeltaNet (`shaders/deltanet_{off,batch}.comp`):** Crushes RADV/ACO's `386 VGPR / 33 KiB scratch` spill down to **`0 B` scratch**, running **`4.48×` faster decode (`400.3 GB/s`)** and **`9.70×` faster `B=64` batched prefill**.
5. **`3.1×–4.2×` Faster Long-Context Attention + SWA >2048 Causality Fix (`shaders/attn_gqa_{step,prefill}.comp`):** 16-lane half-warp / 4-head K/V tile sharing (`0` `Float16` caps, up to `420.9 GB/s`), CU-aware split scheduling, and `SWA_RING_PAD=64` ring-buffer padding fixing upstream future-token overwrites past `pos >= 2048` (`10/10` sequential-vs-batched parity).
6. **`6.0×` Fused `rmsnorm_fused.comp`, Fused `gemv_s4_gu_act.comp` (`491.7 GB/s`), `19.2 µs` GPU Radix `lm_topk.comp`, 16 GB-First S4 Planner, Non-PLE `gemma4` GGUF Support, and Lossless `--spec` N-Gram Self-Speculative Decoding** (with zero-GEMM `~1.1 ms` DeltaNet rollback).

---

## Documentation & Roadmaps

- **[`BLACKADDER.md`](./BLACKADDER.md)** — Full technical dossier, exact `RADV_DEBUG=shaderstats` & parity receipts, environment flags (`OROCHI_GPU`, `OROCHI_NO_IDP=1`, `OROCHI_LM_FULL_RERANK=1`, `OROCHI_NGRAM_SPEC=1`, `OROCHI_KV_VAULT=1`), and honest disclosures.
- **[`QWEN4_ROADMAP.md`](./QWEN4_ROADMAP.md)** — Phase 6 blueprint for native `Qwen4-35B-A3B` (`qwen4exp`) Dual-Brain MoE on 16 GB RX 6800 XT (`212–231/256` hot experts in VRAM + `mmap`'d shard-1 PLE + `blk.40` NextN/MTP).
- **[`SECURITY.md`](./SECURITY.md)** · **[`LICENSE`](./LICENSE)** (`GNU AGPL-3.0`) · **[`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)** (upstream OROCHI licensing).
