# Phase 6 Engineering Roadmap: `Qwen4-35B-A3B` (`qwen4exp`) on BLACKADDER

> **Status (BLACKADDER v2.0 — `a47548a`):** **ALL FOUR MILESTONES (M1, M2, M3, M4) + v2.0 NATIVE GPU `--mmproj` VISION ARE 100% SHIPPED & LIVE-VERIFIED ON AMD RX 6800 XT (Mesa RADV 26.2.4)!**
> - **v2.0 Native GPU Vision (`--mmproj`, `shaders/vit_ops.comp`, `src/vision_encoder.hpp`, `src/engine/vision_mmproj.inc`):** `27L` Qwen3-VL / Qwen4 ViT w/ Wave32 LDS-tiled Flash-Attention 2 (`BK=32` packed FP16, `10.06 KiB` LDS -> 6 WGs/CU), `2×2` `qwen3vl_merger`, 3-axis `IMRoPE` `[11,11,10,0]` + `mrope_delta`, and `PLE` image token ID reset. Loads `mmproj-BF16.gguf` (`597.8 MiB`) alongside `Qwen4-35B-A3B-UD-IQ4_XS` (`14.78 GiB` total VRAM): **`1,025.2 ms`** ViT encode (`1344×756` -> `1,008` img tok), **`266.1 tok/s`** multimodal prefill, **`57.65 tok/s`** decode, **100% exact HD OCR**, `30/30` pipelines `0` spills (`MaxVGPR=128`), `0` VUID, `0.0000 GiB` leak.
> - **M1–M3 (`v1.1` baseline -> `v1.2` `qwen4-turbo`):** DP4A `int8×int8` `gemm_s8_idp.comp` + `B=128/256` MoE prefill (**`286.7–328.2 tok/s` prefill**), streaming zero-SMEM small-`B` `gemm_s{4,8}_batch.comp` (`-10.69 ms/cyc` on `B=4` verify, **`87.17 tok/s`** lossless N-gram `--spec`), Wave32 `gemv_s8_off.comp` + `hc_ops.comp mode=4` (`-40` dispatches/tok), and `OROCHI_S8_MODE=selective` (`0x19F`, saves `525 MiB` VRAM -> `207–215/256` hot experts/L).
> - **M4a — Native `blk.40` NextN/MTP Lossless Speculative Drafting (`shaders/mtp_ops.comp`, `shaders/mtp_moe_allgpu.comp`, `src/engine/qwen4_mtp.inc`):** 1-submit all-GPU `blk.40` MoE (**`0.92 ms / drafted token`**), lossless Leviathan et al. rejection sampling (greedy & sampled `--temp > 0`), default `--mtp-draft 2` + `OROCHI_MTP_PMIN=0.35`, and `OroMtpTrailer` EOF persistence inside `OROCHIB` v11 caches:
>   - **`UD-IQ4_XS` (default `backbone` + MTP):** **Code `74.50 tok/s`** (**`+56.0%` vs `llama.cpp` `47.76`**), **Prose `63.73 tok/s`**, **Sampled `--temp 0.7` `63.76 tok/s`**, **`EVAL PPL = 9.3329`** (`ref = 22.4206`), **`64K QSA+MTP` (`6,870t` needle): `328.2 tok/s` prefill + exact `ORCHID-FALCON-9472-AMBER`** (`VmRSS = 6.19 GiB`).
>   - **`UD-IQ4_XS` (`OROCHI_S8_MODE=selective` + MTP):** **Code `82.67 tok/s`** (**`+73.1%` vs `llama.cpp`!!**), **Prose `65.36 tok/s`**.
> - **M4b — 6 Bit-Exact GGML IQ1/2/3 Dequantizers (`src/gguf_iq_dequant.hpp`):** `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_M` verified **`0` bit mismatches (`6/6` BIT-EXACT)** against upstream `ggml-quants.c` under ASan+UBSan — unlocking **`SC117-GSQ-RCO-IQ3_XXS`** at **Code `77.32` / Prose `61.80` / `810t` pp `268.2 tok/s` / `EVAL PPL = 9.5658`** (`backbone`), and **`83.26 tok/s`** (`selective` + MTP — **`+24.6%` faster than `llama.cpp` `66.80 tok/s`!**).
> - **Clean Silicon & Zero-Leak Teardown:** `RADV_DEBUG=shaderstats` **`29 / 29` pipelines `0` spills / `0 B` scratch / `MaxVGPR=128`**; `VK_LAYER_KHRONOS_validation` **`0` VUID errors** across CLI, `64K QSA+MTP`, and 4 live `Qwen4-64K MTP <-> Muse-64K` cross-arch HTTP hot-switches (**`0.0000 GiB` VRAM leak**, **`ple_maps: 1 -> 0 -> 1 -> 0`**).

> **Original Scope:** Concrete implementation blueprint for running **`Qwen4-35B-A3B`** (`general.architecture = qwen4exp`) natively on **BLACKADDER** (AMD RX 6800 XT 15.52 GiB avail VRAM + Ryzen 5 7600X AVX-512 VNNI), distilled from a read-only GGUF & engine audit of the 2-shard `Qwen4-35B-A3B` GGUF distributions (`UD-IQ4_XS`, `SC117-UD-IQ4_XS`, `SC117-GSQ-RCO-IQ3_XXS`).

---

## 1. Model Artifacts & Exact `qwen4exp` Architecture

All three local variants are **2-shard GGUF v3** archives where **`shard0`** holds `911` tensors (full model backbone + 256 MoE experts + `blk.40` MTP) and **`shard1`** holds **`1` tensor**: `per_layer_token_embd.weight` (`dims=(128, 160,003,584)`, `IQ4_NL`, **`10.729 GiB`**).

| Variant | Shard 0 (`911` tensors) | Shard 1 (`PLE`) | Quant Support in `BLACKADDER v1.2` |
|---|---:|---:|---|
| **`UD-IQ4_XS`** | `19.107 GiB` | `10.729 GiB` | **100% Supported** (`F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL`) |
| **`SC117-UD-IQ4_XS`** *(abliterated + `mtp_patch`)* | `19.107 GiB` | `10.729 GiB` | **100% Supported** (identical tensor shapes & byte split) |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(abliterated IQ3)* | `14.471 GiB` | `10.729 GiB` | **100% Supported (v1.2)** — all 6 IQ1/2/3 dequantizers (`IQ3_S, IQ2_S, IQ2_XXS, IQ3_XXS, IQ2_XS, IQ1_M`) bit-exact |

### Key Architecture Parameters (`UD-IQ4_XS` / `SC117-UD-IQ4_XS` / `SC117-GSQ-RCO-IQ3_XXS`)
- **Layers:** `block_count = 41` = **40 active trunk layers** (`30` DeltaNet + `10` FullAttn at `blk.{3,7,11,...,39}`, `full_attention_interval = 4`) + **`1` NextN/MTP layer at `blk.40`** (`nextn_predict_layers = 1`, active natively in `v1.2`).
- **Dimensions:** `H = 2048`, `context_length = 1,048,576`, `vocab = 248,320` (`eos = 248046`, `pad = 248044`, `pre = qwen4`).
- **Full Attention (`10L` trunk + `1L` `blk.40` MTP):** `n_q = 16`, `n_kv = 2`, `D = 256`, `rot_dim = 64` (M-RoPE `sections = [11, 11, 10, 0]`, `theta = 1e7`), **Sparse Indexer** (`head_count = 4, key_length = 128, top_k = 2048, compress_ratios = 4`).
- **DeltaNet (`30L`):** `conv_kernel = 4`, `state_size = 128`, `group_count = 16`, `time_step_rank = 32` (`n_v = 32`), `inner_size = 4096`, `deltanet_tiled_v = true`.
- **MoE (`40L` trunk + `1L` `blk.40` MTP):** `expert_count = 256`, `expert_used_count = 8`, `expert_ffn = 512`, `shared_expert_ffn = 512`.
- **Hyper-Connections:** `n_hc = 4`, `low_rank = 256` -> active residual stream is **`[4, 2048]` (width `8192`)** with per-sublayer `hc_{attn,ffn}_{norm(8192), up(256,8192), down_inject(8192,260)}` + `output_hc_{norm, up, down}` + `blk.40.nextn.{enorm, hnorm, eh_proj, hc_head_norm, hc_head_down, hc_head_up}`.
- **Per-Layer Embeddings (`PLE`, `blk.1`):** 16-head 3-gram sparse lookup (`ple.layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8`, `conv_kernel = 4`, `ple_dim = 128`) backed by shard-1 `per_layer_token_embd.weight` (`1.15 KiB` read per token via read-only `mmap`).

---

## 2. Exact 16 GB RX 6800 XT VRAM & Host RAM Budget (`40L` Trunk + `blk.40` MTP)

| Component | Exact Size (`v1.2`) | Placement |
|---|---:|---|
| 1 routed expert (`gate + up + down`, `H=2048, MI=512`, 4-bit S4) | `1.547 MiB` (`1,622,016 B`) | Split across GPU VRAM + Host RAM |
| `40L` Trunk Backbone (`FMT_S8` `backbone` / `selective 0x19F`) | `1,805.2 MiB` / `1,280.2 MiB` (`-525 MiB`) | **100% GPU VRAM** (`S8_SLAB_ID = -3`) |
| `blk.40` NextN/MTP Head (`FMT_S8` backbone + `256/256` hot S4 experts) | `48 MiB` S8 + `396 MiB` S4 + `~18 MiB` scratch | **100% GPU VRAM** (`allgpu_moe=1` 1-submit!) |
| `40L` Trunk Hot Experts (`199–215 / 256` per layer on 16 GB VRAM) | `12.0–13.0 GiB` | **GPU VRAM** (`OROCHIB` v11 dynamic slabs); cold tail on Zen 4 AVX-512 VNNI |
| GPU 4-bit S4 LM Head (`248,320 × 2048`) | `250.1 MiB` | **GPU VRAM** |
| DeltaNet State (`30L × 32 × 128 × 128 × 4 B`) | `63.8 MiB` | **GPU VRAM** |
| 4-bit S4 KV Cache (`11L` w/ MTP, `n_kv=2, D=256`) + QSA Pools (`44 MiB` @ 64K) | `49 MiB` @ 8K · `396 MiB` @ 64K | **GPU VRAM** |
| **Shard-1 `per_layer_token_embd.weight`** (`IQ4_NL`) | `10.729 GiB` on disk | **`mmap` read-only from NVMe** (`0 MiB` VRAM, `VmRSS = 6.19 GiB` steady @ 64K!) |

---

## 3. All Four Phased Milestones — Shipped & Live-Verified Receipts

| Milestone | Status | Scope | Live-Verified RX 6800 XT Exit Receipt (`1a8c1b2`) |
|---|---|---|---|
| **M1 — Loader & Exact `<2K` Parity** | **SHIPPED (`v1.1`)** | `qwen4exp` arch, 40L trunk, fused `attn_qkv_gate`/`ssm_beta_alpha` unpack, `pre=qwen4` tokenizer, `hc_ops.comp`, `PleMmap` shard-1 PLE, **`FMT_S8` backbone**, dense `<2K` attention | **`60.67 tok/s`** plain (`+27.0%` vs `llama.cpp` `47.76`), `qwen4_eval_2k` `PPL=9.04–9.61`, `SC117` `PPL=8.8558`, `15/15` greedy match, `4/4` `llama-tokenize` bit-exact |
| **M2 — Sparse Indexer (`>2K` -> `64K+`)** | **SHIPPED (`v1.1` + `v1.2`)** | `blk.{3,7,...,39,40}.indexer` compressed K/V (`indexer_qsa.comp`) + GPU Top-2048 (`512` pools × `4` tok) sparse mask inside `attn_gqa_{step,prefill}.comp` (`flags & 128u`) | **`UD-IQ4_XS` 64K QSA+MTP (`6,870t` needle):** `ORCHID-FALCON-9472-AMBER` **exact**, **`328.2 tok/s` prefill**, `VmRSS=6.19 GiB`, `0` VUID · **`SC117` 32K:** **exact**, `280.5 pp` / `59.79 tg` |
| **M3 — MoE Speed Sprint (`v1.1` + `v1.2` `qwen4-turbo`)** | **SHIPPED (`v1.1` + `v1.2`)** | AVX-512 VNNI cold MoE, DP4A `gemm_s8_idp.comp` + `B=128/256` MoE prefill, streaming zero-SMEM small-`B` `gemm_s{4,8}_batch.comp`, Wave32 `gemv_s8_off.comp` + `hc_ops mode=4`, `OROCHI_S8_MODE=selective` (`0x19F`), grouped GPU hot experts, lossless MoE N-gram `--spec` | **`286.7–328.2 tok/s`** prefill, **`-10.69 ms/cyc`** `B=4` verify, **`87.17 tok/s`** N-gram `--spec`, **`0.0000 GiB` leak** & **`ple_maps: 1->0->1->0`** across cross-arch HTTP hot-switches |
| **M4 — Native `blk.40` MTP & 6 `IQ1/2/3` Dequantizers** | **SHIPPED (`v1.2`)** | `shaders/mtp_ops.comp`, 1-submit all-GPU `shaders/mtp_moe_allgpu.comp` (`0.92 ms/tok`), `src/engine/qwen4_mtp.inc` lossless Leviathan rejection + `draft=2 / p_min=0.35`, `OroMtpTrailer` EOF in `OROCHIB` v11 cache, + `src/gguf_iq_dequant.hpp` (`IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ1_M`) | **`UD-IQ4_XS`:** Code **`74.50`** (`+56.0%`) / **`82.67`** `selective` (`+73.1%` vs `llama.cpp`), Prose **`63.73–65.36`**, Sampled `--temp 0.7` **`63.76`**, `EVAL PPL 9.3329` · **`SC117-GSQ-RCO-IQ3_XXS`:** **`77.32` / `83.26 tok/s`** (`+24.6%` vs `llama.cpp` `66.80`), `EVAL PPL 9.5658` · `29/29` `0` spills, `0` VUID |
