# BLACKADDER v2.4+ Speculative Decoding & RADV Performance Roadmap

*Compiled from `@perf-scout` read-only audit of v2.3.2 (`1819e87`, 2026-12-22), updated with v2.3.3 landed status (`0669bd7` + `0104ed0`). Target hardware: AMD RX 6800 XT (RDNA2 / Navi 21, 72 CUs, Mesa RADV Vulkan 1.2, 16 GiB VRAM) running hybrid Nemotron-H Mamba-2 (Cascade-3 30B-A3B), Qwen4 MTP, Gemma4 draft, and GGUF MoE/dense models for long-context agentic tool-calling loops.*

> **Provenance note:** All external references and numbers below come verbatim from the v2.3.2 source audit and cited GitHub PRs/commits/papers (no `getxapi` results due to HTTP 429 on `/twitter/tweet/advanced_search`). No unverified benchmarks are included.

---

## Confirmed Already-Shipped (Do Not Redo)

- **Wave32 + `exp2()` Flash-Attention** (`shaders/attn_gqa_{step,prefill}.comp`: 22 / 14 `exp2()` sites; matches merged `llama.cpp` #34153 `50e24fd`, Dec 19 2026).
- **`VK_KHR_shader_integer_dot_product` DP4A `BM=64xBN=64xBK=64` prefill** (`gemm_{s4,s8}_idp.comp`) + K-stride phase swizzle + streaming zero-LDS `B<=4` verify (`gemm_{s4,s8}_batch.comp`).
- **Explicit graphics+compute queue selection** (`vk_context.inc:184` lands on queue family 0 = universal graphics+compute on RADV; explicit preference + `OROCHI_COMPUTE_QUEUE=1` fallback locked in for v2.3.3, matching `llama.cpp` PR #20599 / commit `740a447`).
- **Nemotron-H `wdown` shared-expert FP32 prefill path** (`forward_batch.inc:1303`) — intentional v2.3.2 accuracy fix (7-bit Q8_K32 IDP activation quant broke non-256-aligned Mamba-2 prefix determinism unless `OROCHI_NEMOTRON_IDP=1`). Keep intact.

## Landed in v2.3.3 (Bucket A Quick Wins)

- `shaders/mtp_moe_allgpu.comp`: `local_size_x` `128 -> 64` (2 warps x 4 rows/warp; keeps exact `((MI+7)/8, TK)` / `((H+7)/8)` dispatch grid).
- `shaders/gemm_s8_tiled.comp`: exact-FP32 `BM=64xBN=64xBK=32` planar S8 GEMM (preserves Nemotron-H exact-FP32 `wdown` when `!nemotron_idp`), plus grouped MoE tiled S4 reuse for `nh >= 32`.
- `src/engine/qwen4_mtp.inc`: `p_mtp_router_gpu` writing straight to resized VRAM `b_mtp_rlog` (flag bit 7 `rlog_off_H`) + `thread_local` vector reuse in `mtp_compute_dist()`.
- `src/engine/vk_context.inc`: persistent `VkPipelineCache` under `.cache/blackadder/` keyed on `(vendorID, deviceID, driverVersion, pipelineCacheUUID)` + explicit graphics+compute queue family preference (`OROCHI_COMPUTE_QUEUE=1` fallback).
- `src/engine/cpu_pool.hpp`: env-tunable `OROCHI_CPU_SPIN` (default `80000`, clamped `0..5000000`).
- Skipped `exp() -> exp2()` in `mamba2_{step,batch}.comp` because ACO already compiles both to `64 VGPRs / 0 spills / 16 sg/SIMD` on `RADV PHOENIX`.

---

## Bucket B — Ranked v2.4+ Roadmap (by RX 6800 XT ROI)

### 1. Hybrid N-gram/Suffix-Tree + MTP Cost-Aware EMA Arbiter (`Qwen4-35B-A3B` & OMP loops)
- **Gap:** `qwen4_mtp.inc:1110` runs only `blk.40` MTP (max 2-3 tok/cyc, `74.5-82.7 tok/s`), ignoring exact code/tool-output matches in context where `--spec` N-gram already hit `87.17 tok/s` (`5.70 tok/cyc`). And `forward_batch.inc:973` does a naive backward linear scan capped at 8,192 tokens (missing 64K-256K OMP file reads).
- **References:**
  - `stew675/llama-cpp-rdna-boosts` `r600` PR #586 (2026-12-22, `LLAMA_SPEC_HYBRID_ARBITER`: `1.05x` skip bonus, probes skipped n-gram hits every 16 steps)
  - `stew675/llama-cpp-rdna-boosts` `r597` PR #576 (`ngram-v2`, `n_max=63`)
  - `SuffixDecoding` (`arXiv:2411.04975`, `snowflakedb/ArcticInference`: up to `5.3x` on SWE-bench, `1.8-4.5x` on OpenHands agentic coding)
- **Implementation sketch:** Maintain an incremental CPU suffix automaton / rolling hash-index over full `kv_tok_ids` (0 VRAM, O(1) lookup beyond 8K) + per-bucket EMA arbiter choosing suffix vs `blk.40` MTP each cycle; cross-turn response corpus optional.
- **Expected impact (projected, unverified on RX 6800 XT):** `+15-40%+` on repetitive OMP patches/tool JSON/file edits (exact lossless).

### 2. Nemotron-H Mamba-2 Speculative Rollback + Suffix/N-gram Speculation
- **Gap:** `forward_batch.inc:973` hard-disables `ngram_spec` when `C.has_mamba2`, and `snapshot_state()`/`restore_state()` (`forward_batch.inc:2-50`) only cover `has_deltanet`. Yet Nemotron-H Mamba-2 state is only `46 MiB` (`conv=2.2 MiB`) — `<0.1 ms` D2D copy at 502 GB/s GDDR6.
- **References:**
  - *Snakes and Ladders* (Wu et al., NeurIPS 2024 ENLSP / PMLR 262, `https://openreview.net/pdf?id=rylXBkrYDS` — Activation Replay / Joint Attainment)
  - `SpecMamba` (`arXiv:2509.19873`)
  - `vLLM` PR #40454 (`--mamba-cache-mode align`)
  - `SGLang` `MambaRadixCache` / `UnifiedRadixCache`
- **Implementation sketch:** Snapshot `b_state` + `b_conv` (48 MiB) pre-verify; on partial accept `m_end < B-1`, restore + replay `mamba2_batch` (`B_keep = m_end+1`, or store per-token activation replay / `B` small checkpoints if VRAM allows — `8*46 = 368 MiB`).
- **Expected impact (projected, unverified on RX 6800 XT):** `1.4-2.5x` on repetitive OMP code/XML tool calls on Cascade-3 (pushes `148.8 tok/s` toward `200-350 tok/s` on edits).

### 3. `mamba2_batch.comp` Occupancy Split -> Mamba-2 SSD Chunked Prefill
- **Gap:** `forward_batch.inc:1250` dispatches `64` WGs on a `72-CU` RX 6800 XT (8 CUs idle, 1 WG/CU), and `mamba2_batch.comp:135-177` runs a serial `for (b = 0..B-1)` loop inside each WG with `red32` per `(b, p)` — driving the `-24..-30%` `pp2048` gap vs `llama.cpp` `1,395 tok/s`.
- **References:**
  - `Mamba-2` SSD (`arXiv:2405.21060`, Dao & Gu) chunkwise matmul + inter-chunk recurrence
- **Implementation sketch:**
  - Phase 1 (quick): split `8` independent `p`-rows into `dispatch2d(n_head, 4)` -> 256 WGs, 8 state VGPRs/thread instead of 32 (100% bit-exact, zero math change).
  - Phase 2 (v2.4): SSD `Q=64` chunked intra-chunk `(C B^T * L) X` GEMM + inter-chunk state pass.
- **Expected impact (projected, unverified on RX 6800 XT):** `+15-30%` `pp2048` on Cascade-3 (closing gap toward `llama.cpp` `1,395 tok/s`).

### 4. RDNA2 Large-Tile `128x64` / `128x128` DP4A Prefill + Bank-Conflict-Free LDS (`gemm_{s4,s8}_idp.comp`)
- **Gap:** `gemm_{s4,s8}_idp.comp` are pinned at `BM=64, BN=64, BK=64` with `+4` pad (`s_W[16][68]`). RDNA2 lacks `VK_KHR_cooperative_matrix`, so tile reuse is the dominant prefill lever.
- **References:**
  - `AccursedGalaxy/vk-evolve` RX 6800 XT `llama-prefill-rdna2.patch` (`128x64`/`128x128` DP4A tiles, strided LDS, `split_k`: `pp512 +14.4%`, `pp2048 +12.7%`, `pp4096 +11.5%`, `n=16` `2.20x`, `n=32` `2.04x`)
  - `AccursedGalaxy/vk-evolve` `llama-moe-rdna2.patch` (`MUL_MAT_ID` `BK_STEP=4`, `128x64` tile: `pp2048 +7.84%`)
  - `AccursedGalaxy/vk-evolve` `llama-tg128-rdna2.patch` (`DMMV_WG_SIZE_LARGE` for `m<=4096 && k>=4096`: `+4.96..+6.00%`)
- **Implementation sketch:** Add `BM=128, BN=64` `gemm_{s4,s8}_idp_l.comp` variant (keep LDS `<=28 KiB` for 2 WGs/CU on 64 KiB RDNA2 CU) for `B>=64`, plus `split_k` for `B<=32` / small-M projections.

### 5. Eliminate Per-Layer `submit_and_wait()` & Global Barriers on Nemotron-H/MoE + Persistent/Merged Kernel Explorations
- **Gap:** `forward_batch.inc:1314` executes a full GPU->CPU `submit_and_wait()` sync on EVERY MoE layer (`23x` per prefill chunk) just to run top-6 router on CPU, and `forward_step.inc` falls back to CPU router sync whenever 1 layer is partial (`29/128` or `54/128`). Also `mamba2_step.comp` runs 3 dispatches + 2 full `CS_PARTIAL_FLUSH`-class compute barriers (`mode=0/1/2`) across 23 layers (`46` extra barriers/tok).
- **References:**
  - *Mirage Persistent Kernel (MPK)* (`arXiv:2512.22219`)
  - `AccursedGalaxy/vk-evolve` `whisper` `NORM_MUL_ADD` fusion (`-8.3..-14.1%`)
  - `llama.cpp` `VK_KHR_push_descriptor` & `VK_KHR_timeline_semaphore` notes
- **Implementation sketch:**
  - (a) Fuse `mamba2_step` `mode=1` + `mode=2` (`n_group=8` -> 1 WG/group owns 8 heads, computes RMSNorm in LDS before writing `y_out` — cuts 23 dispatches + 23 barriers/tok).
  - (b) Move Nemotron-H batched prefill router to GPU (`relu2_moe_ops.comp mode=1` already exists) for 100%-resident layers (`21-22/23L`), skipping 21 `submit_and_wait()` roundtrips/chunk.
  - (c) Add `VK_KHR_push_descriptor` / timeline semaphores if command recording becomes CPU-bound.

### 6. Next-Gen Drafters (Conditional on Checkpoint Availability): `EAGLE-3` / `DFlash` / `MTPv2`
- **References:**
  - `EAGLE-3` (`arXiv:2503.01840`, `AL ~3.33` on code)
  - `DFlash` (`arXiv:2602.06036`, Feb 2026 — block-diffusion parallel drafting conditioned on target KV injection) + `rdna-boosts` PR #590 (`LLAMA_DFLASH_P_CUM=0.3`)
  - NVIDIA `Nemotron-3.5-Super` `MTPv2` (Hidden State Mixing + Gradient Detach, `+21.8%` acceptance length under sampling) & `LiLiCorr`
- **Note:** Only worth implementing when a target GGUF ships a compatible trained head (e.g., if Cascade-3/Qwen4 updates ship `MTPv2`/`DFlash` heads); otherwise #1 + #2 (training-free suffix + Mamba-2 rollback) win immediately with 0 extra VRAM.
