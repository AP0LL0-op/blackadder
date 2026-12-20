# Phase 6 Engineering Roadmap: `Qwen4-35B-A3B` (`qwen4exp`) on BLACKADDER

> **Status (BLACKADDER v1.1 — `d5c2b43`):** **Milestones M1, M2, and M3 are SHIPPED & LIVE-VERIFIED on AMD RX 6800 XT (Mesa RADV 26.2.4)!**
> - **`UD-IQ4_XS` (M1, `ctx=2048`):** **`60.67 tok/s`** plain decode (**`+27.0%` faster than `llama.cpp` `47.76 tok/s`**), `229.0 tok/s` prefill, **`57.16–82.84 tok/s`** `--spec`, `EVAL PPL = 9.04–9.61` (ref `8.78`), `qwen4_eval_ref` `PPL = 22.26` (ref `24.93`), 15-word exact greedy parity.
> - **`UD-IQ4_XS` (M2 QSA `64K`):** **`ORCHID-FALCON-9472-AMBER` exact** (`6,870t` needle, `40.0 MiB` QSA pools), `200/256` hot experts/L, `14.68 GiB` VRAM, `VmRSS = 6.31 GiB`, **`271.7 pp` / `58.91 tg` tok/s**.
> - **`SC117-UD-IQ4_XS` (Abliterated, M2 QSA `32K`):** **`ORCHID-FALCON-9472-AMBER` exact** (`3,640t` needle, `20.0 MiB` QSA pools), `204/256` hot experts/L, `14.73 GiB` VRAM, **`280.5 pp` / `59.79 tg` tok/s**, M1 `EVAL PPL = 8.8558`, `4/4` `llama-tokenize` bit-exact.
> - **Clean Silicon & Zero-Leak Teardown:** `RADV_DEBUG=shaderstats` **`26 / 26` pipelines `0` spills / `0 B` scratch**; `VK_LAYER_KHRONOS_validation` **`0` VUID errors** (including `32K` QSA sparse path and 3 live `Qwen4-64K <-> Muse-Glimmer` cross-arch HTTP hot-switches with **`0.0000 GiB` VRAM leak** and **`ple_maps: 1 -> 0 -> 1 -> 0`**).
> - **Remaining Stretch Work:** **M4** (`blk.40` NextN/MTP speculative drafting & 6 missing `IQ1/IQ2/IQ3` dequantizers for `GSQ-RCO-IQ3_XXS`).

> **Original Scope:** Concrete implementation blueprint for running **`Qwen4-35B-A3B`** (`general.architecture = qwen4exp`) natively on **BLACKADDER** (AMD RX 6800 XT 15.47 GiB avail VRAM + Ryzen 5 7600X AVX-512 VNNI, 26 GiB avail RAM + 28 GiB `zram0`), distilled from a read-only GGUF & engine audit of the 2-shard `Qwen4-35B-A3B` GGUF distributions (`UD-IQ4_XS`, `SC117-UD-IQ4_XS`, `SC117-GSQ-RCO-IQ3_XXS`).

---

## 1. Model Artifacts & Exact `qwen4exp` Architecture

All three local variants are **2-shard GGUF v3** archives where **`shard0`** holds `911` tensors (full model backbone + 256 MoE experts + `blk.40` MTP) and **`shard1`** holds **`1` tensor**: `per_layer_token_embd.weight` (`dims=(128, 160,003,584)`, `IQ4_NL`, **`10.729 GiB`**).

| Variant | Shard 0 (`911` tensors) | Shard 1 (`PLE`) | Quant Types in `gguf_jit.hpp` |
|---|---:|---:|---|
| **`UD-IQ4_XS`** *(primary Phase 6 target)* | `19.107 GiB` | `10.729 GiB` | **9 / 9 already supported** (`F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL`) |
| **`SC117-UD-IQ4_XS`** *(abliterated + 88B `mtp_patch`)* | `19.107 GiB` | `10.729 GiB` | **9 / 9 already supported** (identical tensor shapes & byte split) |
| **`SC117-GSQ-RCO-IQ3_XXS`** *(stretch)* | `14.471 GiB` | `10.729 GiB` | Missing 6 dequantizers (`IQ3_S, IQ2_S, IQ2_XXS, IQ3_XXS, IQ2_XS, IQ1_M` in `ffn_*_exps`) |

### Key Architecture Parameters (`UD-IQ4_XS` / `SC117-UD-IQ4_XS`)
- **Layers:** `block_count = 41` = **40 active layers** (`30` DeltaNet + `10` FullAttn at `blk.{3,7,11,...,39}`, `full_attention_interval = 4`) + **`1` NextN/MTP layer at `blk.40`** (`nextn_predict_layers = 1`).
- **Dimensions:** `H = 2048`, `context_length = 1,048,576`, `vocab = 248,320` (`eos = 248046`, `pad = 248044`, `pre = qwen4`).
- **Full Attention (`10L`):** `n_q = 16`, `n_kv = 2`, `D = 256`, `rot_dim = 64` (M-RoPE `sections = [11, 11, 10, 0]`, `theta = 1e7`), **Sparse Indexer** (`head_count = 4, key_length = 128, top_k = 2048, compress_ratios = 4`).
- **DeltaNet (`30L`):** `conv_kernel = 4`, `state_size = 128`, `group_count = 16`, `time_step_rank = 32` (`n_v = 32`), `inner_size = 4096`, `deltanet_tiled_v = true`.
- **MoE (`40L`):** `expert_count = 256`, `expert_used_count = 8`, `expert_ffn = 512`, `shared_expert_ffn = 512`.
- **Hyper-Connections:** `n_hc = 4`, `low_rank = 256` -> active residual stream is **`[4, 2048]` (width `8192`)** with per-sublayer `hc_{attn,ffn}_{norm(8192), up(256,8192), down_inject(8192,260)}` + `output_hc_{norm, up, down}` (`0.303 GiB` total).
- **Per-Layer Embeddings (`PLE`, `blk.1`):** 16-head 3-gram sparse lookup (`ple.layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8`, `conv_kernel = 4`, `ple_dim = 128`) backed by shard-1 `per_layer_token_embd.weight` (`1.15 KiB` read per token).

---

## 2. Exact 16 GB RX 6800 XT VRAM & Host RAM Budget (`40L` Active, 4-bit S4)

| Component | Exact 4-bit S4 Size | Placement |
|---|---:|---|
| 1 routed expert (`gate + up + down`, `H=2048, MI=512`) | `1.547 MiB` (`1,622,016 B`) | Split across GPU VRAM + Host RAM |
| All `256` experts × `40L` (`396.0 MiB/L`) | `15.469 GiB` | **83%–90% GPU Hot + 10%–17% CPU Cold** |
| 40L Backbone (`DeltaNet 495M + FullAttn 92.8M + SharedExp 61.9M + HC 168.4M + Indexer 6.4M + misc 101.6M`) | `926 MiB` | **100% GPU VRAM** |
| Optional GPU 4-bit S4 LM Head (`248,320 × 2048`) | `250.1 MiB` | **GPU VRAM** (auto-on, `free >= 890 MiB`) |
| DeltaNet State (`30L × 32 × 128 × 128 × 4 B`) | `63.8 MiB` *(107 MiB reserve)* | **GPU VRAM** |
| 4-bit S4 KV Cache (`10L, n_kv=2, D=256`) | `45 MiB` @ 8K · `180 MiB` @ 32K · `360 MiB` @ 64K | **GPU VRAM** |
| **Shard-1 `per_layer_token_embd.weight`** (`IQ4_NL`) | `10.729 GiB` on disk | **`mmap` read-only from NVMe** (`0 MiB` VRAM, tiny page-cache RSS!) |

### Hot-Expert Capacity on RX 6800 XT (`15.47 GiB` Available VRAM)

| Config | Ideal Hot Experts / Layer | Current `engine_loader` Slack Formula | Cold Experts in Host RAM | Steady Host RSS *(w/ `mmap` PLE)* |
|---|---:|---:|---:|---:|
| `32K KV`, no GPU-LM | **`231 / 256` (`90.2%`)** (`13.96 GiB` VRAM) | `219 / 256` (`85.5%`) | `1.51–2.24 GiB` | `3.9–4.6 GiB` |
| `32K KV` + GPU-LM (`250M`) | **`227 / 256` (`88.7%`)** | `215 / 256` (`84.0%`) | `1.75–2.48 GiB` | `4.1–4.9 GiB` |
| `64K KV` + GPU-LM (`250M`) | **`224 / 256` (`87.5%`)** | `212 / 256` (`82.8%`) | `1.93–2.66 GiB` | `4.3–5.1 GiB` |

> **Hard Memory Constraint (Shipped):** Shard-1 `per_layer_token_embd.weight` (`10.729 GiB`) stays read-only **`mmap`** (`PleMmap` -> `0 MiB` VRAM, `0 MiB` unpacked RAM, `ple_maps: 1 -> 0` cleanly closed on hot-switch).
> **Shipped Precision Upgrade (`FMT_S8` Backbone, `OROCHIA` v10):** During M1 parity verification, quantizing Unsloth-protected `Q8_0`/`Q6_K`/`Q5_K`/`BF16` non-expert backbone tensors (`hc_attn_down_inject`, `output_hc_up`, `attn_v`, `shexp`) down to 4-bit S4 introduced a `16–26%` rel-RMSE outlier cliff (`EVAL PPL = 31.18`). Promoting the `qwen4exp` non-expert backbone to planar **`FMT_S8`** (per-32 `int8` + FP16 scale, `s8_slab = 1,805.2 MiB`, `+929 MiB` over pure S4) collapsed `qwen4_eval_2k` PPL to `9.04–9.61` (matching `llama.cpp` `8.78` and 15-word greedy parity) while keeping **`200–207 / 256` hot experts/L** in VRAM (`14.06–14.73 GiB` total VRAM, `VmRSS = 6.31 GiB` @ `ctx=65536`) and delivering **`60.67 tok/s`** plain decode!

---

## 3. Six `qwen4exp` Architectural Gaps to Wire

**Already compatible out of the box:** multi-shard `-00001-of-00002.gguf` loader, all 9 `UD-IQ4_XS` GGML dequantizers, `tokenizer.ggml.*` loader, MoE router (`router_fp32.comp` `[256, 2048]`) & shared expert fields, DeltaNet `ssm_a = -exp(A_log)` + `tiled_v` (`nk=16, nv=32, kd=128, vd=128`), `D=256` `attn_gqa_{step,prefill}`, `p_rmsnorm_f`, and `p_lm_s4` + `p_lm_topk`.

**Blockers requiring Phase 6 engineering:**
1. **Architecture & `blk.40` NextN/MTP Clamp (`src/gguf_jit.hpp`):** Recognize `arch == "qwen4exp"`, set `supports_thinking = true`, clamp active transformer layers to `block_count - nextn_predict_layers = 40` (do not run `blk.40` as layer 40; keep `blk.40.nextn.*` + its `0.516 GiB` experts staged separately for Milestone 4 MTP drafting), and verify M-RoPE `rope.dimension_sections = [11, 11, 10, 0]` / `gguf_rope_norm`.
2. **Fused DeltaNet Projections (`src/gguf_jit.hpp`):** `blk.{0..2,4..6,...}` store fused `attn_qkv_gate.weight` (`dims=(2048, 12288)`) and fused `ssm_beta_alpha.weight` (`dims=(2048, 64)`) instead of separate `attn_qkv`/`attn_gate`/`ssm_alpha`/`ssm_beta` — currently silently zero-filled. Unpack/slice into `L.wqkv`, `L.wz`, `L.in_a_off`, `L.in_b_off` at JIT repack time (or dispatch fused projection).
3. **Hyper-Connections (`n_hc=4, low_rank=256`, width `8192`):** Replace scalar `[H]` residual state with `[4, 2048]` (`b_hc_x`, `32 KiB`) and add a lightweight `hc_ops.comp` shader implementing `hc_{attn,ffn}_{norm(8192), up(256,8192), down_inject(8192,260)}` + `output_hc_{norm, up, down}` (mixing the 4 residual streams before/after every attention and MoE block).
4. **Disk-`mmap` Sparse PLE (`blk.1`):** Map shard-1 `per_layer_token_embd.weight` (`IQ4_NL`) read-only via `mmap`, compute the 16-head 3-gram index (`ple.layer_multipliers`, `head_offsets`, `head_vocab_sizes`, `eos`/`image` boundary reset), dequantize the `16 × 128` slice (`1.15 KiB`/tok) on CPU -> upload `8 KiB` to GPU -> execute `blk.1.ple_{conv1d(4,8192), norm_{conv,key,query}(8192), key(2048,8192), value(2048,2048)}` fusion at layer 1.
5. **Sparse Attention Indexer (`blk.{3,7,...,39}`):** Wire `indexer.{q_proj(2048,512), k_proj(2048,128), q_norm(128), k_norm(128)}` (`4` heads × `D=128`, `compress_ratios = 4`, `top_k = 2048`). First validate dense 10-layer full attention at `<2048` context (where `top_k = 2048` selects 100% of tokens -> zero indexer approximation!), then add GPU Top-2048 sparse selection for `>2K` context.
6. **Tokenizer Pre-Regex (`src/bpe_tokenizer.hpp`):** Add explicit `tokenizer.ggml.pre == "qwen4"` pre-tokenizer branch and verify 100% token-ID parity against `llama.cpp` on code, prose, Unicode, and chat templates.

---

## 4. High-ROI MoE Runtime Performance Unlocks (Rx 6800 XT + Ryzen 7600X)

Four surgical upgrades unlock full Phase 5B speed on MoE models (currently bypassed when `C.is_moe == true`):

1. **AVX-512 VNNI Cold MoE Batching (`src/engine/cpu_mlp_runners.inc:134-176`):**
   `run_cpu_moe_experts_batch` currently calls AVX2-only `s4_row_dot_batch_avx2_i8` directly; switch to `s4_single_dot_batch_avx512` (already in `cpu_simd_mlp_kernels.inc`). With only `1.5–2.7 GiB` of cold experts (`10%–17%` miss rate, overlapped 100% with GPU hot experts!), cold misses become virtually free on Zen 4 AVX-512 VNNI.
2. **Unlock `B=64` DP4A `gemm_s4_idp` in `prefill_moe_batch` (`src/engine/forward_batch.inc`, `src/server/http_server.hpp`):**
   `all_gpu_batch_active` is forced `false` for `C.is_moe`, capping `prefill_moe_batch` to `MAX_SPEC_B = 16` so it never triggers `gemm_s4_idp` (`B >= 32`). Decouple `MAX_MOE_PREFILL_B = 64` and route backbone/shared-expert prefill projections through `quant_x_i8` + `gemm_s4_idp`.
3. **Grouped GPU Hot Experts in `prefill_moe_batch` (`src/engine/forward_batch.inc:1232-1267`):**
   Currently dispatches GPU hot experts token-by-token (`for b = 0..B-1`) with per-token `vkCmdCopyBuffer` + `transfer_barrier()`. Group tokens by `(expert_slot)` just like the CPU cold path so each active hot expert weight is read **once** per batch via batched GEMM/GEMV instead of up to `B` times.
4. **Native `blk.40` NextN/MTP + N-Gram Speculative Decoding:**
   Enable `step_ngram_speculative` for MoE (`main.cpp:337`, `forward_batch.inc:897`), and once 40L parity is locked, wire the embedded `blk.40` NextN/MTP head (`0.55 GiB`) for 3–5× lossless draft acceptance across all workloads (not just repeated spans). Also fuse `p_add_io` (`forward_step.inc:261`) into the next layer's `hc_attn_norm` dispatch.

---

## 5. Phased Execution Milestones & Live RX 6800 XT Receipts

| Milestone | Status | Scope | Live-Verified RX 6800 XT Exit Receipt (`d5c2b43`) |
|---|---|---|---|
| **M1 — Loader & Exact `<2K` Parity** | **SHIPPED** | `qwen4exp` arch, 40L clamp, fused `attn_qkv_gate`/`ssm_beta_alpha` unpack, `pre=qwen4` tokenizer, `hc_ops.comp`, `PleMmap` shard-1 PLE, **`FMT_S8` backbone** (`OROCHIA` v10), dense `<2K` attention | **`60.67 tok/s`** plain (`+27.0%` vs `llama.cpp` `47.76`), `qwen4_eval_ref` `PPL=22.26` (ref `24.93`), `qwen4_eval_2k` `PPL=9.04–9.61` (ref `8.78`), `SC117` `PPL=8.8558`, `15/15` greedy match, `4/4` `llama-tokenize` bit-exact, `26/26` `0` spills, `0` VUIDs |
| **M2 — Sparse Indexer (`>2K` -> `64K+`)** | **SHIPPED** | `blk.{3,7,...,39}.indexer` compressed K/V (`indexer_qsa.comp`) + GPU Top-2048 (`512` pools × `4` tok) sparse mask inside `attn_gqa_{step,prefill}.comp` (`flags & 128u`) | **`UD-IQ4_XS` 64K (`6,870t` needle):** `ORCHID-FALCON-9472-AMBER` **exact**, `200/256` hot/L, `14.68 GiB` VRAM, `VmRSS=6.31 GiB`, **`271.7 pp` / `58.91 tg` tok/s** · **`SC117` 32K (`3,640t` needle):** **exact**, `204/256` hot/L, `14.73 GiB` VRAM, **`280.5 pp` / `59.79 tg` tok/s**, `0` VUIDs |
| **M3 — MoE Speed Sprint** | **SHIPPED** | AVX-512 VNNI `run_cpu_moe_experts_batch`, `B=64` `gemm_s4_idp` + `gemm_s8_batch` prefill, dynamic-SSBO grouped GPU hot experts (`prefill_moe_batch`), lossless MoE N-gram `--spec` + fast DeltaNet/PLE/QSA rollback | **`229.0–280.5 tok/s`** prefill, **`60.67 tok/s`** plain decode, **`57.16–82.84 tok/s`** `--spec` (`78.8%` acc, `avg 5.70 tok/cyc`), **`0.0000 GiB` leak** & **`ple_maps: 1->0->1->0`** across live cross-arch HTTP hot-switches |
| **M4 — Native `blk.40` MTP & `IQ3_XXS`** | *Future Stretch* | Optional `blk.40` NextN/MTP lossless speculative drafting + 6 missing `IQ1/IQ2/IQ3` dequantizers (optional 100%-VRAM `GSQ-RCO-IQ3_XXS`) | Deferred to post-v1.1; `blk.40` cleanly skipped at load time with zero memory overhead |
