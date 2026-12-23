// qwen4_mtp.inc — [v1.2-mtp] Native Qwen4 blk.40 NextN/MTP Lossless Speculative Drafting
// Reference math: llama-upstream/src/models/qwen4exp.cpp graph_mtp (lines 582-670)
//                 llama-upstream/common/speculative.cpp common_speculative_impl_draft_mtp
//
// Alignment invariant (100% identical to llama.cpp):
//   - After trunk processes tokens x_0..x_{L-1}, b_mtp_h_pending holds trunk h_{L-1}
//     (res_hc right after blk.39, before output_hc_*), and MTP KV/QSA slots 0..L-1 hold
//     (0, x_0)@0, (h_0, x_1)@1, ..., (h_{L-2}, x_{L-1})@{L-1}; mtp_synced_len == L.
//   - Draft cycle starting with (cur_tok = x_L, pos_cur = L):
//       d=0: MTP(h_{L-1}, x_L) @ L -> snapshots b_mtp_pool_acc_snap at L, emits d_0, h_mtp_0
//       d=1: MTP(h_mtp_0, d_0) @ L+1 -> emits d_1, h_mtp_1
//       ...
//       Verify [x_L, d_0, ..., d_{K-1}] on trunk (B = K+1) -> exact_next[0..m_end], h_verify[0..m_end]
//       Restore b_mtp_pool_acc_snap (exact state at L)
//       If m_end > 0: catch-up MTP on (h_verify[0..m_end-1], d_0..d_{m_end-1}) @ L+1..L+m_end (skip_lm=true)
//       b_mtp_h_pending <- h_verify[m_end] (= h_{L+m_end}); mtp_synced_len = L + m_end + 1.

    static constexpr int MAX_MTP_DRAFT = 7; // verify batch B <= MAX_MTP_DRAFT + 1 == 8 == MAX_NGRAM_B

    struct MtpDraftDist {
        int chosen = 0;
        std::vector<std::pair<int, float>> probs; // normalized sparse q_d(v) > 0, sorted by id
    };

    static inline float mtp_lookup_prob(const std::vector<std::pair<int, float>>& dist, int id) {
        auto it = std::lower_bound(dist.begin(), dist.end(), id,
                                   [](const std::pair<int, float>& a, int b) { return a.first < b; });
        return (it != dist.end() && it->first == id) ? it->second : 0.0f;
    }

    static inline void mtp_add_to_candidates(std::vector<std::pair<float, int>>& top, int vid, int V) {
        if (vid < 0 || vid >= V) return;
        for (const auto& pr : top) if (pr.second == vid) return;
        top.push_back({0.0f, vid});
    }

    // Pure host helper (also unit-tested directly without GPU):
    // Standard Leviathan et al. (2023) lossless speculative rejection sampling.
    // Returns number of accepted draft tokens in [0, K] (== m_end), fills out_emitted[0..m_end].
    template <typename TargetDistFn, typename RngT>
    static int mtp_rejection_verify_core(int K, const int* draft_toks,
                                         const std::vector<MtpDraftDist>& draft_dists,
                                         TargetDistFn&& get_target_dist,
                                         RngT& rng_ref,
                                         int* out_emitted) {
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for (int b = 0; b < K; ++b) {
            std::vector<std::pair<int, float>> p_dist;
            get_target_dist(b, draft_toks[b], draft_dists[b].probs, p_dist);
            const int x = draft_toks[b];
            const float p = mtp_lookup_prob(p_dist, x);
            const float q = std::max(1e-30f, mtp_lookup_prob(draft_dists[b].probs, x));
            const float u = u01(rng_ref);
            if (u * q < p) {
                out_emitted[b] = x;
                continue;
            }
            // Reject: sample correction token from exact residual r(v) = max(0, p(v) - q(v)) / Z
            double z = 0.0;
            std::vector<std::pair<int, float>> res;
            res.reserve(p_dist.size());
            for (const auto& kv : p_dist) {
                float d = kv.second - mtp_lookup_prob(draft_dists[b].probs, kv.first);
                if (d > 0.0f) { res.push_back({kv.first, d}); z += (double)d; }
            }
            int corr = p_dist.empty() ? x : p_dist.back().first;
            if (z > 0.0) {
                double r = (double)u01(rng_ref) * z;
                double acc = 0.0;
                corr = res.back().first;
                for (const auto& kv : res) {
                    acc += (double)kv.second;
                    if (r <= acc) { corr = kv.first; break; }
                }
            }
            out_emitted[b] = corr;
            return b;
        }
        // All K draft tokens accepted -> sample bonus token from target distribution at row K
        std::vector<std::pair<int, float>> bonus_p, empty_q;
        get_target_dist(K, -1, empty_q, bonus_p);
        int bonus = 0;
        if (!bonus_p.empty()) {
            double r = (double)u01(rng_ref);
            double acc = 0.0;
            bonus = bonus_p.back().first;
            for (const auto& kv : bonus_p) {
                acc += (double)kv.second;
                if (r <= acc) { bonus = kv.first; break; }
            }
        }
        out_emitted[K] = bonus;
        return K;
    }

    void free_mtp_vulkan() {
        if (!dev) return;
        free_pipe(p_mtp_eh_prep);
        free_pipe(p_mtp_eh_proj);
        free_pipe(p_mtp_eh_proj_b);
        free_pipe(p_mtp_moe_allgpu);
        free_pipe(p_mtp_router_gpu);
        free_buf(b_mtp_e_in);
        free_buf(b_mtp_h_verify);
        free_buf(b_mtp_h_pending);
        free_buf(b_mtp_h_in);
        free_buf(b_mtp_h_cur);
        free_buf(b_mtp_eh_in);
        free_buf(b_mtp_pool_acc_snap);
        free_buf(b_mtp_rlog);
        free_buf(b_mtp_route);
        mtp_active = false;
        mtp_allgpu_moe_ok = false;
        mtp_synced_len = 0;
        mtp_in_verify = false;
        mtp_defer_sample = false;
        mtp_exp_slot.clear();
        mtp_exp_hits.clear();
    }

    bool init_mtp_vulkan(VkBufferUsageFlags S, VkMemoryPropertyFlags DL, size_t batch_cap) {
        free_mtp_vulkan();
        if (!model.mtp.present || kv_vault.active || mtp_disabled || mtp_draft_max <= 0) return false;
        const auto& C = model.cfg;
        if (!C.has_hc || !C.is_moe) return false;
        if ((int)kv_layer_base_u32.size() <= C.num_hidden_layers) return false;
        if (C.has_sparse_indexer && mtp_full_idx < 0) return false;
        if (!p_s8_q.pipe || !p_bs8_q.pipe || !p_hc_ops_attn.pipe || !p_hc_ops_attn_b.pipe) {
            fprintf(stderr, "[OROCHI MTP WARN] S8/HC pipelines unavailable; disabling MTP.\n");
            return false;
        }
        const size_t H = (size_t)C.hidden_size;
        const size_t W = (size_t)C.hc_width();
        const size_t cap = std::max<size_t>((size_t)moe_prefill_b, batch_cap); // [v1.2-turbo + v1.2-mtp]
        const size_t idim = (size_t)std::max(1, C.indexer_key_length);
        const size_t MI = (size_t)C.moe_intermediate_size;

        b_mtp_e_in          = make_buf(cap * H * 4ULL, S, DL);
        b_mtp_h_verify      = make_buf(cap * W * 4ULL, S, DL);
        b_mtp_h_pending     = make_buf(W * 4ULL, S, DL);
        b_mtp_h_in          = make_buf(cap * W * 4ULL, S, DL);
        b_mtp_h_cur         = make_buf(W * 4ULL, S, DL);
        b_mtp_eh_in         = make_buf(cap * (size_t)C.n_hc * (2ULL * H) * 4ULL, S, DL);
        b_mtp_pool_acc_snap = make_buf(idim * 4ULL, S, DL);
        b_mtp_rlog          = make_buf((H + (size_t)std::max(256, C.num_experts) + 16ULL) * 4ULL, S, DL);
        b_mtp_route         = make_buf(std::max<size_t>(256ULL, (size_t)(C.num_experts_per_tok + 1) * 8ULL), S, DL);

        p_mtp_eh_prep   = make_pipe_mem(mtp_ops_spv, mtp_ops_spv_len, {b_mtp_e_in, b_mtp_h_in, b_misc, b_mtp_eh_in}, 28, false);
        p_mtp_eh_proj   = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_mtp_eh_in, b_hc_x}, 32, true);
        p_mtp_eh_proj_b = make_pipe_mem(gemm_s8_batch_spv, gemm_s8_batch_spv_len, {b_slab_s8, b_slab_s8, b_mtp_eh_in, b_hc_x_b}, 32, true);

        const auto& ML = model.mtp.layer;
        const bool allgpu_ok = (ML.gpu_hot_experts == C.num_experts) &&
                               (C.num_experts > 0 && C.num_experts <= 256) &&
                               (C.num_experts_per_tok > 0 && C.num_experts_per_tok <= 16) &&
                               (ML.gpu_exp_slab >= 0 && ML.gpu_exp_slab < n_s4_slabs) && // [v1.2-platform]
                               ((H & 31ULL) == 0ULL) && ((MI & 31ULL) == 0ULL) &&
                               ((model.exp_one_bytes & 15ULL) == 0ULL) &&
                               ((ML.gpu_exp_off & 15ULL) == 0ULL) &&
                               ((model.exp_off_gq & 15ULL) == 0ULL) &&
                               ((model.exp_off_uq & 15ULL) == 0ULL) &&
                               ((model.exp_off_dq & 15ULL) == 0ULL) &&
                               ((model.exp_off_gs & 3ULL) == 0ULL) &&
                               ((model.exp_off_us & 3ULL) == 0ULL) &&
                               ((model.exp_off_ds & 3ULL) == 0ULL) &&
                               (b_eh.size >= (size_t)C.num_experts_per_tok * MI * 4ULL) &&
                               (b_sub.size >= H * 4ULL) && (b_x.size >= H * 4ULL);
        if (allgpu_ok) {
            VkBuf exp_slab = b_slabs[ML.gpu_exp_slab]; // [v1.2-platform]
            p_mtp_router_gpu = make_pipe_mem(router_fp32_spv, router_fp32_spv_len, {b_misc, b_xn, b_mtp_rlog}, 16, true);
            p_mtp_moe_allgpu = make_pipe_mem(
                mtp_moe_allgpu_spv, mtp_moe_allgpu_spv_len,
                {exp_slab, exp_slab, b_xn, b_mtp_rlog, b_mtp_route, b_eh, b_sub, b_x, b_misc, b_eh},
                76, true);
            mtp_allgpu_moe_ok = (p_mtp_router_gpu.pipe != VK_NULL_HANDLE) && (p_mtp_moe_allgpu.pipe != VK_NULL_HANDLE);
        }

        mtp_exp_slot.assign(C.num_experts, -1);
        mtp_exp_hits.assign(C.num_experts, 0u);
        for (int e = 0; e < C.num_experts; ++e)
            mtp_exp_slot[e] = (e < ML.gpu_hot_experts) ? e : -(e - ML.gpu_hot_experts + 1);

        std::memset(mtp_pos_draft, 0, sizeof(mtp_pos_draft));
        std::memset(mtp_pos_acc, 0, sizeof(mtp_pos_acc));
        mtp_prof_draft_ms = mtp_prof_snap_ms = mtp_prof_verify_ms = mtp_prof_restore_ms = mtp_prof_catchup_ms = 0.0;
        mtp_prof_cyc = 0;
        mtp_active = true;
        mtp_synced_len = 0;
        mtp_in_verify = false;
        mtp_defer_sample = false;
        reset_mtp_state();
        printf("[OROCHI MTP] Native blk.40 NextN active: draft_max=%d | %d/%d hot experts | allgpu_moe=%d | S8 backbone | KV slot=%d | QSA idx=%d | scratch=%.1f MiB\n",
               mtp_draft_max, ML.gpu_hot_experts, C.num_experts, (int)mtp_allgpu_moe_ok, C.num_hidden_layers, mtp_full_idx,
               (double)(b_mtp_e_in.size + b_mtp_h_verify.size + b_mtp_h_pending.size + b_mtp_h_in.size +
                        b_mtp_h_cur.size + b_mtp_eh_in.size + b_mtp_pool_acc_snap.size +
                        b_mtp_rlog.size + b_mtp_route.size) / 1048576.0);
        fflush(stdout);
        return true;
    }

    void reset_mtp_state() {
        mtp_synced_len = 0;
        mtp_in_verify = false;
        mtp_defer_sample = false;
        if (!mtp_active || !dev || !b_mtp_h_pending.buf) return;
        begin_cmd();
        vkCmdFillBuffer(cmd, b_mtp_h_pending.buf, 0, b_mtp_h_pending.size, 0);
        if (b_mtp_pool_acc_snap.buf) vkCmdFillBuffer(cmd, b_mtp_pool_acc_snap.buf, 0, b_mtp_pool_acc_snap.size, 0);
        submit_and_wait();
    }

    void mtp_fill_embed_io(const int* tok_ids, int B) {
        const auto& C = model.cfg;
        const int H = C.hidden_size, V = C.vocab_size;
        const float esc = C.embed_scale;
        float* io = (float*)b_io.mapped;
        for (int b = 0; b < B; ++b) {
            int tid = (tok_ids[b] >= 0 && tok_ids[b] < V) ? tok_ids[b] : 0;
            const uint16_t* erow = model.embed_bf16.data() + (size_t)tid * H;
            float* dst = io + (size_t)b * H;
            for (int i = 0; i < H; ++i) dst[i] = bf16_to_f32(erow[i]) * esc;
            if (C.embed_rms_norm) {
                double ss = 0.0;
                for (int i = 0; i < H; ++i) ss += (double)dst[i] * (double)dst[i];
                float inv = 1.0f / std::sqrt((float)(ss / (double)H) + C.rms_norm_eps);
                for (int i = 0; i < H; ++i) dst[i] *= inv;
            }
        }
    }

    void mtp_apply_penalties(const std::vector<std::pair<float, int>>& top, float* exact_sc,
                             const std::vector<int>& rec_view) const {
        if (rec_view.empty()) return;
        const size_t n_rec = rec_view.size();
        if (samp_rep_pen > 1.0f || samp_pres_pen > 0.0f) {
            size_t ws = (n_rec > 192) ? (n_rec - 192) : 0;
            for (size_t i = 0; i < top.size(); ++i) {
                int tid = top[i].second;
                int cnt = 0;
                for (size_t j = ws; j < n_rec; ++j) if (rec_view[j] == tid) cnt++;
                if (cnt > 0) {
                    if (samp_rep_pen > 1.0f) {
                        if (exact_sc[i] > 0.0f) exact_sc[i] /= samp_rep_pen; else exact_sc[i] *= samp_rep_pen;
                    }
                    exact_sc[i] -= samp_pres_pen;
                }
            }
        }
        // Mirror lm_sampler.inc code/path/digit-safe degenerate loop guard exactly
        static const bool no_loop_guard = (std::getenv("OROCHI_NO_LOOP_GUARD") != nullptr &&
                                           std::atoi(std::getenv("OROCHI_NO_LOOP_GUARD")) != 0);
        if (!no_loop_guard) {
            if (n_rec >= 16) {
                bool all16 = true;
                int t_last = rec_view[n_rec - 1];
                for (size_t k = 2; k <= 16; ++k) {
                    if (rec_view[n_rec - k] != t_last) { all16 = false; break; }
                }
                if (all16) {
                    for (size_t i = 0; i < top.size(); ++i)
                        if (top[i].second == t_last) { exact_sc[i] -= 100.0f; break; }
                }
                bool ab8 = (rec_view[n_rec - 1] != rec_view[n_rec - 2]);
                if (ab8) {
                    int tb = rec_view[n_rec - 1], ta = rec_view[n_rec - 2];
                    for (size_t k = 1; k < 8; ++k) {
                        if (rec_view[n_rec - 1 - 2 * k] != tb || rec_view[n_rec - 2 - 2 * k] != ta) {
                            ab8 = false;
                            break;
                        }
                    }
                    if (ab8) {
                        for (size_t i = 0; i < top.size(); ++i)
                            if (top[i].second == ta) { exact_sc[i] -= 50.0f; break; }
                    }
                }
            }
            if (n_rec >= 16) {
                for (int P = 4; P <= 256; ++P) {
                    const int reps = (P <= 48) ? 4 : 3;
                    if ((size_t)(reps * P) > n_rec) continue;
                    bool exact_loop = true;
                    for (int k = 0; k < P && exact_loop; ++k) {
                        int t0 = rec_view[n_rec - 1 - k];
                        for (int r = 1; r < reps; ++r) {
                            if (rec_view[n_rec - 1 - k - r * P] != t0) { exact_loop = false; break; }
                        }
                    }
                    if (exact_loop) {
                        int ban_t = rec_view[n_rec - P];
                        for (size_t i = 0; i < top.size(); ++i)
                            if (top[i].second == ban_t) { exact_sc[i] -= 45.0f; break; }
                        break;
                    }
                }
            }
        }
    }

    // Exact BF16 rerank -> normalized sparse probability distribution (mirrors finish_lm_rerank_and_sample)
    void mtp_compute_dist(const float* x, std::vector<std::pair<float, int>>& top,
                          const std::vector<int>& rec_view, std::vector<std::pair<int, float>>& out_probs,
                          float* out_top1_p = nullptr) const {
        const auto& C = model.cfg;
        const int H = C.hidden_size, V = C.vocab_size;
        for (int eid : C.eos_token_ids) mtp_add_to_candidates(top, eid, V);
        const uint16_t* lmp = model.lm_bf16_ptr();
        const size_t n_top = top.size();
        float exact_sc_stk[512];
        std::vector<float> exact_sc_vec;
        float* exact_sc = exact_sc_stk;
        if (n_top > 512u) { exact_sc_vec.resize(n_top); exact_sc = exact_sc_vec.data(); }
        const bool has_512 = runtime_has_avx512f();
        for (size_t i = 0; i < n_top; ++i) {
            const uint16_t* row = lmp + (size_t)top[i].second * H;
            float sc_v;
            if (has_512) {
                sc_v = bf16_dot_avx512(row, x, H);
            } else {
                __m256 acc = _mm256_setzero_ps();
                for (int c = 0; c < H; c += 8) {
                    __m128i u16 = _mm_loadu_si128((const __m128i*)(row + c));
                    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
                    acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u32), _mm256_loadu_ps(x + c), acc);
                }
                sc_v = hsum256(acc);
            }
            if (C.logit_scale != 1.0f) sc_v *= C.logit_scale;
            if (C.final_logit_softcapping > 0.0f)
                sc_v = C.final_logit_softcapping * std::tanh(sc_v / C.final_logit_softcapping);
            exact_sc[i] = sc_v;
        }
        mtp_apply_penalties(top, exact_sc, rec_view);
        out_probs.clear();
        if (samp_temp <= 1e-4f) {
            int best_id = top[0].second;
            float bs = -1e30f;
            for (size_t i = 0; i < n_top; ++i)
                if (std::isfinite(exact_sc[i]) && exact_sc[i] > bs) { bs = exact_sc[i]; best_id = top[i].second; }
            if (out_top1_p) {
                double sp = 0.0;
                for (size_t i = 0; i < n_top; ++i)
                    if (std::isfinite(exact_sc[i])) sp += std::exp((double)exact_sc[i] - (double)bs);
                *out_top1_p = (sp > 0.0) ? (float)(1.0 / sp) : 1.0f;
            }
            out_probs.push_back({best_id, 1.0f});
            return;
        }
        thread_local std::vector<std::pair<float, int>> cand;
        cand.clear();
        if (cand.capacity() < n_top) cand.reserve(n_top);
        for (size_t i = 0; i < n_top; ++i)
            if (std::isfinite(exact_sc[i])) cand.push_back({exact_sc[i], top[i].second});
        if (cand.empty()) {
            fprintf(stderr, "[OROCHI MTP ERR] Non-finite logits across all %zu reranked candidates!\n", n_top);
            std::exit(1);
        }
        int klim = std::min<int>((int)cand.size(), std::max(1, samp_top_k));
        std::partial_sort(cand.begin(), cand.begin() + klim, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float ml = cand[0].first, invt = 1.0f / samp_temp, sp = 0.0f;
        thread_local std::vector<float> pr;
        pr.resize((size_t)klim);
        for (int i = 0; i < klim; ++i) { pr[i] = std::exp((cand[i].first - ml) * invt); sp += pr[i]; }
        for (int i = 0; i < klim; ++i) pr[i] /= sp;
        float min_p_thresh = (samp_min_p > 0.0f) ? (pr[0] * samp_min_p) : 0.0f;
        float cum = 0.0f; int cut = klim;
        for (int i = 0; i < klim; ++i) {
            if (i > 0 && pr[i] < min_p_thresh) { cut = i; break; }
            cum += pr[i];
            if (cum >= samp_top_p) { cut = i + 1; break; }
        }
        float np = 0.0f; for (int i = 0; i < cut; ++i) np += pr[i];
        float inv_np = (np > 0.0f) ? (1.0f / np) : 1.0f;
        out_probs.reserve((size_t)cut);
        for (int i = 0; i < cut; ++i) out_probs.push_back({cand[i].second, pr[i] * inv_np});
        std::sort(out_probs.begin(), out_probs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    int mtp_sample_dist(const std::vector<std::pair<int, float>>& probs) {
        if (probs.empty()) return 0;
        if (probs.size() == 1) return probs[0].first;
        float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
        float acc = 0.0f;
        for (const auto& kv : probs) { acc += kv.second; if (r <= acc) return kv.first; }
        return probs.back().first;
    }

    void mtp_unpack_topk(const uint32_t* pairs, int n_cand, std::vector<std::pair<float, int>>& out) const {
        const int V = model.cfg.vocab_size;
        out.clear();
        out.reserve((size_t)n_cand + 64u);
        for (int i = 0; i < n_cand; ++i) {
            float sc; uint32_t id = pairs[(size_t)i * 2u + 1u];
            std::memcpy(&sc, pairs + (size_t)i * 2u, 4);
            if (id < (uint32_t)V && std::isfinite(sc)) out.push_back({sc, (int)id});
        }
    }

    // Collect top-K candidate pairs from CPU stage-1 scores (used only when gpu_lm_active == false)
    void mtp_cpu_stage1_topk(const float* x, int K_cand, std::vector<std::pair<float, int>>& top) {
        const auto& C = model.cfg;
        const int H = C.hidden_size, V = C.vocab_size;
        int max_c = std::min(H, (V > 200000) ? 1024 : 640);
        int min_c = std::min(max_c, (V > 200000) ? 512 : lm_c_act);
        struct Chan { float ax; int idx; };
        std::vector<Chan> ch(H);
        double tot_e = 1e-12;
        for (int i = 0; i < H; ++i) { float v = x[i]; tot_e += (double)v * v; ch[i] = {std::fabs(v), i}; }
        std::partial_sort(ch.begin(), ch.begin() + max_c, ch.end(), [](const Chan& a, const Chan& b) { return a.ax > b.ax; });
        int C_ACT = min_c;
        double cum_e = 0.0, e_tgt = (V > 200000) ? 0.90 : 0.72;
        for (int i = 0; i < max_c; ++i) {
            cum_e += (double)ch[i].ax * ch[i].ax;
            if (i + 1 >= min_c && cum_e >= e_tgt * tot_e) { C_ACT = i + 1; break; }
            C_ACT = i + 1;
        }
        std::vector<int> act_idx(C_ACT);
        std::vector<float> act_w(C_ACT);
        for (int i = 0; i < C_ACT; ++i) { int c = ch[i].idx; act_idx[i] = c; act_w[i] = x[c] * model.lm_col_sc[c]; }
        const int TILE = 4096, n_tiles = (V + TILE - 1) / TILE;
        pool.run([&](int tid, int nt) {
            for (int tile = tid; tile < n_tiles; tile += nt) {
                int v0 = tile * TILE, vn = std::min(TILE, V - v0);
                float* out = lm_scores.data() + v0;
                std::memset(out, 0, (size_t)vn * 4);
                if (runtime_has_avx512f()) {
                    lm_stage1_tile_avx512(model.lm_col_i8.data(), (size_t)V, v0, vn, act_idx.data(), act_w.data(), C_ACT, out);
                } else {
                    for (int k = 0; k < C_ACT; ++k) {
                        const int8_t* col = model.lm_col_i8.data() + (size_t)act_idx[k] * V + v0;
                        __m256 vw = _mm256_set1_ps(act_w[k]);
                        int j = 0;
                        for (; j + 8 <= vn; j += 8) {
                            __m128i b8 = _mm_loadl_epi64((const __m128i*)(col + j));
                            __m256 f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                            _mm256_storeu_ps(out + j, _mm256_fmadd_ps(f32, vw, _mm256_loadu_ps(out + j)));
                        }
                        for (; j < vn; ++j) out[j] += (float)col[j] * act_w[k];
                    }
                }
            }
        });
        top.clear();
        top.reserve((size_t)K_cand + lm_pinned_ids.size() + 32u);
        float mv = -1e30f;
        for (int v = 0; v < V; ++v) {
            float sc = lm_scores[v];
            if (!std::isfinite(sc)) continue;
            if ((int)top.size() < K_cand) {
                top.push_back({sc, v});
                if ((int)top.size() == K_cand) { std::make_heap(top.begin(), top.end(), std::greater<>()); mv = top.front().first; }
            } else if (sc > mv) {
                std::pop_heap(top.begin(), top.end(), std::greater<>());
                top.back() = {sc, v};
                std::push_heap(top.begin(), top.end(), std::greater<>());
                mv = top.front().first;
            }
        }
        for (int vid : lm_pinned_ids) mtp_add_to_candidates(top, vid, V);
    }

    // Single-token blk.40 forward pass.
    //   first_step=true: reads b_mtp_h_pending; first_step=false: reads b_mtp_h_in (chained h_nextn from prior draft).
    //   snapshot_d0_pool=true: saves blk.40's QSA pool_acc after updating pos -> b_mtp_pool_acc_snap.
    //   skip_lm=true: advances KV/QSA only (no LM head).
    //   restore_d0_pool=true: restores blk.40's QSA pool_acc from b_mtp_pool_acc_snap before mode=0 update.
    //   copy_from_verify_1=true: fuses m_end==1 h_verify[0]->h_in and h_verify[1]->h_pending into opening cmdbuf.
    //   post_copy_h_cur=true: with skip_lm=true, fuses b_mtp_h_cur->b_mtp_h_pending after eh_prep has read old pending.
    int mtp_forward_one(int tok_id, int pos, bool first_step, bool skip_lm, bool snapshot_d0_pool,
                        const std::vector<int>* rec_view = nullptr, MtpDraftDist* out_dist = nullptr,
                        bool restore_d0_pool = false, bool copy_from_verify_1 = false, bool post_copy_h_cur = false,
                        float* out_top1_p = nullptr) {
        const auto& C = model.cfg;
        const auto& ML = model.mtp.layer;
        const int H = C.hidden_size, V = C.vocab_size;
        const int NE = C.num_experts, TK = C.num_experts_per_tok, MI = C.moe_intermediate_size;
        const int kv_slot_idx = C.num_hidden_layers;
        const uint32_t W = (uint32_t)C.hc_width();
        const uint32_t R = (uint32_t)C.hc_low_rank;
        const float inv_nhc = 1.0f / (float)C.n_hc;
        const uint32_t hc_lo_str = (uint32_t)(C.hc_low_rank + C.n_hc);
        const uint32_t act_mode = C.use_gelu ? 4u : 0u;

        struct GemvS4PC    { uint32_t q, s, xo, yo, M, K, add; float sc; };
        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct VecPC       { uint32_t mode, N; float sc; uint32_t pad; };
        struct HcPC        { uint32_t mode, B, H, n_hc, R, lo_stride, norm_off; float eps, inv_nhc; };
        struct IdxPC       { uint32_t mode, full_idx, max_pools, pos0, B, idx_dim, n_h, rot_dim, kpool, n_complete, top_pools, k_norm_off, q_norm_off; float eps, rope_theta, inv_sqrt_d; int32_t mrope_delta; }; // [v2.0-vision]
        struct MtpPrepPC   { uint32_t B, H, n_hc, enorm_off, hnorm_off, h_in_off_f32; float eps; };
        struct AttnPC {
            uint32_t ph, kv_base, pos, max_slots, nq, nkv, D, rd, flags, qn, kn, qb, kb, vb;
            float eps, theta, asc;
            uint32_t n_splits, win_len, write_slot, hot_len, recall_base, recall_len;
            int32_t mrope_delta; // [v2.0-vision]
        };

        auto emit_w = [&](const VkPipe* sl, const VkPipe& s8p, const S4Matrix& m) {
            GemvS4PC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2), 0u, 0u, (uint32_t)m.M, (uint32_t)m.K, 0u, 1.0f};
            dispatch((m.fmt == FMT_S8 && s8p.pipe) ? s8p : sl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 7u) / 8u);
        };
        auto emit_hc_mix_1 = [&](uint32_t norm_off, const S4Matrix& m_dn, const S4Matrix& m_up, uint32_t lo_str) {
            HcPC h0{0u, 1u, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch2d(p_hc_ops_attn, &h0, sizeof(h0), (uint32_t)C.n_hc, 1u);
            barrier();
            GemvS4PC gd{(uint32_t)(m_dn.off_q >> 4), (uint32_t)(m_dn.off_s >> 2), 0u, 0u, (uint32_t)m_dn.M, (uint32_t)m_dn.K, 0u, inv_nhc};
            dispatch((m_dn.fmt == FMT_S8 && p_s8_hc_dn.pipe) ? p_s8_hc_dn : p_hc_dn[m_dn.slab_id], &gd, sizeof(gd), ((uint32_t)m_dn.M + 7u) / 8u);
            barrier();
            HcPC h1{1u, 1u, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn, &h1, sizeof(h1), (R + 255u) / 256u);
            barrier();
            GemvS4PC gu{(uint32_t)(m_up.off_q >> 4), (uint32_t)(m_up.off_s >> 2), 0u, 0u, (uint32_t)m_up.M, (uint32_t)m_up.K, 0u, 1.0f};
            dispatch((m_up.fmt == FMT_S8 && p_s8_hc_up.pipe) ? p_s8_hc_up : p_hc_up[m_up.slab_id], &gu, sizeof(gu), ((uint32_t)m_up.M + 7u) / 8u);
            barrier();
            HcPC h2{2u, 1u, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn, &h2, sizeof(h2), ((uint32_t)H + 255u) / 256u);
            barrier();
        };
        auto emit_hc_combine_1 = [&](const VkPipe& hp, uint32_t lo_str) {
            HcPC h3{3u, 1u, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, 0u, C.rms_norm_eps, inv_nhc};
            dispatch(hp, &h3, sizeof(h3), ((uint32_t)H + 255u) / 256u);
            barrier();
        };

        mtp_fill_embed_io(&tok_id, 1);

        // Submission 1: eh_prep -> eh_proj -> hc_attn_mix -> QSA -> FullAttn -> hc_attn_combine -> hc_ffn_mix -> router + shexp
        // (When mtp_allgpu_moe_ok && !skip_lm: entire draft step executes in ONE single Vulkan submit!)
        begin_cmd();
        VkBufferCopy c_e{0, 0, (VkDeviceSize)H * 4ULL};
        vkCmdCopyBuffer(cmd, b_io.buf, b_mtp_e_in.buf, 1, &c_e);
        if (copy_from_verify_1) {
            VkBufferCopy ch{0, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_in.buf, 1, &ch);
            VkBufferCopy cp{(VkDeviceSize)W * 4ULL, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_pending.buf, 1, &cp);
        } else if (first_step) {
            VkBufferCopy c_h{0, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_pending.buf, b_mtp_h_in.buf, 1, &c_h);
        }
        if (restore_d0_pool && C.has_sparse_indexer && mtp_full_idx >= 0) {
            const uint32_t idim = (uint32_t)C.indexer_key_length;
            VkBufferCopy c_pr{0, (VkDeviceSize)mtp_full_idx * idim * 4ULL, (VkDeviceSize)idim * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_pool_acc_snap.buf, b_idx_pool_acc.buf, 1, &c_pr);
        }
        transfer_barrier();

        MtpPrepPC mpc{1u, (uint32_t)H, (uint32_t)C.n_hc, model.mtp.enorm_off, model.mtp.hnorm_off, 0u, C.rms_norm_eps};
        dispatch2d(p_mtp_eh_prep, &mpc, sizeof(mpc), (uint32_t)C.n_hc, 1u);
        barrier();
        const auto& eh = model.mtp.eh_proj;
        GemmBatchPC ehp{(uint32_t)(eh.off_q >> 4), (uint32_t)(eh.off_s >> 2),
                        (uint32_t)((2 * H) >> 2), (uint32_t)H, (uint32_t)eh.M, (uint32_t)eh.K, (uint32_t)C.n_hc, 1.0f};
        dispatch2d(p_mtp_eh_proj, &ehp, sizeof(ehp), ((uint32_t)eh.M + 15u) / 16u, ((uint32_t)C.n_hc + 15u) / 16u);
        barrier();

        emit_hc_mix_1(ML.hc_attn_norm_off, ML.hc_attn_down_inject, ML.hc_attn_up, hc_lo_str);

        bool qsa_active = false;
        if (C.has_sparse_indexer && ML.has_indexer && mtp_full_idx >= 0) {
            emit_w(p_idx_k, p_s8_idx_k, ML.idx_k);
            barrier();
            uint32_t fi = (uint32_t)mtp_full_idx;
            uint32_t kpool = (uint32_t)std::max(1, C.indexer_compress_ratio);
            uint32_t idim = (uint32_t)C.indexer_key_length;
            uint32_t inh = (uint32_t)C.indexer_head_count;
            uint32_t lrd_i = (uint32_t)C.layer_rot_dim(kv_slot_idx);
            float l_th_i = C.layer_rope_theta(kv_slot_idx);
            uint32_t n_comp = ((uint32_t)pos + 1u) / kpool;
            IdxPC ipc{0u, fi, (uint32_t)idx_max_pools, (uint32_t)pos, 1u,
                      idim, inh, lrd_i, kpool, n_comp, (uint32_t)idx_top_pools,
                      ML.idx_k_norm_off, ML.idx_q_norm_off, C.rms_norm_eps, l_th_i, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
            dispatch(p_idx_ops, &ipc, sizeof(ipc), 1u);
            if (snapshot_d0_pool) {
                transfer_barrier();
                VkBufferCopy c_pa{(VkDeviceSize)fi * idim * 4ULL, 0, (VkDeviceSize)idim * 4ULL};
                vkCmdCopyBuffer(cmd, b_idx_pool_acc.buf, b_mtp_pool_acc_snap.buf, 1, &c_pa);
                transfer_barrier();
            }
            if (!skip_lm && n_comp > (uint32_t)idx_top_pools) { // [v1.2-mtp] skip QSA top-K when KV/QSA-only
                emit_w(p_idx_q, p_s8_idx_q, ML.idx_q);
                barrier();
                IdxPC ipc1{1u, fi, (uint32_t)idx_max_pools, (uint32_t)pos, 0u,
                           idim, inh, lrd_i, kpool, n_comp, (uint32_t)idx_top_pools,
                           ML.idx_k_norm_off, ML.idx_q_norm_off, C.rms_norm_eps, l_th_i, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
                dispatch(p_idx_ops, &ipc1, sizeof(ipc1), inh);
                barrier();
                IdxPC ipc2 = ipc1; ipc2.mode = 2u;
                dispatch(p_idx_ops, &ipc2, sizeof(ipc2), (n_comp + 3u) / 4u);
                barrier();
                IdxPC ipc3 = ipc1; ipc3.mode = 3u; ipc3.B = 0u;
                dispatch(p_idx_ops, &ipc3, sizeof(ipc3), 1u);
                qsa_active = true;
            }
        }

        emit_w(p_sl_q, p_s8_q, ML.wq);
        emit_w(p_sl_k, p_s8_k, ML.wk);
        if (!ML.k_eq_v) emit_w(p_sl_v, p_s8_v, ML.wv);
        barrier();
        {
            uint32_t lhd  = (uint32_t)(ML.head_dim > 0 ? ML.head_dim : C.head_dim);
            uint32_t lnkv = (uint32_t)(ML.n_kv > 0 ? ML.n_kv : C.num_key_value_heads);
            uint32_t lrd  = (uint32_t)C.layer_rot_dim(kv_slot_idx);
            float l_theta = C.layer_rope_theta(kv_slot_idx);
            float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            uint32_t flags = (ML.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                           | (ML.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                           | (C.has_v_norm ? 16u : 0u) | (ML.k_eq_v ? 32u : 0u)
                           | (C.layer_rope_prop(kv_slot_idx) ? 64u : 0u)
                           | (qsa_active ? 128u : 0u);
            uint32_t max_sp = MAX_ATTN_SPLITS;
            if (const char* es = std::getenv("OROCHI_ATTN_SPLITS")) max_sp = (uint32_t)std::max(1, std::min((int)MAX_ATTN_SPLITS, std::atoi(es)));
            uint32_t eff_t = qsa_active
                ? ((uint32_t)idx_top_pools * (uint32_t)std::max(1, C.indexer_compress_ratio) + (((uint32_t)pos + 1u) & 3u))
                : ((uint32_t)pos + 1u);
            uint32_t G = (uint32_t)C.num_attention_heads / std::max(1u, lnkv);
            uint32_t g_chunks = (lhd == 128u) ? ((G + 15u) >> 4u) : ((G + 7u) >> 3u);
            uint32_t base_wg = std::max(1u, lnkv * g_chunks);
            uint32_t n_splits = 1u;
            if (eff_t >= 32u && max_sp > 1u) {
                uint32_t sp = (eff_t >= 8192u) ? 64u : ((eff_t >= 2048u) ? 32u : std::max(1u, (64u + base_wg - 1u) / base_wg));
                sp = std::min(std::min(sp, max_sp), std::max(1u, eff_t / 8u));
                while ((n_splits << 1u) <= sp) n_splits <<= 1u;
            }
            AttnPC apc{0u, kv_layer_base_u32[kv_slot_idx], (uint32_t)pos, kv_layer_max_slots[kv_slot_idx],
                       (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                       ML.q_norm_off, ML.k_norm_off, ML.q_bias_off, ML.k_bias_off, ML.v_bias_off,
                       C.rms_norm_eps, l_theta, l_asc, n_splits, 0u,
                       (uint32_t)pos, (uint32_t)pos + 1u, qsa_active ? 1u : 0u,
                       qsa_active ? (uint32_t)idx_top_pools : 0u, mrope_pos_delta}; // [v2.0-vision]
            dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads + lnkv);
            if (skip_lm) { // [v1.2-mtp] KV+QSA-only fast exit: post-ph=0 ops are dead outputs (pending_h comes from trunk)
                if (post_copy_h_cur && b_mtp_h_cur.buf) {
                    transfer_barrier();
                    VkBufferCopy cp{0, 0, (VkDeviceSize)W * 4ULL};
                    vkCmdCopyBuffer(cmd, b_mtp_h_cur.buf, b_mtp_h_pending.buf, 1, &cp);
                }
                submit_and_wait();
                return 0;
            }
            barrier();
            apc.ph = 1u;
            dispatch2d(p_attn, &apc, sizeof(apc), lnkv * g_chunks, n_splits);
            if (n_splits > 1u) {
                barrier();
                apc.ph = 2u;
                dispatch(p_attn, &apc, sizeof(apc), (uint32_t)C.num_attention_heads);
            }
            barrier();
        }
        emit_w(p_sl_o, p_s8_o, ML.wo);
        barrier();
        emit_hc_combine_1(p_hc_ops_attn, hc_lo_str);
        emit_hc_mix_1(ML.hc_ffn_norm_off, ML.hc_ffn_down_inject, ML.hc_ffn_up, hc_lo_str);

        struct RouterPC { uint32_t ro, so, H, ne; } rpc{ML.router_off, ML.sh_gate_off, (uint32_t)H, (uint32_t)NE};
        if (mtp_allgpu_moe_ok) { // [v1.2-mtp] 1-submit all-GPU blk.40 MoE + hc_head_mix + LM head (0 mid-layer CPU stalls!)
            struct MtpMoePC {
                uint32_t mode, H, MI, NE, TK, flags, act_mode, rbias_off;
                uint32_t exp_base_u4, exp_base_s32, exp_one_u4, exp_one_s32;
                uint32_t off_gq_u4, off_gs_s32, off_uq_u4, off_us_s32, off_dq_u4, off_ds_s32;
                float routed_scale;
            };
            const uint32_t mflags = (C.use_sigmoid_router ? 1u : 0u) |
                                    (C.norm_topk_prob ? 2u : 0u) |
                                    (ML.has_shared_gate ? 4u : 0u) |
                                    (ML.has_shared_expert ? 8u : 0u) |
                                    (ML.has_router_bias ? 16u : 0u) |
                                    128u /*rlog_off_H: read directly from VRAM b_mtp_rlog, zero PCIe bounce*/;
            MtpMoePC mpc{
                0u, (uint32_t)H, (uint32_t)MI, (uint32_t)NE, (uint32_t)TK, mflags, act_mode,
                ML.has_router_bias ? ML.router_bias_off : 0u,
                (uint32_t)(ML.gpu_exp_off >> 4), (uint32_t)(ML.gpu_exp_off >> 2),
                (uint32_t)(model.exp_one_bytes >> 4), (uint32_t)(model.exp_one_bytes >> 2),
                (uint32_t)(model.exp_off_gq >> 4), (uint32_t)(model.exp_off_gs >> 2),
                (uint32_t)(model.exp_off_uq >> 4), (uint32_t)(model.exp_off_us >> 2),
                (uint32_t)(model.exp_off_dq >> 4), (uint32_t)(model.exp_off_ds >> 2),
                C.routed_scaling_factor
            };
            dispatch(p_mtp_router_gpu, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
            if (ML.has_shared_expert) {
                emit_w(p_sl_g, p_s8_g, ML.wgate);
                emit_w(p_sl_u, p_s8_u, ML.wup);
            }
            barrier();
            if (ML.has_shared_expert) {
                VecPC vsw{act_mode, (uint32_t)C.shared_expert_intermediate_size, 1.0f, 0u};
                dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)C.shared_expert_intermediate_size + 255u) / 256u);
            }
            dispatch(p_mtp_moe_allgpu, &mpc, sizeof(mpc), 1u);
            if (ML.has_shared_expert) emit_w(p_sl_d, p_s8_d, ML.wdown);
            barrier();
            mpc.mode = 1u;
            dispatch2d(p_mtp_moe_allgpu, &mpc, sizeof(mpc), ((uint32_t)MI + 7u) / 8u, (uint32_t)TK);
            barrier();
            mpc.mode = 2u;
            dispatch(p_mtp_moe_allgpu, &mpc, sizeof(mpc), ((uint32_t)H + 7u) / 8u);
            barrier();

            emit_hc_combine_1(p_hc_ops_moe, hc_lo_str);
            transfer_barrier();
            VkBufferCopy c_hn{0, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_hc_x.buf, b_mtp_h_in.buf, 1, &c_hn);
            transfer_barrier();

            emit_hc_mix_1(model.mtp.hc_head_norm_off, model.mtp.hc_head_down, model.mtp.hc_head_up, R);
            transfer_barrier();
            VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4ULL};
            vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);

            const int topk_k = (samp_temp <= 1e-4f) ? 64 : std::min(256, std::max(128, samp_top_k * 2));
            if (gpu_lm_active && !lm_full_rerank) {
                GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
                dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
                struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
                uint32_t k_loc = (topk_k <= 64) ? 16u : 32u;
                barrier();
                TopKPC tk0{0u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
                dispatch(p_lm_topk, &tk0, sizeof(tk0), 128u);
                barrier();
                TopKPC tk1{1u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
                dispatch(p_lm_topk, &tk1, sizeof(tk1), 1u);
            }
            submit_and_wait();

            const float* x_fin = (const float*)b_rb.mapped;
            std::vector<std::pair<float, int>> top;
            if (gpu_lm_active && !lm_full_rerank) {
                mtp_unpack_topk((const uint32_t*)b_lm_topk_rb.mapped, topk_k, top);
            } else {
                mtp_cpu_stage1_topk(x_fin, topk_k, top);
            }
            if (top.empty()) {
                fprintf(stderr, "[OROCHI MTP ERR] Empty LM candidate set during draft step!\n");
                std::exit(1);
            }
            const std::vector<int>& rv = rec_view ? *rec_view : recent_toks;
            std::vector<std::pair<int, float>> probs;
            mtp_compute_dist(x_fin, top, rv, probs, out_top1_p);
            int tok = mtp_sample_dist(probs);
            if (out_dist) { out_dist->chosen = tok; out_dist->probs = std::move(probs); }
            return tok;
        }

        dispatch(p_router, &rpc, sizeof(rpc), ((uint32_t)NE + 4u) / 4u);
        transfer_barrier();
        VkBufferCopy c_xn{0, 0, (VkDeviceSize)H * 4ULL};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_xn);
        if (ML.has_shared_expert) {
            emit_w(p_sl_g, p_s8_g, ML.wgate);
            emit_w(p_sl_u, p_s8_u, ML.wup);
            barrier();
            VecPC vsw{act_mode, (uint32_t)C.shared_expert_intermediate_size, 1.0f, 0u};
            dispatch(p_swiglu, &vsw, sizeof(vsw), ((uint32_t)C.shared_expert_intermediate_size + 255u) / 256u);
            barrier();
            emit_w(p_sl_d, p_s8_d, ML.wdown);
        }
        submit_and_wait();

        const float* rb_moe = (const float*)b_rb.mapped;
        const float* rlog = rb_moe + H;
        float sh_scale = ML.has_shared_gate ? (1.0f / (1.0f + std::exp(-rlog[NE]))) : 1.0f;
        std::vector<std::pair<float, int>> sc_e(NE);
        std::vector<float> sig_raw;
        if (C.use_sigmoid_router) {
            sig_raw.resize(NE);
            const float* rbias = ML.has_router_bias ? (model.misc_f32.data() + ML.router_bias_off) : nullptr;
            for (int e = 0; e < NE; ++e) {
                float s = 1.0f / (1.0f + std::exp(-rlog[e]));
                sig_raw[e] = s;
                sc_e[e] = {s + (rbias ? rbias[e] : 0.0f), e};
            }
        } else {
            float mx = -1e30f;
            for (int e = 0; e < NE; ++e) if (rlog[e] > mx) mx = rlog[e];
            for (int e = 0; e < NE; ++e) sc_e[e] = {std::exp(rlog[e] - mx), e};
        }
        std::partial_sort(sc_e.begin(), sc_e.begin() + TK, sc_e.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        double top_sum = 0.0;
        for (int k = 0; k < TK; ++k) {
            int e = sc_e[k].second;
            top_sum += C.use_sigmoid_router ? (double)sig_raw[e] : (double)sc_e[k].first;
        }
        std::vector<std::pair<int, float>> gpu_hits, cpu_misses;
        gpu_hits.reserve(TK);
        for (int k = 0; k < TK; ++k) {
            int e = sc_e[k].second;
            float raw_w = C.use_sigmoid_router ? sig_raw[e] : sc_e[k].first;
            float wt = (C.norm_topk_prob ? (float)((double)raw_w / std::max(1e-12, top_sum)) : raw_w) * C.routed_scaling_factor;
            mtp_exp_hits[e]++;
            int sl = mtp_exp_slot[e];
            if (sl >= 0) gpu_hits.push_back({sl, wt});
            else         cpu_misses.push_back({-sl - 1, wt});
        }
        if (!cpu_misses.empty()) std::memcpy(cpu_x.data(), rb_moe, (size_t)H * 4ULL);

        // Submission 2: GPU hot experts + shared expert + hc_ffn_combine + save h_nextn + hc_head_mix + LM head
        begin_cmd();
        vkCmdFillBuffer(cmd, b_x.buf, 0, (VkDeviceSize)H * 4ULL, 0);
        transfer_barrier();
        if (!gpu_hits.empty()) {
            const VkPipe& peg = p_sl_eg[ML.gpu_exp_slab];
            const VkPipe& peu = p_sl_eu[ML.gpu_exp_slab];
            const VkPipe& ped = p_sl_ed[ML.gpu_exp_slab];
            for (size_t k = 0; k < gpu_hits.size(); ++k) {
                uint64_t eb = ML.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                GemvS4PC pg{(uint32_t)((eb + model.exp_off_gq) >> 4), (uint32_t)((eb + model.exp_off_gs) >> 2), 0u, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                GemvS4PC pu{(uint32_t)((eb + model.exp_off_uq) >> 4), (uint32_t)((eb + model.exp_off_us) >> 2), 0u, (uint32_t)(k * MI), (uint32_t)MI, (uint32_t)H, 0u, 1.0f};
                dispatch(peg, &pg, sizeof(pg), ((uint32_t)MI + 7u) / 8u);
                dispatch(peu, &pu, sizeof(pu), ((uint32_t)MI + 7u) / 8u);
            }
            barrier();
            VecPC ves{act_mode, (uint32_t)(gpu_hits.size() * MI), 1.0f, 0u};
            dispatch(p_eswiglu, &ves, sizeof(ves), ((uint32_t)(gpu_hits.size() * MI) + 255u) / 256u);
            barrier();
            for (size_t k = 0; k < gpu_hits.size(); ++k) {
                uint64_t eb = ML.gpu_exp_off + (uint64_t)gpu_hits[k].first * model.exp_one_bytes;
                GemvS4PC pd{(uint32_t)((eb + model.exp_off_dq) >> 4), (uint32_t)((eb + model.exp_off_ds) >> 2), (uint32_t)((k * MI) >> 2), (uint32_t)(k * H), (uint32_t)H, (uint32_t)MI, 0u, gpu_hits[k].second};
                dispatch(ped, &pd, sizeof(pd), ((uint32_t)H + 7u) / 8u);
            }
            barrier();
            VecPC ver{3u, (uint32_t)H, 1.0f, (uint32_t)gpu_hits.size()};
            dispatch(p_ered, &ver, sizeof(ver), ((uint32_t)H + 255u) / 256u);
            barrier();
        }
        if (ML.has_shared_expert) {
            VecPC vsh{1u, (uint32_t)H, sh_scale, 0u};
            dispatch(p_add_sub, &vsh, sizeof(vsh), ((uint32_t)H + 255u) / 256u);
            barrier();
        }
        if (!cpu_misses.empty()) {
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
            run_cpu_moe_experts(ML, cpu_x.data(), cpu_misses, cpu_sub.data());
            ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
            begin_cmd();
            std::memcpy(b_io.mapped, cpu_sub.data(), (size_t)H * 4ULL);
            VecPC va{1u, (uint32_t)H, 1.0f, 0u};
            dispatch(p_add_io, &va, sizeof(va), ((uint32_t)H + 255u) / 256u);
            barrier();
        }

        emit_hc_combine_1(p_hc_ops_moe, hc_lo_str);
        // Save t_h_nextn (BEFORE hc_head_mix!) directly into b_mtp_h_in for next chained draft step
        transfer_barrier();
        VkBufferCopy c_hn{0, 0, (VkDeviceSize)W * 4ULL};
        vkCmdCopyBuffer(cmd, b_hc_x.buf, b_mtp_h_in.buf, 1, &c_hn);
        transfer_barrier();

        if (skip_lm) {
            submit_and_wait();
            return 0;
        }

        // hc_head_mix -> b_xn (matches llama.cpp graph_mtp line 661)
        emit_hc_mix_1(model.mtp.hc_head_norm_off, model.mtp.hc_head_down, model.mtp.hc_head_up, R);
        transfer_barrier();
        VkBufferCopy c_out{0, 0, (VkDeviceSize)H * 4ULL};
        vkCmdCopyBuffer(cmd, b_xn.buf, b_rb.buf, 1, &c_out);

        const int topk_k = (samp_temp <= 1e-4f) ? 64 : std::min(256, std::max(128, samp_top_k * 2));
        if (gpu_lm_active && !lm_full_rerank) {
            GemvS4PC lpc{(uint32_t)(lm_s4_mat.off_q >> 4), (uint32_t)(lm_s4_mat.off_s >> 2), 0u, 0u, (uint32_t)V, (uint32_t)H, 0u, 1.0f};
            dispatch(p_lm_s4, &lpc, sizeof(lpc), ((uint32_t)V + 7u) / 8u);
            struct TopKPC { uint32_t phase, V, K, K_loc, logits_off, tmp_off, out_off; };
            uint32_t k_loc = (topk_k <= 64) ? 16u : 32u;
            barrier();
            TopKPC tk0{0u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
            dispatch(p_lm_topk, &tk0, sizeof(tk0), 128u);
            barrier();
            TopKPC tk1{1u, (uint32_t)V, (uint32_t)topk_k, k_loc, 0u, 0u, 0u};
            dispatch(p_lm_topk, &tk1, sizeof(tk1), 1u);
        }
        submit_and_wait();

        const float* x_fin = (const float*)b_rb.mapped;
        std::vector<std::pair<float, int>> top;
        if (gpu_lm_active && !lm_full_rerank) {
            mtp_unpack_topk((const uint32_t*)b_lm_topk_rb.mapped, topk_k, top);
        } else {
            mtp_cpu_stage1_topk(x_fin, topk_k, top);
        }
        if (top.empty()) {
            fprintf(stderr, "[OROCHI MTP ERR] Empty LM candidate set during draft step!\n");
            std::exit(1);
        }
        const std::vector<int>& rv = rec_view ? *rec_view : recent_toks;
        std::vector<std::pair<int, float>> probs;
        mtp_compute_dist(x_fin, top, rv, probs, out_top1_p);
        int tok = mtp_sample_dist(probs);
        if (out_dist) { out_dist->chosen = tok; out_dist->probs = std::move(probs); }
        return tok;
    }

    // Batched blk.40 catch-up / prefill (skip_lm=true always; advances KV & QSA slot mtp_full_idx).
    //   h_from_verify=false (prefill): h[0]=b_mtp_h_pending, h[1..B-1]=b_mtp_h_verify[0..B-2]; updates b_mtp_h_pending <- b_mtp_h_verify[B-1].
    //   h_from_verify=true  (verify catch-up for m_end accepted drafts): h[0..B-1]=b_mtp_h_verify[0..B-1]; updates b_mtp_h_pending <- b_mtp_h_verify[B].
    //   restore_d0_pool=true: fuses b_mtp_pool_acc_snap -> b_idx_pool_acc before QSA mode=0 update (saves 1 submit/cyc).
    void mtp_forward_batch(const int* tok_ids, int B, int pos0, bool h_from_verify, bool restore_d0_pool = false) {
        if (!mtp_active || B <= 0) return;
        const auto& C = model.cfg;
        const auto& ML = model.mtp.layer;
        const int H = C.hidden_size;
        const int kv_slot_idx = C.num_hidden_layers;
        const uint32_t W = (uint32_t)C.hc_width();
        const uint32_t R = (uint32_t)C.hc_low_rank;
        const float inv_nhc = 1.0f / (float)C.n_hc;
        const uint32_t hc_lo_str = (uint32_t)(C.hc_low_rank + C.n_hc);
        const uint32_t q_dim = (uint32_t)C.max_q_dim();
        const uint32_t q_proj_out = C.has_q_gate ? (q_dim * 2u) : q_dim;
        const uint32_t kv_dim = (uint32_t)C.max_kv_dim();
        const uint32_t lin_vdim = (uint32_t)std::max(1, C.lin_nv * C.lin_vd);
        const uint32_t aout_dim = std::max(q_dim, lin_vdim);

        if (B == 1) {
            if (h_from_verify) {
                mtp_forward_one(tok_ids[0], pos0, /*first_step=*/false, /*skip_lm=*/true, /*snapshot_d0_pool=*/false,
                                nullptr, nullptr, restore_d0_pool, /*copy_from_verify_1=*/true, /*post_copy_h_cur=*/false);
            } else {
                begin_cmd();
                VkBufferCopy ch{0, 0, (VkDeviceSize)W * 4ULL};
                vkCmdCopyBuffer(cmd, b_mtp_h_pending.buf, b_mtp_h_in.buf, 1, &ch);
                transfer_barrier(); // [v1.2-mtp] prevent WAR hazard before overwriting b_mtp_h_pending
                VkBufferCopy cp{0, 0, (VkDeviceSize)W * 4ULL};
                vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_pending.buf, 1, &cp);
                submit_and_wait();
                mtp_forward_one(tok_ids[0], pos0, /*first_step=*/false, /*skip_lm=*/true, /*snapshot_d0_pool=*/false,
                                nullptr, nullptr, restore_d0_pool, false, false);
            }
            mtp_synced_len = pos0 + 1;
            return;
        }

        struct GemmBatchPC { uint32_t q, s, x_str_v4, y_str_f32, M, K, B; float sc; };
        struct HcPC        { uint32_t mode, B, H, n_hc, R, lo_stride, norm_off; float eps, inv_nhc; };
        struct IdxPC       { uint32_t mode, full_idx, max_pools, pos0, B, idx_dim, n_h, rot_dim, kpool, n_complete, top_pools, k_norm_off, q_norm_off; float eps, rope_theta, inv_sqrt_d; int32_t mrope_delta; }; // [v2.0-vision]
        struct MtpPrepPC   { uint32_t B, H, n_hc, enorm_off, hnorm_off, h_in_off_f32; float eps; };
        struct AttnPrefillPC {
            uint32_t ph, kv_base, pos0, B, max_slots, nq, nkv, D, rd, flags;
            uint32_t qn, kn, qb, kb, vb, q_ts, kv_ts, ao_ts;
            float eps, theta, asc;
            uint32_t win_len, slot0, qsa_sel_stride;
            uint32_t mrope_sec;   // [v2.0-vision]
            int32_t  mrope_delta; // [v2.0-vision]
        };

        auto emit_bs8 = [&](const VkPipe* bl, const VkPipe& s8p, const S4Matrix& m, uint32_t x_str_f32, uint32_t y_str_f32) {
            GemmBatchPC pc{(uint32_t)(m.off_q >> 4), (uint32_t)(m.off_s >> 2),
                           x_str_f32 >> 2u, y_str_f32, (uint32_t)m.M, (uint32_t)m.K, (uint32_t)B, 1.0f};
            dispatch2d((m.fmt == FMT_S8 && s8p.pipe) ? s8p : bl[m.slab_id], &pc, sizeof(pc), ((uint32_t)m.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
        };
        auto emit_hc_mix_b = [&](uint32_t norm_off, const S4Matrix& m_dn, const S4Matrix& m_up, uint32_t lo_str) {
            HcPC h0{0u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch2d(p_hc_ops_attn_b, &h0, sizeof(h0), (uint32_t)C.n_hc, (uint32_t)B);
            barrier();
            GemmBatchPC gd{(uint32_t)(m_dn.off_q >> 4), (uint32_t)(m_dn.off_s >> 2),
                           W >> 2u, lo_str, (uint32_t)m_dn.M, (uint32_t)m_dn.K, (uint32_t)B, inv_nhc};
            dispatch2d((m_dn.fmt == FMT_S8 && p_bs8_hc_dn.pipe) ? p_bs8_hc_dn : p_hc_dn_b[m_dn.slab_id], &gd, sizeof(gd), ((uint32_t)m_dn.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier();
            HcPC h1{1u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn_b, &h1, sizeof(h1), ((uint32_t)(B * R) + 255u) / 256u);
            barrier();
            GemmBatchPC gu{(uint32_t)(m_up.off_q >> 4), (uint32_t)(m_up.off_s >> 2),
                           lo_str >> 2u, W, (uint32_t)m_up.M, (uint32_t)m_up.K, (uint32_t)B, 1.0f};
            dispatch2d((m_up.fmt == FMT_S8 && p_bs8_hc_up.pipe) ? p_bs8_hc_up : p_hc_up_b[m_up.slab_id], &gu, sizeof(gu), ((uint32_t)m_up.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier();
            HcPC h2{2u, (uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, R, lo_str, norm_off, C.rms_norm_eps, inv_nhc};
            dispatch(p_hc_ops_attn_b, &h2, sizeof(h2), ((uint32_t)(B * H) + 255u) / 256u);
            barrier();
        };

        mtp_fill_embed_io(tok_ids, B);

        begin_cmd();
        VkBufferCopy c_eb{0, 0, (VkDeviceSize)B * H * 4ULL};
        vkCmdCopyBuffer(cmd, b_io.buf, b_mtp_e_in.buf, 1, &c_eb);
        if (h_from_verify) {
            VkBufferCopy ch{0, 0, (VkDeviceSize)B * W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_in.buf, 1, &ch);
            VkBufferCopy cp{(VkDeviceSize)B * W * 4ULL, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_pending.buf, 1, &cp);
        } else {
            VkBufferCopy ch0{0, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_pending.buf, b_mtp_h_in.buf, 1, &ch0);
            VkBufferCopy chr{0, (VkDeviceSize)W * 4ULL, (VkDeviceSize)(B - 1) * W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_in.buf, 1, &chr);
            transfer_barrier(); // [v1.2-mtp] prevent WAR hazard before overwriting b_mtp_h_pending
            VkBufferCopy cp{(VkDeviceSize)(B - 1) * W * 4ULL, 0, (VkDeviceSize)W * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_pending.buf, 1, &cp);
        }
        if (restore_d0_pool && C.has_sparse_indexer && mtp_full_idx >= 0) {
            const uint32_t idim = (uint32_t)C.indexer_key_length;
            VkBufferCopy c_pr{0, (VkDeviceSize)mtp_full_idx * idim * 4ULL, (VkDeviceSize)idim * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_pool_acc_snap.buf, b_idx_pool_acc.buf, 1, &c_pr);
        }
        transfer_barrier();

        MtpPrepPC mpc{(uint32_t)B, (uint32_t)H, (uint32_t)C.n_hc, model.mtp.enorm_off, model.mtp.hnorm_off, 0u, C.rms_norm_eps};
        dispatch2d(p_mtp_eh_prep, &mpc, sizeof(mpc), (uint32_t)C.n_hc, (uint32_t)B);
        barrier();
        const auto& eh = model.mtp.eh_proj;
        uint32_t eh_rows = (uint32_t)(B * C.n_hc);
        GemmBatchPC ehp{(uint32_t)(eh.off_q >> 4), (uint32_t)(eh.off_s >> 2),
                        (uint32_t)((2 * H) >> 2), (uint32_t)H, (uint32_t)eh.M, (uint32_t)eh.K, eh_rows, 1.0f};
        dispatch2d(p_mtp_eh_proj_b, &ehp, sizeof(ehp), ((uint32_t)eh.M + 15u) / 16u, (eh_rows + 15u) / 16u);
        barrier();

        emit_hc_mix_b(ML.hc_attn_norm_off, ML.hc_attn_down_inject, ML.hc_attn_up, hc_lo_str);

        // [v1.2-mtp] Populate QSA pool keys (mode=0) & KV cache (ph=0) only; skip dead idx_q/attn(ph=1)/wo/MoE
        if (C.has_sparse_indexer && ML.has_indexer && mtp_full_idx >= 0) {
            uint32_t fi = (uint32_t)mtp_full_idx;
            uint32_t idim = (uint32_t)C.indexer_key_length;
            uint32_t inh  = (uint32_t)C.indexer_head_count;
            uint32_t kpool = (uint32_t)std::max(1, C.indexer_compress_ratio);
            GemmBatchPC pk{(uint32_t)(ML.idx_k.off_q >> 4), (uint32_t)(ML.idx_k.off_s >> 2),
                           (uint32_t)(H >> 2), idim, (uint32_t)ML.idx_k.M, (uint32_t)ML.idx_k.K, (uint32_t)B, 1.0f};
            dispatch2d((ML.idx_k.fmt == FMT_S8 && p_bs8_idx_k.pipe) ? p_bs8_idx_k : p_idx_k_b[ML.idx_k.slab_id],
                       &pk, sizeof(pk), ((uint32_t)ML.idx_k.M + 15u) / 16u, ((uint32_t)B + 15u) / 16u);
            barrier();
            uint32_t n_comp = ((uint32_t)(pos0 + B)) / kpool;
            uint32_t lrd_i = (uint32_t)C.layer_rot_dim(kv_slot_idx);
            float l_th_i = C.layer_rope_theta(kv_slot_idx);
            IdxPC ipc{0u, fi, (uint32_t)idx_max_pools, (uint32_t)pos0, (uint32_t)B,
                      idim, inh, lrd_i, kpool, n_comp, (uint32_t)idx_top_pools,
                      ML.idx_k_norm_off, ML.idx_q_norm_off, C.rms_norm_eps, l_th_i, 1.0f / std::sqrt((float)idim), mrope_pos_delta}; // [v2.0-vision]
            dispatch(p_idx_ops_b, &ipc, sizeof(ipc), 1u);
        }

        emit_bs8(p_bl_q, p_bs8_q, ML.wq, (uint32_t)H, q_proj_out);
        emit_bs8(p_bl_k, p_bs8_k, ML.wk, (uint32_t)H, kv_dim);
        if (!ML.k_eq_v) emit_bs8(p_bl_v, p_bs8_v, ML.wv, (uint32_t)H, kv_dim);
        barrier();
        {
            uint32_t lhd  = (uint32_t)(ML.head_dim > 0 ? ML.head_dim : C.head_dim);
            uint32_t lnkv = (uint32_t)(ML.n_kv > 0 ? ML.n_kv : C.num_key_value_heads);
            uint32_t lrd  = (uint32_t)C.layer_rot_dim(kv_slot_idx);
            float l_theta = C.layer_rope_theta(kv_slot_idx);
            float l_asc   = (C.attn_scale_override > 0.0f) ? C.attn_scale_override : (1.0f / std::sqrt((float)lhd));
            uint32_t flags = (ML.has_qk_norm ? 1u : 0u) | (C.one_plus_w_norm ? 2u : 0u)
                           | (ML.has_qkv_bias ? 4u : 0u) | (C.has_q_gate ? 8u : 0u)
                           | (C.has_v_norm ? 16u : 0u) | (ML.k_eq_v ? 32u : 0u)
                           | (C.layer_rope_prop(kv_slot_idx) ? 64u : 0u);
            uint32_t m_sec_pack = (uint32_t)(C.mrope_sections[0] & 0xFF)
                                | ((uint32_t)(C.mrope_sections[1] & 0xFF) << 8u)
                                | ((uint32_t)(C.mrope_sections[2] & 0xFF) << 16u);
            AttnPrefillPC pfpc{0u, kv_layer_base_u32[kv_slot_idx], (uint32_t)pos0, (uint32_t)B, kv_layer_max_slots[kv_slot_idx],
                               (uint32_t)C.num_attention_heads, lnkv, lhd, lrd, flags,
                               ML.q_norm_off, ML.k_norm_off, ML.q_bias_off, ML.k_bias_off, ML.v_bias_off,
                               q_proj_out, kv_dim, aout_dim,
                               C.rms_norm_eps, l_theta, l_asc, 0u, (uint32_t)pos0, 0u, m_sec_pack, mrope_pos_delta}; // [v2.0-vision]
            dispatch2d(p_attn_prefill, &pfpc, sizeof(pfpc), (uint32_t)C.num_attention_heads + lnkv, (uint32_t)B);
        }
        submit_and_wait();
        mtp_synced_len = pos0 + B;
    }

    // Advance MTP by 1 token right after standalone step() saved trunk h_pos into b_mtp_h_cur.
    void mtp_catchup_from_step(int tok_id, int pos) {
        if (!mtp_active || mtp_in_verify) return;
        mtp_forward_one(tok_id, pos, /*first_step=*/true, /*skip_lm=*/true, /*snapshot_d0_pool=*/false,
                        nullptr, nullptr, false, false, /*post_copy_h_cur=*/true);
        mtp_synced_len = pos + 1;
    }

    // Full Lossless Native blk.40 NextN/MTP Speculative Cycle (BOTH greedy temp==0 & sampled temp>0!).
    void step_mtp_speculative(int cur_tok, int pos_cur, int max_rem, std::vector<int>& out_emitted) {
        out_emitted.clear();
        const auto& C = model.cfg;
        if (!mtp_active || mtp_draft_max <= 0 || max_rem <= 1 || pos_cur >= max_ctx - 2 || mtp_synced_len != pos_cur) {
            out_emitted.push_back(step(cur_tok, pos_cur, false));
            return;
        }
        const int max_k = std::min(std::min(mtp_draft_max, MAX_MTP_DRAFT),
                                   std::min(max_rem - 1, (max_ctx - 2) - pos_cur));
        if (max_k <= 0) {
            out_emitted.push_back(step(cur_tok, pos_cur, false));
            return;
        }

        static const bool prof_mtp = (std::getenv("OROCHI_PROF_MTP") && std::atoi(std::getenv("OROCHI_PROF_MTP")) != 0);
        static const float mtp_pmin = []() {
            const char* e = std::getenv("OROCHI_MTP_PMIN");
            if (!e) return 0.35f; // [v1.2] optimal lossless default for greedy & sampled (set 0 to disable)
            float v = (float)std::atof(e);
            return (std::isfinite(v) && v > 0.0f) ? std::min(v, 1.0f) : 0.0f;
        }();
        auto tp_now = []() { return std::chrono::steady_clock::now(); };
        auto ms_diff = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t_d0 = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};

        const bool is_sampled = (samp_temp > 1e-4f);
        int draft[MAX_MTP_DRAFT + 1];
        draft[0] = cur_tok;
        std::vector<MtpDraftDist> draft_dists;
        if (is_sampled) draft_dists.reserve((size_t)max_k);
        std::vector<int> draft_rec = recent_toks;
        int B = 1;
        for (int d = 0; d < max_k; ++d) {
            MtpDraftDist dd;
            float top1_p = 1.0f;
            int dt = mtp_forward_one(draft[d], pos_cur + d, /*first_step=*/(d == 0),
                                     /*skip_lm=*/false, /*snapshot_d0_pool=*/(d == 0),
                                     &draft_rec, is_sampled ? &dd : nullptr,
                                     false, false, false, (!is_sampled && mtp_pmin > 0.0f) ? &top1_p : nullptr);
            // Lossless horizon stopping time adapted strictly to draft distribution q_d (never target p)
            const float draft_conf = is_sampled ? mtp_lookup_prob(dd.probs, dt) : top1_p;
            if (mtp_pmin > 0.0f && draft_conf < mtp_pmin && d > 0) break;
            draft[B++] = dt;
            if (is_sampled) draft_dists.push_back(std::move(dd));
            draft_rec.push_back(dt);
            bool eos = false;
            for (int e : C.eos_token_ids) if (dt == e) { eos = true; break; }
            if (eos || (mtp_pmin > 0.0f && draft_conf < mtp_pmin)) break;
        }
        const auto t_s0 = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};

        // Verify [cur_tok, d_0, ..., d_{K-1}] in ONE trunk batched forward pass!
        if (C.has_deltanet) snapshot_state();
        const auto t_v0 = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};
        std::vector<int> base_recent = recent_toks;
        int exact_next[MAX_MTP_DRAFT + 1]{};
        int m_end = B - 1;
        ngram_spec_saving = true;
        mtp_in_verify = true;
        mtp_defer_sample = is_sampled;
        prefill_moe_batch(draft, B, pos_cur, /*skip_lm=*/false, exact_next, &m_end);
        mtp_defer_sample = false;
        mtp_in_verify = false;
        ngram_spec_saving = false;
        if (cancel_requested.load(std::memory_order_relaxed)) { out_emitted.clear(); return; }

        if (is_sampled) {
            const int H = C.hidden_size, V = C.vocab_size;
            const int K = B - 1;
            const float* rb = (const float*)b_rb.mapped;
            const int topk_k = std::min(256, std::max(128, samp_top_k * 2));
            const bool use_gpu_blm = gpu_lm_active && p_lm_s4_b.pipe && p_lm_topk_b.pipe && B <= MAX_NGRAM_B && !lm_full_rerank;
            const uint32_t* topk_rb = use_gpu_blm ? (const uint32_t*)b_lm_topk_rb.mapped : nullptr;
            std::vector<int> rec_row = base_recent;
            int prev_row = -1;
            m_end = mtp_rejection_verify_core(
                K, draft + 1, draft_dists,
                [&](int row_b, int draft_x, const std::vector<std::pair<int, float>>& q_dist,
                    std::vector<std::pair<int, float>>& out_p) {
                    while (prev_row + 1 < row_b) { prev_row++; rec_row.push_back(draft[prev_row + 1]); }
                    prev_row = row_b;
                    const float* xr = rb + (size_t)row_b * H;
                    std::vector<std::pair<float, int>> top;
                    if (topk_rb) mtp_unpack_topk(topk_rb + (size_t)row_b * 512u, topk_k, top);
                    else         mtp_cpu_stage1_topk(xr, topk_k, top);
                    // Ensure union(top_p, support(q_dist), draft_x) is reranked in exact BF16
                    if (draft_x >= 0) mtp_add_to_candidates(top, draft_x, V);
                    for (const auto& qkv : q_dist) mtp_add_to_candidates(top, qkv.first, V);
                    mtp_compute_dist(xr, top, rec_row, out_p);
                },
                rng, exact_next);
            std::vector<int> rec_fin = base_recent;
            for (int i = 0; i <= m_end; ++i) rec_fin.push_back(exact_next[i]);
            recent_toks = std::move(rec_fin);
        }

        for (int i = 0; i <= m_end; ++i) out_emitted.push_back(exact_next[i]);
        const auto t_r0 = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};

        // Rollback trunk DeltaNet/PLE/QSA on partial reject
        if (m_end < B - 1) {
            if (C.has_deltanet) {
                std::vector<int> keep_recent = recent_toks;
                restore_state();
                recent_toks = std::move(keep_recent);
                replay_deltanet_fast(m_end + 1, pos_cur);
                for (int b = 0; b <= m_end; ++b) kv_tok_ids.push_back(draft[b]);
            } else if (kv_tok_ids.size() > (size_t)(pos_cur + m_end + 1)) {
                kv_tok_ids.resize((size_t)(pos_cur + m_end + 1));
            }
        }
        const auto t_c0 = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};

        // Restore blk.40 QSA pool_acc strictly to exact pos_cur (fused into catch-up or pending copy — saves 1 submit/cyc!)
        const bool need_pool_restore = (C.has_sparse_indexer && mtp_full_idx >= 0);
        if (m_end > 0) {
            mtp_forward_batch(draft + 1, m_end, pos_cur + 1, /*h_from_verify=*/true, need_pool_restore);
        } else {
            begin_cmd();
            if (need_pool_restore) {
                const uint32_t idim = (uint32_t)C.indexer_key_length;
                VkBufferCopy c_pa{0, (VkDeviceSize)mtp_full_idx * idim * 4ULL, (VkDeviceSize)idim * 4ULL};
                vkCmdCopyBuffer(cmd, b_mtp_pool_acc_snap.buf, b_idx_pool_acc.buf, 1, &c_pa);
            }
            VkBufferCopy cp{0, 0, (VkDeviceSize)C.hc_width() * 4ULL};
            vkCmdCopyBuffer(cmd, b_mtp_h_verify.buf, b_mtp_h_pending.buf, 1, &cp);
            submit_and_wait();
            mtp_synced_len = pos_cur + 1;
        }
        const auto t_end = prof_mtp ? tp_now() : std::chrono::steady_clock::time_point{};

        const int K_draft = B - 1;
        for (int d = 0; d < K_draft && d < 7; ++d) {
            mtp_pos_draft[d]++;
            if (d < m_end) mtp_pos_acc[d]++;
        }
        mtp_cycles++;
        mtp_draft_tot += (uint64_t)K_draft;
        mtp_acc_tot   += (uint64_t)m_end;
        if (prof_mtp) {
            mtp_prof_draft_ms   += ms_diff(t_d0, t_s0);
            mtp_prof_snap_ms    += ms_diff(t_s0, t_v0);
            mtp_prof_verify_ms  += ms_diff(t_v0, t_r0);
            mtp_prof_restore_ms += ms_diff(t_r0, t_c0);
            mtp_prof_catchup_ms += ms_diff(t_c0, t_end);
            mtp_prof_cyc++;
            if (mtp_prof_cyc % 16 == 0) {
                double n = (double)mtp_prof_cyc;
                double tot = mtp_prof_draft_ms + mtp_prof_snap_ms + mtp_prof_verify_ms + mtp_prof_restore_ms + mtp_prof_catchup_ms;
                fprintf(stderr, "\n[MTP PROF /%llu cyc] draft=%.2fms | snap=%.2fms | verify=%.2fms | restore=%.2fms | catchup=%.2fms | tot=%.2fms |",
                        (unsigned long long)mtp_prof_cyc, mtp_prof_draft_ms / n, mtp_prof_snap_ms / n,
                        mtp_prof_verify_ms / n, mtp_prof_restore_ms / n, mtp_prof_catchup_ms / n, tot / n);
                for (int d = 0; d < mtp_draft_max && d < 7; ++d)
                    if (mtp_pos_draft[d])
                        fprintf(stderr, " d%d=%.0f%%", d, 100.0 * (double)mtp_pos_acc[d] / (double)mtp_pos_draft[d]);
                fprintf(stderr, "\n");
            }
        }
    }
