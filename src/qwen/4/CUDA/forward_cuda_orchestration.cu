// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_orchestration.cu - out-of-line dei Impl methods: allocation, upload, layer graph,
// state snapshot. Compiled by nvcc (CUDA) or g++ (-DQ4_CUDA_EMU).
#include "forward_cuda.h"
#include "cuda_rt.h"
#include "dequant.h"
#include "ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
#include "forward_cuda_impl.h"
namespace q4 {
const float* GpuForward::Impl::mtp_run(int token, bool want_logits) {
        const LayerDev& L = ld[mtp_il];
        if (mtp_pos >= max_ctx) throw std::runtime_error("mtp context full");
        if (token < 0 || token >= h.n_vocab) throw std::runtime_error("mtp token fuori vocabolario");
        const int save_pos = pos, save_scap = scap;
        const bool save_graph = graph_on;
        pos = mtp_pos;               // full_attn/k_attn_prep leggono "pos": qui e' la posizione nella cache di draft
        scap = mtp_pos + 1;
        graph_on = false;            // niente d_pos/graph per il draft (lanci diretti sullo stream di default)
        try {
            dequant_tensor_row(*m.tok_embd, token, h_emb.data());
            h2d(d_emb, h_emb.data(), (size_t)E * sizeof(float));
            // OTTIMIZZAZIONE MTP: kernel fusionato rmsnorm+concat (3 kernel -> 1 kernel)
            // Riduce la latenza per il draft MTP fusionando 2 rmsnorm + 1 concat in un solo lancio
            const int smem_size = 2 * kSmBlock * sizeof(float);  // shared memory per le riduzioni
            Q4_LAUNCH(gk::k_mtp_norm_cat, 3, kSmBlock, smem_size, d_emb, L.enorm, d_tres, L.hnorm, d_men, d_mhn, d_meh, E, HC, h.hc, h.rms_eps);
            // Matvec per ogni stream HC (sequenziale, ma il kernel fusionato riduce già la latenza)
            for (int s = 0; s < h.hc; ++s) mv(L.eh_proj, d_meh + (size_t)s * 2 * E, d_res + (size_t)s * E, E);   // res[s] = eh_proj @ [e ; h_s]

            hc_mix(L.hc_attn_norm, &L.hc_attn_di, nullptr, L.hc_attn_up, d_cur, d_inj);
            full_attn(mtp_il);
            hc_combine();
            hc_mix(L.hc_ffn_norm, &L.hc_ffn_di, nullptr, L.hc_ffn_up, d_cur, d_inj);
            moe(mtp_il);
            hc_combine();
            // warm-up (want_logits=false): serve solo la K/V del blocco (scritta in full_attn); testa LM e d2h dei logits si saltano
            if (want_logits) {
                hc_mix(L.hh_norm, nullptr, &L.hh_down, L.hh_up, d_cur, nullptr);
                mv(out_w, d_cur, d_mlogits, h.n_vocab);
                d2h(h_mlogits.data(), d_mlogits, (size_t)h.n_vocab * sizeof(float));
            }
        } catch (...) {
            pos = save_pos; scap = save_scap; graph_on = save_graph;
            throw;
        }
        pos = save_pos; scap = save_scap; graph_on = save_graph;
        ++mtp_pos;
        return want_logits ? h_mlogits.data() : nullptr;
    }
float* GpuForward::Impl::dalloc_f(size_t n) {
        void* p = dmalloc(n * sizeof(float));
        dzero(p, n * sizeof(float));
        dev_allocs.push_back(p);
        return (float*)p;
    }
float* GpuForward::Impl::hostalloc_f(size_t n) {
        void* dptr = nullptr;
        void* hp = hostalloc_mapped(n * sizeof(float), &dptr);
        host_allocs.push_back(hp);
        memset(hp, 0, n * sizeof(float));
        return (float*)dptr;
    }
Dev GpuForward::Impl::up(const TensorInfo* t) {
        Dev d;
        // bulk-upload --mmap: la tensor data e' gia' in VRAM (repointed by the single cudaMemcpyAsync).
        // Wrap it directly: no new alloc, no H2D copy.
        if (bulk_vram && dev_ptr(t->data)) {
            d.p = (uint8_t*)t->data;
        } else if (dense_on_ram) {
            // Q4_DENSE_ON_RAM: lae lae pesi densi in host pinned RAM (zero-copy via PCIe, UVA alias).
            // Free VRAM at the cost of PCIe traffic per access.
            void* dptr = nullptr;
            void* hp = hostalloc_mapped(t->nbytes, &dptr);
            host_allocs.push_back(hp);
            memcpy(hp, t->data, t->nbytes);
            dense_bytes += t->nbytes;
            d.p = (uint8_t*)dptr;
        } else {
            void* p = dmalloc(t->nbytes);
            dev_allocs.push_back(p);
            h2d(p, t->data, t->nbytes);
            dense_bytes += t->nbytes;
            d.p = (uint8_t*)p;
        }
        d.type = (int)t->type;
        d.K = (int)t->ne[0];
        d.rows = t->nelems() / t->ne[0];
        d.rb = dtype_row_bytes(t->type, t->ne[0]);
        return d;
    }
float* GpuForward::Impl::upvec(const TensorInfo* t) {
        std::vector<float> v = load_f32(*t);
        float* p;
        if (dense_on_ram) {
            // Q4_DENSE_ON_RAM: lae lae vec densi in host pinned RAM (zero-copy via PCIe, UVA alias).
            void* dptr = nullptr;
            void* hp = hostalloc_mapped(v.size() * sizeof(float), &dptr);
            host_allocs.push_back(hp);
            memcpy(hp, v.data(), v.size() * sizeof(float));
            dense_bytes += v.size() * sizeof(float);
            p = (float*)dptr;
        } else {
            p = dalloc_f(v.size());
            h2d(p, v.data(), v.size() * sizeof(float));
            dense_bytes += v.size() * sizeof(float);
        }
        return p;
    }
void GpuForward::Impl::mv(const Dev& w, const float* x, float* y, int64_t rows, int64_t row0) {
        const int nl = pick_nl(w.type, w.K), blk = mv_block(rows, nl, kMvBlock), rpb = (blk / 32) * (32 / nl);
        Q4_LAUNCH(gk::k_matvec, cdiv(rows, rpb), blk, xs_bytes(w.K), w.type, w.p + row0 * w.rb, w.rb, w.K,
                  (int)rows, x, y, nl);
    }
void GpuForward::Impl::mv_group(const Seg* sg, int n, const float* x) {
        bool ok = fuse && n >= 2 && n <= 4;
        for (int i = 1; i < n && ok; ++i) ok = sg[i].w->K == sg[0].w->K;
        if (!ok) {
            for (int i = 0; i < n; ++i) mv(*sg[i].w, x, sg[i].y, sg[i].rows);
            return;
        }
        gk::MvMulti mm;
        memset(&mm, 0, sizeof(mm));
        mm.n = n;
        int blocks = 0;
        for (int i = 0; i < n; ++i) {
            const int nl = pick_nl(sg[i].w->type, sg[i].w->K), rpb = (kMvBlock / 32) * (32 / nl);
            mm.s[i] = gk::MvSeg{sg[i].w->p, sg[i].y, sg[i].w->rb, sg[i].w->type, (int)sg[i].rows, nl, blocks};
            blocks += (int)cdiv(sg[i].rows, rpb);
        }
        const int K = sg[0].w->K;
        Q4_LAUNCH(gk::k_matvec_multi, blocks, kMvBlock, xs_bytes(K), mm, K, x);
    }
void GpuForward::Impl::hc_mix(const float* wn, const Dev* wdi, const Dev* wdown, const Dev& wup, float* cur, float* inj) {
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, d_res, wn, d_xn, E, E, h.rms_eps);
        const int n_inj = wdi ? h.hc : 0;
        mv(wdi ? *wdi : *wdown, d_xn, d_li, h.hc_low_rank + n_inj);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, d_li, d_lo, inj, h.hc_low_rank, n_inj, 1.0f / (float)h.hc);
        mv(wup, d_lo, d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, d_xn, d_gate, cur, E, h.hc);
    }
void GpuForward::Impl::hc_combine() {
        Q4_LAUNCH(gk::k_hc_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_res, d_blk, d_inj, E, h.hc);
    }
void GpuForward::Impl::deltanet(int il) {
        const LayerDev& L = ld[il];
        const int S = h.ssm_state, nk = h.ssm_n_group, nv = h.ssm_dt_rank;
        {
            const Seg sg[2] = {{&L.qkv_gate, d_qkvz, conv_dim + val_dim}, {&L.beta_alpha, d_ba, 2 * nv}};
            mv_group(sg, 2, d_cur);
        }
        Q4_LAUNCH(gk::k_dn_gates, 1, kSmBlock, 0, d_ba, L.dt_bias, L.ssm_a, d_beta, d_g, nv);
        Q4_LAUNCH(gk::k_dn_conv, cdiv(conv_dim, kSmBlock), kSmBlock, 0, d_qkvz, L.conv1d, st_conv[il], d_conv, conv_dim, kc);
        Q4_LAUNCH(gk::k_l2norm_g, 2 * nk, kSmBlock, gk::kRed, d_conv, d_conv, S, h.rms_eps);   // q e k sono contigui
        Q4_LAUNCH(gk::k_dn_recur, dim3(cdiv(S, kSmBlock / 32), nv), kSmBlock, (size_t)2 * S * sizeof(float), st_ssm[il], d_conv,
                  d_g, d_beta, d_o, nk, S, key_dim);
        Q4_LAUNCH(gk::k_dn_norm, nv, kSmBlock, gk::kRed, d_o, d_qkvz + conv_dim, L.ssm_norm, d_fin, S, h.rms_eps);
        mv(L.ssm_out, d_fin, d_blk, E);
    }
void GpuForward::Impl::qsa_indexer(int il) {
        const LayerDev& L = ld[il];
        const int D = idx_dim, nh_i = idx_n_head, kp = idx_kpool;
        // graph mode: pos vive su device (d_pos), tutti gli offset/branching dipendono da device.
        const int* dp = graph_on ? d_pos : nullptr;
        // raw key: project cur and write DIRECTLY into the cache cell (no norm, no rope).
        // graph mode: k_matvec_pos scrive a idx_raw[*dpos*D + r] (offset da device, non da pos host).
        if (dp) {
            const int nl = pick_nl(L.idx_k.type, L.idx_k.K), blk = mv_block(D, nl, kMvBlock), rpb = (blk / 32) * (32 / nl);
            Q4_LAUNCH(gk::k_matvec_pos, cdiv(D, rpb), blk, xs_bytes(L.idx_k.K), L.idx_k.type, L.idx_k.p, L.idx_k.rb,
                      L.idx_k.K, D, d_cur, idx_raw[il], nl, dp, (int64_t)D);
        } else {
            mv(L.idx_k, d_cur, idx_raw[il] + (size_t)pos * D, D);
        }
        // build the pooled key only when a block of kp cells just completed (pos+1 == multiple of kp).
        // graph mode: il kernel decide da d_pos (early-exit se non boundary); grid fissa = 1.
        if (dp) {
            Q4_LAUNCH(gk::k_idx_pool, 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float), idx_raw[il], L.ikn,
                      idx_pool[il], 0, h.rope_base, h.rms_eps, D, h.rope_dim, kp, dp);
        } else if ((pos + 1) % kp == 0) {
            const int p = pos / kp;
            Q4_LAUNCH(gk::k_idx_pool, 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float), idx_raw[il], L.ikn,
                      idx_pool[il], p, h.rope_base, h.rms_eps, D, h.rope_dim, kp, nullptr);
        }
        // query: project cur into scratch, then per-head RMS-norm + rope at pos.
        mv(L.idx_q, d_cur, d_iqraw, (int64_t)nh_i * D);
        Q4_LAUNCH(gk::k_idx_q, nh_i, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iqraw, L.iqn, d_iq,
                  pos, dp, h.rope_base, h.rms_eps, D, h.rope_dim);
        // score of every live pool against the query (causal self-mask inside the kernel).
        // graph mode: grid fissa = idx_pool_cap (i pool invisibili scrivono -inf, k_idx_topk li clampa).
        const int n_pool = graph_on ? idx_pool_cap : (pos + kp) / kp;   // ceil((pos+1)/kp)
        Q4_LAUNCH(gk::k_idx_score, n_pool, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iq, idx_pool[il],
                  d_iscore, pos, dp, nh_i, D, kp, 1.0f / sqrtf((float)D));
    }
void GpuForward::Impl::full_attn(int il) {
        const LayerDev& L = ld[il];
        const int Dh = h.head_dim, nh = h.n_head, nkv = h.n_head_kv;
        if (qsa_on) qsa_indexer(il);
        {
            const Seg sg[3] = {{&L.attn_q, d_qf, 2 * qh}, {&L.attn_k, d_kraw, kvd}, {&L.attn_v, d_vraw, kvd}};
            mv_group(sg, 3, d_cur);
        }
        const int* dp = graph_on ? d_pos : nullptr;
        // QSA stage 4/5: sparse attention over the selected cells. The decision is host-side and
        // deterministic: when the selection CEILING (kSelMax = kpool*(top_k/kpool)+kpool-1) is below
        // the context, the dense scan is strictly more work than the sparse one. At ctx <= 2048 the
        // selection covers everything, so the DENSE path stays bit-identical to the CPU oracle and
        // the existing tests keep passing untouched. Under CUDA graph the sparse path is ALWAYS used
        // (the graph is captured once, pos is device-driven, so the pos+1>kSelMax host gate cannot work).
        const bool sparse = qsa_on && idx_kpool > 0 && idx_top_k > 0 &&
                            (graph_on || pos + 1 > gk::kSelMax);
        if (sparse) {
            // graph mode: n_pool/n_top computed device-side by k_idx_topk from d_pos (grid fissa).
            const int n_pool = graph_on ? idx_pool_cap : (pos + idx_kpool) / idx_kpool;
            const int n_top = graph_on ? (idx_top_k / idx_kpool) : std::min(n_pool, idx_top_k / idx_kpool);
            Q4_LAUNCH(gk::k_idx_topk, 1, kSmBlock, gk::kIdxTopkSmem, d_iscore, n_pool, n_top, d_sel_pool, d_sel_n,
                      dp, idx_kpool, idx_pool_cap);
            Q4_LAUNCH(gk::k_sel_expand, 1, kSmBlock, 0, d_sel_pool, d_sel_n, idx_kpool, pos, dp, d_sel_cells, d_sel_n + 1);
            if (kv_q8) {
                Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                          d_q, d_gattn, kq8[il], vq8[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps, nkv, kv_seg);
                Q4_LAUNCH(gk::k_attn_sparse_q8, dim3(nh, attn_ns_sparse), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float),
                          d_q, kq8[il], vq8[il], d_sel_cells, d_sel_n + 1, d_pm, d_pl, d_pacc,
                          nh, nkv, Dh, kv_seg, attn_ns_sparse, 1.0f / sqrtf((float)Dh));
            } else {
                Q4_LAUNCH(gk::k_attn_sparse, dim3(nh, attn_ns_sparse), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float),
                          d_q, kcache[il], vcache[il], d_sel_cells, d_sel_n + 1, d_pm, d_pl, d_pacc,
                          nh, nkv, Dh, kvd, attn_ns_sparse, 1.0f / sqrtf((float)Dh));
            }
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns_sparse + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns_sparse);
            mv(L.attn_o, d_att, d_blk, E);
            return;
        }
        if (kv_q8) {
            Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                      d_q, d_gattn, kq8[il], vq8[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps, nkv, kv_seg);
            Q4_LAUNCH(gk::k_attn_part_q8, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kq8[il], vq8[il],
                      d_pm, d_pl, d_pacc, nh, nkv, Dh, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh), kv_seg);
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
        } else {
            Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                      d_q, d_gattn, kcache[il], vcache[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps);
            Q4_LAUNCH(gk::k_attn_part, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kcache[il], vcache[il],
                      d_pm, d_pl, d_pacc, nh, nkv, Dh, kvd, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh));
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
        }
        mv(L.attn_o, d_att, d_blk, E);
    }
void GpuForward::Impl::moe(int il) {
        const LayerDev& L = ld[il];
        const int NE = h.n_expert, K = h.n_expert_used, FF = h.n_ff_exp, FS = h.n_ff_shexp;
        int* ids = d_ids + (size_t)il * K;
        float* wts = d_wts + (size_t)il * K;
        {
            // gate_inp e i tre pesi shared-expert leggono lo stesso x e sono indipendenti dal router: un solo lancio
            const Seg sg[4] = {{&L.gate_inp, d_rl, NE}, {&L.gate_shexp, d_gs, FS}, {&L.up_shexp, d_us, FS},
                               {&L.gate_inp_shexp, d_sg, 1}};
            mv_group(sg, 4, d_cur);
        }
        Q4_LAUNCH(gk::k_router_topk, 1, kSmBlock, (size_t)(NE + 96) * sizeof(float), d_rl, NE, K, ids, wts);
        const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
        const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
        
        // Decode staging SELECTIVO: at T=1 the full-layer DMA (ALL the host experts of the layer, ~5.37 GB/token)
        // costs ~20x more than the zero-copy read of the K selected (~275 MB/token): that is why Q4_DECODE_STAGE=1
        // dropped the generation from ~100 to ~8 tok/s. Copy ONLY the expert the router actually selected: the
        // destination is the slot of the staging table (exp_hi = index inside the packed host block), so gtab_s
        // stays valid and the traffic per token becomes K*per instead of n_host*per.
        const uint8_t** use_gtab = L.gtab;
        const uint8_t** use_utab = L.utab;
        const uint8_t** use_dtab = L.dtab;
        if (stg_on && dec_stage && !graph_on && L.stg_ok && K <= 64) {
            bool sel_ok = true;
            for (int k = 0; k < 3; ++k)
                if (L.exp_per[k] == 0 || !L.exp_host[k] || L.exp_hi[k].size() != (size_t)NE) { sel_ok = false; break; }
            if (sel_ok) {
                int sel[64];
                d2h(sel, (const int*)ids, (size_t)K * sizeof(int));   // ids of this token (the router just finished)
                const int b = il & 1;
#ifndef Q4_CUDA_EMU
                ck(cudaStreamWaitEvent(stg_stream, stg_freed[b], 0), "stg sel wait freed");
#endif
                for (int k = 0; k < 3; ++k) {
                    const int64_t per = L.exp_per[k];
                    for (int j = 0; j < K; ++j) {
                        const int e = sel[j];
                        if (e < 0 || e >= NE) continue;
                        const int hi = L.exp_hi[k][e];
                        if (hi < 0) continue;   // expert resident in VRAM: nothing to copy
#ifndef Q4_CUDA_EMU
                        ck(cudaMemcpyAsync(stg_buf[b] + L.stg_off[k] + (size_t)hi * per,
                                          L.exp_host[k] + (size_t)hi * per, (size_t)per,
                                          cudaMemcpyHostToDevice, stg_stream), "stg sel copy");
#else
                        memcpy(stg_buf[b] + L.stg_off[k] + (size_t)hi * per,
                               L.exp_host[k] + (size_t)hi * per, (size_t)per);
#endif
                    }
                }
#ifndef Q4_CUDA_EMU
                ck(cudaEventRecord(stg_done[b], stg_stream), "stg sel record");
                ck(cudaStreamWaitEvent(cur_stream(), stg_done[b], 0), "stg sel wait");
#endif
                use_gtab = L.gtab_s;
                use_utab = L.utab_s;
                use_dtab = L.dtab_s;
            }
        }
        
        Q4_LAUNCH(gk::k_moe_gate_up, dim3(cdiv(FF, rpbg), K), kMvBlock, xs_bytes(E), L.tg, L.tu, use_gtab, use_utab,
                  ids, E, FF, L.rbg, L.rbu, d_cur, d_hgu, nlg);
        Q4_LAUNCH(gk::k_moe_down, dim3(cdiv(E, rpbd), K), kMvBlock, xs_bytes(FF), L.td, use_dtab, ids, FF, E,
                  L.rbd, d_hgu, d_oexp, nld);
        Q4_LAUNCH(gk::k_silu_mul, cdiv(FS, kSmBlock), kSmBlock, 0, d_gs, d_us, FS);
        mv(L.down_shexp, d_gs, d_osh, E);
        Q4_LAUNCH(gk::k_moe_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_oexp, wts, d_osh, d_sg, d_blk, E, K);
        
        // Rilascia il buffer di staging per il prossimo layer (dopo aver finito di usarlo)
        if (stg_on && dec_stage && !graph_on && L.stg_ok) {
            stg_release_(il);
        }
    }
void GpuForward::Impl::ple_block(int il) {
        const LayerDev& L = ld[il];
        {
            const Seg sg[2] = {{&L.ple_key, d_key, HC}, {&L.ple_value, d_value, E}};
            mv_group(sg, 2, d_ple_emb);
        }
        Q4_LAUNCH(gk::k_ple_gate, h.hc, kSmBlock, gk::kRed, d_key, d_value, d_res, L.ple_nk, L.ple_nq, d_gated, E, h.rms_eps);
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, d_gated, L.ple_nc, d_norm, E, E, h.rms_eps);
        Q4_LAUNCH(gk::k_ple_conv, cdiv(HC, kSmBlock), kSmBlock, 0, d_norm, ple_cw, ple_ring, d_convp, HC, h.ple_conv_kernel,
                  h.ple_ngram, ple_L, pos, graph_on ? d_pos : nullptr);
        Q4_LAUNCH(gk::k_add2, cdiv(HC, kSmBlock), kSmBlock, 0, d_res, d_gated, d_convp, HC);
    }
void GpuForward::Impl::body(const std::function<void(int, const float*)>* on_layer, bool head) {
        std::vector<float> dbg;
        Q4_LAUNCH(gk::k_bcast, cdiv(HC, kSmBlock), kSmBlock, 0, d_emb, d_res, E, h.hc);
        
        // NB: no prefetch here. The ids of a layer exist only after its router has run, so the
        // selective staging is issued inside moe(); stg_issue_ would DMA the WHOLE host block of the
        // layer (5.37 GB/token at T=1), which is the regression this path caused.
        for (int il = 0; il < h.n_layer; ++il) {
            LayerDev& D = ld[il];
            if (il == h.ple_layer) ple_block(il);

            hc_mix(D.hc_attn_norm, &D.hc_attn_di, nullptr, D.hc_attn_up, d_cur, d_inj);
            if (h.recr(il)) deltanet(il);
            else full_attn(il);
            hc_combine();

            hc_mix(D.hc_ffn_norm, &D.hc_ffn_di, nullptr, D.hc_ffn_up, d_cur, d_inj);
            moe(il);
            hc_combine();

            if (on_layer && *on_layer) {
                dbg.resize((size_t)HC);
                dsync();
                d2h(dbg.data(), d_res, (size_t)HC * sizeof(float));
                (*on_layer)(il, dbg.data());
            }
        }
        if (!head) return;   // prefill senza logits
        hc_mix(out_hc_norm, nullptr, &out_down, out_up, d_cur, nullptr);
        mv(out_w, d_cur, d_logits, h.n_vocab);
    }
size_t GpuForward::Impl::conv_elems() const {
        return (size_t)(kc - 1) * conv_dim;
    }
size_t GpuForward::Impl::ssm_elems() const {
        return (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state;
    }
size_t GpuForward::Impl::state_base_floats() const {
        size_t n = 0;
        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) n += conv_elems();
            if (st_ssm[i]) n += ssm_elems();
        }
        if (ple_ring) n += (size_t)ple_L * HC;
        return n;
    }
size_t GpuForward::Impl::qsa_raw_live_floats() const {
        if (!qsa_on || pos <= 0 || idx_dim <= 0) return 0;
        size_t n = 0;
        for (float* p : idx_raw) if (p) n += (size_t)pos * idx_dim;
        return n;
    }
size_t GpuForward::Impl::qsa_pool_live_floats() const {
        if (!qsa_on || pos <= 0 || idx_dim <= 0 || idx_kpool <= 0) return 0;
        const size_t pools = (size_t)pos / (size_t)idx_kpool;
        size_t n = 0;
        for (float* p : idx_pool) if (p) n += pools * idx_dim;
        return n;
    }
size_t GpuForward::Impl::state_floats() const {
        return state_base_floats()
             + qsa_raw_live_floats()
             + qsa_pool_live_floats();
    }
bool GpuForward::Impl::allocate_snapshot_() {
        if (sn_allocated) return true;

        sn_conv.assign(st_conv.size(), nullptr);
        sn_ssm.assign(st_ssm.size(), nullptr);

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) sn_conv[i] = dalloc_f(conv_elems());
            if (st_ssm[i]) sn_ssm[i] = dalloc_f(ssm_elems());
        }

        if (ple_ring) sn_ple = dalloc_f((size_t)ple_L * HC);

        sn_allocated = true;
        return true;
    }
bool GpuForward::Impl::save_state_() {
        if (pos < 0 || pos > max_ctx) return false;
        if (!allocate_snapshot_()) return false;

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i])
                d2d(sn_conv[i], st_conv[i], conv_elems() * sizeof(float));
            if (st_ssm[i])
                d2d(sn_ssm[i], st_ssm[i], ssm_elems() * sizeof(float));
        }

        if (ple_ring)
            d2d(sn_ple, ple_ring, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;

            sn_idx_raw.assign(idx_raw.size(), {});
            sn_idx_pool.assign(idx_pool.size(), {});

            for (size_t i = 0; i < idx_raw.size(); ++i) {
                if (idx_raw[i] && raw_n) {
                    sn_idx_raw[i].resize(raw_n);
                    d2h(sn_idx_raw[i].data(), idx_raw[i],
                        raw_n * sizeof(float));
                }
            }

            for (size_t i = 0; i < idx_pool.size(); ++i) {
                if (idx_pool[i] && pool_n) {
                    sn_idx_pool[i].resize(pool_n);
                    d2h(sn_idx_pool[i].data(), idx_pool[i],
                        pool_n * sizeof(float));
                }
            }
        }

        dsync();
        sn_pos = pos;
        sn_mtp_pos = mtp_pos;
        sn_prev1 = prev1;
        sn_prev2 = prev2;
        return true;
    }
bool GpuForward::Impl::restore_state_(int n) {
        if (!sn_allocated || sn_pos < 0 || sn_pos != n) return false;

        // Validare completa prima di modificare lo stato GPU.
        if (qsa_on) {
            if (sn_idx_raw.size() != idx_raw.size() ||
                sn_idx_pool.size() != idx_pool.size()) return false;

            const size_t raw_n = (size_t)sn_pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0
                ? (size_t)sn_pos / idx_kpool * idx_dim
                : 0;

            for (size_t i = 0; i < idx_raw.size(); ++i) {
                const size_t expected = idx_raw[i] ? raw_n : 0;
                if (sn_idx_raw[i].size() != expected) return false;
            }

            for (size_t i = 0; i < idx_pool.size(); ++i) {
                const size_t expected = idx_pool[i] ? pool_n : 0;
                if (sn_idx_pool[i].size() != expected) return false;
            }
        }

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i])
                d2d(st_conv[i], sn_conv[i], conv_elems() * sizeof(float));
            if (st_ssm[i])
                d2d(st_ssm[i], sn_ssm[i], ssm_elems() * sizeof(float));
        }

        if (ple_ring)
            d2d(ple_ring, sn_ple, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)sn_pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)sn_pos / idx_kpool * idx_dim : 0;

            for (size_t i = 0; i < idx_raw.size(); ++i)
                if (idx_raw[i] && raw_n)
                    h2d(idx_raw[i], sn_idx_raw[i].data(),
                        raw_n * sizeof(float));

            for (size_t i = 0; i < idx_pool.size(); ++i)
                if (idx_pool[i] && pool_n)
                    h2d(idx_pool[i], sn_idx_pool[i].data(),
                        pool_n * sizeof(float));
        }

        dsync();
        pos = sn_pos;
        mtp_pos = sn_mtp_pos;
        prev1 = sn_prev1;
        prev2 = sn_prev2;
        return true;
    }
bool GpuForward::Impl::state_get_(StateBlob& o) {
        if (pos < 0 || pos > max_ctx) return false;

        o.data.resize(state_base_floats());
        float* p = o.data.data();

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) {
                d2h(p, st_conv[i], conv_elems() * sizeof(float));
                p += conv_elems();
            }
            if (st_ssm[i]) {
                d2h(p, st_ssm[i], ssm_elems() * sizeof(float));
                p += ssm_elems();
            }
        }

        if (ple_ring)
            d2h(p, ple_ring, (size_t)ple_L * HC * sizeof(float));

        o.qsa_raw.clear();
        o.qsa_pool.clear();
        o.qsa_max_ctx = 0;
        o.qsa_idx_dim = 0;
        o.qsa_kpool = 0;

        if (qsa_on) {
            o.qsa_max_ctx = max_ctx;
            o.qsa_idx_dim = idx_dim;
            o.qsa_kpool = idx_kpool;

            o.qsa_raw.resize(qsa_raw_live_floats());
            o.qsa_pool.resize(qsa_pool_live_floats());

            float* rp = o.qsa_raw.data();
            float* pp = o.qsa_pool.data();

            const size_t raw_n = (size_t)pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;

            for (float* src : idx_raw) {
                if (src && raw_n) {
                    d2h(rp, src, raw_n * sizeof(float));
                    rp += raw_n;
                }
            }

            for (float* src : idx_pool) {
                if (src && pool_n) {
                    d2h(pp, src, pool_n * sizeof(float));
                    pp += pool_n;
                }
            }
        }

        dsync();
        o.pos = pos;
        o.mtp_pos = mtp_pos;
        o.prev1 = prev1;
        o.prev2 = prev2;
        return true;
    }
bool GpuForward::Impl::state_put_(const StateBlob& in) {
        if (in.pos < 0 || in.pos > max_ctx) return false;
        if (in.data.size() != state_base_floats()) return false;

        if (qsa_on) {
            if (in.qsa_max_ctx != max_ctx ||
                in.qsa_idx_dim != idx_dim ||
                in.qsa_kpool != idx_kpool) return false;

            const size_t raw_n = (size_t)in.pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;

            size_t expected_raw = 0, expected_pool = 0;
            for (float* src : idx_raw) if (src) expected_raw += raw_n;
            for (float* src : idx_pool) if (src) expected_pool += pool_n;

            if (in.qsa_raw.size() != expected_raw ||
                in.qsa_pool.size() != expected_pool) return false;
        } else {
            if (!in.qsa_raw.empty() || !in.qsa_pool.empty() ||
                in.qsa_max_ctx || in.qsa_idx_dim || in.qsa_kpool)
                return false;
        }

        const float* p = in.data.data();

        for (size_t i = 0; i < st_conv.size(); ++i) {
            if (st_conv[i]) {
                h2d(st_conv[i], p, conv_elems() * sizeof(float));
                p += conv_elems();
            }
            if (st_ssm[i]) {
                h2d(st_ssm[i], p, ssm_elems() * sizeof(float));
                p += ssm_elems();
            }
        }

        if (ple_ring)
            h2d(ple_ring, p, (size_t)ple_L * HC * sizeof(float));

        if (qsa_on) {
            const size_t raw_n = (size_t)in.pos * idx_dim;
            const size_t pool_n =
                idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;

            const float* rp = in.qsa_raw.data();
            const float* pp = in.qsa_pool.data();

            for (float* dst : idx_raw) {
                if (dst && raw_n) {
                    h2d(dst, rp, raw_n * sizeof(float));
                    rp += raw_n;
                }
            }

            for (float* dst : idx_pool) {
                if (dst && pool_n) {
                    h2d(dst, pp, pool_n * sizeof(float));
                    pp += pool_n;
                }
            }
        }

        dsync();
        pos = in.pos;
        mtp_pos = in.mtp_pos;
        prev1 = in.prev1;
        prev2 = in.prev2;
        return true;
    }
void GpuForward::Impl::reset_states_() {
        for (float* p : st_conv) if (p) dzero(p, (size_t)(kc - 1) * conv_dim * sizeof(float));
        for (float* p : st_ssm) if (p) dzero(p, (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state * sizeof(float));
        if (ple_ring) dzero(ple_ring, (size_t)ple_L * HC * sizeof(float));
        pos = 0;
        mtp_pos = 0;
        prev1 = prev2 = -1;
    }
void GpuForward::Impl::ple_gather(int token) {
    ple_gather_to(token, prev1, prev2, h_ple_emb.data());
    h2d(d_ple_emb, h_ple_emb.data(), h_ple_emb.size() * sizeof(float));
}
void GpuForward::Impl::ple_gather_to(int token, long long pv1, long long pv2, float* out) {
        const int n_gram = h.ple_ngram, per = h.ple_heads_per_ngram;
        const long long eos = (long long)h.ple_eos;
        std::vector<long long> ctx(n_gram);
        ctx[0] = token;
        const long long prev[2] = {pv1, pv2};
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const long long t = (cut || s > 2) ? -1 : prev[s - 1];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * h.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * h.ple_mult[j];
            for (int gi = 0; gi < per; ++gi) {
                const int hi = (n - 2) * per + gi;
                const uint64_t row = mixed % h.ple_vocab[hi] + h.ple_offsets[hi];
                dequant_tensor_row(*m.ple_table, (int64_t)row, out + (size_t)hi * h.ple_head_dim);
            }
        }
    }

// ---------------------------------------------------------------------- staging DMA degli expert host (prefill)
void GpuForward::Impl::stg_init_(size_t cap) {
    if (bulk_vram || cap == 0) return;
    cap = (cap + 255) / 256 * 256;
    for (int b = 0; b < 2; ++b) {
        stg_buf[b] = (uint8_t*)dmalloc(cap);
        dev_allocs.push_back(stg_buf[b]);
    }
#ifndef Q4_CUDA_EMU
    ck(cudaStreamCreateWithFlags(&stg_stream, cudaStreamNonBlocking), "stg stream");
    for (int b = 0; b < 2; ++b) {
        ck(cudaEventCreateWithFlags(&stg_done[b], cudaEventDisableTiming), "stg event done");
        ck(cudaEventCreateWithFlags(&stg_freed[b], cudaEventDisableTiming), "stg event freed");
    }
#endif
    stg_cap = cap;
    stg_on = true;
    stg_build_();
}

void GpuForward::Impl::stg_build_() {
    if (!stg_on) return;
    const int NE = h.n_expert, NL = h.n_layer;
    std::vector<const uint8_t*> tab((size_t)NE);
    int n_ok = 0, n_big = 0;
    size_t max_b = 0, tot_b = 0;
    for (int il = 0; il < NL; ++il) {
        LayerDev& D = ld[il];
        D.stg_ok = false;
        size_t off = 0;
        for (int k = 0; k < 3; ++k) {
            D.stg_off[k] = off;
            D.stg_nb[k] = 0;
            if (D.exp_slot[k].size() != (size_t)NE || D.exp_per[k] == 0) continue;
            size_t c = 0;
            for (int e = 0; e < NE; ++e) c += (D.exp_slot[k][e] == 0) ? 1 : 0;
            D.stg_nb[k] = c * (size_t)D.exp_per[k];
            off += (D.stg_nb[k] + 255) / 256 * 256;
        }
        if (off == 0) continue;                       // tutti gli expert del layer sono in VRAM
        tot_b += D.stg_nb[0] + D.stg_nb[1] + D.stg_nb[2];
        max_b = std::max(max_b, off);
        if (off > stg_cap) { ++n_big; continue; }     // non entra: resta zero-copy
        const uint8_t** orig[3] = {D.gtab, D.utab, D.dtab};
        const uint8_t** alt[3] = {D.gtab_s, D.utab_s, D.dtab_s};
        for (int k = 0; k < 3; ++k) {
            if (D.exp_slot[k].size() != (size_t)NE || D.exp_per[k] == 0 || !orig[k]) continue;
            if (!alt[k]) {
                alt[k] = (const uint8_t**)dmalloc((size_t)NE * sizeof(void*));
                dev_allocs.push_back((void*)alt[k]);
            }
            d2h(tab.data(), (const void*)orig[k], (size_t)NE * sizeof(void*));
            size_t hi = 0;
            for (int e = 0; e < NE; ++e) {
                if (D.exp_slot[k][e] == 0) {
                    tab[e] = stg_buf[il & 1] + D.stg_off[k] + hi * (size_t)D.exp_per[k];
                    ++hi;
                }
            }
            h2d((void*)alt[k], tab.data(), (size_t)NE * sizeof(void*));
        }
        D.gtab_s = alt[0]; D.utab_s = alt[1]; D.dtab_s = alt[2];
        D.stg_ok = true;
        ++n_ok;
    }
    fprintf(stderr, "[stage] staging DMA: %d layer in staging, %d oltre il tetto (zero-copy), buffer 2 x %.1f MB, "
                    "layer piu' grande %.1f MB, expert host nei layer del tronco %.2f GB\n",
            n_ok, n_big, stg_cap / 1048576.0, max_b / 1048576.0, tot_b / 1e9);
}

void GpuForward::Impl::stg_ton_begin_(int T) {
    // Chunk TON: decide by BYTES, not by env floor (Q4_PF_STREAM_MIN often unset -> old code
    // never entered the selective path and kept the 15.3 GB bulk DMA). Selective staging per
    // layer costs ~T*K*unique*(per_g+per_u+per_d); bulk costs the whole host block. If the
    // selective upper bound is cheaper, the prefill uses it (and stg_issue_/stg_wait_ no-op).
    // Q4_PF_STAGE_BULK=1: force the bulk path (bisect: isolate staging selettivo vs garbage).
    static const int stage_bulk = [] { const char* e = getenv("Q4_PF_STAGE_BULK"); return e ? atoi(e) : 0; }();
    ton_T = T;
    if (stage_bulk) { ton_pending = false; ton_pending_layer = -1; return; }
    const int K = h.n_expert_used > 0 ? h.n_expert_used : 1;
    size_t bulk_min = (size_t)-1, sel_max = 0;
    for (int il = 0; il < h.n_layer; ++il) {
        const LayerDev& D = ld[il];
        if (!D.stg_ok) continue;
        const size_t bulk = D.stg_nb[0] + D.stg_nb[1] + D.stg_nb[2];
        if (bulk < bulk_min) bulk_min = bulk;
        const int64_t per_all = D.exp_per[0] + D.exp_per[1] + D.exp_per[2];
        if (per_all > 0) {
            const int64_t s = (int64_t)T * K * per_all;
            if (s > (int64_t)sel_max) sel_max = (int64_t)s;
        }
    }
    // sel_max = 0 => no layer with valid per: keep bulk path
    ton_pending = (sel_max > 0 && sel_max < bulk_min);
    ton_pending_layer = -1;
}

void GpuForward::Impl::stg_issue_(int il) {
    if (!stg_on || il < 0 || il >= h.n_layer) return;
    const LayerDev& D = ld[il];
    if (!D.stg_ok) return;
    const int b = il & 1;
    // Chunk TON (T < stream_floor): NESSUNA copia bulk. Il prefill fa staging SELECTIVO per layer
    // dopo il router (solo gli expert selezionati, come il decode): la copia bulk dell'intero host
    // block (15.3 GB) costa ~830ms per chunk e la verifica spec (T=2-3) crolla a 2 tok/s.
    if (ton_pending) return;
#ifndef Q4_CUDA_EMU
    ck(cudaStreamWaitEvent(stg_stream, stg_freed[b], 0), "stg wait freed");   // il MoE che usava questo buffer e' finito
#endif
    for (int k = 0; k < 3; ++k) {
        if (D.stg_nb[k] == 0 || !D.exp_host[k]) continue;
#ifndef Q4_CUDA_EMU
        ck(cudaMemcpyAsync(stg_buf[b] + D.stg_off[k], D.exp_host[k], D.stg_nb[k], cudaMemcpyHostToDevice, stg_stream), "stg copy");
#else
        memcpy(stg_buf[b] + D.stg_off[k], D.exp_host[k], D.stg_nb[k]);
#endif
    }
#ifndef Q4_CUDA_EMU
    ck(cudaEventRecord(stg_done[b], stg_stream), "stg record done");
#endif
}

void GpuForward::Impl::stg_wait_(int il) {
    if (!stg_on || il < 0 || il >= h.n_layer || !ld[il].stg_ok) return;
    // Chunk TON: la wait selettiva e' fatta inline nel moe() del prefill (dopo il router),
    // per layer, con gli eventi stg_done/stg_freed (come il percorso decode).
    if (ton_pending) return;
#ifndef Q4_CUDA_EMU
    ck(cudaStreamWaitEvent(cur_stream(), stg_done[il & 1], 0), "stg wait done");
#endif
}

void GpuForward::Impl::stg_release_(int il) {
    if (!stg_on || il < 0 || il >= h.n_layer || !ld[il].stg_ok) return;
#ifndef Q4_CUDA_EMU
    ck(cudaEventRecord(stg_freed[il & 1], cur_stream()), "stg record freed");
#endif
}

void GpuForward::Impl::stg_sync_() {
    if (stg_on) dsync();   // cudaDeviceSynchronize: ferma anche lo stream di copia
}
}  // namespace q4
