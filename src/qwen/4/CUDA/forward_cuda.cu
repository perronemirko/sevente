// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.cu - thin TU: ctor, step, rebalance_experts, MTP wrappers, test_matvec.
// Kernel i namespace gk e in forward_cuda_kernels.cu; Impl methods e in forward_cuda_orchestration.cu;
// prefill e in forward_cuda_prefill.cu.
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
// ---------------------------------------------------------------------- costruttore
GpuForward::GpuForward(const Model& m, int max_ctx, double expert_vram_pct, const std::string& expert_list, bool kv_host, bool kv_q8, bool bulk_vram, bool kv_q4) : p_(new Impl(m, max_ctx, kv_host, kv_q8, kv_q4, bulk_vram)) {
    Impl& I = *p_;
    I.expert_vram_pct = expert_vram_pct;
    const Hparams& h = I.h;
    try {
        // --- bulk-upload --mmap: ONE cudaMemcpyAsync of the whole GGUF into a single device buffer,
        // then repoint every quantized tensor to it. cudaHostRegister the mmap (page-aligned) so the
        // single H2D is a fast pinned DMA. token_embd / per_layer_token_embd + F32 stay on host (dequant).
        // Real CUDA only: the emulator has no pinned-memory / async-copy runtime.
#ifndef Q4_CUDA_EMU
        if (I.bulk_vram) {
            if (!m.src_) throw std::runtime_error("--mmap requires a GGUFFile-backed model");
            const int nsh = m.src_->n_shards();
            for (int s = 0; s < nsh; ++s) {
                uint64_t sz = 0, ds = 0;
                const uint8_t* host = m.src_->shard_mmap(s, &sz, &ds);
                // cudaHostRegister requires ptr AND size to be page-aligned. The mmap base is
                // page-aligned but the file size is not, so round the size up to the page boundary.
                // The mapped region already covers those pages (mmap rounds up internally), so
                // registering the padded span is safe; we still copy only the real bytes.
                const size_t page = 4096;
                const size_t reg_sz = (size_t)((sz + page - 1) / page * page);
                // Pinning is only a zero-copy optimization: on file-backed MAP_PRIVATE pages the
                // driver may reject cudaHostRegister. Treat it as best-effort; if it fails we skip
                // pinning and the cudaMemcpyAsync below still works on pageable host memory.
                cudaError_t reg_err = cudaHostRegister((void*)host, reg_sz, cudaHostRegisterDefault);
                if (reg_err == cudaSuccess) {
                    I.bulk_host_reg.push_back(std::make_pair((void*)host, reg_sz));
                } else {
                    cudaGetErrorString(reg_err); // swallow: pinning optional
                    cudaGetLastError();          // clear the sticky error
                }
                // ONE device buffer mirroring the whole mmap, filled by a single async copy
                void* dev = nullptr;
                ck(cudaMalloc(&dev, (size_t)sz), "bulk cudaMalloc");
                ck(cudaMemcpyAsync(dev, host, (size_t)sz, cudaMemcpyHostToDevice, 0), "bulk memcpyAsync");
                I.dev_allocs.push_back(dev);
                I.bulk_dev.push_back(std::make_pair((const uint8_t*)dev, (size_t)sz));
                // repoint quantized tensors of this shard to the device buffer. The underlying GGUFFile
                // object is non-const (owned by the caller); const_cast is legal here.
                static const std::vector<std::string> kSkip = {"token_embd.weight", "per_layer_token_embd.weight"};
                const_cast<GGUFFile*>(m.src_)->repoint_shard_to_device(s, (const uint8_t*)dev, ds, kSkip);
                I.dense_bytes += (size_t)sz;  // the whole mmap now lives in VRAM
            }
            // wait for the copies to finish before any kernel reads the device weights
            ck(cudaDeviceSynchronize(), "bulk memcpy wait");
        }
#endif
        I.E = h.n_embd;
        I.HC = h.hc_dim();
        I.kc = h.ssm_conv;
        I.key_dim = h.ssm_state * h.ssm_n_group;
        I.val_dim = h.ssm_state * h.ssm_dt_rank;
        I.conv_dim = 2 * I.key_dim + I.val_dim;
        I.qh = h.head_dim * h.n_head;
        I.kvd = h.head_dim * h.n_head_kv;
        // Q4_KV_Q4 ha la precedence su Q4_KV_Q8: lae lae e' Q4 si both are requested (Impl ctor ya set kv_q4).
        if (kv_q4 && kv_q8) fprintf(stderr, "[gpu] Q4_KV_Q4=1 ha la precedence: KV e' Q4, Q8 ignored\n");
        I.kv_seg = I.kv_q4 ? h.head_dim / 2 + 4 : h.head_dim + 4;   // byte di un segment: Q4 = head_dim/2+4, Q8 = head_dim+4
        I.idx_dim = h.idx_head_size;
        I.idx_n_head = h.idx_n_head;
        I.idx_kpool = h.idx_kpool;
        I.idx_top_k = h.idx_top_k;
        if (h.ssm_dt_rank % h.ssm_n_group != 0) throw std::runtime_error("v heads non multiplo delle k heads");
        if (h.ple_layer >= 0 && h.ple_ngram > 3) throw std::runtime_error("PLE con ngram > 3 non supportato");
        const int E = I.E, HC = I.HC, NV = h.ssm_dt_rank, S = h.ssm_state, K = h.n_expert_used, NL = h.n_layer;
        {
            const char* ef = getenv("Q4_FUSE");
            const char* eg = getenv("Q4_GRAPH");
            I.fuse = ef && atoi(ef) != 0;
            I.graph_on = eg && atoi(eg) != 0;
            const char* eq = getenv("Q4_QSA");
            I.qsa_on = eq && atoi(eq) != 0;
            const char* ed = getenv("Q4_DENSE_ON_RAM");
            I.dense_on_ram = ed && atoi(ed) != 0;
            const char* ed2 = getenv("Q4_DECODE_STAGE");
            I.dec_stage = ed2 && atoi(ed2) != 0;   // default off: at T=1 the DMA of ALL host experts
                                                   // costs more than the zero-copy read of the K selected
            { const char* ef = getenv("Q4_EXPERT_FILL"); I.expert_fill = ef ? atoi(ef) : 1; }
            if (I.fuse || I.graph_on || I.qsa_on || I.dense_on_ram)
                fprintf(stderr, "[gpu] Q4_FUSE=%d Q4_GRAPH=%d Q4_QSA=%d Q4_DENSE_ON_RAM=%d\n",
                        (int)I.fuse, (int)I.graph_on, (int)I.qsa_on, (int)I.dense_on_ram);
            const char* em = getenv("Q4_MTP_GPU");
            if (em && atoi(em) != 0) {
                const bool has = h.n_nextn > 0 && h.n_layer_all > h.n_layer && m.layers[h.n_layer].nextn_eh_proj &&
                                 m.layers[h.n_layer].nextn_enorm && m.layers[h.n_layer].nextn_hnorm &&
                                 m.layers[h.n_layer].nextn_hc_head_norm && m.layers[h.n_layer].nextn_hc_head_down &&
                                 m.layers[h.n_layer].nextn_hc_head_up && !h.recr(h.n_layer);
                if (has) { I.mtp_on = true; I.mtp_il = h.n_layer; fprintf(stderr, "[gpu] Q4_MTP_GPU=1: blocco MTP sul device\n"); }
                else fprintf(stderr, "[gpu] Q4_MTP_GPU=1 ma il modello non ha il blocco MTP: ignorato\n");
            }
        }
        const int NLm = NL + (I.mtp_on ? 1 : 0);   // layer del tronco + eventuale blocco MTP
#ifndef Q4_CUDA_EMU
        cudaSetDeviceFlags(cudaDeviceMapHost);   // ignorato se il contesto esiste gia'
#endif
        // --- pesi densi (non-esperti) del tronco
        I.ld.resize(NLm);
        for (int il = 0; il < NLm; ++il) {
            const Layer& L = m.layers[il];
            Impl::LayerDev& D = I.ld[il];
            if (il >= NL) {   // blocco MTP: pesi nextn
                D.eh_proj = I.up(L.nextn_eh_proj);
                D.hh_down = I.up(L.nextn_hc_head_down);
                D.hh_up = I.up(L.nextn_hc_head_up);
                D.enorm = I.upvec(L.nextn_enorm);
                D.hnorm = I.upvec(L.nextn_hnorm);
                D.hh_norm = I.upvec(L.nextn_hc_head_norm);
            }
            D.hc_attn_norm = I.upvec(L.hc_attn_norm);
            D.hc_ffn_norm = I.upvec(L.hc_ffn_norm);
            D.hc_attn_di = I.up(L.hc_attn_down_inject);
            D.hc_attn_up = I.up(L.hc_attn_up);
            D.hc_ffn_di = I.up(L.hc_ffn_down_inject);
            D.hc_ffn_up = I.up(L.hc_ffn_up);
            if (h.recr(il)) {
                D.qkv_gate = I.up(L.attn_qkv_gate);
                D.beta_alpha = I.up(L.ssm_beta_alpha);
                D.ssm_out = I.up(L.ssm_out);
                D.conv1d = I.upvec(L.ssm_conv1d);
                D.dt_bias = I.upvec(L.ssm_dt_bias);
                D.ssm_a = I.upvec(L.ssm_a);
                D.ssm_norm = I.upvec(L.ssm_norm);
            } else {
                D.attn_q = I.up(L.attn_q);
                D.attn_k = I.up(L.attn_k);
                D.attn_v = I.up(L.attn_v);
                D.attn_o = I.up(L.attn_output);
                D.qn = I.upvec(L.attn_q_norm);
                D.kn = I.upvec(L.attn_k_norm);
                if (I.qsa_on) {
                    D.idx_q = I.up(L.idx_q_proj);
                    D.idx_k = I.up(L.idx_k_proj);
                    D.iqn = I.upvec(L.idx_q_norm);
                    D.ikn = I.upvec(L.idx_k_norm);
                }
            }
            if (il == h.ple_layer) {
                D.ple_key = I.up(L.ple_key);
                D.ple_value = I.up(L.ple_value);
                D.ple_nk = I.upvec(L.ple_norm_key);
                D.ple_nq = I.upvec(L.ple_norm_query);
                D.ple_nc = I.upvec(L.ple_norm_conv);
                I.ple_cw = I.upvec(L.ple_conv1d);
            }
            D.gate_inp = I.up(L.ffn_gate_inp);
            D.gate_shexp = I.up(L.ffn_gate_shexp);
            D.up_shexp = I.up(L.ffn_up_shexp);
            D.down_shexp = I.up(L.ffn_down_shexp);
            D.gate_inp_shexp = I.up(L.ffn_gate_inp_shexp);
        }
        I.out_hc_norm = I.upvec(m.out_hc_norm);
        I.out_down = I.up(m.out_hc_down);
        I.out_up = I.up(m.out_hc_up);
        I.out_w = I.up(m.output ? m.output : m.tok_embd);

        // --- PREFLIGHT dei memoria: la KV cache + i QSA indexer cache + gli CUDA graph e' allocata
        // QUI, before the expert budget. Without this the first big cudaMalloc fails and the daemon
        // dies with "CUDA cudaMalloc: out of memory" (see test_promote.log / repro_run.log with
        // Q4_CTX=126000/136000): no cause, no remedy. Compute the reservation and refuse the ctx
        // with an actionable message instead.
        {
            size_t f0 = 0, t0 = 0;
            dfree_info(&f0, &t0);
            int n_full = 0;
            for (int il = 0; il < NLm; ++il) if (!h.recr(il)) ++n_full;
            const size_t ctx_sz = (size_t)max_ctx;
            size_t kv_dev = 0, idx_dev = 0;
            if (I.kv_q8) {
                kv_dev = (size_t)n_full * 2u * ctx_sz * (size_t)I.kv_seg;   // Q8: head_dim+4 / Q4: head_dim/2+4 byte/seg
            } else if (!I.kv_host) {
                kv_dev = (size_t)n_full * 2u * ctx_sz * (size_t)I.kvd * sizeof(float);
            }
            if (I.qsa_on && I.idx_dim > 0) {
                const size_t n_pool_cap = (ctx_sz + (size_t)(I.idx_kpool > 0 ? I.idx_kpool : 1) - 1u) /
                                          (size_t)(I.idx_kpool > 0 ? I.idx_kpool : 1);
                idx_dev = (size_t)n_full * (ctx_sz + n_pool_cap) * (size_t)I.idx_dim * sizeof(float);
            }
            size_t graph_res = 0;
            const int n_bucket = I.graph_on ? (max_ctx / Impl::kBucket + 1) : 0;
            if (I.graph_on) {
                // One cudaGraphExec_t per 256-position bucket: at ctx 136000 that is 532 graphs.
                // Q4_GRAPH_MARGIN_MB is a FIXED headroom, so it under-reserves at large ctx.
                // Q4_GRAPH_PER_BUCKET_MB = headroom PER graph (default 2): the honest model.
                const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
                const char* penv = getenv("Q4_GRAPH_PER_BUCKET_MB");
                const size_t per_b = (size_t)(penv ? atoi(penv) : 2) << 20;
                const size_t by_bucket = (size_t)n_bucket * per_b;
                const size_t by_margin = (size_t)(genv ? atoi(genv) : 1024) << 20;
                graph_res = by_bucket > by_margin ? by_bucket : by_margin;
            }
            const size_t need = kv_dev + idx_dev + graph_res;
            if (need > f0) {
                std::string msg = "ctx=" + std::to_string(max_ctx) + " does not fit: KV+indexer+graph need ";
                msg += std::to_string(need / 1048576u) + " MB, only " + std::to_string(f0 / 1048576u) + " MB free. ";
                // ctx che entra (KV + indexer e' linear in max_ctx; la graph reserva e' costante)
                const size_t per_tok = (size_t)n_full * 2u *
                    (size_t)(I.kv_q8 ? I.kv_seg : (int)(I.kvd * sizeof(float)));
                const size_t per_tok_idx = I.qsa_on && I.idx_dim > 0
                    ? (size_t)n_full * (size_t)(1 + 1.0 / (double)(I.idx_kpool > 0 ? I.idx_kpool : 1)) *
                        (size_t)I.idx_dim * sizeof(float)
                    : 0u;
                const size_t per_tok_total = per_tok + per_tok_idx;
                const size_t slack = f0 > graph_res ? f0 - graph_res : 0;
                size_t fit_ctx = per_tok_total > 0 ? slack / per_tok_total : 0;
                if (fit_ctx > (size_t)Impl::kBucket) fit_ctx = fit_ctx / (size_t)Impl::kBucket * (size_t)Impl::kBucket;
                msg += "try: --kv-host (KV in host pinned RAM), or --kv-q8, or ctx<=" + std::to_string(fit_ctx) + ".";
                throw std::runtime_error(msg);
            }
            fprintf(stderr,
                    "[gpu] preflight OK: KV device=%.2f GB, indexer=%.2f GB, graph reserve=%.2f GB, free=%.2f GB\n",
                    kv_dev / 1e9, idx_dev / 1e9, graph_res / 1e9, f0 / 1e9);
        }

        // --- stati e scratch
        I.st_conv.assign(NLm, nullptr);
        I.st_ssm.assign(NLm, nullptr);
        I.kcache.assign(NLm, nullptr);
        I.vcache.assign(NLm, nullptr);
        I.kq8.assign(NLm, nullptr);
        I.vq8.assign(NLm, nullptr);
        I.idx_raw.assign(NLm, nullptr);
        I.idx_pool.assign(NLm, nullptr);
        for (int il = 0; il < NLm; ++il) {
            if (h.recr(il)) {
                I.st_conv[il] = I.dalloc_f((size_t)(I.kc - 1) * I.conv_dim);
                I.st_ssm[il] = I.dalloc_f((size_t)NV * S * S);
            } else if (I.kv_q8) {
                // KV cache quantizzato per segment (head_dim): Q8 = 1 float scale + int8[head_dim] = head_dim+4 byte;
                // Q4 = 1 float scale + nibble[head_dim] = head_dim/2+4 byte (~6.5x less VRAM than fp32).
                const size_t nseg = (size_t)max_ctx * h.n_head_kv;
                const size_t nbytes = nseg * (size_t)I.kv_seg;
                if (kv_host) {
                    // Q8 + host: il KV quantizzato sta in RAM pinned+mappata (zero-copy via PCIe): ~3.7x meno RAM e meno
                    // traffico PCIe per token rispetto al KV fp32 in host.
                    void* dk = nullptr; void* dv = nullptr;
                    void* hk = hostalloc_mapped(nbytes, &dk); I.host_allocs.push_back(hk); memset(hk, 0, nbytes);
                    void* hv = hostalloc_mapped(nbytes, &dv); I.host_allocs.push_back(hv); memset(hv, 0, nbytes);
                    I.kq8[il] = (uint8_t*)dk;
                    I.vq8[il] = (uint8_t*)dv;
                    I.kv_host_bytes += 2 * nbytes;
                } else {
                    void* kp = dmalloc(nbytes); dzero(kp, nbytes); I.dev_allocs.push_back(kp);
                    void* vp = dmalloc(nbytes); dzero(vp, nbytes); I.dev_allocs.push_back(vp);
                    I.kq8[il] = (uint8_t*)kp;
                    I.vq8[il] = (uint8_t*)vp;
                }
                I.kv_q8_bytes += 2 * nbytes;
            } else if (kv_host) {
                // KV cache in host pinned RAM (zero-copy via PCIe): free VRAM, pay PCIe traffic per token.
                const size_t nkv = (size_t)max_ctx * I.kvd;
                I.kcache[il] = I.hostalloc_f(nkv);
                I.vcache[il] = I.hostalloc_f(nkv);
                I.kv_host_bytes += 2 * nkv * sizeof(float);
            } else {
                I.kcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
                I.vcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
            }
            // QSA indexer caches (full-attention layers only): raw key per token + pooled key per block.
            if (!h.recr(il) && I.qsa_on) {
                const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
                I.idx_raw[il] = I.dalloc_f((size_t)max_ctx * I.idx_dim);
                I.idx_pool[il] = I.dalloc_f((size_t)n_pool_cap * I.idx_dim);
                I.idx_bytes += (size_t)(max_ctx + n_pool_cap) * I.idx_dim * sizeof(float);
            }
        }
        if (h.ple_layer >= 0) {
            I.ple_L = (h.ple_conv_kernel - 1) * h.ple_ngram;
            I.ple_ring = I.dalloc_f((size_t)I.ple_L * HC);
            I.h_ple_emb.assign((size_t)h.ple_head_dim * h.ple_n_heads, 0.0f);
        }
        const int FF = h.n_ff_exp, FS = h.n_ff_shexp, NE = h.n_expert;
        I.d_emb = I.dalloc_f(E);       I.d_res = I.dalloc_f(HC);      I.d_xn = I.dalloc_f(HC);
        I.d_li = I.dalloc_f(h.hc_low_rank + h.hc);                      I.d_lo = I.dalloc_f(h.hc_low_rank);
        I.d_inj = I.dalloc_f(h.hc);    I.d_gate = I.dalloc_f(HC);     I.d_cur = I.dalloc_f(E);
        I.d_blk = I.dalloc_f(E);       I.d_qkvz = I.dalloc_f(I.conv_dim + I.val_dim);
        I.d_ba = I.dalloc_f(2 * NV);   I.d_beta = I.dalloc_f(NV);     I.d_g = I.dalloc_f(NV);
        I.d_conv = I.dalloc_f(I.conv_dim);                              I.d_o = I.dalloc_f(I.val_dim);
        I.d_fin = I.dalloc_f(I.val_dim);                                I.d_qf = I.dalloc_f(2 * I.qh);
        I.d_q = I.dalloc_f(I.qh);      I.d_gattn = I.dalloc_f(I.qh);  I.d_kraw = I.dalloc_f(I.kvd);
        I.d_vraw = I.dalloc_f(I.kvd);  I.d_att = I.dalloc_f(I.qh);    I.d_rl = I.dalloc_f(NE);
        I.d_hgu = I.dalloc_f((size_t)K * FF);                           I.d_oexp = I.dalloc_f((size_t)K * E);
        I.d_gs = I.dalloc_f(FS);       I.d_us = I.dalloc_f(FS);       I.d_osh = I.dalloc_f(E);
        I.d_sg = I.dalloc_f(1);
        I.d_pos = (int*)I.dalloc_f(1);
        I.d_ple_emb = I.dalloc_f(std::max<size_t>(1, I.h_ple_emb.size()));
        I.d_key = I.dalloc_f(HC);      I.d_value = I.dalloc_f(E);     I.d_gated = I.dalloc_f(HC);
        I.d_norm = I.dalloc_f(HC);     I.d_convp = I.dalloc_f(HC);    I.d_logits = I.dalloc_f(h.n_vocab);
        I.d_wts = I.dalloc_f((size_t)NLm * K);
        I.d_ids = (int*)I.dalloc_f((size_t)NLm * K);
        I.attn_ns = (max_ctx + gk::kAttnChunk - 1) / gk::kAttnChunk;
        I.d_pm = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pl = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pacc = I.dalloc_f((size_t)h.n_head * I.attn_ns * h.head_dim);
        // QSA indexer scratch: raw key (idx_dim), query (n_idx_h*idx_dim), score (n_pool_cap).
        if (I.qsa_on) {
            const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
            I.idx_pool_cap = n_pool_cap;   // grid fissa di k_idx_score (graph mode)
            I.d_iqraw = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);   // k_idx_q legge nh_i*D float
            I.d_iq = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);
            I.d_iscore = I.dalloc_f((size_t)n_pool_cap);
            // QSA stage 4/5: selection list + sparse attention scratch (sized by the CONSTANT ceiling
            // n_sel = kpool*(top_k/kpool) + kpool - 1, independent of max_ctx: that is the whole point
            // of the sparse path — the cost stops growing with the context.
            I.d_sel_pool = (int*)I.dalloc_f((size_t)gk::kSelMax);
            I.d_sel_cells = (int*)I.dalloc_f((size_t)gk::kSelMax);
            I.d_sel_n = (int*)I.dalloc_f(8);
            I.attn_ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
        }
        if (I.mtp_on) {
            I.d_tres = I.dalloc_f(HC);     I.d_men = I.dalloc_f(E);     I.d_mhn = I.dalloc_f(HC);
            I.d_meh = I.dalloc_f((size_t)2 * E * h.hc);                  I.d_mlogits = I.dalloc_f(h.n_vocab);
            I.h_tres.assign(HC, 0.0f);
            I.h_mlogits.assign(h.n_vocab, 0.0f);
        }
        I.h_emb.assign(E, 0.0f);
        I.h_logits.assign(h.n_vocab, 0.0f);
        I.h_wts.assign((size_t)NL * K, 0.0f);
        I.h_ids.assign((size_t)NL * K, 0);

        // --- esperti: i primi layer in VRAM, gli altri in host pinned+mappato (letti via PCIe)
        size_t budget;
        size_t f = 0, t = 0;
        dfree_info(&f, &t);
        // PCT semantics: expert_vram_pct = percent of TOTAL device VRAM for the experts.
        // The share is then capped by free VRAM minus margin (same margin as the auto path),
        // so an over-request is safe and never OOMs.
        bool explicit_share = expert_vram_pct >= 0.0;
        size_t share = 0;
        if (explicit_share) {
            double p = expert_vram_pct > 100.0 ? 100.0 : expert_vram_pct;
            share = (size_t)((double)t * p / 100.0);
        }
        // Q4_EXPERT_VRAM_GB: absolute cap in GB for the expert share. It was a DEAD KNOB: the daemon
        // sets it (tools/q4_serve.cpp) and the adaptive config parses it, but no getenv existed in
        // either forward, so test_promote.sh --expert-vram-gb 40 was silently ignored. Honour it now:
        // the GB cap wins over the percent (it is the more explicit request), and both are still
        // clamped by the free-minus-margin below, so an over-request never OOMs.
        {
            const char* genv = getenv("Q4_EXPERT_VRAM_GB");
            if (genv) {
                const double gb = atof(genv);
                if (gb >= 0.0) {
                    const size_t cap = (size_t)(gb * 1048576.0);
                    share = explicit_share ? (share > cap ? cap : share) : cap;
                    explicit_share = true;
                }
            }
        }
        {
            // margine lasciato libero DOPO gli esperti (contesto, moduli, display); override: Q4_VRAM_MARGIN_MB
            const char* env = getenv("Q4_VRAM_MARGIN_MB");
            size_t margin = (size_t)(env ? atoi(env) : 256) << 20;
            // Q4_GRAPH=1: cudaGraphInstantiateWithFlags serve extra device memory per bucket
            // (graph exec + internal scratch). Without headroom the instantiate OOMs. Reserve a
            // graph budget unless the user already raised the margin above it.
            if (I.graph_on) {
                const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
                const size_t gm = (size_t)(genv ? atoi(genv) : 1024) << 20;
                if (margin < gm) margin = gm;
            }
            size_t avail = f > margin ? f - margin : 0;
            budget = explicit_share ? (share < avail ? share : avail) : avail;
        }
        // If a calibration list is given, promote in VRAM ONLY the experts actually used; the rest
        // stay in host pinned (zero-copy via PCIe). Without a list, want = all (layer fallback).
        ExpertList elist;
        const bool has_list = !expert_list.empty();
        if (has_list) {
            if (!expert_list_load(expert_list, elist))
                throw std::runtime_error("cannot load expert list: " + expert_list);
            if (elist.n_layer != NL || elist.n_expert != NE)
                throw std::runtime_error("expert list dims mismatch (layer/expert)");
        }
        // Staging DMA del prefill: riserva 2 buffer (pari/dispari) tolti dal budget degli expert. Il buffer deve contenere
        // gli expert host del layer piu' "pesante": si simula il piazzamento (solo conteggi) e si itera, perche' riservare
        // VRAM sposta altri expert in host. Q4_STAGE=0 spegne, Q4_STAGE_MAX_MB = tetto per buffer (default 640).
        size_t stg_S = 0;
        {
            const char* es = getenv("Q4_STAGE");
            if (!I.bulk_vram && !(es && atoi(es) == 0)) {
                const char* cm = getenv("Q4_STAGE_MAX_MB");
                const size_t cap = (size_t)(cm ? atoi(cm) : 640) << 20;
                auto sim = [&](size_t b) -> size_t {
                    size_t used_s = 0, mx = 0;
                    for (int il = 0; il < NL; ++il) {
                        const Layer& Ls = m.layers[il];
                        const TensorInfo* ts[3] = {Ls.ffn_gate_exps, Ls.ffn_up_exps, Ls.ffn_down_exps};
                        size_t nwant = 0;
                        for (int e = 0; e < NE; ++e) nwant += has_list ? (elist.used[il][e] ? 1 : 0) : 1;
                        size_t hb = 0;
                        for (int k = 0; k < 3; ++k) {
                            const size_t per = (size_t)(ts[k]->nbytes / ts[k]->ne[2]);
                            const size_t room = b > used_s ? (b - used_s) / per : 0;
                            const size_t fit = std::min(nwant, room);
                            used_s += fit * per;
                            hb += ((size_t)NE - fit) * per;
                        }
                        mx = std::max(mx, hb);
                    }
                    return mx;
                };
                for (int it = 0; it < 3; ++it) {
                    const size_t b = budget > 2 * stg_S ? budget - 2 * stg_S : 0;
                    stg_S = std::min(sim(b), cap);
                    if (stg_S) stg_S += 768;   // margine per l'allineamento a 256 byte dei 3 tensori
                }
                budget = budget > 2 * stg_S ? budget - 2 * stg_S : 0;
            }
        }
        size_t used = 0;
        for (int il = 0; il < NLm; ++il) {
            const Layer& L = m.layers[il];
            Impl::LayerDev& D = I.ld[il];
            const TensorInfo* tt[3] = {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps};
            std::vector<uint8_t> want((size_t)NE, 0);
            if (has_list && il < NL) {   // il == NL (blocco MTP): nessuna calibrazione, prende cio' che resta del budget
                for (int e = 0; e < NE; ++e) want[e] = elist.used[il][e];
            } else {
                for (int e = 0; e < NE; ++e) want[e] = 1;
            }
            int n_dev_layer = 0, n_host_layer = 0;
            for (int k = 0; k < 3; ++k) {
                const int64_t per_expert = tt[k]->nbytes / tt[k]->ne[2];
                std::vector<const uint8_t*> tab((size_t)NE, nullptr);
                std::vector<int> hi_idx((size_t)NE, -1);   // index of expert e inside the packed host block (-1 = VRAM)
                if (I.bulk_vram) {
                    // bulk-upload --mmap: la tensor data e' gia' in VRAM (repointed by the single
                    // cudaMemcpyAsync). All experts device-resident: build the pointer table directly,
                    // no per-expert alloc/copy.
                    for (int e = 0; e < NE; ++e) tab[e] = tt[k]->data + (size_t)e * per_expert;
                    if (k == 0) { n_dev_layer = NE; n_host_layer = 0; }
                    I.exp_dev_bytes += tt[k]->nbytes;
                } else {
                    // Decide which experts of THIS tensor fit the VRAM budget (greedy by id).
                    // Q4_EXPERT_FILL=1 (default): after the listed experts, fill the REMAINING
                    // budget with unlisted ones. Q4_EXPERT_VRAM_PCT is the share reserved for
                    // experts: leaving it unused (list caps promotion) wastes ~16 GB of VRAM and
                    // keeps 16 GB of weights on the PCIe path (the 8 tok/s regression).
                    const bool expert_fill = I.expert_fill != 0;
                    std::vector<uint8_t> dev_slot((size_t)NE, 0);
                    size_t n_dev = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (want[e] && used + per_expert <= budget) { dev_slot[e] = 1; ++n_dev; used += per_expert; }
                    }
                    if (expert_fill) {
                        for (int e = 0; e < NE; ++e) {
                            if (!want[e] && used + per_expert <= budget) { dev_slot[e] = 1; ++n_dev; used += per_expert; }
                        }
                    }
                    // Count this layer by the ACTUAL placement of the gate tensor (k==0).
                    if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                    const size_t n_host = (size_t)NE - n_dev;
                    uint8_t* dev = nullptr;
                    uint8_t* host_devptr = nullptr;
                    if (n_dev) {
                        dev = (uint8_t*)dmalloc(n_dev * per_expert);
                        I.dev_allocs.push_back(dev);
                    }
                    uint8_t* hp = nullptr;
                    if (n_host) {
                        void* dptr = nullptr;
                        void* hptr = hostalloc_mapped(n_host * per_expert, &dptr);
                        hp = (uint8_t*)hptr;
                        I.host_allocs.push_back(hptr);
                        host_devptr = (uint8_t*)dptr;
                    }
                    size_t di = 0, hi = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (dev_slot[e]) {
                            h2d(dev + di * per_expert, tt[k]->data + (size_t)e * per_expert, per_expert);
                            tab[e] = dev + di * per_expert;
                            ++di;
                            I.exp_dev_bytes += per_expert;
                        } else {
                            memcpy(host_devptr + hi * per_expert, tt[k]->data + (size_t)e * per_expert, per_expert);
                            tab[e] = host_devptr + hi * per_expert;
                            hi_idx[e] = (int)hi;
                            ++hi;
                            I.exp_host_bytes += per_expert;
                        }
                    }
                    D.exp_src[k] = tt[k]->data;
                    D.exp_per[k] = per_expert;
                    D.exp_dev[k] = dev;
                    D.exp_host[k] = hp;
                    D.exp_slot[k] = std::move(dev_slot);
                    D.exp_hi[k] = std::move(hi_idx);   // selective decode staging: source slot of each host expert
                }
                const uint8_t** dt = (const uint8_t**)dmalloc(NE * sizeof(void*));
                I.dev_allocs.push_back((void*)dt);
                h2d((void*)dt, tab.data(), NE * sizeof(void*));
                if (k == 0) D.gtab = dt; else if (k == 1) D.utab = dt; else D.dtab = dt;
            }
            D.tg = (int)tt[0]->type; D.tu = (int)tt[1]->type; D.td = (int)tt[2]->type;
            D.rbg = dtype_row_bytes(tt[0]->type, tt[0]->ne[0]);
            D.rbu = dtype_row_bytes(tt[1]->type, tt[1]->ne[0]);
            D.rbd = dtype_row_bytes(tt[2]->type, tt[2]->ne[0]);
            if (n_dev_layer) ++I.n_res;
            if (n_host_layer) ++I.n_spill;
        }
        if (stg_S) I.stg_init_(stg_S);
        I.reset_states_();
    } catch (...) {
        delete p_;
        p_ = nullptr;
        throw;
    }
}

GpuForward::~GpuForward() { delete p_; }

void GpuForward::reset() { p_->reset_states_(); }
int GpuForward::pos() const { return p_->pos; }

// ---------------------------------------------------------------------- rebalance_experts
// Runtime expert promotion: given a new ExpertList (most-used experts), move experts between
// VRAM and host pinned RAM. Frees old blocks, allocates new ones, copies data from the
// original GGUF source, updates pointer tables. Skips bulk_vram (--mmap) mode.
void GpuForward::rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority) {
    Impl& I = *p_;
    if (I.bulk_vram) return;  // all in VRAM, nothing to rebalance
    I.stg_sync_();            // lo staging legge i blocchi host che stiamo per liberare
    // Diagnostica: GB di expert in VRAM/host e tipo dei puntatori nelle tabelle gtab/utab/dtab.
    auto rebalance_report_ = [&](const char* when) {
        const int NE_ = I.h.n_expert;
        const int NLm_ = I.h.n_layer + (I.mtp_on ? 1 : 0);
        long n_dev = 0, n_host = 0, n_pageable = 0, n_other = 0;
        (void)NE_; (void)NLm_; (void)n_dev; (void)n_host; (void)n_pageable; (void)n_other;
#ifdef Q4_CUDA_EMU
        fprintf(stderr, "[promote] %s: expert VRAM=%.2f GB, host=%.2f GB\n", when, I.exp_dev_bytes / 1e9, I.exp_host_bytes / 1e9);
#else
        std::vector<const uint8_t*> tab((size_t)NE_);
        for (int il = 0; il < NLm_; ++il) {
            auto& D = I.ld[il];
            const uint8_t** tabs[3] = {D.gtab, D.utab, D.dtab};
            for (int k = 0; k < 3; ++k) {
                if (!tabs[k] || D.exp_per[k] == 0) continue;
                d2h(tab.data(), (const void*)tabs[k], NE_ * sizeof(void*));
                for (int e = 0; e < NE_; ++e) {
                    cudaPointerAttributes a;
                    if (cudaPointerGetAttributes(&a, tab[e]) != cudaSuccess) { cudaGetLastError(); ++n_pageable; continue; }
                    if (a.type == cudaMemoryTypeDevice) ++n_dev;
                    else if (a.type == cudaMemoryTypeHost) ++n_host;
                    else if (a.type == cudaMemoryTypeManaged) ++n_other;
                    else ++n_pageable;
                }
            }
        }
        fprintf(stderr, "[promote] %s: expert VRAM=%.2f GB, host=%.2f GB | puntatori: device=%ld host-registrato=%ld non-registrato=%ld altro=%ld\n",
                when, I.exp_dev_bytes / 1e9, I.exp_host_bytes / 1e9, n_dev, n_host, n_pageable, n_other);
#endif
    };
    const Hparams& h = I.h;
    const int NL = h.n_layer, NE = h.n_expert;
    const int NLm = NL + (I.mtp_on ? 1 : 0);
    // recompute budget
    size_t budget;
    size_t f = 0, t = 0;
    dfree_info(&f, &t);
    // FIX: gli expert gia' residenti in VRAM sono contati come "non liberi" da dfree_info, ma qui vengono
    // liberati e riallocati layer per layer. Il costruttore calcola il budget PRIMA di allocarli: per avere
    // lo stesso budget va riaggiunto cio' che occupano ora. Senza questo, avail ~ 0 e quasi tutti gli expert
    // vengono retrocessi in host (letti via PCIe).
    f += I.exp_dev_bytes;
    rebalance_report_("prima");
    // PCT semantics: percent of TOTAL device VRAM for the experts, capped by free-minus-margin.
    // Must match the constructor formula EXACTLY, otherwise the first rebalance moves experts that
    // the ctor would never have promoted (and demotes ones it did).
    bool explicit_share = I.expert_vram_pct >= 0.0;
    size_t share = 0;
    if (explicit_share) {
        double p = I.expert_vram_pct > 100.0 ? 100.0 : I.expert_vram_pct;
        share = (size_t)((double)t * p / 100.0);
    }
    {
        // Q4_EXPERT_VRAM_GB: same absolute cap as the ctor (the GB cap wins over the percent).
        const char* genv2 = getenv("Q4_EXPERT_VRAM_GB");
        if (genv2) {
            const double gb = atof(genv2);
            if (gb >= 0.0) {
                const size_t cap = (size_t)(gb * 1048576.0);
                share = explicit_share ? (share > cap ? cap : share) : cap;
                explicit_share = true;
            }
        }
    }
    {
        const char* env = getenv("Q4_VRAM_MARGIN_MB");
        size_t margin = (size_t)(env ? atoi(env) : 256) << 20;
        if (I.graph_on) {
            const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
            const size_t gm = (size_t)(genv ? atoi(genv) : 1024) << 20;
            if (margin < gm) margin = gm;
        }
        size_t avail = f > margin ? f - margin : 0;
        budget = explicit_share ? (share < avail ? share : avail) : avail;
    }
    // subtract non-expert device usage already accounted (dense weights, states, etc.)
    // The constructor budget was computed BEFORE expert allocation, so we use the same formula.
    // However, we must subtract what's already used by non-expert device allocations.
    // The free VRAM now already accounts for those, so dfree_info gives us the correct remaining.
    size_t used = 0;
    I.exp_dev_bytes = 0;
    I.exp_host_bytes = 0;
    I.n_res = 0;
    I.n_spill = 0;
    for (int il = 0; il < NLm; ++il) {
        Impl::LayerDev& D = I.ld[il];
        int n_dev_layer = 0, n_host_layer = 0;
        for (int k = 0; k < 3; ++k) {
            const int64_t per_expert = D.exp_per[k];
            if (per_expert == 0) continue;  // no experts in this layer
            // determine want
            std::vector<uint8_t> want((size_t)NE, 0);
            if (il < NL) {
                for (int e = 0; e < NE; ++e) want[e] = elist.used[il][e];
            } else {
                for (int e = 0; e < NE; ++e) want[e] = 1;
            }
            // compute new dev_slot: sort by priority (usage count desc), then greedy fill
            std::vector<uint8_t> new_slot((size_t)NE, 0);
            size_t n_dev = 0;
            {
                std::vector<int> order((size_t)NE);
                for (int e = 0; e < NE; ++e) order[e] = e;
                // sort: want first, then by priority desc
                const std::vector<int>& pri = (il < (int)priority.size()) ? priority[il] : std::vector<int>();
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (want[a] != want[b]) return want[a] > want[b];
                    int pa = (!pri.empty() && a < (int)pri.size()) ? pri[a] : 0;
                    int pb = (!pri.empty() && b < (int)pri.size()) ? pri[b] : 0;
                    if (pa != pb) return pa > pb;
                    return a < b;
                });
                // Same fill rule as the ctor: listed first (sort priority), then unlisted if
                // Q4_EXPERT_FILL=1 (default) and the budget still has room.
                const bool fill = I.expert_fill != 0;
                for (int e : order) {
                    if ((want[e] || fill) && used + (size_t)per_expert <= budget) {
                        new_slot[e] = 1;
                        ++n_dev;
                        used += (size_t)per_expert;
                    }
                }
            }
            const size_t n_host = (size_t)NE - n_dev;
            // check if placement changed
            bool changed = false;
            for (int e = 0; e < NE; ++e) {
                if (D.exp_slot[k][e] != new_slot[e]) { changed = true; break; }
            }
            if (!changed) {
                // same placement: just account bytes (exp_hi stays valid: nothing moved)
                if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                I.exp_dev_bytes += n_dev * (size_t)per_expert;
                I.exp_host_bytes += n_host * (size_t)per_expert;
                continue;
            }
            // free old blocks
            if (D.exp_dev[k]) { I.release(D.exp_dev[k]); D.exp_dev[k] = nullptr; }
            if (D.exp_host[k]) {
                void* old = D.exp_host[k];
                I.host_allocs.erase(std::remove(I.host_allocs.begin(), I.host_allocs.end(), old), I.host_allocs.end());
                hostfree(old);
                D.exp_host[k] = nullptr;
            }
            // allocate new blocks
            uint8_t* dev = nullptr;
            uint8_t* hp = nullptr;
            uint8_t* host_devptr = nullptr;
            if (n_dev) {
                dev = (uint8_t*)dmalloc(n_dev * (size_t)per_expert);
                I.dev_allocs.push_back(dev);
            }
            if (n_host) {
                void* dptr = nullptr;
                void* hptr = hostalloc_mapped(n_host * (size_t)per_expert, &dptr);
                hp = (uint8_t*)hptr;
                I.host_allocs.push_back(hptr);
                host_devptr = (uint8_t*)dptr;
            }
            // copy data from original source to new locations
            std::vector<const uint8_t*> tab((size_t)NE, nullptr);
            std::vector<int> hi_idx((size_t)NE, -1);   // index of expert e inside the packed host block (-1 = VRAM)
            size_t di = 0, hi = 0;
            for (int e = 0; e < NE; ++e) {
                const uint8_t* src = D.exp_src[k] + (size_t)e * per_expert;
                if (new_slot[e]) {
                    h2d(dev + di * per_expert, src, (size_t)per_expert);
                    tab[e] = dev + di * per_expert;
                    ++di;
                } else {
                    memcpy(host_devptr + hi * per_expert, src, (size_t)per_expert);
                    tab[e] = host_devptr + hi * per_expert;
                    hi_idx[e] = (int)hi;
                    ++hi;
                }
            }
            // update pointer table in-place (reuse existing device allocation)
            const uint8_t** dt = (k == 0) ? D.gtab : (k == 1) ? D.utab : D.dtab;
            h2d((void*)dt, tab.data(), NE * sizeof(void*));
            // store new tracking
            D.exp_dev[k] = dev;
            D.exp_host[k] = hp;
            D.exp_slot[k] = std::move(new_slot);
            D.exp_hi[k] = std::move(hi_idx);
            if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
            I.exp_dev_bytes += n_dev * (size_t)per_expert;
            I.exp_host_bytes += n_host * (size_t)per_expert;
        }
        if (n_dev_layer) ++I.n_res;
        if (n_host_layer) ++I.n_spill;
    }
    I.stg_build_();           // nuovi offset e tabelle alternative (i buffer di staging restano quelli del costruttore)
    fprintf(stderr, "[promote] budget=%.2f GB (free+residenti=%.2f GB, margin incl.)\n", budget / 1e9, f / 1e9);
    rebalance_report_("dopo");
}

void GpuForward::qsa_get_score(int il, float* out, int* n) const {
    (void)il;   // d_iscore e' scratch condiviso: contiene lo score dell'ULTIMO layer full eseguito (con MTP attivo,
                // dopo una mtp_step contiene invece quello del blocco di draft: leggere PRIMA di chiamarla)
    const Impl& I = *p_;
    if (!I.qsa_on || I.pos <= 0) { *n = 0; return; }
    const int kp = I.idx_kpool;
    const int np = (I.pos - 1 + kp) / kp;   // step() ha gia' incrementato pos: il kernel ha usato pos-1
    *n = np;
    d2h(out, I.d_iscore, (size_t)np * sizeof(float));
}

GpuForward::Stats GpuForward::stats() const {
    Stats st;
    st.layers_resident = p_->n_res;
    st.layers_spilled = p_->n_spill;
    st.n_layer = p_->h.n_layer;
    st.n_expert = p_->h.n_expert;
    st.expert_vram_gb = p_->exp_dev_bytes / 1e9;
    st.expert_pinned_gb = p_->exp_host_bytes / 1e9;
    st.dense_vram_gb = p_->dense_bytes / 1e9;
    st.kv_host_gb = p_->kv_host_bytes / 1e9;
    st.kv_q8_gb = p_->kv_q8_bytes / 1e9;
    st.kv_q8 = p_->kv_q8;
    st.kv_q4 = p_->kv_q4;
    return st;
}

const float* GpuForward::step(int token, bool want_logits) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    if (token < 0 || token >= h.n_vocab) throw std::runtime_error("token fuori vocabolario");
    if (I.pos >= I.max_ctx) throw std::runtime_error("contesto pieno (max_ctx)");
    const int K = h.n_expert_used;

    dequant_tensor_row(*I.m.tok_embd, token, I.h_emb.data());
    h2d(I.d_emb, I.h_emb.data(), (size_t)I.E * sizeof(float));
    if (h.ple_layer >= 0) I.ple_gather(token);

    // capacita' della shared dei punteggi di k_attn_decode: con graph fissa per bucket di 256 posizioni (il graph e'
    // catturato una volta per bucket), altrimenti esattamente pos+1 come prima
    I.scap = I.graph_on ? std::min(I.max_ctx, (I.pos / Impl::kBucket + 1) * Impl::kBucket) : I.pos + 1;
    if (I.graph_on) h2d(I.d_pos, &I.pos, sizeof(int));

#ifndef Q4_CUDA_EMU
    if (I.graph_on && !on_layer) I.run_graph(want_logits);
    else
#endif
        I.body(on_layer ? &on_layer : nullptr, want_logits);
    // want_logits=false (prefill): niente testa LM ne' d2h dei logits. NB: senza d2h bloccante il token
    // non ha sync; l'ordine sullo stream di default e' comunque garantito dai lanci/copie successivi.
    if (want_logits)
        d2h(I.h_logits.data(), I.d_logits, (size_t)h.n_vocab * sizeof(float));   // unico sync per token

    if (on_route) {
        d2h(I.h_ids.data(), I.d_ids, I.h_ids.size() * sizeof(int32_t));
        d2h(I.h_wts.data(), I.d_wts, I.h_wts.size() * sizeof(float));
        for (int il = 0; il < h.n_layer; ++il) on_route(il, I.h_ids.data() + (size_t)il * K, I.h_wts.data() + (size_t)il * K, K);
    }
    if (I.mtp_on) d2d(I.d_tres, I.d_res, (size_t)I.HC * sizeof(float));   // residuo del tronco per il draft MTP
    I.prev2 = I.prev1;
    I.prev1 = token;
    ++I.pos;
    return want_logits ? I.h_logits.data() : nullptr;
}

// ---------------------------------------------------------------------- MTP
bool GpuForward::mtp_available() const { return p_->mtp_on; }
int GpuForward::mtp_pos() const { return p_->mtp_pos; }
bool GpuForward::save_state() { return p_->save_state_(); }
bool GpuForward::restore_state(int n) { return p_->restore_state_(n); }
size_t GpuForward::state_bytes() const {
return p_->state_floats() * sizeof(float); }
bool GpuForward::state_get(StateBlob& out) { return p_->state_get_(out); }
bool GpuForward::state_put(const StateBlob& in) { return p_->state_put_(in); }
void GpuForward::mtp_reset() {
    // la cache di draft non va azzerata: le posizioni > mtp_pos non vengono lette
    p_->mtp_pos = 0;
}
const float* GpuForward::trunk_res() {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("trunk_res: Q4_MTP_GPU non attivo");
    d2h(I.h_tres.data(), I.d_tres, (size_t)I.HC * sizeof(float));
    return I.h_tres.data();
}
const float* GpuForward::mtp_step(int token, const float* trunk_res_hc) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("MTP non attivo (serve Q4_MTP_GPU=1 e un modello col blocco nextn)");
    if (trunk_res_hc && trunk_res_hc != I.h_tres.data()) h2d(I.d_tres, trunk_res_hc, (size_t)I.HC * sizeof(float));
    return I.mtp_run(token);
}

// Warm-up della K/V di draft senza testa LM ne' d2h dei logits. res: come mtp_step (nullptr = copia gia' sul device).
void GpuForward::mtp_warm(int token, const float* trunk_res_hc) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("MTP non attivo (serve Q4_MTP_GPU=1 e un modello col blocco nextn)");
    if (trunk_res_hc && trunk_res_hc != I.h_tres.data()) h2d(I.d_tres, trunk_res_hc, (size_t)I.HC * sizeof(float));
    I.mtp_run(token, false);
}

void GpuForward::test_matvec(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y) {
    const int64_t K = w.ne[0], rb = dtype_row_bytes(w.type, K);
    uint8_t* dw = (uint8_t*)dmalloc((size_t)(nrows * rb));
    float* dx = (float*)dmalloc((size_t)K * sizeof(float));
    float* dy = (float*)dmalloc((size_t)nrows * sizeof(float));
    h2d(dw, w.data + row0 * rb, (size_t)(nrows * rb));
    h2d(dx, x, (size_t)K * sizeof(float));
    const int nl = pick_nl((int)w.type, (int)K), rpb = (kMvBlock / 32) * (32 / nl);
    Q4_LAUNCH(gk::k_matvec, cdiv(nrows, rpb), kMvBlock, xs_bytes((int)K), (int)w.type, dw, rb, (int)K, (int)nrows, dx, dy, nl);
    d2h(y, dy, (size_t)nrows * sizeof(float));
    dfree(dw);
    dfree(dx);
    dfree(dy);
}
}  // namespace q4
