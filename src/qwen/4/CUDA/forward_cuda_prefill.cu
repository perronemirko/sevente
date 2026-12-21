// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_prefill.cu - batched prefill (port from Strata): pb_* scratch + GpuForward::prefill().
#include "forward_cuda.h"
#include "cuda_rt.h"
#include "dequant.h"
#include "ops.h"
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <future>
#include <thread>
#include <map>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
#include "forward_cuda_impl.h"
namespace q4 {
// ---------------------------------------------------------------------- prefill (batched prompt, port from Strata)
// Process a chunk of prompt tokens at once: batched matvec for projections, sequential
// for DeltaNet state / causal attention / PLE. One sync at the end (last token's logits).
// chunk_size: internal chunk (0 = auto from Q4_PREFILL_CHUNK or 256).
// Expert streaming ring (port da Strata): expert non resident in VRAM, DMA pinned RAM -> device.
// Env: Q4_PF_RING (num expert in the ring, 0=disattiva; 1 slot = 1 expert), Q4_PF_RING_BUDGET (MB,
// override auto), Q4_PF_STREAM_MIN (token floor, override auto).
const float* GpuForward::prefill(const int* tokens, int n, bool want_logits, int chunk_size) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    if (n <= 0) return nullptr;
    if (I.pos + n > I.max_ctx) throw std::runtime_error("prefill: context overflow");

    // chunk size: env Q4_PREFILL_CHUNK or param or default 256
    static const int env_chunk = [] { const char* e = getenv("Q4_PREFILL_CHUNK"); return e ? atoi(e) : 0; }();
    const int CS_req = env_chunk > 0 ? env_chunk : (chunk_size > 0 ? chunk_size : 256);
    // tetto 1536: oltre, il MoE raggruppato non entra piu' nella shared (T*K*4 <= 48 KB) e si cade nel percorso lento
    const int CS = std::min(CS_req, 1536);
    if (CS != CS_req) { static bool w = false; if (!w) { w = true; fprintf(stderr, "[prefill] chunk %d ridotto a %d (tetto)\n", CS_req, CS); } }

    // Expert streaming ring: init lazy al primo prefill.
    // Q4_PF_RING = num expert in the ring (unit: expert; 1 slot = 1 expert). Q4_PF_RING_BUDGET
    // e Q4_PF_STREAM_MIN automanticamete tarati from that count; setta them only to override.
    static const int ring_experts_env = [] { const char* e = getenv("Q4_PF_RING"); return e ? atoi(e) : 0; }();
    static const int ring_budget_ovr = [] { const char* e = getenv("Q4_PF_RING_BUDGET"); return e ? atoi(e) : 0; }();
    static const int64_t stream_floor_ovr = [] { const char* e = getenv("Q4_PF_STREAM_MIN"); return e ? atoll(e) : 0; }();
    
    if (!I.exp_ring_on && !I.ring_init_done && ring_experts_env > 0) {
        I.ring_init_done = true;  // attempt only one time: no retry each prefill on OOM
        // Ring attivo: calcola expert_bytes dal primo layer
        const Layer& L0 = I.m.layers[0];
        size_t expert_bytes = L0.expert_bytes();
        if (expert_bytes == 0) {
            fprintf(stderr, "[prefill] expert ring: expert_bytes=0, ring disattiva\n");
        } else {
        // Auto-calibration from expert count: budget = expert * expert_bytes (exact fit),
        // stream_floor = slot * K (max chunk T with T*K activation all in slot, no LRU eviction).
        // Q4_PF_RING_BUDGET / Q4_PF_STREAM_MIN override only if explicitly set.
        const int k_act = h.n_expert_used > 0 ? h.n_expert_used : 1;
        const int slots_req = std::min(ring_experts_env, 1024);  // cap 1024 (Strata max)
        uint64_t budget_bytes = (uint64_t)slots_req * (uint64_t)expert_bytes;
        if (ring_budget_ovr > 0 && ((uint64_t)ring_budget_ovr << 20) < budget_bytes) {
            budget_bytes = (uint64_t)ring_budget_ovr << 20;
        }
        I.ring_budget_mb = (int)((budget_bytes + ((1ULL << 20) - 1)) >> 20);
        int64_t auto_floor = (int64_t)std::min(slots_req, (int)(budget_bytes / expert_bytes)) * (int64_t)k_act;
        I.stream_floor = (stream_floor_ovr > 0) ? stream_floor_ovr : std::max<int64_t>(auto_floor, 1);
        
        // Calcola quanti slot il budget può sostenere
        int max_slots_by_budget = (int)(budget_bytes / expert_bytes);
        
        // Limita expert count al budget disponibile
        int effective_slots = std::min(slots_req, max_slots_by_budget);
        if (effective_slots < ring_experts_env) {
            fprintf(stderr, "[prefill] expert ring: Q4_PF_RING=%d limitato a %d slot dal budget %d MB (expert_bytes=%zu)\n",
                    ring_experts_env, effective_slots, I.ring_budget_mb, expert_bytes);
        }
        
        // Init ring con expert/layer count per mapping expert->slot
        if (I.exp_ring.init(effective_slots, expert_bytes, budget_bytes, h.n_expert, h.n_layer)) {
            I.exp_ring_on = true;
            fprintf(stderr, "[prefill] expert ring: %d expert (%d slot), %d MB budget, stream_floor=%lld (K=%d), experts=%d, layers=%d\n",
                    I.exp_ring.ring_slots, I.exp_ring.ring_slots, I.ring_budget_mb,
                    (long long)I.stream_floor, k_act, h.n_expert, h.n_layer);
        } else {
            fprintf(stderr, "[prefill] expert ring: init fallito (OOM?)\n");
        }
        }  // end expert_bytes guard
    }

    const int E = I.E, HC = I.HC, K = h.n_expert_used, NL = h.n_layer;
    const int FF = h.n_ff_exp, FS = h.n_ff_shexp, NE = h.n_expert;
    const int NV = h.ssm_dt_rank, S = h.ssm_state;
    const int conv_dim = I.conv_dim, val_dim = I.val_dim;
    const int qh = I.qh, kvd = I.kvd;
    const int hc_lr = h.hc_low_rank;

    // Percorsi paralleli sui token (default ON): un lancio per chunk invece di uno per token. Q4_PF_HC / Q4_PF_DN / Q4_PF_ATT=0
    // ripristinano il ciclo per token originale (oracolo di confronto e bisect). HC e DN sono bit-identici al vecchio percorso;
    // l'attention usa softmax online (stessa matematica, ordine di somma diverso dallo split-K: differenze ~1e-7 relative).
    static const bool pf_hc_env = [] { const char* e = getenv("Q4_PF_HC"); return !e || atoi(e) != 0; }();
    static const bool pf_dn_env = [] { const char* e = getenv("Q4_PF_DN"); return !e || atoi(e) != 0; }();
    static const bool pf_att_env = [] { const char* e = getenv("Q4_PF_ATT"); return !e || atoi(e) != 0; }();
    const bool pf_hc = pf_hc_env;
    const bool pf_dn = pf_dn_env && S % 32 == 0 && S <= 256 && I.kc >= 2 && I.kc - 1 <= 7;
    const int pf_G = h.n_head_kv > 0 ? h.n_head / h.n_head_kv : 0;
    // attention a tile (flash, esatta FP32): Q4_PF_FLASH=0 torna ai kernel k_attn_pf*. Serve G | 64, head_dim 128 o 256.
    // Q4_PF_FLASH=2: stesso flash con tensor core (mma fp16, accumulo FP32).
    static const int pf_flash_mode = [] { const char* e = getenv("Q4_PF_FLASH"); return e ? atoi(e) : 1; }();
    const bool pf_flash_env = pf_flash_mode != 0;
    const bool pf_flash = pf_flash_env && pf_G >= 1 && pf_G <= gk::kMaxG && (gk::kFlBR % pf_G) == 0 &&
                          (h.head_dim == 256 || h.head_dim == 128) && (!I.kv_q8 || I.kv_seg % 4 == 0);
#ifdef Q4_CUDA_EMU
    const bool pf_tc = false;
#define Q4_TC_LAUNCH(...) ((void)0)
#else
    const bool pf_tc = pf_flash && pf_flash_mode == 2;
#define Q4_TC_LAUNCH(...) Q4_LAUNCH(__VA_ARGS__)
#endif
    {
        static bool fl_once = false;
        if (!fl_once) { fl_once = true; fprintf(stderr, "[attn] prefill flash=%d tensor-core=%d (G=%d head_dim=%d kv_q8=%d)\n", (int)pf_flash, (int)pf_tc, pf_G, h.head_dim, (int)I.kv_q8); }
    }
    const bool pf_att = pf_att_env && pf_G >= 1 && pf_G <= gk::kMaxG && h.n_head % h.n_head_kv == 0 && h.head_dim % 4 == 0 &&
                        (!I.kv_q8 || I.kv_seg % 4 == 0) &&
                        (size_t)(pf_G * (gk::kAttnChunk + 2 * h.head_dim) + 32) * sizeof(float) <= 48 * 1024;
    {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[prefill] parallelo sui token: hc=%d dn=%d att=%d (Q4_PF_HC/Q4_PF_DN/Q4_PF_ATT=0 per il percorso per-token)\n",
                    (int)pf_hc, (int)pf_dn, (int)pf_att);
        }
    }
    // kernel HC su T token: un lancio (pf_hc) oppure il ciclo per token originale
    auto hc_rmsnorm = [&](const float* nw, int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_rmsnorm_gb, dim3(h.hc, T), kSmBlock, gk::kRed, I.pb_res, nw, I.pb_xn, E, E, h.rms_eps);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed,
                          I.pb_res + (size_t)t * HC, nw, I.pb_xn + (size_t)t * HC, E, E, h.rms_eps);
        }
    };
    auto hc_lo_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_lo_b, T, kSmBlock, 0, I.pb_li, I.pb_lo, I.pb_inj, hc_lr, h.hc, 1.0f / (float)h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, I.pb_li + (size_t)t * (hc_lr + h.hc),
                          I.pb_lo + (size_t)t * hc_lr, I.pb_inj + (size_t)t * h.hc,
                          hc_lr, h.hc, 1.0f / (float)h.hc);
        }
    };
    auto hc_mix_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_mix_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_xn, I.pb_gate, I.pb_cur, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0,
                          I.pb_xn + (size_t)t * HC, I.pb_gate + (size_t)t * HC,
                          I.pb_cur + (size_t)t * E, E, h.hc);
        }
    };
    auto hc_combine_all = [&](int T) {
        if (pf_hc) {
            Q4_LAUNCH(gk::k_hc_combine_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_res, I.pb_blk, I.pb_inj, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_hc_combine, cdiv(E, kSmBlock), kSmBlock, 0,
                          I.pb_res + (size_t)t * HC, I.pb_blk + (size_t)t * E,
                          I.pb_inj + (size_t)t * h.hc, E, h.hc);
        }
    };

    // Proiezione batched Y[t][r] = W[r].X[t]. GEMM a tile se applicabile, altrimenti il vecchio k_matvec_batch.
    // Q4_PF_GEMM=0 ripristina sempre il vecchio percorso. Il GEMM NON e' bit-identico a row_dot (ordine di somma e
    // dequant diversi): attese differenze ~1e-6 relative.
    static const bool pf_gemm_env = [] { const char* e = getenv("Q4_PF_GEMM"); return !e || atoi(e) != 0; }();
    auto mvb = [&](const Dev& w, const float* x, float* y, int Kd, int rows, int T) {
        bool use_gemm = pf_gemm_env && T >= 16 && rows >= 16 && (Kd % 32) == 0 && (((uintptr_t)x & 15) == 0);
        switch (w.type) {
            case 0: case 1: case 30: case 8: case 20: break;
            case 2: case 3: case 6: case 7: case 9: break;
            case 12: case 13: case 14: if (Kd % 256 != 0) use_gemm = false; break;
            case 11: case 21: case 23: if (Kd % 256 != 0) use_gemm = false; break;
            default: use_gemm = false; break;
        }
        if (use_gemm) {
            Q4_LAUNCH(gk::k_gemm_batch, dim3(cdiv(T, gk::kGemmBT), cdiv(rows, gk::kGemmBR)), gk::kGemmThreads,
                      gk::kGemmSmem, w.type, w.p, w.rb, Kd, rows, x, y, T);
        } else {
            const int nl = pick_nl(w.type, Kd);
            const int rpb = (kMvBlock / 32) * (32 / nl);
            Q4_LAUNCH(gk::k_matvec_batch, dim3(cdiv(rows, rpb), T), kMvBlock, xs_bytes(Kd),
                      w.type, w.p, w.rb, Kd, rows, x, y, T, nl);
        }
    };

    // ---- profilo del prefill (Q4_PF_PROF=1): sincronizza a ogni sezione (piu' lento): serve solo a misurare ----
    static const bool pf_prof = [] { const char* e = getenv("Q4_PF_PROF"); return e && atoi(e) != 0; }();
    std::map<std::string, double> prof_acc;
    auto prof_t = std::chrono::steady_clock::now();
    auto prof_begin = [&]() { if (pf_prof) { dsync(); prof_t = std::chrono::steady_clock::now(); } };
    auto prof_end = [&](const char* name) {
        if (!pf_prof) return;
        dsync();
        prof_acc[name] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_t).count();
    };

    // batched scratch: allocate once, reuse across chunks
    // layout: [CS * size] for each buffer
    if (I.pb_alloc && I.pb_cs < CS) {
        float* pp_list[] = {I.pb_emb,I.pb_res,I.pb_xn,I.pb_cur,I.pb_blk,I.pb_li,I.pb_lo,I.pb_inj,I.pb_gate,I.pb_qkvz,I.pb_ba,I.pb_beta,I.pb_g,I.pb_conv,I.pb_o,I.pb_fin,I.pb_qf,I.pb_q,I.pb_gattn,I.pb_kraw,I.pb_vraw,I.pb_att,I.pb_rl,I.pb_hgu,I.pb_oexp,I.pb_gs,I.pb_us,I.pb_osh,I.pb_sg,I.pb_wts,I.pb_ple,I.pb_pm,I.pb_pl,I.pb_pacc};
        for (int i = 0; i < 34; ++i) I.release(pp_list[i]);
        I.release(I.pb_ids);
        I.release(I.pb_moe);
        I.pb_moe = nullptr;
        // QSA per-token: i buffer dipendono da CS (n_pool_cap/B) -> reallocated al prossimo prefill.
        I.release(I.pb_iqraw); I.pb_iqraw = nullptr;
        I.release(I.pb_iq);    I.pb_iq = nullptr;
        I.release(I.pb_iscore); I.pb_iscore = nullptr;
        I.release(I.pb_sel_pool); I.pb_sel_pool = nullptr;
        I.release(I.pb_sel_cells); I.pb_sel_cells = nullptr;
        I.release(I.pb_sel_n); I.pb_sel_n = nullptr;
        I.qsa_b = 0;
        I.pb_alloc = false; I.pb_cs = 0;
    }
    if (!I.pb_alloc || I.pb_cs < CS) {
        auto palloc = [&](size_t n) -> float* {
            void* p = dmalloc(n * sizeof(float));
            I.dev_allocs.push_back(p);
            return (float*)p;
        };
        auto palloc_i = [&](size_t n) -> int* {
            void* p = dmalloc(n * sizeof(int));
            I.dev_allocs.push_back(p);
            return (int*)p;
        };
        I.pb_emb   = palloc((size_t)CS * E);
        I.pb_res   = palloc((size_t)CS * HC);
        I.pb_xn    = palloc((size_t)CS * HC);
        I.pb_cur   = palloc((size_t)CS * E);
        I.pb_blk   = palloc((size_t)CS * E);
        I.pb_li    = palloc((size_t)CS * (hc_lr + h.hc));
        I.pb_lo    = palloc((size_t)CS * hc_lr);
        I.pb_inj   = palloc((size_t)CS * h.hc);
        I.pb_gate  = palloc((size_t)CS * HC);
        I.pb_qkvz  = palloc((size_t)CS * (conv_dim + val_dim));
        I.pb_ba    = palloc((size_t)CS * 2 * NV);
        I.pb_beta  = palloc((size_t)CS * NV);
        I.pb_g     = palloc((size_t)CS * NV);
        I.pb_conv  = palloc((size_t)CS * conv_dim);
        I.pb_o     = palloc((size_t)CS * val_dim);
        I.pb_fin   = palloc((size_t)CS * val_dim);
        I.pb_qf    = palloc((size_t)CS * 2 * qh);
        I.pb_q     = palloc((size_t)CS * qh);
        I.pb_gattn = palloc((size_t)CS * qh);
        I.pb_kraw  = palloc((size_t)CS * kvd);
        I.pb_vraw  = palloc((size_t)CS * kvd);
        I.pb_att   = palloc((size_t)CS * qh);
        I.pb_rl    = palloc((size_t)CS * NE);
        I.pb_hgu   = palloc((size_t)CS * K * FF);
        I.pb_oexp  = palloc((size_t)CS * K * E);
        I.pb_gs    = palloc((size_t)CS * FS);
        I.pb_us    = palloc((size_t)CS * FS);
        I.pb_osh   = palloc((size_t)CS * E);
        I.pb_sg    = palloc((size_t)CS);
        I.pb_ids   = palloc_i((size_t)CS * NL * K);
        I.pb_wts   = palloc((size_t)CS * NL * K);
        I.pb_moe   = palloc_i((size_t)2 * NE + 8 + 2 * (size_t)CS * K);
        I.pb_ple   = palloc((size_t)CS * std::max<size_t>(1, (size_t)h.ple_n_heads * h.ple_head_dim));
        // QSA sparse prefill: partial softmax state per token per head (split-K)
        // ns_sparse = ceil(kSelMax / kAttnChunk) = ceil(2052 / 512) = 5
        const int ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
        I.pb_pm    = palloc((size_t)CS * h.n_head * ns_sparse);
        I.pb_pl    = palloc((size_t)CS * h.n_head * ns_sparse);
        I.pb_pacc  = palloc((size_t)CS * h.n_head * ns_sparse * h.head_dim);
        // QSA selection per-token (plans/qsa-prefill-per-token-plan.md): query indexer batched,
        // score sub-batchata (B token alla volta, budget ~64 MB), selection per-token.
        // n_pool_cap = ceil(max_ctx/kpool) (stessa grid fissa di k_idx_score_b nel layer loop).
        if (I.qsa_on && I.idx_dim > 0) {
            I.pb_iqraw = palloc((size_t)CS * I.idx_n_head * I.idx_dim);
            I.pb_iq    = palloc((size_t)CS * I.idx_n_head * I.idx_dim);
            const int n_pool_cap = (I.max_ctx + I.idx_kpool - 1) / I.idx_kpool;
            static const int64_t qsa_budget = [] { const char* e = getenv("Q4_QSA_BUDGET_MB"); return e ? atoll(e) : 64; }();
            int B = (int)((qsa_budget * 1048576) / ((int64_t)n_pool_cap * 4));
            if (B < 1) B = 1;
            if (B > CS) B = CS;
            I.qsa_b = B;
            I.pb_iscore   = palloc((size_t)B * n_pool_cap);
            I.pb_sel_pool = palloc_i((size_t)CS * (I.idx_top_k / I.idx_kpool));
            I.pb_sel_cells = palloc_i((size_t)CS * gk::kSelMax);
            I.pb_sel_n     = palloc_i((size_t)CS);
        }
        I.pb_cs    = CS;
        I.pb_alloc = true;
    }

    // ---- PLE: gather host degli embedding per-token (dipende solo dai token) con prefetch del chunk successivo ----
    // tokat(g): token alla posizione g del prompt; g<0 = storico prima del prefill (prev1/prev2 all'ingresso).
    const size_t ple_pe = (size_t)h.ple_n_heads * (size_t)h.ple_head_dim;
    const long long ple_prev1_0 = I.prev1, ple_prev2_0 = I.prev2;
    auto tokat = [&](long long g) -> long long {
        return g >= 0 ? (long long)tokens[g] : (g == -1 ? ple_prev1_0 : (g == -2 ? ple_prev2_0 : -1LL));
    };
    std::vector<float> ple_buf[2];   // doppio buffer: chunk corrente / chunk successivo
    std::future<double> ple_fut;
    auto ple_start = [&](int o) {
        if (h.ple_layer < 0 || o >= n) return;
        const int Tn = std::min(CS, n - o);
        std::vector<float>& b = ple_buf[(o / CS) & 1];
        b.assign((size_t)Tn * ple_pe, 0.0f);
        // 2) dentro ple_start: il lambda deve avere -> double e fare return
        ple_fut = std::async(std::launch::async, [&I, &tokens, &tokat, &b, o, Tn, ple_pe]() -> double {
            const auto g0 = std::chrono::steady_clock::now();
            // gather parallelo sui token (ple_gather_to e' pura): Q4_PLE_THREADS (default min(16, hw)).
            static const int nthr_env = [] {
                const char* e = getenv("Q4_PLE_THREADS");
                const int hw = (int)std::thread::hardware_concurrency();
                return e ? atoi(e) : std::min(16, hw > 0 ? hw : 1);
            }();
            const int nthr = std::max(1, std::min(nthr_env, Tn / 8));
            auto work = [&](int a, int z) {
                for (int t = a; t < z; ++t)
                    I.ple_gather_to(tokens[o + t], tokat((long long)o + t - 1), tokat((long long)o + t - 2),
                                    b.data() + (size_t)t * ple_pe);
            };
            if (nthr <= 1) work(0, Tn);
            else {
                std::vector<std::thread> th;
                for (int k = 1; k < nthr; ++k) th.emplace_back(work, (int)((long long)Tn * k / nthr), (int)((long long)Tn * (k + 1) / nthr));
                work(0, Tn / nthr);
                for (auto& x : th) x.join();
            }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        });
    };

    // 1. dequant the WHOLE prompt on host, then upload to VRAM in ONE bulk H2D transfer.
    // The chunk loop below reads the embeddings from device memory (pb_prompt_emb), so there is
    // no per-chunk H2D sync. This is the "move all context to VRAM, then start the prefill" path.
    if (I.pb_prompt_n < n) {
        I.release(I.pb_prompt_emb);
        I.pb_prompt_emb = nullptr; I.pb_prompt_n = 0;   // se dmalloc lancia, niente puntatore appeso
        I.pb_prompt_emb = (float*)dmalloc((size_t)n * E * sizeof(float));
        I.dev_allocs.push_back((void*)I.pb_prompt_emb);
        I.pb_prompt_n = n;
    }
    {
        std::vector<float> h_emb_all((size_t)n * E, 0.0f);
        for (int t = 0; t < n; ++t) {
            const int tok = tokens[t];
            if (tok < 0 || tok >= h.n_vocab) throw std::runtime_error("prefill: token out of vocab");
            dequant_tensor_row(*I.m.tok_embd, tok, h_emb_all.data() + (size_t)t * E);
        }
        h2d(I.pb_prompt_emb, h_emb_all.data(), (size_t)n * E * sizeof(float));
    }

    // Log leggero (non serializza): quanto la GPU resta ferma ad aspettare la DMA dello staging. Q4_PF_STAGE_LOG=0 lo spegne.
    static const bool stg_log_env = [] { const char* e = getenv("Q4_PF_STAGE_LOG"); return !e || atoi(e) != 0; }();
    const bool stg_log = stg_log_env && I.stg_on;
#ifndef Q4_CUDA_EMU
    static std::vector<cudaEvent_t> sev;   // 2 per layer: prima/dopo l'attesa; + 2 per inizio/fine chunk
    if (stg_log && sev.empty()) { sev.resize(2 * (size_t)NL + 2); for (auto& e : sev) cudaEventCreate(&e); }
#endif
    static int stg_log_n = 0;
    for (int off = 0; off < n; off += CS) {
        const int T = std::min(CS, n - off);  // tokens in this chunk
#ifndef Q4_CUDA_EMU
        if (stg_log) cudaEventRecord(sev[2 * (size_t)NL], cur_stream());
#endif
        double stg_mb = 0.0;
        const auto prof_c0 = std::chrono::steady_clock::now();
        if (off == 0) ple_start(0);
        // 3) all'inizio del chunk
        if (ple_fut.valid()) {
            const auto w0 = std::chrono::steady_clock::now();
            const double g = ple_fut.get();
            if (pf_prof) fprintf(stderr, "[ple] gather=%.1fms attesa=%.1fms\n", g,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count());
        }
        ple_start(off + CS);                  // prefetch del successivo mentre la GPU lavora

        // embeddings del t-esim token di quest chunk, sull device
        const float* emb = I.pb_prompt_emb + (size_t)off * E;

        // 2. broadcast embeddings to residual [T * HC]
        // k_bcast: res[i] = emb[i % E] for i < E*hc. Batched: grid.y = T
        if (pf_hc) {
            Q4_LAUNCH(gk::k_bcast_b, dim3(cdiv(HC, kSmBlock), T), kSmBlock, 0, emb, I.pb_res, E, h.hc);
        } else {
            for (int t = 0; t < T; ++t)
                Q4_LAUNCH(gk::k_bcast, cdiv(HC, kSmBlock), kSmBlock, 0,
                          emb + (size_t)t * E, I.pb_res + (size_t)t * HC, E, h.hc);
        }

        // 3. PLE gather (sequential per token, needs n-gram history)
        // done inside the layer loop below (at ple_layer)

        // 4. per-layer forward
        if (I.stg_on) I.stg_ton_begin_(T);   // chunk TON (T < Q4_PF_STREAM_MIN): staging SELETTIVO per layer dopo il router (stg_issue_ no-op)
        if (I.stg_on) I.stg_issue_(0);   // staging: la copia del layer 0 parte subito, quella del layer il+1 a inizio di il (no-op se chunk TON)
        for (int il = 0; il < NL; ++il) {
            const Impl::LayerDev& L = I.ld[il];
            if (I.stg_on && il + 1 < NL) I.stg_issue_(il + 1);

            // PLE block: key/value dipendono solo dai token => proiezioni batched su tutto il chunk (un h2d + 2 GEMM);
            // resta per token solo la parte che legge il residuo e l'anello di conv (sequenziale). Niente d2d, niente sync.
            if (il == h.ple_layer) {
                prof_begin();
                h2d(I.pb_ple, ple_buf[(off / CS) & 1].data(), (size_t)T * ple_pe * sizeof(float));
                // pb_xn e pb_blk sono liberi qui (li riscrivono hc_rmsnorm e le proiezioni dopo)
                mvb(L.ple_key,   I.pb_ple, I.pb_xn,  L.ple_key.K,   HC, T);   // [T][HC]
                mvb(L.ple_value, I.pb_ple, I.pb_blk, L.ple_value.K, E,  T);   // [T][E]
                for (int t = 0; t < T; ++t) {
                    float* res_t = I.pb_res + (size_t)t * HC;
                    Q4_LAUNCH(gk::k_ple_gate, h.hc, kSmBlock, gk::kRed, I.pb_xn + (size_t)t * HC, I.pb_blk + (size_t)t * E,
                              res_t, L.ple_nk, L.ple_nq, I.d_gated, E, h.rms_eps);
                    Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, I.d_gated, L.ple_nc, I.d_norm, E, E, h.rms_eps);
                    Q4_LAUNCH(gk::k_ple_conv, cdiv(HC, kSmBlock), kSmBlock, 0, I.d_norm, I.ple_cw, I.ple_ring, I.d_convp,
                              HC, h.ple_conv_kernel, h.ple_ngram, I.ple_L, I.pos + t, nullptr);
                    Q4_LAUNCH(gk::k_add2, cdiv(HC, kSmBlock), kSmBlock, 0, res_t, I.d_gated, I.d_convp, HC);
                }
                prof_end("ple");
            }

            // --- HC attn mix (batched) ---
            prof_begin();
            hc_rmsnorm(L.hc_attn_norm, T);
            // batched projection: down_inject
            mvb(L.hc_attn_di, I.pb_xn, I.pb_li, HC, hc_lr + h.hc, T);
            hc_lo_all(T);
            // batched projection: up
            mvb(L.hc_attn_up, I.pb_lo, I.pb_gate, hc_lr, HC, T);
            hc_mix_all(T);
            prof_end("hc_mix_attn");

            // --- attention or deltanet ---
            prof_begin();
            if (h.recr(il)) {
                // batched projections
                mvb(L.qkv_gate,   I.pb_cur, I.pb_qkvz, E, conv_dim + val_dim, T);
                mvb(L.beta_alpha, I.pb_cur, I.pb_ba,   E, 2 * NV,             T);
                // DeltaNet parallelo sui token: gates/conv/l2norm/norm batched; la ricorrenza dello stato gira in UN kernel che
                // porta avanti ogni riga di stato per tutti i T token (niente copie d2d, niente lancio per token).
                if (pf_dn) {
                    Q4_LAUNCH(gk::k_dn_gates_b, T, kSmBlock, 0, I.pb_ba, L.dt_bias, L.ssm_a, I.pb_beta, I.pb_g, NV);
                    Q4_LAUNCH(gk::k_dn_conv_b, cdiv(conv_dim, kSmBlock), kSmBlock, 0,
                              I.pb_qkvz, L.conv1d, I.st_conv[il], I.pb_conv, conv_dim, I.kc, T, conv_dim + val_dim);
                    Q4_LAUNCH(gk::k_l2norm_gb, dim3(2 * h.ssm_n_group, T), kSmBlock, gk::kRed,
                              I.pb_conv, I.pb_conv, S, h.rms_eps, conv_dim);
                    Q4_LAUNCH(gk::k_dn_recur_seq, dim3(cdiv(S, kSmBlock / 32), NV), kSmBlock, 0,
                              I.st_ssm[il], I.pb_conv, I.pb_g, I.pb_beta, I.pb_o, h.ssm_n_group, S, I.key_dim,
                              T, conv_dim, NV, val_dim);
                    Q4_LAUNCH(gk::k_dn_norm_b, dim3(NV, T), kSmBlock, gk::kRed,
                              I.pb_o, I.pb_qkvz + conv_dim, L.ssm_norm, I.pb_fin, S, h.rms_eps, val_dim, conv_dim + val_dim);
                } else
                // percorso per-token originale (Q4_PF_DN=0)
                for (int t = 0; t < T; ++t) {
                    d2d(I.d_ba, I.pb_ba + (size_t)t * 2 * NV, (size_t)2 * NV * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_gates, 1, kSmBlock, 0, I.d_ba, L.dt_bias, L.ssm_a, I.d_beta, I.d_g, NV);
                    d2d(I.d_qkvz, I.pb_qkvz + (size_t)t * (conv_dim + val_dim), (size_t)(conv_dim + val_dim) * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_conv, cdiv(conv_dim, kSmBlock), kSmBlock, 0,
                              I.d_qkvz, L.conv1d, I.st_conv[il], I.d_conv, conv_dim, I.kc);
                    Q4_LAUNCH(gk::k_l2norm_g, 2 * h.ssm_n_group, kSmBlock, gk::kRed, I.d_conv, I.d_conv, S, h.rms_eps);
                    Q4_LAUNCH(gk::k_dn_recur, dim3(cdiv(S, kSmBlock / 32), NV), kSmBlock, (size_t)2 * S * sizeof(float),
                              I.st_ssm[il], I.d_conv, I.d_g, I.d_beta, I.d_o, h.ssm_n_group, S, I.key_dim);
                    d2d(I.d_qkvz + conv_dim, I.pb_qkvz + (size_t)t * (conv_dim + val_dim) + conv_dim, (size_t)val_dim * sizeof(float));
                    Q4_LAUNCH(gk::k_dn_norm, NV, kSmBlock, gk::kRed, I.d_o, I.d_qkvz + conv_dim, L.ssm_norm, I.d_fin, S, h.rms_eps);
                    d2d(I.pb_fin + (size_t)t * val_dim, I.d_fin, (size_t)val_dim * sizeof(float));
                }
                // batched ssm_out projection
                mvb(L.ssm_out, I.pb_fin, I.pb_blk, val_dim, E, T);
            } else {
                // batched QKV projections
                mvb(L.attn_q, I.pb_cur, I.pb_qf,   E, 2 * qh, T);
                mvb(L.attn_k, I.pb_cur, I.pb_kraw, E, kvd,    T);
                mvb(L.attn_v, I.pb_cur, I.pb_vraw, E, kvd,    T);
                // QSA prefill: riempie idx_raw e idx_pool per le posizioni [pos, pos+T) come fa qsa_indexer() nel decode.
                // k_matvec_batch scrive y[t*rows + r]: stesso layout di idx_raw (D float per token, contiguo).
                if (I.qsa_on) {
                    const int D = I.idx_dim, kp = I.idx_kpool;
                    mvb(L.idx_k, I.pb_cur, I.idx_raw[il] + (size_t)I.pos * D, E, D, T);
                    // pool completate in questo chunk: p in [pos/kp, (pos+T)/kp - 1]
                    const int p0 = I.pos / kp, p1 = (I.pos + T) / kp - 1;
                    if (p1 >= p0)
                        Q4_LAUNCH(gk::k_idx_pool, p1 - p0 + 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float),
                                  I.idx_raw[il], L.ikn, I.idx_pool[il], p0, h.rope_base, h.rms_eps, D, h.rope_dim, kp, nullptr);
                }
                // Sparse attention prefill PER-TOKEN (plans/qsa-prefill-per-token-plan.md): ogni token
                // del chunk ha la PROPRIA selection (query propria -> score per-token -> top-k ->
                // expand + coda propria), come la reference (ref/qwen4exp.cpp: pool_mask[n_pool, n_tokens]).
                // Il vecchio path (UNA selection = ultimo token per tutti i T) causava il loop ed e'
                // stato sostituito. Gate: sparse solo se il ceiling kSelMax < contesto (sotto, il dense
                // e' gia' ottimale e bit-identico all'oracle) e i buffer per-token sono allocati.
                // Q4_QSA_FORCE=1 forza il path sparse a QUALSIASI contesto: serve ai test di parita'
                // (il mini-modello ha ctx < kSelMax, senza force il path non si attiverebbe mai).
                static const int qsa_force = [] { const char* e = getenv("Q4_QSA_FORCE"); return e ? atoi(e) : 0; }();
                const bool sparse_on = I.qsa_on && I.idx_kpool > 0 && I.idx_top_k > 0 &&
                                       I.pb_sel_cells != nullptr &&
                                       (qsa_force != 0 || I.pos + T > gk::kSelMax);
                // Attention parallela sui token: 1) K/V (e query/gate) di tutti i T token in cache con un lancio, 2) attention
                // causale di tutti i token con un lancio (token t -> posizione I.pos + t, vede le chiavi [0..I.pos+t]).
                // Un blocco = (kv-head, token): le G teste GQA condividono la lettura della cache. Niente split-K/scratch per token.
                // Con sparse: dopo k_attn_prep_b, usa k_attn_sparse_batch (split-K, fixed smem) invece di k_attn_pf/flash.
                if (pf_att) {
                    const float att_scale = 1.0f / sqrtf((float)h.head_dim);
                    const size_t pf_smem = (size_t)(pf_G * (gk::kAttnChunk + 2 * h.head_dim) + 32) * sizeof(float);
                    // ns per sparse: n_sel ceiling = kSelMax (CONSTANT in ctx)
                    const int ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
                    if (I.kv_q8) {
                        Q4_LAUNCH(gk::k_attn_prep_q8_b, dim3(h.n_head + h.n_head_kv, T), kSmBlock,
                                  (size_t)(2 * h.head_dim + 32) * sizeof(float),
                                  I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                                  I.pb_q, I.pb_gattn, I.kq8[il], I.vq8[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, I.pos,
                                  h.rope_base, h.rms_eps, h.n_head_kv, I.kv_seg);
                        if (sparse_on) {
                            // QSA stage 4/5 per-token: selection (passi 2-6 del piano) + sparse attention.
                            // 2) query projection batched su tutti i T token: pb_iqraw[T][nh_i*D].
                            mvb(L.idx_q, I.pb_cur, I.pb_iqraw, E, I.idx_n_head * I.idx_dim, T);
                            // 3) norm+rope per-token a pos+t: pb_iq[T][nh_i*D].
                            Q4_LAUNCH(gk::k_idx_q_b, dim3(I.idx_n_head, T), kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                      I.pb_iqraw, L.iqn, I.pb_iq, I.pos, h.rope_base, h.rms_eps, I.idx_dim, h.rope_dim);
                            // 4-6) score/topk/expand in sub-batch di B token (score matrix [B][n_pool] <= ~64 MB).
                            // n_pool_cap = ceil(max_ctx/kpool): grid fissa, i pool oltre (pos+t) scrivono -inf
                            // (mask causale per-token dentro k_idx_score_b) -> niente OOB su pb_iscore.
                            const int n_pool_cap = I.idx_pool_cap;
                            const int n_top = std::min(I.idx_top_k / I.idx_kpool, n_pool_cap);
                            const int B = I.qsa_b;
                            for (int b0 = 0; b0 < T; b0 += B) {
                                const int Bs = std::min(B, T - b0);
                                Q4_LAUNCH(gk::k_idx_score_b, dim3(n_pool_cap, Bs), kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                          I.pb_iq + (size_t)b0 * I.idx_n_head * I.idx_dim, I.idx_pool[il],
                                          I.pb_iscore, I.pos + b0, I.idx_n_head, I.idx_dim, I.idx_kpool, 1.0f / sqrtf((float)I.idx_dim));
                                Q4_LAUNCH(gk::k_idx_topk_b, dim3(1, Bs), kSmBlock, gk::kIdxTopkSmem,
                                          I.pb_iscore, n_pool_cap, n_top,
                                          I.pb_sel_pool + (size_t)b0 * n_top, I.pb_sel_n + b0, I.idx_kpool);
                                Q4_LAUNCH(gk::k_sel_expand_b, dim3(1, Bs), kSmBlock, 0,
                                          I.pb_sel_pool + (size_t)b0 * n_top, I.pb_sel_n + b0, I.idx_kpool, I.pos + b0,
                                          I.pb_sel_cells + (size_t)b0 * gk::kSelMax, I.pb_sel_n + b0, n_top);
                            }
                            // 7) sparse attention per-token: grid = (nh, ns_sparse, T), sel_cell/sel_n [T].
                            Q4_LAUNCH(gk::k_attn_sparse_batch_q8,
                                      dim3(h.n_head, ns_sparse, T), kSmBlock,
                                      (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                      I.pb_q, I.kq8[il], I.vq8[il],
                                      I.pb_sel_cells, I.pb_sel_n,
                                      I.pb_pm, I.pb_pl, I.pb_pacc,
                                      h.n_head, h.n_head_kv, h.head_dim, I.kv_seg, T, ns_sparse, I.pos, att_scale);
                            Q4_LAUNCH(gk::k_attn_comb_batch, dim3(h.n_head, 1, T), kSmBlock,
                                      (size_t)(ns_sparse + 32) * sizeof(float),
                                      I.pb_pm, I.pb_pl, I.pb_pacc, I.pb_gattn, I.pb_att,
                                      h.head_dim, ns_sparse);
                        } else if (pf_flash) {
                            const dim3 fg(h.n_head_kv, cdiv(T, gk::kFlBR / pf_G));
                            if (h.head_dim == 256)
                                { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_q8_256, fg, gk::kGemmThreads, gk::tc_smem(256),
                                          I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, I.kv_seg); else Q4_LAUNCH(gk::k_attn_flash_q8_256, fg, gk::kGemmThreads, gk::kFlSmem,
                                          I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, I.kv_seg); }
                            else
                                { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_q8_128, fg, gk::kGemmThreads, gk::tc_smem(128),
                                          I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, I.kv_seg); else Q4_LAUNCH(gk::k_attn_flash_q8_128, fg, gk::kGemmThreads, gk::kFlSmem,
                                          I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, I.kv_seg); }
                        } else
                        Q4_LAUNCH(gk::k_attn_pf_q8, dim3(h.n_head_kv, T), kSmBlock, pf_smem,
                                  I.pb_q, I.kq8[il], I.vq8[il], I.pb_gattn, I.pb_att,
                                  h.n_head, h.n_head_kv, h.head_dim, I.pos, gk::kAttnChunk, att_scale, I.kv_seg);
                    } else {
                        Q4_LAUNCH(gk::k_attn_prep_b, dim3(h.n_head + h.n_head_kv, T), kSmBlock,
                                  (size_t)(h.head_dim + 32) * sizeof(float),
                                  I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                                  I.pb_q, I.pb_gattn, I.kcache[il], I.vcache[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, I.pos,
                                  h.rope_base, h.rms_eps);
                        if (sparse_on) {
                            // QSA stage 4/5 per-token: selection (passi 2-6 del piano) + sparse attention.
                            mvb(L.idx_q, I.pb_cur, I.pb_iqraw, E, I.idx_n_head * I.idx_dim, T);
                            Q4_LAUNCH(gk::k_idx_q_b, dim3(I.idx_n_head, T), kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                      I.pb_iqraw, L.iqn, I.pb_iq, I.pos, h.rope_base, h.rms_eps, I.idx_dim, h.rope_dim);
                            // n_pool_cap = ceil(max_ctx/kpool): grid fissa, i pool oltre (pos+t) scrivono -inf
                            // (mask causale per-token dentro k_idx_score_b) -> niente OOB su pb_iscore.
                            const int n_pool_cap = I.idx_pool_cap;
                            const int n_top = std::min(I.idx_top_k / I.idx_kpool, n_pool_cap);
                            const int B = I.qsa_b;
                            for (int b0 = 0; b0 < T; b0 += B) {
                                const int Bs = std::min(B, T - b0);
                                Q4_LAUNCH(gk::k_idx_score_b, dim3(n_pool_cap, Bs), kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                          I.pb_iq + (size_t)b0 * I.idx_n_head * I.idx_dim, I.idx_pool[il],
                                          I.pb_iscore, I.pos + b0, I.idx_n_head, I.idx_dim, I.idx_kpool, 1.0f / sqrtf((float)I.idx_dim));
                                Q4_LAUNCH(gk::k_idx_topk_b, dim3(1, Bs), kSmBlock, gk::kIdxTopkSmem,
                                          I.pb_iscore, n_pool_cap, n_top,
                                          I.pb_sel_pool + (size_t)b0 * n_top, I.pb_sel_n + b0, I.idx_kpool);
                                Q4_LAUNCH(gk::k_sel_expand_b, dim3(1, Bs), kSmBlock, 0,
                                          I.pb_sel_pool + (size_t)b0 * n_top, I.pb_sel_n + b0, I.idx_kpool, I.pos + b0,
                                          I.pb_sel_cells + (size_t)b0 * gk::kSelMax, I.pb_sel_n + b0, n_top);
                            }
                            // Sparse attention per-token: grid = (nh, ns_sparse, T), sel_cell/sel_n [T].
                            Q4_LAUNCH(gk::k_attn_sparse_batch,
                                      dim3(h.n_head, ns_sparse, T), kSmBlock,
                                      (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                      I.pb_q, I.kcache[il], I.vcache[il],
                                      I.pb_sel_cells, I.pb_sel_n,
                                      I.pb_pm, I.pb_pl, I.pb_pacc,
                                      h.n_head, h.n_head_kv, h.head_dim, kvd, T, ns_sparse, I.pos, att_scale);
                            Q4_LAUNCH(gk::k_attn_comb_batch, dim3(h.n_head, 1, T), kSmBlock,
                                      (size_t)(ns_sparse + 32) * sizeof(float),
                                      I.pb_pm, I.pb_pl, I.pb_pacc, I.pb_gattn, I.pb_att,
                                      h.head_dim, ns_sparse);
                        } else if (pf_flash) {
                            const dim3 fg(h.n_head_kv, cdiv(T, gk::kFlBR / pf_G));
                            if (h.head_dim == 256)
                                { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_f32_256, fg, gk::kGemmThreads, gk::tc_smem(256),
                                          I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, 0); else Q4_LAUNCH(gk::k_attn_flash_f32_256, fg, gk::kGemmThreads, gk::kFlSmem,
                                          I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, 0); }
                            else
                                { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_f32_128, fg, gk::kGemmThreads, gk::tc_smem(128),
                                          I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, 0); else Q4_LAUNCH(gk::k_attn_flash_f32_128, fg, gk::kGemmThreads, gk::kFlSmem,
                                          I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                          h.n_head, h.n_head_kv, T, kvd, I.pos, att_scale, 0); }
                        } else
                        Q4_LAUNCH(gk::k_attn_pf, dim3(h.n_head_kv, T), kSmBlock, pf_smem,
                                  I.pb_q, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  h.n_head, h.n_head_kv, h.head_dim, kvd, I.pos, gk::kAttnChunk, att_scale);
                    }
                } else
                // percorso per-token originale (Q4_PF_ATT=0): causal attention token per token
                for (int t = 0; t < T; ++t) {
                    const int p = I.pos + t;  // position in KV cache
                    d2d(I.d_qf, I.pb_qf + (size_t)t * 2 * qh, (size_t)2 * qh * sizeof(float));
                    d2d(I.d_kraw, I.pb_kraw + (size_t)t * kvd, (size_t)kvd * sizeof(float));
                    d2d(I.d_vraw, I.pb_vraw + (size_t)t * kvd, (size_t)kvd * sizeof(float));
                    // attn_prep writes K/V to cache at position p
                    if (I.kv_q8) {
                        Q4_LAUNCH(gk::k_attn_prep_q8, h.n_head + h.n_head_kv, kSmBlock,
                                  (size_t)(2 * h.head_dim + 32) * sizeof(float),
                                  I.d_qf, I.d_kraw, I.d_vraw, L.qn, L.kn,
                                  I.d_q, I.d_gattn, I.kq8[il], I.vq8[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, p, nullptr,
                                  h.rope_base, h.rms_eps, h.n_head_kv, I.kv_seg);
                        const int ns = (p + gk::kAttnChunk) / gk::kAttnChunk;
                        Q4_LAUNCH(gk::k_attn_part_q8, dim3(h.n_head, ns), kSmBlock,
                                  (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                  I.d_q, I.kq8[il], I.vq8[il], I.d_pm, I.d_pl, I.d_pacc,
                                  h.n_head, h.n_head_kv, h.head_dim, p, nullptr, ns,
                                  1.0f / sqrtf((float)h.head_dim), I.kv_seg);
                        Q4_LAUNCH(gk::k_attn_comb, h.n_head, kSmBlock, (size_t)(ns + 32) * sizeof(float),
                                  I.d_pm, I.d_pl, I.d_pacc, I.d_gattn, I.d_att, h.head_dim, ns);
                    } else {
                        Q4_LAUNCH(gk::k_attn_prep, h.n_head + h.n_head_kv, kSmBlock,
                                  (size_t)(h.head_dim + 32) * sizeof(float),
                                  I.d_qf, I.d_kraw, I.d_vraw, L.qn, L.kn,
                                  I.d_q, I.d_gattn, I.kcache[il], I.vcache[il],
                                  h.n_head, h.head_dim, kvd, h.rope_dim, p, nullptr,
                                  h.rope_base, h.rms_eps);
                        const int ns = (p + gk::kAttnChunk) / gk::kAttnChunk;
                        Q4_LAUNCH(gk::k_attn_part, dim3(h.n_head, ns), kSmBlock,
                                  (size_t)(gk::kAttnChunk + h.head_dim + 32) * sizeof(float),
                                  I.d_q, I.kcache[il], I.vcache[il], I.d_pm, I.d_pl, I.d_pacc,
                                  h.n_head, h.n_head_kv, h.head_dim, kvd, p, nullptr, ns,
                                  1.0f / sqrtf((float)h.head_dim));
                        Q4_LAUNCH(gk::k_attn_comb, h.n_head, kSmBlock, (size_t)(ns + 32) * sizeof(float),
                                  I.d_pm, I.d_pl, I.d_pacc, I.d_gattn, I.d_att, h.head_dim, ns);
                    }
                    d2d(I.pb_att + (size_t)t * qh, I.d_att, (size_t)qh * sizeof(float));
                }
                // batched output projection
                mvb(L.attn_o, I.pb_att, I.pb_blk, qh, E, T);
            }
            prof_end(h.recr(il) ? "deltanet" : "attention");

            // --- HC attn combine ---
            prof_begin();
            hc_combine_all(T);

            // --- HC ffn mix (batched) ---
            hc_rmsnorm(L.hc_ffn_norm, T);
            mvb(L.hc_ffn_di, I.pb_xn, I.pb_li, HC, hc_lr + h.hc, T);
            hc_lo_all(T);
            mvb(L.hc_ffn_up, I.pb_lo, I.pb_gate, hc_lr, HC, T);
            hc_mix_all(T);
            prof_end("hc_combine+hc_mix_ffn");

            // --- MoE (batched projections, per-token routing/experts) ---
            prof_begin();
            mvb(L.gate_inp, I.pb_cur, I.pb_rl, E, NE, T);
            // shared expert: gate/up (valori grezzi; la silu*mul la fa k_silu_mul_batch piu' sotto)
            mvb(L.gate_shexp, I.pb_cur, I.pb_gs, E, FS, T);
            mvb(L.up_shexp,   I.pb_cur, I.pb_us, E, FS, T);
            mvb(L.gate_inp_shexp, I.pb_cur, I.pb_sg, E, 1, T);   // rows=1 => fallback automatico al vecchio kernel
            // Router batch: un lancio per l'intero chunk.
            {
                int* ids_base = I.pb_ids + (size_t)il * K;
                float* wts_base = I.pb_wts + (size_t)il * K;
                Q4_LAUNCH(gk::k_router_topk_batch, T, kSmBlock,
                          (size_t)(NE + 96) * sizeof(float),
                          I.pb_rl, NE, K, ids_base, wts_base, NL * K, T);
            }
            prof_end("moe_router+shared_gate_up");
            // MoE batched: tutti i token del chunk in un singolo lancio.
            // Expert streaming ring: se T < stream_floor e ring attivo, usa ring per expert non resident.
            {
                const int* ids_base = I.pb_ids + (size_t)il * K;
                const int ids_stride = NL * K;

                const float* wts_base = I.pb_wts + (size_t)il * K;
                const int wts_stride = NL * K;

                const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E));
                const int nld = pick_nl(L.td, FF);

                const int rpbg = (kMvBlock >> 5) * (32 / nlg);
                const int rpbd = (kMvBlock >> 5) * (32 / nld);

                prof_begin();
                // MoE raggruppato per esperto (Q4_PF_MOE=0 ripristina il percorso per-token). Le coppie (token, slot) sono
                // ordinate per esperto: ogni esperto e' dequantizzato UNA volta per tile di btm token, non una per coppia.
                static const bool pf_moe_env = [] { const char* e = getenv("Q4_PF_MOE"); return !e || atoi(e) != 0; }();
                
                // Expert streaming: se chunk sotto stream_floor e ring attivo, usa ring per expert non resident.
                // Altrimenti usa percorso attuale (dequant on-the-fly da host pinned o VRAM).
                const bool use_ring = I.exp_ring_on && T < I.stream_floor;
                
                // Tabelle ring-aware: puntatori ai ring slot per expert non resident.
                // Se ring attivo, queste tabelle puntano ai ring slot; altrimenti puntano a gtab/utab/dtab originali.
                const uint8_t** ring_gtab = L.gtab;
                const uint8_t** ring_utab = L.utab;
                const uint8_t** ring_dtab = L.dtab;
                
                // Buffer temporanei per tabelle ring-aware (allocati una volta, riutilizzati)
                static std::vector<const uint8_t*> ring_gtab_buf, ring_utab_buf, ring_dtab_buf;
                static std::vector<int> ring_slot_for_expert;  // [NE] slot ring per expert, -1 se non in ring
                
                if (use_ring) {
                    // Ridiimensiona buffer se necessario
                    if ((int)ring_gtab_buf.size() != NE) {
                        ring_gtab_buf.resize(NE);
                        ring_utab_buf.resize(NE);
                        ring_dtab_buf.resize(NE);
                        ring_slot_for_expert.resize(NE);
                    }
                    
                    // Riempi tabelle ring-aware: per ogni expert, usa ring slot se disponibile, altrimenti originale
                    const uint8_t* exp_src_g = L.exp_src[0];  // gate expert source (GGUF tensor data)
                    int64_t exp_per_g = L.exp_per[0];
                    
                    for (int e = 0; e < NE; ++e) {
                        // Check se expert è in VRAM (residente)
                        bool resident = (L.exp_slot[0][e] == 1);
                        
                        if (resident) {
                            // Expert in VRAM: usa puntatore originale
                            ring_gtab_buf[e] = L.gtab[e];
                            ring_utab_buf[e] = L.utab[e];
                            ring_dtab_buf[e] = L.dtab[e];
                            ring_slot_for_expert[e] = -1;
                        } else {
                            // Expert non in VRAM: streamma dal ring (usa default stream)
                            int slot = I.exp_ring.get_or_stream(e, il, exp_src_g + e * exp_per_g, 0);
                            if (slot >= 0) {
                                // Expert streammato: usa ring slot
                                ring_gtab_buf[e] = I.exp_ring.dev_slots[slot];
                                ring_utab_buf[e] = I.exp_ring.dev_slots[slot];  // TODO: separare gate/up/down se necessario
                                ring_dtab_buf[e] = I.exp_ring.dev_slots[slot];
                                ring_slot_for_expert[e] = slot;
                            } else {
                                // Ring pieno: fallback a expert originale (sarà in host pinned)
                                ring_gtab_buf[e] = L.gtab[e];
                                ring_utab_buf[e] = L.utab[e];
                                ring_dtab_buf[e] = L.dtab[e];
                                ring_slot_for_expert[e] = -1;
                            }
                        }
                    }
                    
                    // Usa tabelle ring-aware
                    ring_gtab = ring_gtab_buf.data();
                    ring_utab = ring_utab_buf.data();
                    ring_dtab = ring_dtab_buf.data();
                }
                const bool staged = !use_ring && I.stg_on && L.stg_ok;
                // Chunk TON (T < stream_floor, es. verifica spec con N piccolo): staging SELECTIVO.
                // La copia bulk dell'intero host block del layer (15.3 GB) costa ~830ms per chunk e la
                // verifica spec (T=2-3) crolla a 2 tok/s. Si copiano SOLO gli expert selezionati dal
                // router (T*K unici, ~26-45 MB/layer), come nel percorso decode (see moe() in orchestration).
                bool ton_sel = staged && I.ton_pending && K <= 64;
                if (ton_sel) {
                    for (int k = 0; k < 3; ++k)
                        if (L.exp_per[k] == 0 || !L.exp_host[k] || L.exp_hi[k].size() != (size_t)NE) { ton_sel = false; break; }
                }
                if (ton_sel) {
                    prof_begin();
#ifndef Q4_CUDA_EMU
                    if (stg_log) cudaEventRecord(sev[2 * (size_t)il], cur_stream());
#endif
                    const int b = il & 1;
                    static std::vector<int> sel_seen;   // [NE] stamp per dedup tra i token del chunk
                    static int sel_stamp = 0;
                    if ((int)sel_seen.size() != NE) sel_seen.assign(NE, -1);
                    ++sel_stamp;
                    std::vector<int> ids_h((size_t)T * K);
#ifndef Q4_CUDA_EMU
                    // ids del layer il per tutti i T token: layout [T][NL*K] (stride NL*K) -> cudaMemcpy2D.
                    // Serve asincrono sullo STREAM DI CALCURO (cur_stream, es. lane del spec) + event:
                    // la synchronous cudaMemcpy2D usava lo default stream -> race contra lo router
                    // su quest stream non-default (garbage ids -> text ￿f￿f).
                    static cudaEvent_t ids_ev = nullptr;
                    if (!ids_ev) ck(cudaEventCreateWithFlags(&ids_ev, cudaEventBlockingSync), "ids event");
                    ck(cudaMemcpy2DAsync(ids_h.data(), (size_t)K * sizeof(int), ids_base,
                                         (size_t)ids_stride * sizeof(int), (size_t)K * sizeof(int), T,
                                         cudaMemcpyDeviceToHost, cur_stream()), "stg sel ids");
                    ck(cudaEventRecord(ids_ev, cur_stream()), "ids record");
                    ck(cudaEventSynchronize(ids_ev), "ids sync");
#else
                    for (int t = 0; t < T; ++t)
                        memcpy(ids_h.data() + (size_t)t * K, ids_base + (size_t)t * ids_stride, (size_t)K * sizeof(int));
#endif
                    double sel_mb = 0.0;
#ifndef Q4_CUDA_EMU
                    ck(cudaStreamWaitEvent(I.stg_stream, I.stg_freed[b], 0), "stg sel wait freed");
#endif
                    for (int t = 0; t < T; ++t) {
                        for (int j = 0; j < K; ++j) {
                            const int e = ids_h[(size_t)t * K + j];
                            if (e < 0 || e >= NE || sel_seen[e] == sel_stamp) continue;
                            sel_seen[e] = sel_stamp;
                            for (int k = 0; k < 3; ++k) {
                                const int hi = L.exp_hi[k][e];
                                if (hi < 0) continue;   // expert residente in VRAM: niente da copiare
                                const int64_t per = L.exp_per[k];
#ifndef Q4_CUDA_EMU
                                ck(cudaMemcpyAsync(I.stg_buf[b] + L.stg_off[k] + (size_t)hi * per,
                                                  L.exp_host[k] + (size_t)hi * per, (size_t)per,
                                                  cudaMemcpyHostToDevice, I.stg_stream), "stg sel copy");
#else
                                memcpy(I.stg_buf[b] + L.stg_off[k] + (size_t)hi * per,
                                       L.exp_host[k] + (size_t)hi * per, (size_t)per);
#endif
                                sel_mb += (double)per / 1048576.0;
                            }
                        }
                    }
#ifndef Q4_CUDA_EMU
                    ck(cudaEventRecord(I.stg_done[b], I.stg_stream), "stg sel record");
                    ck(cudaStreamWaitEvent(cur_stream(), I.stg_done[b], 0), "stg sel wait");
#endif
                    stg_mb += sel_mb;
#ifndef Q4_CUDA_EMU
                    if (stg_log) cudaEventRecord(sev[2 * (size_t)il + 1], cur_stream());
#endif
                    prof_end("stage_attesa");
                    prof_begin();
                    ring_gtab = L.gtab_s;
                    ring_utab = L.utab_s;
                    ring_dtab = L.dtab_s;
                } else if (staged) {
                    if (I.ton_pending) {
                        // Fallback TON (K > 64 o tabelle non valide): copia bulk sincrona del layer sul
                        // stream di calcolo. stg_issue_ non ha copiato (ton_pending): l'ordine su
                        // cur_stream garantisce che il MoE del layer il-2 (stesso buffer) sia finito.
                        for (int k = 0; k < 3; ++k) {
                            if (L.stg_nb[k] == 0 || !L.exp_host[k]) continue;
                            h2d(I.stg_buf[il & 1] + L.stg_off[k], L.exp_host[k], L.stg_nb[k]);
                        }
                        stg_mb += (L.stg_nb[0] + L.stg_nb[1] + L.stg_nb[2]) / 1048576.0;
                    } else {
                        // staging DMA: gli expert host sono gia' (o stanno arrivando) in VRAM nel buffer del layer
                        prof_begin();
#ifndef Q4_CUDA_EMU
                        if (stg_log) cudaEventRecord(sev[2 * (size_t)il], cur_stream());
#endif
                        I.stg_wait_(il);
#ifndef Q4_CUDA_EMU
                        if (stg_log) cudaEventRecord(sev[2 * (size_t)il + 1], cur_stream());
#endif
                        stg_mb += (L.stg_nb[0] + L.stg_nb[1] + L.stg_nb[2]) / 1048576.0;
                        prof_end("stage_attesa");   // con Q4_PF_PROF i dsync serializzano: l'overlap vero si vede dai tok/s del prefill
                    }
                    prof_begin();
                    ring_gtab = L.gtab_s;
                    ring_utab = L.utab_s;
                    ring_dtab = L.dtab_s;
                }
                
                auto moe_ty_ok = [](int ty, int Kd) {
                    switch (ty) {
                        case 0: case 1: case 30: case 8: case 20:
                        case 2: case 3: case 6: case 7: case 9: return Kd % 32 == 0;
                        case 12: case 13: case 14: return Kd % 256 == 0;
                        case 11: case 21: case 23: return Kd % 256 == 0;
                        default: return false;
                    }
                };
                const double moe_avg = (double)T * K / (double)NE;
                const int btm = moe_avg < 12.0 ? 16 : (moe_avg < 24.0 ? 32 : 64);
                const bool grp = pf_moe_env && I.pb_moe != nullptr && T >= 16 &&
                                 moe_ty_ok(L.tg, E) && moe_ty_ok(L.tu, E) && moe_ty_ok(L.td, FF) &&
                                 (size_t)T * K * sizeof(int) <= 48 * 1024 &&
                                 (((uintptr_t)I.pb_cur & 15) == 0) && (((uintptr_t)I.pb_hgu & 15) == 0);
                static bool once=false; if(!once){once=true; fprintf(stderr,"[moe] grp=%d btm=%d avg=%.1f tg=%d tu=%d td=%d\n",(int)grp,btm,moe_avg,L.tg,L.tu,L.td);}
                int* moe_eoff = I.pb_moe;
                int* moe_list = I.pb_moe ? moe_eoff + (NE + 1) : nullptr;
                int* moe_tiles = I.pb_moe ? moe_list + (size_t)I.pb_cs * K : nullptr;
                int* moe_nt = I.pb_moe ? moe_tiles + (size_t)NE + (size_t)I.pb_cs * K : nullptr;
                const int moe_max_tiles = (int)std::min<int64_t>((int64_t)NE * cdiv(T, btm),
                                                                  (int64_t)NE + (int64_t)T * K / btm + 1);
                if (grp) {
                    Q4_LAUNCH(gk::k_moe_bucket, 1, kSmBlock, (size_t)T * K * sizeof(int),
                              ids_base, ids_stride, T, K, NE, btm, moe_eoff, moe_list, moe_tiles, moe_nt);
                    Q4_LAUNCH(gk::k_moe_gate_up_grp, dim3(cdiv(FF, gk::kGemmBR), moe_max_tiles), gk::kGemmThreads,
                              (size_t)(2 * gk::kGemmBR + btm) * gk::kGemmLD * sizeof(float) + (size_t)btm * sizeof(int),
                              L.tg, L.tu, ring_gtab, ring_utab, moe_eoff, moe_list, moe_tiles, moe_nt,
                              K, E, FF, L.rbg, L.rbu, btm, I.pb_cur, I.pb_hgu);
                } else {
                    Q4_LAUNCH(gk::k_moe_gate_up_batch,
                        dim3(cdiv(FF, rpbg), K, T),
                        kMvBlock, xs_bytes(E),
                        L.tg, L.tu, ring_gtab, ring_utab,
                        ids_base, ids_stride,
                        E, FF, L.rbg, L.rbu,
                        I.pb_cur, I.pb_hgu, nlg);
                }


                prof_end("moe_gate_up");
                prof_begin();
                Q4_LAUNCH(gk::k_silu_mul_batch,
                    dim3(cdiv(FS, kSmBlock), 1, T),
                    kSmBlock, 0,
                    I.pb_gs, I.pb_us, FS);

                // shared expert: down
                mvb(L.down_shexp, I.pb_gs, I.pb_osh, FS, E, T);

                if (grp) {
                    Q4_LAUNCH(gk::k_moe_down_grp, dim3(cdiv(E, gk::kGemmBR), moe_max_tiles), gk::kGemmThreads,
                              (size_t)(gk::kGemmBR + btm) * gk::kGemmLD * sizeof(float) + (size_t)btm * sizeof(int),
                              L.td, ring_dtab, moe_eoff, moe_list, moe_tiles, moe_nt, FF, E, L.rbd, btm, I.pb_hgu, I.pb_oexp);
                    Q4_LAUNCH(gk::k_moe_combine_batch, dim3(cdiv(E, kSmBlock), 1, T), kSmBlock, 0,
                              I.pb_oexp, wts_base, wts_stride, I.pb_osh, I.pb_sg, I.pb_blk, E, K);
                } else {
                    Q4_LAUNCH(gk::k_moe_down_combine_batch,
                        dim3(cdiv(E, rpbd), 1, T),
                        kMvBlock, xs_bytes(FF),
                        L.td, ring_dtab,
                        ids_base, ids_stride,
                        wts_base, wts_stride,
                        FF, E, K, L.rbd,
                        I.pb_hgu, I.pb_osh, I.pb_sg,
                        I.pb_blk, nld);
                }
                prof_end("moe_down+shared_down");
                if (staged) I.stg_release_(il);   // il buffer di questo layer puo' essere riscritto dal prefetch di il+2
            }

            // --- HC ffn combine ---
            prof_begin();
            hc_combine_all(T);
            prof_end("hc_combine_ffn");
        }

#ifndef Q4_CUDA_EMU
        if (stg_log) {
            cudaEventRecord(sev[2 * (size_t)NL + 1], cur_stream());
            cudaEventSynchronize(sev[2 * (size_t)NL + 1]);
            if (stg_log_n < 3 || stg_log_n % 16 == 0) {
                float gpu_ms = 0.f, st = 0.f, e;
                cudaEventElapsedTime(&gpu_ms, sev[2 * (size_t)NL], sev[2 * (size_t)NL + 1]);
                for (int il = 0; il < NL; ++il)
                    if (I.ld[il].stg_ok && cudaEventElapsedTime(&e, sev[2 * (size_t)il], sev[2 * (size_t)il + 1]) == cudaSuccess) st += e;
                fprintf(stderr, "[stage] chunk off=%d T=%d gpu=%.1fms (%.0f tok/s) attesa-DMA=%.1fms (%.0f%%) copiati=%.0f MB (%.1f GB/s effettivi)\n",
                        off, T, gpu_ms, 1000.0 * T / gpu_ms, st, 100.0 * st / gpu_ms, stg_mb, stg_mb / 1024.0 / (gpu_ms / 1000.0));
            }
            ++stg_log_n;
        }
#endif
        if (pf_prof) {
            dsync();
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_c0).count();
            double tot = 0.0;
            for (const auto& kv : prof_acc) tot += kv.second;
            static int prof_n = 0;
            if (prof_n++ < 6) {
                fprintf(stderr, "[prof] chunk off=%d T=%d wall=%.1fms (%.0f tok/s) non misurato=%.1fms\n", off, T, wall,
                        1000.0 * T / wall, wall - tot);
                for (const auto& kv : prof_acc)
                    fprintf(stderr, "[prof]   %-26s %9.1fms (%4.1f%%)\n", kv.first.c_str(), kv.second, 100.0 * kv.second / wall);
            }
            prof_acc.clear();
        }

        // 5. advance position and PLE history for all tokens in chunk
        for (int t = 0; t < T; ++t) {
            I.prev2 = I.prev1;
            I.prev1 = tokens[off + t];
            ++I.pos;
        }
    }

    // 6. final LM head: only last token's residual
    if (!want_logits) return nullptr;
    // copy last token's residual to d_res for the output head
    d2d(I.d_res, I.pb_res + (size_t)((n - 1) % CS) * HC, (size_t)HC * sizeof(float));
    // HC output mix
    {
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, I.d_res, I.out_hc_norm, I.d_xn, E, E, h.rms_eps);
        I.mv(I.out_down, I.d_xn, I.d_li, hc_lr);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, I.d_li, I.d_lo, nullptr, hc_lr, 0, 1.0f / (float)h.hc);
        I.mv(I.out_up, I.d_lo, I.d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, I.d_xn, I.d_gate, I.d_cur, E, h.hc);
    }
    I.mv(I.out_w, I.d_cur, I.d_logits, h.n_vocab);
    d2h(I.h_logits.data(), I.d_logits, (size_t)h.n_vocab * sizeof(float));
    return I.h_logits.data();
}
}  // namespace q4
