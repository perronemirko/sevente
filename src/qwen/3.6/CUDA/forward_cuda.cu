// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.cu - forward GPU RESIDENTE per qwen35moe (Qwen3.6-35B-A3B): single-stream pre-norm GDN
// hybrid. Reuses the arch-agnostic kernels in namespace gk (compiled in src/qwen/4/CUDA/forward_cuda_kernels.cu).
// All weights uploaded to VRAM (the model fits a 24 GB RTX 4090); experts that do not fit the
// Q4_EXPERT_VRAM_PCT/GB budget stay in host pinned RAM (zero-copy via UVA) and can be rebalanced at
// runtime via rebalance_experts() (port da qwen4). QSA indexer stage 1-5 via Q4_QSA=1 (port da qwen4,
// richiede i tensori attention.indexer.* nel GGUF). NO PLE / hyper-connections.
// CUDA-graph decode via Q4_GRAPH=1 (port da qwen4). Correctness-first
// path; prefill = per-token loop. C++14 / CUDA 12.8.
#include "qwen/3.6/forward_cuda.h"
#include "cuda_rt.h"
#include "dequant.h"
#include "ops.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
#include "expert_list.h"

namespace q4 {

struct Q36GpuForward::Impl {
    const Model& m;
    const Hparams& h;
    int max_ctx, pos = 0;
    int E, kc, key_dim, val_dim, conv_dim, qh, kvd;
    int kv_seg = 0;

    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;   // host pinned+mappata (expert spill, KV host): liberare con hostfree
    size_t dense_bytes = 0, exp_dev_bytes = 0, exp_host_bytes = 0, kv_host_bytes = 0, kv_q8_bytes = 0;
    int n_res = 0, n_spill = 0;
    bool kv_host = false;   // KV cache (kcache/vcache) in host pinned RAM (zero-copy) invece di VRAM
    bool kv_q8 = false;     // KV cache quantizzata per segment (Q8 o Q4): 1 float scale + int/nibble per elemento
    bool kv_q4 = false;     // Q4_KV_Q4: format Q4 (nibble per element, seg = head_dim/2+4). Ha la precedence su Q4_KV_Q8.
    double expert_vram_pct = -1.0;  // % della VRAM totale per gli expert (<0 = auto: free minus margin)
    std::vector<uint8_t*> kq8, vq8;   // per layer full-attn: [max_ctx * n_head_kv * kv_seg] byte (Q8)

    struct DevW { uint8_t* p = nullptr; int type = 0, K = 0; int64_t rows = 0, rb = 0; };

    struct LayerDev {
        float *attn_norm = nullptr, *post_attn_norm = nullptr;
        // deltanet
        DevW attn_qkv, attn_gate, ssm_beta, ssm_alpha, ssm_out;
        float *conv1d = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
        // attention
        DevW attn_q, attn_k, attn_v, attn_o;
        float *qn = nullptr, *kn = nullptr;
        // QSA indexer (solo layer full-attn, solo se qsa_on e il modello ha i tensori indexer)
        DevW idx_q, idx_k;
        float *iqn = nullptr, *ikn = nullptr;
        // moe
        DevW gate_inp, gate_shexp, up_shexp, down_shexp, gate_inp_shexp;
        const uint8_t** gtab = nullptr, * *utab = nullptr, **dtab = nullptr;
        int tg = 0, tu = 0, td = 0;
        int64_t rbg = 0, rbu = 0, rbd = 0;
        // expert placement (VRAM budget / host spill): sorgente GGUF, byte per expert, blocco device,
        // blocco host pinned, slot per expert (1=device, 0=host). I kernel MoE leggono gtab/utab/dtab
        // (tabelle di puntatori): i puntatori host funzionano via UVA, nessuna modifica ai kernel.
        const uint8_t* exp_src[3] = {nullptr, nullptr, nullptr};
        int64_t exp_per[3] = {0, 0, 0};
        uint8_t* exp_dev[3] = {nullptr, nullptr, nullptr};
        uint8_t* exp_host[3] = {nullptr, nullptr, nullptr};
        std::vector<uint8_t> exp_slot[3];
        // MTP
        DevW eh_proj;
        float *enorm = nullptr, *hnorm = nullptr, *shnorm = nullptr;
    };
    std::vector<LayerDev> ld;
    DevW out_w;
    float* output_norm = nullptr;

    // stati
    std::vector<float*> st_conv, st_ssm, kcache, vcache;

    // scratch device
    float *d_emb, *d_res, *d_cur, *d_blk, *d_qkv, *d_z, *d_ba, *d_beta, *d_g, *d_conv, *d_o, *d_fin,
        *d_qf, *d_q, *d_gattn, *d_kraw, *d_vraw, *d_att, *d_rl, *d_hgu, *d_oexp, *d_gs, *d_us, *d_osh,
        *d_sg, *d_logits, *d_wts;
    int* d_ids;
    float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr;
    int attn_ns = 0;

    // batched prefill scratch: [chunk * size] buffers, allocated lazily (port from qwen4 prefill).
    // qwen3.6 e' single-stream pre-norm (HC=0): residuo [T][E], niente pb_res[HC*E] ni HC kernel.
    bool pb_alloc = false;
    int pb_cs = 0;  // chunk size allocated
    float *pb_prompt_emb = nullptr;
    int pb_prompt_n = 0;  // riga de' pb_prompt_emb ([pb_prompt_n * E])
    float *pb_res = nullptr, *pb_cur = nullptr, *pb_blk = nullptr;
    float *pb_qkv = nullptr, *pb_z = nullptr, *pb_ba = nullptr, *pb_beta = nullptr, *pb_g = nullptr;
    float *pb_conv = nullptr, *pb_o = nullptr, *pb_fin = nullptr;
    float *pb_qf = nullptr, *pb_q = nullptr, *pb_gattn = nullptr, *pb_kraw = nullptr, *pb_vraw = nullptr, *pb_att = nullptr;
    float *pb_rl = nullptr, *pb_hgu = nullptr, *pb_oexp = nullptr, *pb_gs = nullptr, *pb_us = nullptr, *pb_osh = nullptr,
        *pb_sg = nullptr;
    float *pb_wts = nullptr;
    int *pb_ids = nullptr;
    // MoE raggruppato per esperto (k_moe_bucket/k_moe_gate_up_grp/k_moe_down_grp): bucket scratch
    int *pb_moe = nullptr;
    // QSA sparse prefill: partial softmax state per token per head (split-K)
    float *pb_pm = nullptr, *pb_pl = nullptr, *pb_pacc = nullptr;

    // MTP
    bool mtp_on = false;
    int mtp_il = -1, mtp_pos = 0;
    float *d_tres = nullptr, *d_men = nullptr, *d_mhn = nullptr, *d_meh = nullptr, *d_mlogits = nullptr, *d_mres = nullptr;
    std::vector<float> h_tres, h_mlogits;

    std::vector<float> h_emb, h_logits;
    std::vector<int32_t> h_ids;
    std::vector<float> h_wts;

    std::function<void(int, const int32_t*, const float*, int)>* on_route = nullptr;
    std::function<void(int, const float*)>* on_layer = nullptr;

    // CUDA graph per il decode (port da qwen4 Q4_GRAPH): un graph per variante (con/senza testa LM),
    // catturato alla prima occorrenza. pos vive su device (d_pos): i kernel attention lo leggono da li',
    // cosi' lo stesso graph vale per ogni posizione. Launch overhead ~400/token -> 1 graph launch.
    bool graph_on = false;
    int* d_pos = nullptr;     // posizione corrente sul device (usata solo con graph_on)
    bool fuse = false;        // Q4_FUSE=1: fonde matvec indipendenti (stesso x, stesso K) in un k_matvec_multi
    // QSA indexer (port da qwen4): Q4_QSA=1 + modello con attention.indexer.* (idx_q_proj/idx_k_proj/
    // idx_q_norm/idx_k_norm per layer full-attn). Cache: raw key per token (idx_raw) + pooled key per
    // block (idx_pool, mean -> norm -> rope sul primo membro). Selection: top-k pool -> celle (k_idx_topk
    // + k_sel_expand) + attention sparsa sulle celle (k_attn_sparse[_q8]). Costo CONSTANT in ctx sopra
    // kSelMax. Senza i tensori indexer nel GGUF qsa_on resta false (warning al ctor).
    std::vector<float*> idx_raw, idx_pool;   // per layer full-attn: [max_ctx*idx_dim], [n_pool_cap*idx_dim]
    int idx_dim = 0, idx_n_head = 0, idx_kpool = 0, idx_top_k = 0;
    int idx_pool_cap = 0;   // ceil(max_ctx / idx_kpool): grid fissa di k_idx_score (graph mode)
    size_t idx_bytes = 0;
    bool qsa_on = false;
    // scratch QSA: raw key (idx_dim), query (idx_n_head*idx_dim), score (idx_pool_cap), selection list
    float *d_iqraw = nullptr, *d_iq = nullptr, *d_iscore = nullptr;
    int *d_sel_pool = nullptr, *d_sel_cells = nullptr, *d_sel_n = nullptr;
    int attn_ns_sparse = 0;   // ns del path sparse (tetto n_sel, non max_ctx)
    // Bulk-upload --mmap (port da qwen4): UN cudaMemcpyAsync dell'intero GGUF in un device buffer,
    // poi repoint di ogni tensore quantizzato. bulk_dev = device buffer che mirrorano ogni mmap
    // (per dev_ptr test). bulk_host_reg = host mmap registrati con cudaHostRegister (unregister al dtor).
    bool bulk_vram = false;
    std::vector<std::pair<const uint8_t*, size_t>> bulk_dev;
    std::vector<std::pair<void*, size_t>> bulk_host_reg;
    bool dev_ptr(const void* p) const {
        for (size_t i = 0; i < bulk_dev.size(); ++i) {
            const uintptr_t a = (uintptr_t)bulk_dev[i].first;
            const uintptr_t b = a + bulk_dev[i].second;
            if ((uintptr_t)p >= a && (uintptr_t)p < b) return true;
        }
        return false;
    }
    // Expert ring prefill (port da qwen4, implementazione CORRETTA): gli expert spill (host pinned)
    // di ogni layer vengono streammati UNA volta in slot VRAM a 3 regioni (gate|up|down) e le tabelle
    // ring-aware (gtab/utab/dtab) vengono uploadate su device: il MoE di prefill legge da VRAM invece
    // che via PCIe/UVA. Dietro Q4_PF_RING (default off => path dense bit-identico).
    // Differenze dallo stub qwen4: (1) slot a 3 regioni distinte (gate/up/down hanno offset propri,
    // lo stub usava lo stesso ptr per tutti e tre); (2) la tabella ring-aware e' h2d'da su device
    // (lo stub passava un vector host pageable al kernel); (3) slot fissi, niente event/LRU: o tutti
    // gli expert spill di un layer ci stanno nel budget, o il ring resta disattivato.
    bool exp_ring_on = false;
    bool ring_init_done = false;
    int ring_slots = 0;
    size_t ring_slot_bytes = 0;
    std::vector<void*> ring_dev;                                  // [ring_slots] slot VRAM (slot_bytes ciascuno)
    std::vector<const uint8_t**> ring_gtab, ring_utab, ring_dtab; // [NL] tabelle puntatori su device
#ifndef Q4_CUDA_EMU
    cudaStream_t gstream = nullptr;
    std::vector<cudaGraphExec_t> gexec;   // [0] = senza testa LM, [1] = con testa LM
#endif

    Impl(const Model& mm, int ctx, bool kvh, bool kq8, bool kq4, double evp, bool bulk)
        : m(mm), h(mm.hp), max_ctx(ctx), kv_host(kvh), kv_q8(kq8 || kq4), kv_q4(kq4), expert_vram_pct(evp), bulk_vram(bulk) {}

    // ---------------------------------------------------------------- helpers
    float* dalloc_f(size_t n) {
        void* p = dmalloc(n * sizeof(float));
        dzero(p, n * sizeof(float));
        dev_allocs.push_back(p);
        return (float*)p;
    }
    // host pinned + mappata (zero-copy via PCIe): la GPU la legge via UVA con lo stesso puntatore device.
    float* hostalloc_f(size_t n) {
        void* dptr = nullptr;
        void* hp = hostalloc_mapped(n * sizeof(float), &dptr);
        host_allocs.push_back(hp);
        memset(hp, 0, n * sizeof(float));
        return (float*)dptr;
    }
    // libera un bloque e lo toglie da dev_allocs (altrimenti il distruttore fa double free)
    void release(void* ptr) {
        if (!ptr) return;
        dev_allocs.erase(std::remove(dev_allocs.begin(), dev_allocs.end(), ptr), dev_allocs.end());
        dfree(ptr);
    }
    DevW up(const TensorInfo* t) {
        DevW d;
        // bulk-upload --mmap (port da qwen4): la tensor data e' gia' in VRAM (repointed by the single
        // cudaMemcpyAsync del ctor). Wrap it directly: no new alloc, no H2D copy.
        if (bulk_vram && dev_ptr(t->data)) {
            d.p = (uint8_t*)t->data;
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
    float* upvec(const TensorInfo* t) {
        std::vector<float> v = load_f32(*t);
        float* p = dalloc_f(v.size());
        h2d(p, v.data(), v.size() * sizeof(float));
        dense_bytes += v.size() * sizeof(float);
        return p;
    }
    void mv(const DevW& w, const float* x, float* y, int64_t rows, int64_t row0 = 0) {
        const int nl = pick_nl(w.type, w.K), blk = mv_block(rows, nl, kMvBlock), rpb = (blk / 32) * (32 / nl);
        Q4_LAUNCH(gk::k_matvec, cdiv(rows, rpb), blk, xs_bytes(w.K), w.type, w.p + row0 * w.rb, w.rb, w.K,
                  (int)rows, x, y, nl);
    }

    // Un gruppo di matvec indipendenti sullo stesso x (port da qwen4 mv_group): fuse <=4 segmenti con
    // stesso K in un solo k_matvec_multi (un launch invece di n); altrimenti lanci separati.
    // Stesso row_dot/nl di k_matvec: risultati bit-identici.
    struct Seg { const DevW* w; float* y; int64_t rows; };
    void mv_group(const Seg* sg, int n, const float* x) {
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

    // Q4_NANCHECK=1: dopo ogni blocco controlla errori CUDA, NaN/Inf e output tutto zero (lento, solo debug).
    void check(const char* what, int il, const float* dev, int n) {
        static const bool on = [] { const char* e = getenv("Q4_NANCHECK"); return e && atoi(e) != 0; }();
        if (!on || graph_on) return;   // graph mode: niente dsync (romperebbe la cattura)
        std::string err;
#ifndef Q4_CUDA_EMU
        const cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) err = cudaGetErrorString(ce);
#endif
        if (err.empty()) {
            std::vector<float> v((size_t)n);
            d2h(v.data(), dev, (size_t)n * sizeof(float));
            bool nonzero = false;
            for (float x : v) {
                if (!std::isfinite(x)) { err = "NaN/Inf"; break; }
                if (x != 0.0f) nonzero = true;
            }
            if (err.empty() && !nonzero) err = "output tutto zero";
        }
        if (err.empty()) return;
        err = std::string("[nancheck] layer ") + std::to_string(il) + " " + what + ": " + err;
        fprintf(stderr, "%s\n", err.c_str());
        throw std::runtime_error(err);
    }

    // Q4_DBG_RES=1: log per-layer della norma del residuo (debug collasso a zero / overflow).
    void dbg_res(const char* tag, int il) {
        static const bool on = [] { const char* e = getenv("Q4_DBG_RES"); return e && atoi(e) != 0; }();
        if (!on || graph_on) return;   // graph mode: niente dsync (romperebbe la cattura)
        dsync();
        std::vector<float> v((size_t)E);
        d2h(v.data(), d_res, (size_t)E * sizeof(float));
        double ss = 0.0; float mx = 0.0f; long nz = 0;
        for (float x : v) {
            if (!std::isfinite(x)) { fprintf(stderr, "[dbg] %s il=%d NONFINITE\n", tag, il); return; }
            ss += (double)x * x;
            const float ax = x < 0.0f ? -x : x;
            if (ax > mx) mx = ax;
            if (x != 0.0f) ++nz;
        }
        fprintf(stderr, "[dbg] %s il=%d ||res||=%.4f max|.|=%.6f nz=%ld\n", tag, il, sqrt(ss), mx, nz);
    }

    void deltanet(int il);
    void full_attn(int il);
    void qsa_indexer(int il);   // QSA stage 1: raw key + pooled key + score (layer full-attn)
    void moe(int il);
    void body(bool head);
#ifndef Q4_CUDA_EMU
    void run_graph(bool head);   // CUDA graph decode (Q4_GRAPH=1): solo su build CUDA reale
#endif
    const float* mtp_run(int token, bool want_logits);
    void reset_states_();

    // Snapshot del estado recurrente (DeltaNet conv + ssm) for prefix reuse. The KV cache is positional
    // and NOT copied: after state_put_() it is enough that positions < pos hold the K/V of the same
    // tokens (same contract as GpuForward). qwen3.6 has NO PLE and NO QSA: the blob is only the
    // recurrent state + pos/mtp_pos.
    std::vector<float*> sn_conv, sn_ssm;
    std::vector<std::vector<float>> sn_idx_raw, sn_idx_pool;   // snapshot cache QSA (host)
    bool sn_allocated = false;
    int sn_pos = -1, sn_mtp_pos = 0;
    size_t conv_elems() const;
    size_t ssm_elems() const;
    size_t state_base_floats() const;
    size_t qsa_raw_live_floats() const;
    size_t qsa_pool_live_floats() const;
    bool allocate_snapshot_();
    bool save_state_();
    bool restore_state_(int n);
    bool state_get_(GpuForward::StateBlob& o);
    bool state_put_(const GpuForward::StateBlob& in);

    ~Impl() {
#ifndef Q4_CUDA_EMU
        for (cudaGraphExec_t e : gexec) if (e) cudaGraphExecDestroy(e);
        if (gstream) cudaStreamDestroy(gstream);
#endif
        for (void* p : dev_allocs) dfree(p);
        for (void* p : host_allocs) hostfree(p);
        // bulk-upload --mmap: unpin the registered host mmaps (the GGUFFile munmaps them later).
        // Real CUDA only: the emulator has no pinned-memory runtime (bulk_host_reg stays empty).
#ifndef Q4_CUDA_EMU
        for (auto& r : bulk_host_reg) cudaHostUnregister(r.first);
#endif
    }
};

// ------------------------------------------------------------------ deltanet (split tensors)
void Q36GpuForward::Impl::deltanet(int il) {
    const LayerDev& L = ld[il];
    const int S = h.ssm_state, nk = h.ssm_n_group, nv = h.ssm_dt_rank;
    
    // DEBUG layer 32
    static const bool debug_l32 = [] { const char* e = getenv("Q4_DEBUG_LAYER32"); return e && atoi(e) != 0; }();
    if (debug_l32 && il == 32) {
        fprintf(stderr, "[DEBUG] layer 32 deltanet start\n");
        fprintf(stderr, "[DEBUG] attn_qkv: p=%p type=%d K=%d rows=%ld rb=%ld\n",
                L.attn_qkv.p, L.attn_qkv.type, L.attn_qkv.K, L.attn_qkv.rows, L.attn_qkv.rb);
        fprintf(stderr, "[DEBUG] d_cur: %p\n", d_cur);
        fprintf(stderr, "[DEBUG] d_qkv: %p\n", d_qkv);
        fprintf(stderr, "[DEBUG] conv_dim=%d\n", conv_dim);
    }
    
    // fused: 4 matvec indipendenti su d_cur (stesso K=E): attn_qkv | attn_gate | ssm_beta | ssm_alpha
    const Seg sg[4] = {{&L.attn_qkv, d_qkv, conv_dim}, {&L.attn_gate, d_z, val_dim},
                       {&L.ssm_beta, d_ba, nv}, {&L.ssm_alpha, d_ba + nv, nv}};
    mv_group(sg, 4, d_cur);
    
    if (debug_l32 && il == 32 && !graph_on) {   // graph mode: dsync romperebbe la cattura
        dsync();
        std::vector<float> dbg(conv_dim);
        d2h(dbg.data(), d_qkv, conv_dim * sizeof(float));
        fprintf(stderr, "[DEBUG] d_qkv after matvec: first 10 values: ");
        for (int i = 0; i < 10 && i < conv_dim; ++i) fprintf(stderr, "%.6f ", dbg[i]);
        fprintf(stderr, "\n");
        bool all_zero = true;
        for (int i = 0; i < conv_dim; ++i) if (dbg[i] != 0.0f) { all_zero = false; break; }
        fprintf(stderr, "[DEBUG] d_qkv all zero: %s\n", all_zero ? "YES" : "NO");
    }
    
    check("deltanet.attn_qkv", il, d_qkv, conv_dim);
    check("deltanet.attn_gate", il, d_z, val_dim);
    Q4_LAUNCH(gk::k_dn_gates, 1, kSmBlock, 0, d_ba, L.dt_bias, L.ssm_a, d_beta, d_g, nv);
    Q4_LAUNCH(gk::k_dn_conv, cdiv(conv_dim, kSmBlock), kSmBlock, 0, d_qkv, L.conv1d, st_conv[il], d_conv, conv_dim, kc);
    check("deltanet.conv", il, d_conv, conv_dim);
    Q4_LAUNCH(gk::k_l2norm_g, 2 * nk, kSmBlock, gk::kRed, d_conv, d_conv, S, h.rms_eps);
    Q4_LAUNCH(gk::k_dn_recur, dim3(cdiv(S, kSmBlock / 32), nv), kSmBlock, (size_t)2 * S * sizeof(float), st_ssm[il], d_conv,
              d_g, d_beta, d_o, nk, S, key_dim);
    check("deltanet.recur", il, d_o, nv * S);
    // qwen35moe: build_norm_gated usa ggml_silu (ref qwen35moe.cpp), non sigmoid come qwen4exp.
    Q4_LAUNCH(gk::k_dn_norm_silu, nv, kSmBlock, gk::kRed, d_o, d_z, L.ssm_norm, d_fin, S, h.rms_eps);
    check("deltanet.norm", il, d_fin, nv * S);
    mv(L.ssm_out, d_fin, d_blk, E);
    check("deltanet.ssm_out", il, d_blk, E);
}

// ------------------------------------------------------------------ QSA indexer (stage 1, port da qwen4)
// Raw key per token (idx_raw, no norm/rope) + pooled key per block (idx_pool: mean -> norm -> rope sul
// primo membro) + score dei pool live contro la query. Side path: la selection/attention restano
// gestite da full_attn (stage 4/5). Graph mode: offset/branching da device (d_pos).
void Q36GpuForward::Impl::qsa_indexer(int il) {
    const LayerDev& L = ld[il];
    const int D = idx_dim, nh_i = idx_n_head, kp = idx_kpool;
    // graph mode: pos vive su device (d_pos), tutti gli offset/branching dipendono da device.
    const int* dp = graph_on ? d_pos : nullptr;
    // raw key: proietta cur e scrive DIRETTAMENTE nella cella di cache (no norm, no rope).
    // graph mode: k_matvec_pos scrive a idx_raw[*dpos*D + r] (offset da device, non da pos host).
    if (dp) {
        const int nl = pick_nl(L.idx_k.type, L.idx_k.K), blk = mv_block(D, nl, kMvBlock), rpb = (blk / 32) * (32 / nl);
        Q4_LAUNCH(gk::k_matvec_pos, cdiv(D, rpb), blk, xs_bytes(L.idx_k.K), L.idx_k.type, L.idx_k.p, L.idx_k.rb,
                  L.idx_k.K, D, d_cur, idx_raw[il], nl, dp, (int64_t)D);
    } else {
        mv(L.idx_k, d_cur, idx_raw[il] + (size_t)pos * D, D);
    }
    // build della pooled key solo quando un block di kp celle si e' completato (pos+1 == multiplo di kp).
    // graph mode: il kernel decide da d_pos (early-exit se non boundary); grid fissa = 1.
    if (dp) {
        Q4_LAUNCH(gk::k_idx_pool, 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float), idx_raw[il], L.ikn,
                  idx_pool[il], 0, h.rope_base, h.rms_eps, D, h.rope_dim, kp, dp);
    } else if ((pos + 1) % kp == 0) {
        const int p = pos / kp;
        Q4_LAUNCH(gk::k_idx_pool, 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float), idx_raw[il], L.ikn,
                  idx_pool[il], p, h.rope_base, h.rms_eps, D, h.rope_dim, kp, nullptr);
    }
    // query: proietta cur in scratch, poi per-head RMS-norm + rope a pos.
    mv(L.idx_q, d_cur, d_iqraw, (int64_t)nh_i * D);
    Q4_LAUNCH(gk::k_idx_q, nh_i, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iqraw, L.iqn, d_iq,
              pos, dp, h.rope_base, h.rms_eps, D, h.rope_dim);
    // score di ogni pool live contro la query (causal self-mask dentro il kernel).
    // graph mode: grid fissa = idx_pool_cap (i pool invisibili scrivono -inf, k_idx_topk li clampa).
    const int n_pool = graph_on ? idx_pool_cap : (pos + kp) / kp;   // ceil((pos+1)/kp)
    Q4_LAUNCH(gk::k_idx_score, n_pool, kSmBlock, (size_t)(D + 32) * sizeof(float), d_iq, idx_pool[il],
              d_iscore, pos, dp, nh_i, D, kp, 1.0f / sqrtf((float)D));
}

// ------------------------------------------------------------------ full attention
void Q36GpuForward::Impl::full_attn(int il) {
    const LayerDev& L = ld[il];
    const int Dh = h.head_dim, nh = h.n_head, nkv = h.n_head_kv;
    if (pos >= max_ctx) throw std::runtime_error("context over max_ctx");
    // graph mode: pos letto da device (d_pos), cosi' lo stesso graph vale per ogni posizione.
    const int* dp = graph_on ? d_pos : nullptr;
    if (qsa_on) qsa_indexer(il);
    {
        // fused: 3 matvec indipendenti su d_cur (stesso K=E): attn_q | attn_k | attn_v
        const Seg sg[3] = {{&L.attn_q, d_qf, L.attn_q.rows}, {&L.attn_k, d_kraw, L.attn_k.rows}, {&L.attn_v, d_vraw, L.attn_v.rows}};
        mv_group(sg, 3, d_cur);
    }
    // QSA stage 4/5 (port da qwen4): attention sparsa sulle celle selezionate. La decisione e' host-side
    // e deterministica: quando il CEILING della selection (kSelMax = kpool*(top_k/kpool)+kpool-1) e'
    // sotto il contesto, la scan densa costa meno di quella sparsa. Sotto ctx <= 2048 la selection
    // copre tutto, quindi il path DENSO resta bit-identico all'oracolo CPU. Sotto CUDA graph il path
    // sparse e' SEMPRE usato (il graph e' catturato una volta, pos e' device-driven, il gate host
    // pos+1>kSelMax non puo' funzionare).
    const bool sparse = qsa_on && idx_kpool > 0 && idx_top_k > 0 &&
                        (graph_on || pos + 1 > gk::kSelMax);
    if (sparse) {
        // graph mode: n_pool/n_top calcolati device-side da k_idx_topk da d_pos (grid fissa).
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
            Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                      d_q, d_gattn, kcache[il], vcache[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps);
            Q4_LAUNCH(gk::k_attn_sparse, dim3(nh, attn_ns_sparse), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float),
                      d_q, kcache[il], vcache[il], d_sel_cells, d_sel_n + 1, d_pm, d_pl, d_pacc,
                      nh, nkv, Dh, kvd, attn_ns_sparse, 1.0f / sqrtf((float)Dh));
        }
        Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns_sparse + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns_sparse);
        mv(L.attn_o, d_att, d_blk, E);
        return;
    }
    if (kv_q8) {
        // KV quantizzato Q8 per segment (seg = head_dim+4 byte): kernel q8, cache in kq8/vq8 (device o host pinned).
        Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                  d_q, d_gattn, kq8[il], vq8[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps, nkv, kv_seg);
        Q4_LAUNCH(gk::k_attn_part_q8, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kq8[il], vq8[il],
                  d_pm, d_pl, d_pacc, nh, nkv, Dh, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh), kv_seg);
    } else {
        Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                  d_q, d_gattn, kcache[il], vcache[il], nh, Dh, kvd, h.rope_dim, pos, dp, h.rope_base, h.rms_eps);
        Q4_LAUNCH(gk::k_attn_part, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kcache[il], vcache[il],
                  d_pm, d_pl, d_pacc, nh, nkv, Dh, kvd, pos, dp, attn_ns, 1.0f / sqrtf((float)Dh));
    }
    Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
    mv(L.attn_o, d_att, d_blk, E);
}

// ------------------------------------------------------------------ MoE
void Q36GpuForward::Impl::moe(int il) {
    const LayerDev& L = ld[il];
    const int NE = h.n_expert, K = h.n_expert_used, FF = h.n_ff_exp, FS = h.n_ff_shexp;
    int* ids = d_ids + (size_t)il * K;
    float* wts = d_wts + (size_t)il * K;
    // fused: 4 matvec indipendenti su d_cur (stesso K=E): gate_inp | gate_shexp | up_shexp | gate_inp_shexp
    const Seg sg[4] = {{&L.gate_inp, d_rl, NE}, {&L.gate_shexp, d_gs, FS},
                       {&L.up_shexp, d_us, FS}, {&L.gate_inp_shexp, d_sg, 1}};
    mv_group(sg, 4, d_cur);
    Q4_LAUNCH(gk::k_router_topk, 1, kSmBlock, (size_t)(NE + 96) * sizeof(float), d_rl, NE, K, ids, wts);
    // Hook dei calibration (q4_experts_cuda --gpu): la route di quest token e' serva in ids/wts.
    // Letti ONLY aqui (on_route null di default): la d2h + dsync e' slow, but e' la only way
    // la q4_experts_cuda produce la list used.q36exp (without quest la list e' all-zero ->
    // all expert in host pinned -> PCIe-bound forward).
    if (on_route && *on_route && !graph_on) {   // graph mode: on_route gestito in step() (bulk d2h post-graph)
        dsync();
        std::vector<int32_t> hid((size_t)K);
        std::vector<float> hw((size_t)K);
        d2h(hid.data(), ids, (size_t)K * sizeof(int));
        d2h(hw.data(), wts, (size_t)K * sizeof(float));
        (*on_route)(il, hid.data(), hw.data(), K);
    }
    const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
    const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
    Q4_LAUNCH(gk::k_moe_gate_up, dim3(cdiv(FF, rpbg), K), kMvBlock, xs_bytes(E), L.tg, L.tu, L.gtab, L.utab,
              ids, E, FF, L.rbg, L.rbu, d_cur, d_hgu, nlg);
    Q4_LAUNCH(gk::k_moe_down, dim3(cdiv(E, rpbd), K), kMvBlock, xs_bytes(FF), L.td, L.dtab, ids, FF, E,
              L.rbd, d_hgu, d_oexp, nld);
    Q4_LAUNCH(gk::k_silu_mul, cdiv(FS, kSmBlock), kSmBlock, 0, d_gs, d_us, FS);
    mv(L.down_shexp, d_gs, d_osh, E);
    Q4_LAUNCH(gk::k_moe_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_oexp, wts, d_osh, d_sg, d_blk, E, K);
}

// ------------------------------------------------------------------ body (single stream, pre-norm)
void Q36GpuForward::Impl::body(bool head) {
    Q4_LAUNCH(gk::k_bcast, cdiv(E, kSmBlock), kSmBlock, 0, d_emb, d_res, E, 1);   // hc=1: res = emb
    for (int il = 0; il < h.n_layer; ++il) {
        const LayerDev& L = ld[il];
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_res, L.attn_norm, d_cur, E, 0, h.rms_eps);
        if (h.recr(il)) deltanet(il);
        else full_attn(il);
        check(h.recr(il) ? "deltanet" : "full_attn", il, d_blk, E);
        // BUG FIX: k_add2(d_res,d_res,d_blk) contava il residuo DOPPIO (res = 2*res + blk).
        Q4_LAUNCH(gk::k_res_add, cdiv(E, kSmBlock), kSmBlock, 0, d_res, d_blk, E);
        dbg_res("post-attn", il);
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_res, L.post_attn_norm, d_cur, E, 0, h.rms_eps);
        moe(il);
        check("moe", il, d_blk, E);
        // BUG FIX: come sopra, niente aliasing r == a.
        Q4_LAUNCH(gk::k_res_add, cdiv(E, kSmBlock), kSmBlock, 0, d_res, d_blk, E);
        dbg_res("post-moe", il);
        if (on_layer && *on_layer) {
            std::vector<float> dbg(E);
            dsync();
            d2h(dbg.data(), d_res, (size_t)E * sizeof(float));
            (*on_layer)(il, dbg.data());
        }
    }
    if (!head) return;
    Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_res, output_norm, d_cur, E, 0, h.rms_eps);
    mv(out_w, d_cur, d_logits, h.n_vocab);
    check("lm_head", h.n_layer, d_logits, h.n_vocab);
}

#ifndef Q4_CUDA_EMU
// Esegue il token con un CUDA graph (catturato alla prima occorrenza). Port da qwen4 GpuForward::Impl::run_graph.
// Un graph per variante (head=0 senza testa LM, head=1 con): pos vive su d_pos, quindi lo stesso graph
// vale per ogni posizione. Niente sync dentro body() (check/dbg_res/on_route gated da !graph_on).
void Q36GpuForward::Impl::run_graph(bool head) {
    if (!gstream) ck(cudaStreamCreate(&gstream), "cudaStreamCreate");   // bloccante: ordinato con h2d/d2h di default
    const size_t bi = head ? 1 : 0;
    if (gexec.size() <= bi) gexec.resize(bi + 1, nullptr);
    if (!gexec[bi]) {
        q4::cur_stream() = gstream;
        ck(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        try {
            body(head);
        } catch (...) {
            cudaGraph_t gg = nullptr;
            cudaStreamEndCapture(gstream, &gg);
            if (gg) cudaGraphDestroy(gg);
            q4::cur_stream() = nullptr;
            throw;
        }
        cudaGraph_t g = nullptr;
        const cudaError_t e = cudaStreamEndCapture(gstream, &g);
        q4::cur_stream() = nullptr;
        ck(e, "EndCapture");
        const cudaError_t e2 = cudaGraphInstantiateWithFlags(&gexec[bi], g, 0);
        cudaGraphDestroy(g);
        if (e2 != cudaSuccess) {
            // Niente headroom per il graph exec (daemon concorrenti / VRAM stretta): degrada gracefully.
            cudaGetLastError();
            fprintf(stderr, "[gpu q36] Q4_GRAPH: instantiate failed (OOM); fallback direct exec\n");
            graph_on = false;
            q4::cur_stream() = nullptr;
            body(head);
            return;
        }
    }
    ck(cudaGraphLaunch(gexec[bi], gstream), "GraphLaunch");
}
#endif

// ------------------------------------------------------------------ MTP draft block
const float* Q36GpuForward::Impl::mtp_run(int token, bool want_logits) {
    const LayerDev& L = ld[mtp_il];
    if (mtp_pos >= max_ctx) throw std::runtime_error("mtp context full");
    if (token < 0 || token >= h.n_vocab) throw std::runtime_error("mtp token out of vocabulary");
    const int save_pos = pos, save_ns = attn_ns;
    pos = mtp_pos;
    try {
        dequant_tensor_row(*m.tok_embd, token, h_emb.data());
        h2d(d_emb, h_emb.data(), (size_t)E * sizeof(float));
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_emb, L.enorm, d_men, E, 0, h.rms_eps);
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_tres, L.hnorm, d_mhn, E, 0, h.rms_eps);
        Q4_LAUNCH(gk::k_mtp_cat, cdiv(2 * E, kSmBlock), kSmBlock, 0, d_men, d_mhn, d_meh, E, 1);
        mv(L.eh_proj, d_meh, d_mres, E);
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_mres, L.attn_norm, d_cur, E, 0, h.rms_eps);
        // full attention (draft cache)
        {
            // fused: 3 matvec indipendenti su d_cur (stesso K=E): attn_q | attn_k | attn_v
            const Seg sg[3] = {{&L.attn_q, d_qf, L.attn_q.rows}, {&L.attn_k, d_kraw, L.attn_k.rows}, {&L.attn_v, d_vraw, L.attn_v.rows}};
            mv_group(sg, 3, d_cur);
            const int Dh = h.head_dim, nh = h.n_head, nkv = h.n_head_kv;
            if (kv_q8) {
                Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                          d_q, d_gattn, kq8[mtp_il], vq8[mtp_il], nh, Dh, kvd, h.rope_dim, pos, nullptr, h.rope_base, h.rms_eps, nkv, kv_seg);
                Q4_LAUNCH(gk::k_attn_part_q8, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kq8[mtp_il], vq8[mtp_il],
                          d_pm, d_pl, d_pacc, nh, nkv, Dh, pos, nullptr, attn_ns, 1.0f / sqrtf((float)Dh), kv_seg);
            } else {
                Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), d_qf, d_kraw, d_vraw, L.qn, L.kn,
                          d_q, d_gattn, kcache[mtp_il], vcache[mtp_il], nh, Dh, kvd, h.rope_dim, pos, nullptr, h.rope_base, h.rms_eps);
                Q4_LAUNCH(gk::k_attn_part, dim3(nh, attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), d_q, kcache[mtp_il], vcache[mtp_il],
                          d_pm, d_pl, d_pacc, nh, nkv, Dh, kvd, pos, nullptr, attn_ns, 1.0f / sqrtf((float)Dh));
            }
            Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(attn_ns + 32) * sizeof(float), d_pm, d_pl, d_pacc, d_gattn, d_att, Dh, attn_ns);
            mv(L.attn_o, d_att, d_blk, E);
        }
        Q4_LAUNCH(gk::k_res_add, cdiv(E, kSmBlock), kSmBlock, 0, d_mres, d_blk, E);   // BUG FIX aliasing r==a
        Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_mres, L.post_attn_norm, d_cur, E, 0, h.rms_eps);
        // MoE (draft)
        {
            const int NE = h.n_expert, K = h.n_expert_used, FF = h.n_ff_exp, FS = h.n_ff_shexp;
            int* ids = d_ids + (size_t)mtp_il * K;
            float* wts = d_wts + (size_t)mtp_il * K;
            // fused: 4 matvec indipendenti su d_cur (stesso K=E): gate_inp | gate_shexp | up_shexp | gate_inp_shexp
            const Seg sg[4] = {{&L.gate_inp, d_rl, NE}, {&L.gate_shexp, d_gs, FS},
                               {&L.up_shexp, d_us, FS}, {&L.gate_inp_shexp, d_sg, 1}};
            mv_group(sg, 4, d_cur);
            Q4_LAUNCH(gk::k_router_topk, 1, kSmBlock, (size_t)(NE + 96) * sizeof(float), d_rl, NE, K, ids, wts);
            const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
            const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
            Q4_LAUNCH(gk::k_moe_gate_up, dim3(cdiv(FF, rpbg), K), kMvBlock, xs_bytes(E), L.tg, L.tu, L.gtab, L.utab,
                      ids, E, FF, L.rbg, L.rbu, d_cur, d_hgu, nlg);
            Q4_LAUNCH(gk::k_moe_down, dim3(cdiv(E, rpbd), K), kMvBlock, xs_bytes(FF), L.td, L.dtab, ids, FF, E,
                      L.rbd, d_hgu, d_oexp, nld);
            Q4_LAUNCH(gk::k_silu_mul, cdiv(FS, kSmBlock), kSmBlock, 0, d_gs, d_us, FS);
            mv(L.down_shexp, d_gs, d_osh, E);
            Q4_LAUNCH(gk::k_moe_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_oexp, wts, d_osh, d_sg, d_blk, E, K);
        }
        Q4_LAUNCH(gk::k_res_add, cdiv(E, kSmBlock), kSmBlock, 0, d_mres, d_blk, E);   // BUG FIX aliasing r==a
        if (want_logits) {
            Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, d_mres, L.shnorm, d_cur, E, 0, h.rms_eps);
            mv(out_w, d_cur, d_mlogits, h.n_vocab);
            d2h(h_mlogits.data(), d_mlogits, (size_t)h.n_vocab * sizeof(float));
        }
    } catch (...) {
        pos = save_pos; attn_ns = save_ns;
        throw;
    }
    pos = save_pos; attn_ns = save_ns;
    ++mtp_pos;
    return want_logits ? h_mlogits.data() : nullptr;
}

void Q36GpuForward::Impl::reset_states_() {
    pos = 0; mtp_pos = 0;
    for (float* p : st_conv) if (p) dzero(p, 0);  // no-op size; states zeroed at alloc
    for (size_t i = 0; i < st_conv.size(); ++i) {
        if (st_conv[i]) dzero(st_conv[i], (size_t)(kc - 1) * conv_dim * sizeof(float));
        if (st_ssm[i]) dzero(st_ssm[i], (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state * sizeof(float));
    }
}

// ------------------------------------------------------------------ state snapshot (prefix reuse)
// The ONLY recurrent state of qwen3.6 is the DeltaNet one (conv window + ssm matrix) per recurrent
// layer: there is NO PLE ring. The KV cache is positional: restoring the recurrent state at position n
// is enough, because the K/V rows [0..n) belong to the same tokens. With Q4_QSA=1 the indexer caches
// (idx_raw/idx_pool) are part of the state too (port da qwen4): they are snapshot/restored alongside.
size_t Q36GpuForward::Impl::conv_elems() const {
    return (size_t)(kc - 1) * conv_dim;
}
size_t Q36GpuForward::Impl::ssm_elems() const {
    return (size_t)h.ssm_dt_rank * h.ssm_state * h.ssm_state;
}
size_t Q36GpuForward::Impl::state_base_floats() const {
    size_t n = 0;
    for (size_t i = 0; i < st_conv.size(); ++i) {
        if (st_conv[i]) n += conv_elems();
        if (st_ssm[i]) n += ssm_elems();
    }
    return n;
}
size_t Q36GpuForward::Impl::qsa_raw_live_floats() const {
    if (!qsa_on || pos <= 0 || idx_dim <= 0) return 0;
    size_t n = 0;
    for (float* p : idx_raw) if (p) n += (size_t)pos * idx_dim;
    return n;
}
size_t Q36GpuForward::Impl::qsa_pool_live_floats() const {
    if (!qsa_on || pos <= 0 || idx_dim <= 0 || idx_kpool <= 0) return 0;
    const size_t pools = (size_t)pos / (size_t)idx_kpool;
    size_t n = 0;
    for (float* p : idx_pool) if (p) n += pools * idx_dim;
    return n;
}
bool Q36GpuForward::Impl::allocate_snapshot_() {
    if (sn_allocated) return true;
    if (st_conv.empty()) return false;
    sn_conv.assign(st_conv.size(), nullptr);
    sn_ssm.assign(st_ssm.size(), nullptr);
    for (size_t i = 0; i < st_conv.size(); ++i) {
        if (st_conv[i]) sn_conv[i] = dalloc_f(conv_elems());
        if (st_ssm[i]) sn_ssm[i] = dalloc_f(ssm_elems());
    }
    sn_allocated = true;
    return true;
}
bool Q36GpuForward::Impl::save_state_() {
    if (pos < 0 || pos > max_ctx) return false;
    if (!allocate_snapshot_()) return false;
    for (size_t i = 0; i < st_conv.size(); ++i) {
        if (st_conv[i]) d2d(sn_conv[i], st_conv[i], conv_elems() * sizeof(float));
        if (st_ssm[i]) d2d(sn_ssm[i], st_ssm[i], ssm_elems() * sizeof(float));
    }
    // QSA indexer caches (port da qwen4): snapshot su host (vettori), non serve device scratch.
    if (qsa_on) {
        const size_t raw_n = (size_t)pos * idx_dim;
        const size_t pool_n = idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;
        sn_idx_raw.assign(idx_raw.size(), {});
        sn_idx_pool.assign(idx_pool.size(), {});
        for (size_t i = 0; i < idx_raw.size(); ++i) {
            if (idx_raw[i] && raw_n) {
                sn_idx_raw[i].resize(raw_n);
                d2h(sn_idx_raw[i].data(), idx_raw[i], raw_n * sizeof(float));
            }
        }
        for (size_t i = 0; i < idx_pool.size(); ++i) {
            if (idx_pool[i] && pool_n) {
                sn_idx_pool[i].resize(pool_n);
                d2h(sn_idx_pool[i].data(), idx_pool[i], pool_n * sizeof(float));
            }
        }
    }
    dsync();
    sn_pos = pos;
    sn_mtp_pos = mtp_pos;
    return true;
}
bool Q36GpuForward::Impl::restore_state_(int n) {
    if (!sn_allocated || sn_pos < 0 || sn_pos != n) return false;
    // Validazione completa QSA prima di modificare lo stato GPU (come qwen4).
    if (qsa_on) {
        if (sn_idx_raw.size() != idx_raw.size() || sn_idx_pool.size() != idx_pool.size()) return false;
        const size_t raw_n = (size_t)sn_pos * idx_dim;
        const size_t pool_n = idx_kpool > 0 ? (size_t)sn_pos / idx_kpool * idx_dim : 0;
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
        if (st_conv[i]) d2d(st_conv[i], sn_conv[i], conv_elems() * sizeof(float));
        if (st_ssm[i]) d2d(st_ssm[i], sn_ssm[i], ssm_elems() * sizeof(float));
    }
    if (qsa_on) {
        const size_t raw_n = (size_t)sn_pos * idx_dim;
        const size_t pool_n = idx_kpool > 0 ? (size_t)sn_pos / idx_kpool * idx_dim : 0;
        for (size_t i = 0; i < idx_raw.size(); ++i)
            if (idx_raw[i] && raw_n) h2d(idx_raw[i], sn_idx_raw[i].data(), raw_n * sizeof(float));
        for (size_t i = 0; i < idx_pool.size(); ++i)
            if (idx_pool[i] && pool_n) h2d(idx_pool[i], sn_idx_pool[i].data(), pool_n * sizeof(float));
    }
    dsync();
    pos = sn_pos;
    mtp_pos = sn_mtp_pos;
    return true;
}
bool Q36GpuForward::Impl::state_get_(GpuForward::StateBlob& o) {
    if (pos < 0 || pos > max_ctx) return false;
    const size_t n = state_base_floats();
    if (n == 0) return false;

    o.data.resize(n);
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
    // QSA indexer caches (port da qwen4): vuoti se qsa_on=false (state_put_ li verifica).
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
        const size_t pool_n = idx_kpool > 0 ? (size_t)pos / idx_kpool * idx_dim : 0;
        for (float* src : idx_raw) {
            if (src && raw_n) { d2h(rp, src, raw_n * sizeof(float)); rp += raw_n; }
        }
        for (float* src : idx_pool) {
            if (src && pool_n) { d2h(pp, src, pool_n * sizeof(float)); pp += pool_n; }
        }
    }

    dsync();
    o.pos = pos;
    o.mtp_pos = mtp_pos;
    o.prev1 = -1;
    o.prev2 = -1;
    return true;
}
bool Q36GpuForward::Impl::state_put_(const GpuForward::StateBlob& in) {
    if (in.pos < 0 || in.pos > max_ctx) return false;
    if (in.data.size() != state_base_floats()) return false;
    if (qsa_on) {
        // Blob QSA: valida dimensioni contro la config corrente (come qwen4).
        if (in.qsa_max_ctx != max_ctx || in.qsa_idx_dim != idx_dim || in.qsa_kpool != idx_kpool) return false;
        const size_t raw_n = (size_t)in.pos * idx_dim;
        const size_t pool_n = idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;
        size_t expected_raw = 0, expected_pool = 0;
        for (float* src : idx_raw) if (src) expected_raw += raw_n;
        for (float* src : idx_pool) if (src) expected_pool += pool_n;
        if (in.qsa_raw.size() != expected_raw || in.qsa_pool.size() != expected_pool) return false;
    } else {
        if (!in.qsa_raw.empty() || !in.qsa_pool.empty() ||
            in.qsa_max_ctx || in.qsa_idx_dim || in.qsa_kpool)
            return false;   // blob from another arch / QSA attivo in un'altra config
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
    if (qsa_on) {
        const size_t raw_n = (size_t)in.pos * idx_dim;
        const size_t pool_n = idx_kpool > 0 ? (size_t)in.pos / idx_kpool * idx_dim : 0;
        const float* rp = in.qsa_raw.data();
        const float* pp = in.qsa_pool.data();
        for (float* dst : idx_raw) {
            if (dst && raw_n) { h2d(dst, rp, raw_n * sizeof(float)); rp += raw_n; }
        }
        for (float* dst : idx_pool) {
            if (dst && pool_n) { h2d(dst, pp, pool_n * sizeof(float)); pp += pool_n; }
        }
    }
    dsync();
    pos = in.pos;
    mtp_pos = in.mtp_pos;
    return true;
}

// ------------------------------------------------------------------ constructor
Q36GpuForward::Q36GpuForward(const Model& m, int max_ctx, double expert_vram_pct, const std::string& expert_list, bool kv_host, bool kv_q8, bool bulk_vram, bool kv_q4)
    : p_(new Impl(m, max_ctx, kv_host, kv_q8, kv_q4, expert_vram_pct, bulk_vram)) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    I.on_route = &on_route;
    I.on_layer = &on_layer;   // senza questo il dump per layer non scattava mai
    {
        const char* eg = getenv("Q4_GRAPH");
        I.graph_on = eg && atoi(eg) != 0;
        if (I.graph_on) fprintf(stderr, "[gpu q36] Q4_GRAPH=1: CUDA graph per il decode (port da qwen4)\n");
        const char* ef = getenv("Q4_FUSE");
        I.fuse = ef && atoi(ef) != 0;
        if (I.fuse) fprintf(stderr, "[gpu q36] Q4_FUSE=1: fused matvec (k_matvec_multi)\n");
        const char* eq = getenv("Q4_QSA");
        I.qsa_on = eq && atoi(eq) != 0;
        if (I.qsa_on) fprintf(stderr, "[gpu q36] Q4_QSA=1: QSA indexer stage 1-5 (port da qwen4)\n");
    }
#ifndef Q4_CUDA_EMU
    cudaSetDeviceFlags(cudaDeviceMapHost);   // ignorato se il contesto esiste gia': serve per hostalloc_mapped (UVA)
#endif
    try {
        // --- bulk-upload --mmap (port da qwen4): UN cudaMemcpyAsync dell'intero GGUF in un device buffer,
        // poi repoint di ogni tensore quantizzato. cudaHostRegister la mmap (page-aligned) cosi' la
        // singola H2D e' una DMA pinned veloce. token_embd / per_layer_token_embd + F32 restano host
        // (dequant). Real CUDA only: l'emulatore non ha pinned-memory / async-copy runtime.
#ifndef Q4_CUDA_EMU
        if (I.bulk_vram) {
            if (!m.src_) throw std::runtime_error("--mmap requires a GGUFFile-backed model");
            const int nsh = m.src_->n_shards();
            for (int s = 0; s < nsh; ++s) {
                uint64_t sz = 0, ds = 0;
                const uint8_t* host = m.src_->shard_mmap(s, &sz, &ds);
                // cudaHostRegister richiede ptr E size page-aligned. La base mmap e' page-aligned ma
                // la size no': arrotonda su. La regione mappata copre gia' quelle pagine (mmap
                // arrotonda internamente), quindi registrare lo span padded e' safe; copiamo solo i byte reali.
                const size_t page = 4096;
                const size_t reg_sz = (size_t)((sz + page - 1) / page * page);
                // Il pinning e' solo un'ottimizzazione zero-copy: su pagine file-backed MAP_PRIVATE il
                // driver puo' rifiutare cudaHostRegister. Best-effort: se fallisce saltiamo il pin e la
                // cudaMemcpyAsync sotto funziona comunque su memoria host pageable.
                cudaError_t reg_err = cudaHostRegister((void*)host, reg_sz, cudaHostRegisterDefault);
                if (reg_err == cudaSuccess) {
                    I.bulk_host_reg.push_back(std::make_pair((void*)host, reg_sz));
                } else {
                    cudaGetErrorString(reg_err); // swallow: pinning optional
                    cudaGetLastError();          // clear the sticky error
                }
                // UN device buffer che mirrora l'intera mmap, riempito da una singola copia async
                void* dev = nullptr;
                ck(cudaMalloc(&dev, (size_t)sz), "bulk cudaMalloc");
                ck(cudaMemcpyAsync(dev, host, (size_t)sz, cudaMemcpyHostToDevice, 0), "bulk memcpyAsync");
                I.dev_allocs.push_back(dev);
                I.bulk_dev.push_back(std::make_pair((const uint8_t*)dev, (size_t)sz));
                // repoint dei tensori quantizzati di questo shard al device buffer. Il GGUFFile
                // sottostante e' non-const (owned dal caller); const_cast e' legale qui.
                static const std::vector<std::string> kSkip = {"token_embd.weight", "per_layer_token_embd.weight"};
                const_cast<GGUFFile*>(m.src_)->repoint_shard_to_device(s, (const uint8_t*)dev, ds, kSkip);
                I.dense_bytes += (size_t)sz;  // lae mmap intera ora vive in VRAM
            }
            // aspetta le copie prima che un kernel legga i pesi device
            ck(cudaDeviceSynchronize(), "bulk memcpy wait");
        }
#endif
        I.E = h.n_embd;
        I.kc = h.ssm_conv;
        I.key_dim = h.ssm_state * h.ssm_n_group;
        I.val_dim = h.ssm_state * h.ssm_dt_rank;
        I.conv_dim = 2 * I.key_dim + I.val_dim;
        I.qh = h.head_dim * h.n_head;
        I.kvd = h.head_dim * h.n_head_kv;
        // Q4_KV_Q4 ha la precedence su Q4_KV_Q8: lae lae e' Q4 si both are requested (Impl ctor ya set kv_q4).
        if (kv_q4 && kv_q8) fprintf(stderr, "[gpu q36] Q4_KV_Q4=1 ha la precedence: KV e' Q4, Q8 ignored\n");
        I.kv_seg = I.kv_q4 ? h.head_dim / 2 + 4 : h.head_dim + 4;   // byte di un segment: Q4 = head_dim/2+4, Q8 = head_dim+4
        // QSA indexer (port da qwen4): parametri dal GGUF (attention.indexer.*). Q4_QSA=1 ma il modello
        // non ha i tensori indexer (qwen35moe standard: sparse_indexer=False) -> qsa_on=false + warning.
        I.idx_dim = h.idx_head_size;
        I.idx_n_head = h.idx_n_head;
        I.idx_kpool = h.idx_kpool;
        I.idx_top_k = h.idx_top_k;
        if (I.qsa_on && (I.idx_dim <= 0 || I.idx_n_head <= 0 || I.idx_top_k <= 0 || I.idx_kpool <= 0)) {
            fprintf(stderr, "[gpu q36] Q4_QSA=1 ma il modello non ha l'indexer QSA (attention.indexer.* assenti): disattivato\n");
            I.qsa_on = false;
        }
        if (h.ssm_dt_rank % h.ssm_n_group != 0) throw std::runtime_error("v heads non multiple of k heads");
        if (h.hc != 0) throw std::runtime_error("qwen35moe GPU forward: hyper_connection.count must be 0");

        const int NL = h.n_layer, NV = h.ssm_dt_rank, S = h.ssm_state, K = h.n_expert_used, NE = h.n_expert;
        const bool has_mtp = h.n_nextn > 0 && h.n_layer_all > h.n_layer &&
                             m.layers[h.n_layer].nextn_eh_proj && m.layers[h.n_layer].nextn_enorm &&
                             m.layers[h.n_layer].nextn_hnorm && m.layers[h.n_layer].nextn_shared_head_norm &&
                             !h.recr(h.n_layer);
        I.mtp_on = has_mtp;
        if (has_mtp) { I.mtp_il = h.n_layer; }
        const int NLm = NL + (I.mtp_on ? 1 : 0);

        I.ld.resize(NLm);
        for (int il = 0; il < NLm; ++il) {
            const Layer& L = m.layers[il];
            Impl::LayerDev& D = I.ld[il];
            
            // DEBUG layer 32 caricamento
            static const bool debug_l32_load = [] { const char* e = getenv("Q4_DEBUG_LAYER32"); return e && atoi(e) != 0; }();
            if (debug_l32_load && il == 32) {
                fprintf(stderr, "[DEBUG LOAD] layer 32: recr=%d\n", h.recr(il) ? 1 : 0);
                fprintf(stderr, "[DEBUG LOAD] attn_qkv tensor: %p\n", L.attn_qkv);
                if (L.attn_qkv) {
                    fprintf(stderr, "[DEBUG LOAD] attn_qkv: type=%d ne=[%ld,%ld] nbytes=%zu\n",
                            (int)L.attn_qkv->type, L.attn_qkv->ne[0], L.attn_qkv->ne[1], L.attn_qkv->nbytes);
                }
            }
            
            D.attn_norm = I.upvec(L.attn_norm);
            D.post_attn_norm = I.upvec(L.post_attention_norm);
            if (h.recr(il)) {
                D.attn_qkv = I.up(L.attn_qkv);
                
                if (debug_l32_load && il == 32) {
                    fprintf(stderr, "[DEBUG LOAD] layer 32 attn_qkv uploaded: p=%p type=%d K=%d rows=%ld rb=%ld\n",
                            D.attn_qkv.p, D.attn_qkv.type, D.attn_qkv.K, D.attn_qkv.rows, D.attn_qkv.rb);
                }
                D.attn_gate = I.up(L.attn_gate);
                D.ssm_beta = I.up(L.ssm_beta);
                D.ssm_alpha = I.up(L.ssm_alpha);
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
                // QSA indexer weights (solo se qsa_on e il layer ha i tensori: il blocco MTP puo' non averli).
                if (I.qsa_on && L.idx_q_proj && L.idx_k_proj && L.idx_q_norm && L.idx_k_norm) {
                    D.idx_q = I.up(L.idx_q_proj);
                    D.idx_k = I.up(L.idx_k_proj);
                    D.iqn = I.upvec(L.idx_q_norm);
                    D.ikn = I.upvec(L.idx_k_norm);
                }
            }
            D.gate_inp = I.up(L.ffn_gate_inp);
            D.gate_shexp = I.up(L.ffn_gate_shexp);
            D.up_shexp = I.up(L.ffn_up_shexp);
            D.down_shexp = I.up(L.ffn_down_shexp);
            D.gate_inp_shexp = I.up(L.ffn_gate_inp_shexp);
            if (has_mtp && il == NL) {
                D.eh_proj = I.up(L.nextn_eh_proj);
                D.enorm = I.upvec(L.nextn_enorm);
                D.hnorm = I.upvec(L.nextn_hnorm);
                D.shnorm = I.upvec(L.nextn_shared_head_norm);
            }
        }
        I.output_norm = I.upvec(m.output_norm);
        I.out_w = I.up(m.output ? m.output : m.tok_embd);

        // states + caches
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
                // KV cache quantizzata per segment (head_dim): Q8 = 1 float scale + int8[head_dim] = head_dim+4 byte;
                // Q4 = 1 float scale + nibble[head_dim] = head_dim/2+4 byte (~6.5x less VRAM/RAM than fp32).
                const size_t nseg = (size_t)max_ctx * h.n_head_kv;
                const size_t nbytes = nseg * (size_t)I.kv_seg;
                if (I.kv_host) {
                    // Q8 + host: il KV quantizzato sta in RAM pinned+mappata (zero-copy via PCIe).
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
            } else if (I.kv_host) {
                // KV cache in host pinned RAM (zero-copy via PCIe): libera VRAM, paga traffico PCIe per token.
                const size_t nkv = (size_t)max_ctx * I.kvd;
                I.kcache[il] = I.hostalloc_f(nkv);
                I.vcache[il] = I.hostalloc_f(nkv);
                I.kv_host_bytes += 2 * nkv * sizeof(float);
            } else {
                I.kcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
                I.vcache[il] = I.dalloc_f((size_t)max_ctx * I.kvd);
            }
            // QSA indexer caches (solo layer full-attn con pesi indexer): raw key per token + pooled key per block.
            if (!h.recr(il) && I.qsa_on && I.ld[il].idx_k.p) {
                const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
                I.idx_raw[il] = I.dalloc_f((size_t)max_ctx * I.idx_dim);
                I.idx_pool[il] = I.dalloc_f((size_t)n_pool_cap * I.idx_dim);
                I.idx_bytes += (size_t)(max_ctx + n_pool_cap) * I.idx_dim * sizeof(float);
            }
        }

        const int E = I.E;
        I.d_emb = I.dalloc_f(E); I.d_res = I.dalloc_f(E); I.d_cur = I.dalloc_f(E); I.d_blk = I.dalloc_f(E);
        I.d_qkv = I.dalloc_f(I.conv_dim); I.d_z = I.dalloc_f(I.val_dim);
        I.d_ba = I.dalloc_f(2 * NV); I.d_beta = I.dalloc_f(NV); I.d_g = I.dalloc_f(NV);
        I.d_conv = I.dalloc_f(I.conv_dim); I.d_o = I.dalloc_f(I.val_dim); I.d_fin = I.dalloc_f(I.val_dim);
        I.d_qf = I.dalloc_f(2 * I.qh); I.d_q = I.dalloc_f(I.qh); I.d_gattn = I.dalloc_f(I.qh);
        I.d_kraw = I.dalloc_f(I.kvd); I.d_vraw = I.dalloc_f(I.kvd); I.d_att = I.dalloc_f(I.qh);
        I.d_rl = I.dalloc_f(NE); I.d_hgu = I.dalloc_f((size_t)K * I.h.n_ff_exp); I.d_oexp = I.dalloc_f((size_t)K * E);
        I.d_gs = I.dalloc_f(I.h.n_ff_shexp); I.d_us = I.dalloc_f(I.h.n_ff_shexp); I.d_osh = I.dalloc_f(E);
        I.d_sg = I.dalloc_f(1); I.d_logits = I.dalloc_f(h.n_vocab);
        I.d_wts = I.dalloc_f((size_t)NLm * K);
        I.d_ids = (int*)I.dalloc_f((size_t)NLm * K);
        I.d_pos = (int*)I.dalloc_f(1);   // posizione su device per il graph mode
        I.attn_ns = (max_ctx + gk::kAttnChunk - 1) / gk::kAttnChunk;
        I.d_pm = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pl = I.dalloc_f((size_t)h.n_head * I.attn_ns);
        I.d_pacc = I.dalloc_f((size_t)h.n_head * I.attn_ns * h.head_dim);
        // QSA indexer scratch (port da qwen4): raw key, query, score + selection list + sparse ns.
        if (I.qsa_on) {
            const int n_pool_cap = (max_ctx + I.idx_kpool - 1) / I.idx_kpool;
            I.idx_pool_cap = n_pool_cap;   // grid fissa di k_idx_score (graph mode)
            I.d_iqraw = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);
            I.d_iq = I.dalloc_f((size_t)I.idx_n_head * I.idx_dim);
            I.d_iscore = I.dalloc_f((size_t)n_pool_cap);
            // Selection list + scratch attention sparsa: dimensionati dal CEILING costante n_sel =
            // kSelMax (kpool*(top_k/kpool)+kpool-1), indipendente da max_ctx: il costo non cresce col ctx.
            I.d_sel_pool = (int*)I.dalloc_f((size_t)gk::kSelMax);
            I.d_sel_cells = (int*)I.dalloc_f((size_t)gk::kSelMax);
            I.d_sel_n = (int*)I.dalloc_f(8);
            I.attn_ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
        }
        if (I.mtp_on) {
            I.d_tres = I.dalloc_f(E); I.d_men = I.dalloc_f(E); I.d_mhn = I.dalloc_f(E);
            I.d_meh = I.dalloc_f((size_t)2 * E); I.d_mres = I.dalloc_f(E); I.d_mlogits = I.dalloc_f(h.n_vocab);
            I.h_tres.assign(E, 0.0f);
            I.h_mlogits.assign(h.n_vocab, 0.0f);
        }
        I.h_emb.assign(E, 0.0f);
        I.h_logits.assign(h.n_vocab, 0.0f);
        I.h_wts.assign((size_t)NL * K, 0.0f);
        I.h_ids.assign((size_t)NL * K, 0);

        // --- esperti: budget VRAM (expert_vram_pct / Q4_VRAM_MARGIN_MB) + expert_list; gli esperti che
        // non entrano restano in host pinned+mappata (zero-copy via PCIe, UVA): i kernel MoE leggono le
        // tabelle di puntatori gtab/utab/dtab, quindi nessuna modifica ai kernel (port da qwen4).
        size_t budget;
        {
            size_t f = 0, t = 0;
            dfree_info(&f, &t);
            // PCT semantics: expert_vram_pct = percent of TOTAL device VRAM for the experts.
            // The share is then capped by free VRAM minus margin (same margin as the auto path),
            // so an over-request is safe and never OOMs.
            bool explicit_share = I.expert_vram_pct >= 0.0;
            size_t share = 0;
            if (explicit_share) {
                double p = I.expert_vram_pct > 100.0 ? 100.0 : I.expert_vram_pct;
                share = (size_t)((double)t * p / 100.0);
            }
            {
                // Q4_EXPERT_VRAM_GB: absolute cap in GB, same semantics as the q4 forward. Without
                // this the knob is dead on q36 too (only Q4_EXPERT_VRAM_PCT was ever read).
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
            // margine lasciato libero DOPO gli esperti (contesto, moduli, display); override: Q4_VRAM_MARGIN_MB
            const char* env = getenv("Q4_VRAM_MARGIN_MB");
            size_t margin = (size_t)(env ? atoi(env) : 256) << 20;
            // Q4_GRAPH=1: cudaGraphInstantiateWithFlags richiede VRAM extra (graph exec + scratch interno).
            // Riserva un budget graph se l'utente non ha gia' alzato il margin sopra (come qwen4).
            if (I.graph_on) {
                const char* genv = getenv("Q4_GRAPH_MARGIN_MB");
                const size_t gm = (size_t)(genv ? atoi(genv) : 1024) << 20;
                if (margin < gm) margin = gm;
            }
            const size_t avail = f > margin ? f - margin : 0;
            budget = explicit_share ? (share < avail ? share : avail) : avail;
        }
        // If a calibration list is given, promote in VRAM ONLY the experts actually used; the rest
        // stay in host pinned (zero-copy via PCIe). Without a list, want = all (layer fallback).
        ExpertList elist;
        bool has_list = !expert_list.empty();
        if (has_list) {
            if (!expert_list_load(expert_list, elist))
                throw std::runtime_error("cannot load expert list: " + expert_list);
            if (elist.n_layer != NL || elist.n_expert != NE)
                throw std::runtime_error("expert list dims mismatch (layer/expert)");
            // Auto-calibration: la list e' all-zero (calibrazione GPU ne' wired, o stale file)
            // -> lae e' useless: treatta as NO list, lae greedy fill VRAM (want=1). Without quest
            // guard la model e' 100% host pinned -> PCIe-bound forward (cause of low tok/s).
            size_t marked = 0;
            for (int il = 0; il < NL; ++il)
                for (int e = 0; e < NE; ++e) marked += elist.used[il][e] ? 1u : 0u;
            if (!marked) {
                fprintf(stderr, "[q36-gpu] expert list %s e' all-zero: auto-calibration (greedy VRAM fill)\n",
                        expert_list.c_str());
                has_list = false;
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
                if (I.bulk_vram) {
                    // bulk-upload --mmap (port da qwen4): la tensor data e' gia' in VRAM (repointed by the
                    // single cudaMemcpyAsync del ctor). Tutti gli esperti device-resident: costruisci la
                    // tabella dei puntatori direttamente, niente alloc/copy per esperto.
                    for (int e = 0; e < NE; ++e) tab[e] = tt[k]->data + (size_t)e * per_expert;
                    if (k == 0) { n_dev_layer = NE; n_host_layer = 0; }
                    I.exp_dev_bytes += tt[k]->nbytes;
                } else {
                    // Decide which experts of THIS tensor fit the VRAM budget (greedy by id).
                    std::vector<uint8_t> dev_slot((size_t)NE, 0);
                    size_t n_dev = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (want[e] && used + (size_t)per_expert <= budget) { dev_slot[e] = 1; ++n_dev; used += (size_t)per_expert; }
                    }
                    // The list is a PRIORITY, not an exclusion. On qwen3.6 the whole expert set (15.93 GB)
                    // fits the 24 GB device, so promoting ONLY the marked experts would spill thousands of
                    // experts that were never used but still fit: pure PCIe cost for nothing. Fill the
                    // remaining budget with the unmarked ones (marked ones keep priority by the pass order).
                    for (int e = 0; e < NE; ++e) {
                        if (!want[e] && used + (size_t)per_expert <= budget) { dev_slot[e] = 1; ++n_dev; used += (size_t)per_expert; }
                    }
                    // Count this layer by the ACTUAL placement of the gate tensor (k==0).
                    if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                    const size_t n_host = (size_t)NE - n_dev;
                    uint8_t* dev = nullptr;
                    uint8_t* host_devptr = nullptr;
                    if (n_dev) {
                        dev = (uint8_t*)dmalloc(n_dev * (size_t)per_expert);
                        I.dev_allocs.push_back(dev);
                    }
                    uint8_t* hp = nullptr;
                    if (n_host) {
                        void* dptr = nullptr;
                        void* hptr = hostalloc_mapped(n_host * (size_t)per_expert, &dptr);
                        hp = (uint8_t*)hptr;
                        I.host_allocs.push_back(hptr);
                        host_devptr = (uint8_t*)dptr;
                    }
                    // tt[k]->data e' memoria HOST (mmap del GGUF): i slot device ricevono una copia h2d,
                    // gli slot host una memcpy nella RAM pinned; la tabella punta a uno o all'altro (UVA).
                    size_t di = 0, hi = 0;
                    for (int e = 0; e < NE; ++e) {
                        if (dev_slot[e]) {
                            h2d(dev + di * (size_t)per_expert, tt[k]->data + (size_t)e * per_expert, (size_t)per_expert);
                            tab[e] = dev + di * (size_t)per_expert;
                            ++di;
                            I.exp_dev_bytes += (size_t)per_expert;
                        } else {
                            memcpy(host_devptr + hi * (size_t)per_expert, tt[k]->data + (size_t)e * per_expert, (size_t)per_expert);
                            tab[e] = host_devptr + hi * (size_t)per_expert;
                            ++hi;
                            I.exp_host_bytes += (size_t)per_expert;
                        }
                    }
                    D.exp_src[k] = tt[k]->data;
                    D.exp_per[k] = per_expert;
                    D.exp_dev[k] = dev;
                    D.exp_host[k] = hp;
                    D.exp_slot[k] = std::move(dev_slot);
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
        fprintf(stderr, "[q36-gpu] experts: %d/%d layer fully in VRAM (%.2f GB), %d/%d layer spilled to host pinned (%.2f GB) | dense %.2f GB",
                I.n_res, NL, I.exp_dev_bytes / 1e9, I.n_spill, NL, I.exp_host_bytes / 1e9, I.dense_bytes / 1e9);
        if (I.kv_q8) fprintf(stderr, " | KV %s %s: %.2f GB\n", I.kv_q4 ? "Q4" : "Q8", I.kv_host ? "host pinned" : "VRAM", I.kv_q8_bytes / 1e9);
        else if (I.kv_host) fprintf(stderr, " | KV host pinned: %.2f GB\n", I.kv_host_bytes / 1e9);
        else fprintf(stderr, "\n");

        I.reset_states_();
    } catch (...) {
        delete p_;
        p_ = nullptr;
        throw;
    }
}

Q36GpuForward::Stats Q36GpuForward::stats() const {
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

Q36GpuForward::~Q36GpuForward() { delete p_; }

void Q36GpuForward::reset() { p_->reset_states_(); }
int Q36GpuForward::pos() const { return p_->pos; }

// ---------------------------------------------------------------------- rebalance_experts
// Runtime expert promotion (port da qwen4 GpuForward::rebalance_experts): data una nuova ExpertList
// (esperti piu' usati) + priorita' per layer (contatori route), sposta gli esperti tra VRAM e host
// pinned RAM. Libera i blocchi vecchi, ne alloca di nuovi, copia dal sorgente GGUF originale e
// aggiorna le tabelle di puntatori gtab/utab/dtab (i kernel MoE le leggono: nessuna modifica ai kernel).
// Differenze da qwen4: niente staging (q36 legge i blocchi host direttamente via UVA -> dsync()),
// niente exp_hi (serveva solo allo staging). bulk_vram (--mmap): no-op, tutti gli esperti sono
// gia' device-resident (come qwen4).
// La formula del budget e' IDENTICA a quella del ctor, altrimenti il primo rebalance muoverebbe
// esperti che il ctor non avrebbe mai promosso (e retrocederebbe quelli che ha promosso).
void Q36GpuForward::rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority) {
    Impl& I = *p_;
    if (I.bulk_vram) return;  // tutto in VRAM, niente da ribilanciare
    // Il ring prefill referencea i puntatori originali delle tabelle gtab/utab/dtab (d2h'di in init):
    // il rebalance libera/rialloca i blocchi expert, quindi le tabelle ring diventerebbero stale.
    // Disattivalo (i buffer ring restano in dev_allocs, liberati al dtor); il prefill torna dense.
    if (I.exp_ring_on) { I.exp_ring_on = false; fprintf(stderr, "[q36] rebalance: expert ring disattivato (tabelle stale)\n"); }
    dsync();   // lavoro pendente deve finire prima di liberare/riallocare i blocchi
    // Diagnostica: GB di esperti in VRAM/host e tipo dei puntatori nelle tabelle gtab/utab/dtab.
    auto rebalance_report_ = [&](const char* when) {
        const int NE_ = I.h.n_expert;
        const int NLm_ = I.h.n_layer + (I.mtp_on ? 1 : 0);
        long n_dev = 0, n_host = 0, n_pageable = 0, n_other = 0;
        (void)NE_; (void)NLm_; (void)n_dev; (void)n_host; (void)n_pageable; (void)n_other;
#ifdef Q4_CUDA_EMU
        fprintf(stderr, "[promote q36] %s: expert VRAM=%.2f GB, host=%.2f GB\n", when, I.exp_dev_bytes / 1e9, I.exp_host_bytes / 1e9);
#else
        std::vector<const uint8_t*> tab((size_t)NE_);
        for (int il = 0; il < NLm_; ++il) {
            Impl::LayerDev& D = I.ld[il];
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
        fprintf(stderr, "[promote q36] %s: expert VRAM=%.2f GB, host=%.2f GB | puntatori: device=%ld host-registrato=%ld non-registrato=%ld altro=%ld\n",
                when, I.exp_dev_bytes / 1e9, I.exp_host_bytes / 1e9, n_dev, n_host, n_pageable, n_other);
#endif
    };
    const Hparams& h = I.h;
    const int NL = h.n_layer, NE = h.n_expert;
    const int NLm = NL + (I.mtp_on ? 1 : 0);
    // Ricalcola il budget (stessa formula del ctor).
    size_t budget;
    size_t f = 0, t = 0;
    dfree_info(&f, &t);
    // FIX (come qwen4): gli esperti gia' residenti in VRAM sono contati come "non liberi" da dfree_info,
    // ma qui vengono liberati e riallocati layer per layer. Il ctor calcolava il budget PRIMA di
    // allocarli: per avere lo stesso budget va riaggiunto cio' che occupano ora. Senza questo,
    // avail ~ 0 e quasi tutti gli esperti vengono retrocessi in host (letti via PCIe).
    f += I.exp_dev_bytes;
    rebalance_report_("prima");
    // PCT semantics: percent of TOTAL device VRAM for the experts, capped by free-minus-margin.
    bool explicit_share = I.expert_vram_pct >= 0.0;
    size_t share = 0;
    if (explicit_share) {
        double p = I.expert_vram_pct > 100.0 ? 100.0 : I.expert_vram_pct;
        share = (size_t)((double)t * p / 100.0);
    }
    {
        // Q4_EXPERT_VRAM_GB: stesso cap assoluto del ctor (il cap GB vince sulla percent).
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
            if (per_expert == 0) continue;   // nessun esperto in questo layer
            // want: dalla lista (layer del tronco); blocco MTP = tutti (come il ctor).
            std::vector<uint8_t> want((size_t)NE, 0);
            if (il < NL) {
                for (int e = 0; e < NE; ++e) want[e] = elist.used[il][e];
            } else {
                for (int e = 0; e < NE; ++e) want[e] = 1;
            }
            // Nuovo dev_slot: ordina per priorita' (contatori uso desc), poi greedy fill.
            std::vector<uint8_t> new_slot((size_t)NE, 0);
            size_t n_dev = 0;
            {
                std::vector<int> order((size_t)NE);
                for (int e = 0; e < NE; ++e) order[e] = e;
                const std::vector<int>& pri = (il < (int)priority.size()) ? priority[il] : std::vector<int>();
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (want[a] != want[b]) return want[a] > want[b];
                    int pa = (!pri.empty() && a < (int)pri.size()) ? pri[a] : 0;
                    int pb = (!pri.empty() && b < (int)pri.size()) ? pri[b] : 0;
                    if (pa != pb) return pa > pb;
                    return a < b;
                });
                // Stessa fill rule del ctor: marcati prima (priorita'), poi i non marcati se il
                // budget ha ancora spazio (q36 riempie sempre: l'intero set entra nel 4090).
                for (int e : order) {
                    if (used + (size_t)per_expert <= budget) {
                        new_slot[e] = 1;
                        ++n_dev;
                        used += (size_t)per_expert;
                    }
                }
            }
            const size_t n_host = (size_t)NE - n_dev;
            // Placement invariato: basta ri-contare i byte (i blocchi restano validi).
            bool changed = false;
            for (int e = 0; e < NE; ++e) {
                if (D.exp_slot[k][e] != new_slot[e]) { changed = true; break; }
            }
            if (!changed) {
                if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
                I.exp_dev_bytes += n_dev * (size_t)per_expert;
                I.exp_host_bytes += n_host * (size_t)per_expert;
                continue;
            }
            // Libera i blocchi vecchi.
            if (D.exp_dev[k]) { I.release(D.exp_dev[k]); D.exp_dev[k] = nullptr; }
            if (D.exp_host[k]) {
                void* old = D.exp_host[k];
                I.host_allocs.erase(std::remove(I.host_allocs.begin(), I.host_allocs.end(), old), I.host_allocs.end());
                hostfree(old);
                D.exp_host[k] = nullptr;
            }
            // Alloca i blocchi nuovi.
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
            // Copia dal sorgente originale (GGUF host mmap) alle nuove posizioni.
            std::vector<const uint8_t*> tab((size_t)NE, nullptr);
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
                    ++hi;
                }
            }
            // Aggiorna la tabella di puntatori in-place (riusa l'alloc device esistente).
            const uint8_t** dt = (k == 0) ? D.gtab : (k == 1) ? D.utab : D.dtab;
            h2d((void*)dt, tab.data(), NE * sizeof(void*));
            D.exp_dev[k] = dev;
            D.exp_host[k] = hp;
            D.exp_slot[k] = std::move(new_slot);
            if (k == 0) { n_dev_layer = (int)n_dev; n_host_layer = NE - (int)n_dev; }
            I.exp_dev_bytes += n_dev * (size_t)per_expert;
            I.exp_host_bytes += n_host * (size_t)per_expert;
        }
        if (n_dev_layer) ++I.n_res;
        if (n_host_layer) ++I.n_spill;
    }
    fprintf(stderr, "[promote q36] budget=%.2f GB (free+residenti=%.2f GB, margin incl.)\n", budget / 1e9, f / 1e9);
    rebalance_report_("dopo");
}

// Solo per test/QSA (port da qwen4): copia su host lo score dei pool dell'ULTIMO layer full eseguito
// (d_iscore e' scratch condiviso, il parametro il non seleziona il layer). n = ceil(pos()/kp), con
// pos() gia' incrementato dallo step. Validi solo dopo uno step() con Q4_QSA=1 e graph_on=false.
void Q36GpuForward::qsa_get_score(int il, float* out, int* n) const {
    (void)il;
    const Impl& I = *p_;
    if (!I.qsa_on || I.pos <= 0) { *n = 0; return; }
    const int kp = I.idx_kpool;
    const int np = (I.pos - 1 + kp) / kp;   // step() ha gia' incrementato pos: il kernel ha usato pos-1
    *n = np;
    d2h(out, I.d_iscore, (size_t)np * sizeof(float));
}

const float* Q36GpuForward::step(int token, bool want_logits) {
    Impl& I = *p_;
    if (token < 0 || token >= I.h.n_vocab) throw std::runtime_error("token out of vocabulary");
    if (I.pos >= I.max_ctx) throw std::runtime_error("context full");
    dequant_tensor_row(*I.m.tok_embd, token, I.h_emb.data());
    h2d(I.d_emb, I.h_emb.data(), (size_t)I.E * sizeof(float));
    if (I.graph_on) h2d(I.d_pos, &I.pos, sizeof(int));   // graph mode: pos su device (i kernel attention lo leggono)
#ifndef Q4_CUDA_EMU
    if (I.graph_on && !on_layer) I.run_graph(want_logits);
    else
#endif
        I.body(want_logits);
    if (want_logits) {
        d2h(I.h_logits.data(), I.d_logits, (size_t)I.h.n_vocab * sizeof(float));
    }
    // graph mode: on_route gestito qui (bulk d2h post-graph), perche' dentro il graph non si puo' syncare.
    // Il path non-graph resta invariato: on_route e' servito per-layer dentro moe().
    if (I.graph_on && on_route) {
        const int K = I.h.n_expert_used;
        d2h(I.h_ids.data(), I.d_ids, I.h_ids.size() * sizeof(int32_t));
        d2h(I.h_wts.data(), I.d_wts, I.h_wts.size() * sizeof(float));
        for (int il = 0; il < I.h.n_layer; ++il)
            on_route(il, I.h_ids.data() + (size_t)il * K, I.h_wts.data() + (size_t)il * K, K);
    }
    ++I.pos;
    return want_logits ? I.h_logits.data() : nullptr;
}

// ------------------------------------------------------------------ prefill (batched prompt)
// Port da qwen4 forward_cuda_prefill.cu, adaptada alla arch qwen35moe: single-stream pre-norm
// (HC=0 => residuo [T][E], niente HC kernel), NO PLE, NO QSA, NO expert ring (all pesi in VRAM).
// Batched: matvec/GEMM projections + DeltaNet/attention/MoE router e' un lancio per chunk.
// Ricorrenza (DeltaNet state) e attention causale e' sequential per construction, but inside ONE
// kernel (k_dn_recur_seq / k_attn_pf): no per-token launch, no d2d copy, one sync at the end.
// Q4_Q36_PF=0 => fallback per-token (bisect oracolo). Q4_PF_GEMM=0 => sempre k_matvec_batch.

namespace {

__global__ void q36_dn_gates_b(const float* bb, const float* ba, const float* dt_bias, const float* ssm_a,
                               float* beta, float* g, int nv) {
    const size_t t = blockIdx.x;
    const float* pb = bb + t * (size_t)nv;
    const float* pa = ba + t * (size_t)nv;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        beta[t * (size_t)nv + i] = 1.0f / (1.0f + expf(-pb[i]));
        const float a = pa[i] + dt_bias[i];
        g[t * (size_t)nv + i] = (a > 20.0f ? a : logf(1.0f + expf(a))) * ssm_a[i];
    }
}

}  // anonymous

const float* Q36GpuForward::prefill(const int* tokens, int n, bool want_logits, int chunk_size) {
    Impl& I = *p_;
    const Hparams& h = I.h;
    if (n <= 0) return nullptr;
    if (I.pos + n > I.max_ctx) throw std::runtime_error("prefill: context overflow");

    static const bool pf_batched = [] { const char* e = getenv("Q4_Q36_PF"); return !e || atoi(e) != 0; }();
    if (!pf_batched) {
        const float* r = nullptr;
        for (int i = 0; i < n; ++i) r = step(tokens[i], want_logits && (i == n - 1));
        return r;
    }

    static const int env_chunk = [] { const char* e = getenv("Q4_PREFILL_CHUNK"); return e ? atoi(e) : 0; }();
    const int CS_req = env_chunk > 0 ? env_chunk : (chunk_size > 0 ? chunk_size : 256);
    // cap 1536: sobre i MoE raggruppato ne' entra mas shared (T*K*4 > 48 KB) ne si cade nel path slow
    const int CS = std::min(CS_req, 1536);
    if (CS != CS_req) { static bool w = false; if (!w) { w = true; fprintf(stderr, "[q36-prefill] chunk %d reducido a %d (tetto)\n", CS_req, CS); } }

    const int E = I.E, K = h.n_expert_used, NL = h.n_layer, NE = h.n_expert;
    const int FF = h.n_ff_exp, FS = h.n_ff_shexp;
    const int NV = h.ssm_dt_rank, S = h.ssm_state, nk = h.ssm_n_group;
    const int conv_dim = I.conv_dim, val_dim = I.val_dim, key_dim = I.key_dim;
    const int qh = I.qh, kvd = I.kvd;
    const int nh = h.n_head, nkv = h.n_head_kv, Dh = h.head_dim;

    // --- expert ring prefill (port da qwen4, implementazione corretta): init lazy al primo prefill ---
    // Q4_PF_RING = numero di slot VRAM per expert non resident (0 = disattiva, default). Q4_PF_RING_BUDGET
    // (MB) override del budget. Gli expert spill (host pinned) di OGNI layer vengono streammati una volta
    // in slot VRAM a 3 regioni (gate|up|down) e le tabelle ring-aware uploadate su device. Se gli expert
    // spill di un layer superano il budget, o in bulk_vram (tutti resident), il ring resta disattivato.
    static const int ring_env = [] { const char* e = getenv("Q4_PF_RING"); return e ? atoi(e) : 0; }();
    static const int ring_budget_ovr = [] { const char* e = getenv("Q4_PF_RING_BUDGET"); return e ? atoi(e) : 0; }();
    if (!I.exp_ring_on && !I.ring_init_done && ring_env > 0 && !I.bulk_vram) {
        I.ring_init_done = true;   // tenta una sola volta: niente retry a ogni prefill su OOM
        const Impl::LayerDev& L0 = I.ld[0];
        const int64_t per_g = L0.exp_per[0], per_u = L0.exp_per[1], per_d = L0.exp_per[2];
        const size_t slot_bytes = (size_t)(per_g + per_u + per_d);
        if (slot_bytes == 0) {
            fprintf(stderr, "[q36-prefill] expert ring: slot_bytes=0, ring disattivato\n");
        } else {
            // quanti expert sono spill (host) per layer? il ring li contiene tutti o resta spento.
            int max_spill = 0;
            for (int il = 0; il < NL; ++il) {
                const Impl::LayerDev& D = I.ld[il];
                int spill = 0;
                for (int e = 0; e < NE; ++e) if (D.exp_slot[0][e] == 0) ++spill;
                if (spill > max_spill) max_spill = spill;
            }
            uint64_t budget = (uint64_t)ring_env * (uint64_t)slot_bytes;
            if (ring_budget_ovr > 0 && ((uint64_t)ring_budget_ovr << 20) < budget) budget = (uint64_t)ring_budget_ovr << 20;
            int slots = (int)(budget / slot_bytes);
            if (slots > ring_env) slots = ring_env;
            // clamp sul VRAM realmente libero (headroom 256 MB per KV/graph/scratch).
            size_t vfree = 0, vtot = 0;
            dfree_info(&vfree, &vtot);
            const size_t headroom = (size_t)256 << 20;
            if (vfree > headroom && (uint64_t)(vfree - headroom) < budget) {
                budget = vfree - headroom;
                slots = (int)(budget / slot_bytes);
            }
            if (max_spill == 0) {
                fprintf(stderr, "[q36-prefill] expert ring: nessun expert spill, ring disattivato\n");
            } else if (slots < max_spill) {
                fprintf(stderr, "[q36-prefill] expert ring: %d slot < %d expert spill (slot_bytes=%zu), ring disattivato\n",
                        slots, max_spill, slot_bytes);
            } else {
                I.ring_slot_bytes = slot_bytes;
                I.ring_slots = slots;
                I.ring_dev.assign((size_t)slots, nullptr);
                I.ring_gtab.assign((size_t)NL, nullptr);
                I.ring_utab.assign((size_t)NL, nullptr);
                I.ring_dtab.assign((size_t)NL, nullptr);
                try {
                    for (int s = 0; s < slots; ++s) {
                        void* p = dmalloc(slot_bytes);
                        I.dev_allocs.push_back(p);
                        I.ring_dev[s] = p;
                    }
                    std::vector<const uint8_t*> og((size_t)NE), ou((size_t)NE), od((size_t)NE);
                    std::vector<const uint8_t*> rg((size_t)NE), ru((size_t)NE), rd((size_t)NE);
                    for (int il = 0; il < NL; ++il) {
                        Impl::LayerDev& D = I.ld[il];
                        d2h(og.data(), (const void*)D.gtab, (size_t)NE * sizeof(void*));
                        d2h(ou.data(), (const void*)D.utab, (size_t)NE * sizeof(void*));
                        d2h(od.data(), (const void*)D.dtab, (size_t)NE * sizeof(void*));
                        int slot_i = 0;
                        for (int e = 0; e < NE; ++e) {
                            if (D.exp_slot[0][e] == 1) {   // resident: puntatore originale (VRAM o host UVA)
                                rg[e] = og[e]; ru[e] = ou[e]; rd[e] = od[e];
                            } else {                       // spill: slot VRAM a 3 regioni
                                uint8_t* base = (uint8_t*)I.ring_dev[slot_i];
                                rg[e] = base;
                                ru[e] = base + per_g;
                                rd[e] = base + (size_t)per_g + per_u;
                                h2d(base,                          D.exp_src[0] + (size_t)e * per_g, (size_t)per_g);
                                h2d(base + per_g,                 D.exp_src[1] + (size_t)e * per_u, (size_t)per_u);
                                h2d(base + (size_t)per_g + per_u, D.exp_src[2] + (size_t)e * per_d, (size_t)per_d);
                                ++slot_i;
                            }
                        }
                        void* pg = dmalloc((size_t)NE * sizeof(void*)); I.dev_allocs.push_back(pg);
                        void* pu = dmalloc((size_t)NE * sizeof(void*)); I.dev_allocs.push_back(pu);
                        void* pd = dmalloc((size_t)NE * sizeof(void*)); I.dev_allocs.push_back(pd);
                        h2d(pg, rg.data(), (size_t)NE * sizeof(void*));
                        h2d(pu, ru.data(), (size_t)NE * sizeof(void*));
                        h2d(pd, rd.data(), (size_t)NE * sizeof(void*));
                        I.ring_gtab[il] = (const uint8_t**)pg;
                        I.ring_utab[il] = (const uint8_t**)pu;
                        I.ring_dtab[il] = (const uint8_t**)pd;
                    }
                    I.exp_ring_on = true;
                    fprintf(stderr, "[q36-prefill] expert ring: %d slot, %d MB budget, %d expert spill max, slot_bytes=%zu\n",
                            slots, (int)(budget >> 20), max_spill, slot_bytes);
                } catch (...) {
                    I.exp_ring_on = false;
                    fprintf(stderr, "[q36-prefill] expert ring: init fallito (OOM?), ring disattivato\n");
                }
            }
        }
    }

    // batched scratch: allocate once, reuse across chunks
    if (I.pb_alloc && I.pb_cs < CS) {
        float* pp_list[] = {I.pb_res,I.pb_cur,I.pb_blk,I.pb_qkv,I.pb_z,I.pb_ba,I.pb_beta,I.pb_g,I.pb_conv,I.pb_o,
                            I.pb_fin,I.pb_qf,I.pb_q,I.pb_gattn,I.pb_kraw,I.pb_vraw,I.pb_att,I.pb_rl,I.pb_hgu,
                            I.pb_oexp,I.pb_gs,I.pb_us,I.pb_osh,I.pb_sg,I.pb_wts,I.pb_pm,I.pb_pl,I.pb_pacc};
        for (size_t i = 0; i < sizeof(pp_list) / sizeof(pp_list[0]); ++i) I.release(pp_list[i]);
        I.release(I.pb_ids);
        I.pb_ids = nullptr;
        I.release(I.pb_moe);
        I.pb_moe = nullptr;
        I.pb_alloc = false; I.pb_cs = 0;
    }
    if (!I.pb_alloc || I.pb_cs < CS) {
        auto palloc = [&](size_t n_) -> float* {
            void* p = dmalloc(n_ * sizeof(float));
            I.dev_allocs.push_back(p);
            return (float*)p;
        };
        auto palloc_i = [&](size_t n_) -> int* {
            void* p = dmalloc(n_ * sizeof(int));
            I.dev_allocs.push_back(p);
            return (int*)p;
        };
        I.pb_res   = palloc((size_t)CS * E);
        I.pb_cur   = palloc((size_t)CS * E);
        I.pb_blk   = palloc((size_t)CS * E);
        I.pb_qkv   = palloc((size_t)CS * conv_dim);
        I.pb_z     = palloc((size_t)CS * val_dim);
        I.pb_ba    = palloc((size_t)CS * 2 * NV);   // beta | alpha (packed per token)
        I.pb_beta  = palloc((size_t)CS * NV);
        I.pb_g     = palloc((size_t)CS * NV);
        I.pb_conv  = palloc((size_t)CS * conv_dim);
        I.pb_o     = palloc((size_t)CS * (size_t)NV * S);
        I.pb_fin   = palloc((size_t)CS * val_dim);
        I.pb_qf    = palloc((size_t)CS * 2 * qh);
        I.pb_q     = palloc((size_t)CS * qh);
        I.pb_gattn = palloc((size_t)CS * qh);
        I.pb_kraw  = palloc((size_t)CS * kvd);
        I.pb_vraw  = palloc((size_t)CS * kvd);
        I.pb_att   = palloc((size_t)CS * qh);
        I.pb_rl    = palloc((size_t)CS * NE);
        I.pb_hgu   = palloc((size_t)CS * K * FF);
        I.pb_gs    = palloc((size_t)CS * FS);
        I.pb_us    = palloc((size_t)CS * FS);
        I.pb_osh   = palloc((size_t)CS * E);
        I.pb_sg    = palloc((size_t)CS);
        I.pb_wts   = palloc((size_t)CS * NL * K);
        I.pb_ids   = palloc_i((size_t)CS * NL * K);
        I.pb_oexp  = palloc((size_t)CS * K * E);
        I.pb_moe   = palloc_i((size_t)2 * NE + 8 + 2 * (size_t)CS * K);
        // QSA sparse prefill: partial softmax state per token per head (split-K)
        // ns_sparse = ceil(kSelMax / kAttnChunk) = ceil(2052 / 512) = 5
        const int ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
        I.pb_pm    = palloc((size_t)CS * nh * ns_sparse);
        I.pb_pl    = palloc((size_t)CS * nh * ns_sparse);
        I.pb_pacc  = palloc((size_t)CS * nh * ns_sparse * Dh);
        I.pb_cs    = CS;
        I.pb_alloc = true;
    }

    // batched projection Y[t][r] = W[r].X[t]: GEMM a tile if applicable, else k_matvec_batch.
    auto mvb = [&](const Impl::DevW& w, const float* x, float* y, int Kd, int rows, int T) {
        bool use_gemm = [] { const char* e = getenv("Q4_PF_GEMM"); return !e || atoi(e) != 0; }() &&
                        T >= 16 && rows >= 16 && (Kd % 32) == 0 && (((uintptr_t)x & 15) == 0);
        switch (w.type) {
            case 0: case 1: case 30: case 8: case 20: break;
            case 12: case 13: case 14: if (Kd % 256 != 0) use_gemm = false; break;
            case 11: case 21: if (Kd % 256 != 0) use_gemm = false; break;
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

    // gates/conv/l2norm/recur/norm batched only if the state fits the register kernel
    const bool pf_dn = S % 32 == 0 && S <= 256 && I.kc >= 2 && I.kc - 1 <= 7;
    const int G = nkv > 0 ? nh / nkv : 0;
    const bool pf_att = G >= 1 && G <= gk::kMaxG && nh % nkv == 0 && Dh % 4 == 0 &&
                        (size_t)(G * (gk::kAttnChunk + 2 * Dh) + 32) * sizeof(float) <= 48 * 1024;
    // attention a tile (flash, esatta FP32): Q4_PF_FLASH=0 => k_attn_pf*; =2 => tensor core (mma fp16, accum FP32).
    // Port da qwen4 prefill: same kernel di namespace gk, same griglia (nkv, cdiv(T, kFlBR/G)).
    static const int pf_flash_mode = [] { const char* e = getenv("Q4_PF_FLASH"); return e ? atoi(e) : 1; }();
    const bool pf_flash = pf_flash_mode != 0 && G >= 1 && G <= gk::kMaxG && (gk::kFlBR % G) == 0 &&
                          (Dh == 128 || Dh == 256) && (!I.kv_q8 || I.kv_seg % 4 == 0);
#ifdef Q4_CUDA_EMU
    const bool pf_tc = false;
#define Q4_TC_LAUNCH(...) ((void)0)
#else
    const bool pf_tc = pf_flash && pf_flash_mode == 2;
#define Q4_TC_LAUNCH(...) Q4_LAUNCH(__VA_ARGS__)
#endif
    // MoE raggruppato per esperto: dequantizza cada expert ONE time per tile of btm token (k_moe_bucket +
    // k_moe_gate_up_grp/k_moe_down_grp), instead of once per (token, slot) pair. Q4_PF_MOE=0 => batch per-token.
    static const bool pf_moe_env = [] { const char* e = getenv("Q4_PF_MOE"); return !e || atoi(e) != 0; }();
    auto moe_ty_ok = [](int ty, int Kd) {
        switch (ty) {
            case 0: case 1: case 30: case 8: case 20: return Kd % 32 == 0;
            case 12: case 13: case 14: return Kd % 256 == 0;
            case 11: case 21: case 23: return Kd % 256 == 0;
            default: return false;
        }
    };
    {
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[q36-prefill] batched: dn=%d att=%d flash=%d tc=%d moe_grp=%d gemm=%d (Q4_Q36_PF=0 => per-token)\n",
                    (int)pf_dn, (int)pf_att, (int)pf_flash, (int)pf_tc, (int)pf_moe_env, 1);
        }
    }
    if (!pf_dn || !pf_att) {
        // arch unsupported by the batched state/attention kernel: fallback per-token (correct, slow)
        const float* r = nullptr;
        for (int i = 0; i < n; ++i) r = step(tokens[i], want_logits && (i == n - 1));
        return r;
    }

    // dequant the WHOLE prompt on host, upload in ONE bulk H2D (no per-chunk sync)
    if (I.pb_prompt_n < n) {
        I.release(I.pb_prompt_emb);
        I.pb_prompt_emb = nullptr; I.pb_prompt_n = 0;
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

    for (int off = 0; off < n; off += CS) {
        const int T = std::min(CS, n - off);
        const float* emb = I.pb_prompt_emb + (size_t)off * E;

        // hc=1: res = emb
        Q4_LAUNCH(gk::k_bcast_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, emb, I.pb_res, E, 1);

        for (int il = 0; il < NL; ++il) {
            const Impl::LayerDev& L = I.ld[il];

            Q4_LAUNCH(gk::k_rmsnorm_gb, dim3(1, T), kSmBlock, gk::kRed, I.pb_res, L.attn_norm, I.pb_cur, E, 0, h.rms_eps);

            if (h.recr(il)) {
                // --- DeltaNet (GDN) batched ---
                mvb(L.attn_qkv, I.pb_cur, I.pb_qkv, E, conv_dim, T);
                mvb(L.attn_gate, I.pb_cur, I.pb_z, E, val_dim, T);
                mvb(L.ssm_beta, I.pb_cur, I.pb_ba, E, NV, T);
                mvb(L.ssm_alpha, I.pb_cur, I.pb_ba + (size_t)CS * NV, E, NV, T);
                Q4_LAUNCH(q36_dn_gates_b, T, kSmBlock, 0, I.pb_ba, I.pb_ba + (size_t)CS * NV,
                          L.dt_bias, L.ssm_a, I.pb_beta, I.pb_g, NV);
                Q4_LAUNCH(gk::k_dn_conv_b, cdiv(conv_dim, kSmBlock), kSmBlock, 0,
                          I.pb_qkv, L.conv1d, I.st_conv[il], I.pb_conv, conv_dim, I.kc, T, conv_dim);
                Q4_LAUNCH(gk::k_l2norm_gb, dim3(2 * nk, T), kSmBlock, gk::kRed, I.pb_conv, I.pb_conv, S, h.rms_eps, conv_dim);
                Q4_LAUNCH(gk::k_dn_recur_seq, dim3(cdiv(S, kSmBlock / 32), NV), kSmBlock, 0,
                          I.st_ssm[il], I.pb_conv, I.pb_g, I.pb_beta, I.pb_o, nk, S, key_dim,
                          T, conv_dim, NV, (size_t)NV * S);
                Q4_LAUNCH(gk::k_dn_norm_b_silu, dim3(NV, T), kSmBlock, gk::kRed,
                          I.pb_o, I.pb_z, L.ssm_norm, I.pb_fin, S, h.rms_eps, (size_t)NV * S, val_dim);
                mvb(L.ssm_out, I.pb_fin, I.pb_blk, val_dim, E, T);
            } else {
                // --- full attention batched (causal, online softmax) ---
                mvb(L.attn_q, I.pb_cur, I.pb_qf, E, 2 * qh, T);
                mvb(L.attn_k, I.pb_cur, I.pb_kraw, E, kvd, T);
                mvb(L.attn_v, I.pb_cur, I.pb_vraw, E, kvd, T);
                // QSA prefill (port da qwen4): riempie idx_raw e idx_pool per le posizioni [pos, pos+T)
                // come fa qsa_indexer() nel decode. k_matvec_batch scrive y[t*rows + r]: stesso layout
                // di idx_raw (D float per token, contiguo).
                if (I.qsa_on && I.idx_raw[il]) {
                    const int D = I.idx_dim, kp = I.idx_kpool;
                    mvb(L.idx_k, I.pb_cur, I.idx_raw[il] + (size_t)I.pos * D, E, D, T);
                    // pool completate in questo chunk: p in [pos/kp, (pos+T)/kp - 1]
                    const int p0 = I.pos / kp, p1 = (I.pos + T) / kp - 1;
                    if (p1 >= p0)
                        Q4_LAUNCH(gk::k_idx_pool, p1 - p0 + 1, kSmBlock, (size_t)(2 * D + 32) * sizeof(float),
                                  I.idx_raw[il], L.ikn, I.idx_pool[il], p0, h.rope_base, h.rms_eps, D, h.rope_dim, kp, nullptr);
                }
                // Sparse attention prefill DISATTIVATO (fix loop): il path batched qui sotto usa UNA sola
                // selection (query dell'ultimo token, pos+T-1) per tutti i T token del chunk. I token
                // non-ultimi attendono quindi alle celle rilevanti per l'ultimo token e spesso a nessuna
                // delle proprie -> hidden state e KV cache corrotti -> generazione degenere/ripetitiva (loop).
                // La selection corretta e' per-token (vedi ref/qwen4exp.cpp: pool_mask[n_pool, n_tokens]);
                // finche' non e' implementata si usa il dense scan (bit-identico all'oracle). La cache
                // indexer (idx_raw/idx_pool) viene comunque popolata sopra, cosi' la QSA per-token del
                // decode resta corretta.
                const bool sparse_on = false;
                if (I.kv_q8) {
                    // KV quantizzato Q8 per segment: k_attn_prep_q8_b quantizza e scrive kq8/vq8; attention letta by
                    // flash (tile, tensor-core optional) o k_attn_pf_q8 (online softmax).
                    Q4_LAUNCH(gk::k_attn_prep_q8_b, dim3(nh + nkv, T), kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float),
                              I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                              I.pb_q, I.pb_gattn, I.kq8[il], I.vq8[il],
                              nh, Dh, kvd, h.rope_dim, I.pos, h.rope_base, h.rms_eps, nkv, I.kv_seg);
                    if (sparse_on) {
                        // QSA stage 4/5: selection + sparse attention (prefill batched).
                        const int n_pool = (I.pos + T + I.idx_kpool - 1) / I.idx_kpool;
                        const int n_top = std::min(n_pool, I.idx_top_k / I.idx_kpool);
                        const int ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
                        // Project last token's query for pool selection (d_iqraw was NOT populated by mvb(L.idx_k,...) above).
                        mvb(L.idx_q, I.pb_cur + (size_t)(T - 1) * E, I.d_iqraw, E, I.idx_n_head * I.idx_dim, 1);
                        Q4_LAUNCH(gk::k_idx_q, I.idx_n_head, kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                  I.d_iqraw, L.iqn, I.d_iq, I.pos + T - 1, nullptr, h.rope_base, h.rms_eps, I.idx_dim, h.rope_dim);
                        Q4_LAUNCH(gk::k_idx_score, n_pool, kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                  I.d_iq, I.idx_pool[il], I.d_iscore, I.pos + T - 1, nullptr, I.idx_n_head, I.idx_dim, I.idx_kpool, 1.0f / sqrtf((float)I.idx_dim));
                        Q4_LAUNCH(gk::k_idx_topk, 1, kSmBlock, gk::kIdxTopkSmem,
                                  I.d_iscore, n_pool, n_top,
                                  I.d_sel_pool, I.d_sel_n + 1, nullptr, I.idx_kpool, n_pool);
                        Q4_LAUNCH(gk::k_sel_expand, 1, kSmBlock, 0,
                                  I.d_sel_pool, I.d_sel_n + 1, I.idx_kpool, I.pos + T - 1,
                                  nullptr, I.d_sel_cells, I.d_sel_n + 2);
                        Q4_LAUNCH(gk::k_attn_sparse_batch_q8,
                                  dim3(nh, ns_sparse, T), kSmBlock,
                                  (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float),
                                  I.pb_q, I.kq8[il], I.vq8[il],
                                  I.d_sel_cells, I.d_sel_n + 2,
                                  I.pb_pm, I.pb_pl, I.pb_pacc,
                                  nh, nkv, Dh, I.kv_seg, T, ns_sparse, I.pos, 1.0f / sqrtf((float)Dh));
                        Q4_LAUNCH(gk::k_attn_comb_batch, dim3(nh, 1, T), kSmBlock,
                                  (size_t)(ns_sparse + 32) * sizeof(float),
                                  I.pb_pm, I.pb_pl, I.pb_pacc, I.pb_gattn, I.pb_att,
                                  Dh, ns_sparse);
                    } else if (pf_flash) {
                        const dim3 fg(nkv, cdiv(T, gk::kFlBR / G));
                        const float att_scale = 1.0f / sqrtf((float)Dh);
                        if (Dh == 256)
                            { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_q8_256, fg, gk::kGemmThreads, gk::tc_smem(256),
                                  I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, I.kv_seg);
                              else Q4_LAUNCH(gk::k_attn_flash_q8_256, fg, gk::kGemmThreads, gk::kFlSmem,
                                  I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, I.kv_seg); }
                        else
                            { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_q8_128, fg, gk::kGemmThreads, gk::tc_smem(128),
                                  I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, I.kv_seg);
                              else Q4_LAUNCH(gk::k_attn_flash_q8_128, fg, gk::kGemmThreads, gk::kFlSmem,
                                  I.pb_q, I.kq8[il], I.vq8[il], (const float*)nullptr, (const float*)nullptr, I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, I.kv_seg); }
                    } else
                    Q4_LAUNCH(gk::k_attn_pf_q8, dim3(nkv, T), kSmBlock,
                              (size_t)(G * (gk::kAttnChunk + 2 * Dh) + 32) * sizeof(float),
                              I.pb_q, I.kq8[il], I.vq8[il], I.pb_gattn, I.pb_att,
                              nh, nkv, Dh, I.pos, gk::kAttnChunk, 1.0f / sqrtf((float)Dh), I.kv_seg);
                } else {
                    Q4_LAUNCH(gk::k_attn_prep_b, dim3(nh + nkv, T), kSmBlock, (size_t)(Dh + 32) * sizeof(float),
                              I.pb_qf, I.pb_kraw, I.pb_vraw, L.qn, L.kn,
                              I.pb_q, I.pb_gattn, I.kcache[il], I.vcache[il],
                              nh, Dh, kvd, h.rope_dim, I.pos, h.rope_base, h.rms_eps);
                    if (sparse_on) {
                        // QSA stage 4/5: selection + sparse attention (prefill batched).
                        const int n_pool = (I.pos + T + I.idx_kpool - 1) / I.idx_kpool;
                        const int n_top = std::min(n_pool, I.idx_top_k / I.idx_kpool);
                        const int ns_sparse = (gk::kSelMax + gk::kAttnChunk - 1) / gk::kAttnChunk;
                        // Project last token's query for pool selection.
                        mvb(L.idx_q, I.pb_cur + (size_t)(T - 1) * E, I.d_iqraw, E, I.idx_n_head * I.idx_dim, 1);
                        Q4_LAUNCH(gk::k_idx_q, I.idx_n_head, kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                  I.d_iqraw, L.iqn, I.d_iq, I.pos + T - 1, nullptr, h.rope_base, h.rms_eps, I.idx_dim, h.rope_dim);
                        Q4_LAUNCH(gk::k_idx_score, n_pool, kSmBlock, (size_t)(I.idx_dim + 32) * sizeof(float),
                                  I.d_iq, I.idx_pool[il], I.d_iscore, I.pos + T - 1, nullptr, I.idx_n_head, I.idx_dim, I.idx_kpool, 1.0f / sqrtf((float)I.idx_dim));
                        Q4_LAUNCH(gk::k_idx_topk, 1, kSmBlock, gk::kIdxTopkSmem,
                                  I.d_iscore, n_pool, n_top,
                                  I.d_sel_pool, I.d_sel_n + 1, nullptr, I.idx_kpool, n_pool);
                        Q4_LAUNCH(gk::k_sel_expand, 1, kSmBlock, 0,
                                  I.d_sel_pool, I.d_sel_n + 1, I.idx_kpool, I.pos + T - 1,
                                  nullptr, I.d_sel_cells, I.d_sel_n + 2);
                        Q4_LAUNCH(gk::k_attn_sparse_batch,
                                  dim3(nh, ns_sparse, T), kSmBlock,
                                  (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float),
                                  I.pb_q, I.kcache[il], I.vcache[il],
                                  I.d_sel_cells, I.d_sel_n + 2,
                                  I.pb_pm, I.pb_pl, I.pb_pacc,
                                  nh, nkv, Dh, kvd, T, ns_sparse, I.pos, 1.0f / sqrtf((float)Dh));
                        Q4_LAUNCH(gk::k_attn_comb_batch, dim3(nh, 1, T), kSmBlock,
                                  (size_t)(ns_sparse + 32) * sizeof(float),
                                  I.pb_pm, I.pb_pl, I.pb_pacc, I.pb_gattn, I.pb_att,
                                  Dh, ns_sparse);
                    } else if (pf_flash) {
                        const dim3 fg(nkv, cdiv(T, gk::kFlBR / G));
                        const float att_scale = 1.0f / sqrtf((float)Dh);
                        if (Dh == 256)
                            { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_f32_256, fg, gk::kGemmThreads, gk::tc_smem(256),
                                  I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, 0);
                              else Q4_LAUNCH(gk::k_attn_flash_f32_256, fg, gk::kGemmThreads, gk::kFlSmem,
                                  I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, 0); }
                        else
                            { if (pf_tc) Q4_TC_LAUNCH(gk::k_attn_flash_tc_f32_128, fg, gk::kGemmThreads, gk::tc_smem(128),
                                  I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, 0);
                              else Q4_LAUNCH(gk::k_attn_flash_f32_128, fg, gk::kGemmThreads, gk::kFlSmem,
                                  I.pb_q, (const uint8_t*)nullptr, (const uint8_t*)nullptr, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                                  nh, nkv, T, kvd, I.pos, att_scale, 0); }
                    } else
                    Q4_LAUNCH(gk::k_attn_pf, dim3(nkv, T), kSmBlock,
                              (size_t)(G * (gk::kAttnChunk + 2 * Dh) + 32) * sizeof(float),
                              I.pb_q, I.kcache[il], I.vcache[il], I.pb_gattn, I.pb_att,
                              nh, nkv, Dh, kvd, I.pos, gk::kAttnChunk, 1.0f / sqrtf((float)Dh));
                }
                mvb(L.attn_o, I.pb_att, I.pb_blk, qh, E, T);
            }

            Q4_LAUNCH(gk::k_res_add_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_res, I.pb_blk, E);

            Q4_LAUNCH(gk::k_rmsnorm_gb, dim3(1, T), kSmBlock, gk::kRed, I.pb_res, L.post_attn_norm, I.pb_cur, E, 0, h.rms_eps);

            // --- MoE: batched router + shared + experts ---
            mvb(L.gate_inp, I.pb_cur, I.pb_rl, E, NE, T);
            mvb(L.gate_shexp, I.pb_cur, I.pb_gs, E, FS, T);
            mvb(L.up_shexp, I.pb_cur, I.pb_us, E, FS, T);
            mvb(L.gate_inp_shexp, I.pb_cur, I.pb_sg, E, 1, T);
            int* ids_base = I.pb_ids + (size_t)il * K;
            float* wts_base = I.pb_wts + (size_t)il * K;
            const int ids_stride = NL * K;
            // Expert ring prefill: se attivo, le tabelle puntano agli slot VRAM (3 regioni gate|up|down)
            // invece dei puntatori originali (gli expert spill sono host pinned via UVA). Ring off =>
            // gtab==L.gtab (path dense bit-identico). Le tabelle ring sono device buffer h2d'di in init.
            const uint8_t** gtab = I.exp_ring_on ? I.ring_gtab[il] : L.gtab;
            const uint8_t** utab = I.exp_ring_on ? I.ring_utab[il] : L.utab;
            const uint8_t** dtab = I.exp_ring_on ? I.ring_dtab[il] : L.dtab;
            Q4_LAUNCH(gk::k_router_topk_batch, T, kSmBlock, (size_t)(NE + 96) * sizeof(float),
                      I.pb_rl, NE, K, ids_base, wts_base, ids_stride, T);
            const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
            const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
            // MoE raggruppato per esperto: le expert dequantizato ONE time per tile of btm token,
            // not one per (token, slot) pair. Port da qwen4 prefill (same kernel di namespace gk).
            const double moe_avg = (double)T * K / (double)NE;
            const int btm = moe_avg < 12.0 ? 16 : (moe_avg < 24.0 ? 32 : 64);
            const bool grp = pf_moe_env && I.pb_moe != nullptr && T >= 16 &&
                             moe_ty_ok(L.tg, E) && moe_ty_ok(L.tu, E) && moe_ty_ok(L.td, FF) &&
                             (size_t)T * K * sizeof(int) <= 48 * 1024 &&
                             (((uintptr_t)I.pb_cur & 15) == 0) && (((uintptr_t)I.pb_hgu & 15) == 0);
            int* moe_eoff = I.pb_moe;
            int* moe_list = I.pb_moe ? moe_eoff + (NE + 1) : nullptr;
            int* moe_tiles = I.pb_moe ? moe_list + (size_t)CS * K : nullptr;
            int* moe_nt = I.pb_moe ? moe_tiles + (size_t)NE + (size_t)CS * K : nullptr;
            const int moe_max_tiles = (int)std::min<int64_t>((int64_t)NE * cdiv(T, btm),
                                                              (int64_t)NE + (int64_t)T * K / btm + 1);
            if (grp) {
                Q4_LAUNCH(gk::k_moe_bucket, 1, kSmBlock, (size_t)T * K * sizeof(int),
                          ids_base, ids_stride, T, K, NE, btm, moe_eoff, moe_list, moe_tiles, moe_nt);
                Q4_LAUNCH(gk::k_moe_gate_up_grp, dim3(cdiv(FF, gk::kGemmBR), moe_max_tiles), gk::kGemmThreads,
                          (size_t)(2 * gk::kGemmBR + btm) * gk::kGemmLD * sizeof(float) + (size_t)btm * sizeof(int),
                          L.tg, L.tu, gtab, utab, moe_eoff, moe_list, moe_tiles, moe_nt,
                          K, E, FF, L.rbg, L.rbu, btm, I.pb_cur, I.pb_hgu);
            } else {
                Q4_LAUNCH(gk::k_moe_gate_up_batch, dim3(cdiv(FF, rpbg), K, T), kMvBlock, xs_bytes(E),
                          L.tg, L.tu, gtab, utab, ids_base, ids_stride, E, FF, L.rbg, L.rbu,
                          I.pb_cur, I.pb_hgu, nlg);
            }
            Q4_LAUNCH(gk::k_silu_mul_batch, dim3(cdiv(FS, kSmBlock), 1, T), kSmBlock, 0, I.pb_gs, I.pb_us, FS);
            mvb(L.down_shexp, I.pb_gs, I.pb_osh, FS, E, T);
            if (grp) {
                Q4_LAUNCH(gk::k_moe_down_grp, dim3(cdiv(E, gk::kGemmBR), moe_max_tiles), gk::kGemmThreads,
                          (size_t)(gk::kGemmBR + btm) * gk::kGemmLD * sizeof(float) + (size_t)btm * sizeof(int),
                          L.td, dtab, moe_eoff, moe_list, moe_tiles, moe_nt, FF, E, L.rbd, btm,
                          I.pb_hgu, I.pb_oexp);
                Q4_LAUNCH(gk::k_moe_combine_batch, dim3(cdiv(E, kSmBlock), 1, T), kSmBlock, 0,
                          I.pb_oexp, wts_base, ids_stride, I.pb_osh, I.pb_sg, I.pb_blk, E, K);
            } else {
                Q4_LAUNCH(gk::k_moe_down_combine_batch, dim3(cdiv(E, rpbd), 1, T), kMvBlock, xs_bytes(FF),
                          L.td, dtab, ids_base, ids_stride, wts_base, ids_stride,
                          FF, E, K, L.rbd, I.pb_hgu, I.pb_osh, I.pb_sg, I.pb_blk, nld);
            }

            Q4_LAUNCH(gk::k_res_add_b, dim3(cdiv(E, kSmBlock), T), kSmBlock, 0, I.pb_res, I.pb_blk, E);
        }

        // --- on_route hook for the batched prefill (calibration only) ---
        // Without this hook the expert list stays all-zero: the prefill is 99% of the routed tokens,
        // so the calibration would be blind and the ctor would promote the WRONG experts in VRAM.
        // ONE d2h per chunk (not per token): pb_ids/pb_wts hold the whole [T][NL][K] of the chunk.
        // Null hook di default (serve) => zero cost, zero extra sync.
        if (I.on_route && *I.on_route) {
            dsync();
            std::vector<int32_t> hid((size_t)T * NL * K);
            std::vector<float> hw((size_t)T * NL * K);
            d2h(hid.data(), I.pb_ids, (size_t)T * NL * K * sizeof(int32_t));
            d2h(hw.data(), I.pb_wts, (size_t)T * NL * K * sizeof(float));
            for (int t = 0; t < T; ++t) {
                for (int il = 0; il < NL; ++il) {
                    const size_t o = ((size_t)t * NL + il) * K;
                    (*I.on_route)(il, hid.data() + o, hw.data() + o, K);
                }
            }
        }

        I.pos += T;
    }

    if (!want_logits) return nullptr;
    // LM head suI last token only
    d2d(I.d_res, I.pb_res + (size_t)((n - 1) % CS) * E, (size_t)E * sizeof(float));
    Q4_LAUNCH(gk::k_rmsnorm_g, 1, kSmBlock, gk::kRed, I.d_res, I.output_norm, I.d_cur, E, 0, h.rms_eps);
    I.mv(I.out_w, I.d_cur, I.d_logits, h.n_vocab);
    d2h(I.h_logits.data(), I.d_logits, (size_t)h.n_vocab * sizeof(float));
    return I.h_logits.data();
}

bool Q36GpuForward::mtp_available() const { return p_->mtp_on; }
const float* Q36GpuForward::mtp_step(int token, const float* trunk_res) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("MTP block absent");
    if (trunk_res) h2d(I.d_tres, trunk_res, (size_t)I.E * sizeof(float));
    else { dsync(); d2h(I.h_tres.data(), I.d_res, (size_t)I.E * sizeof(float)); h2d(I.d_tres, I.h_tres.data(), (size_t)I.E * sizeof(float)); }
    return I.mtp_run(token, true);
}
void Q36GpuForward::mtp_warm(int token, const float* trunk_res) {
    Impl& I = *p_;
    if (!I.mtp_on) return;
    if (!trunk_res) trunk_res = this->trunk_res();
    h2d(I.d_tres, trunk_res, (size_t)I.E * sizeof(float));
    I.mtp_run(token, false);
}
const float* Q36GpuForward::trunk_res() {
    Impl& I = *p_;
    dsync();
    d2h(I.h_tres.data(), I.d_res, (size_t)I.E * sizeof(float));
    return I.h_tres.data();
}
void Q36GpuForward::mtp_reset() { p_->mtp_pos = 0; }
int Q36GpuForward::mtp_pos() const { return p_->mtp_pos; }

// ------------------------------------------------------------------ state snapshot (prefix reuse)
bool Q36GpuForward::save_state() { return p_->save_state_(); }
bool Q36GpuForward::restore_state(int n) { return p_->restore_state_(n); }
size_t Q36GpuForward::state_bytes() const {
    // Include le cache QSA (idx_raw/idx_pool live) quando Q4_QSA=1 (come qwen4).
    return (p_->state_base_floats() + p_->qsa_raw_live_floats() + p_->qsa_pool_live_floats()) * sizeof(float);
}
bool Q36GpuForward::state_get(GpuForward::StateBlob& out) { return p_->state_get_(out); }
bool Q36GpuForward::state_put(const GpuForward::StateBlob& in) { return p_->state_put_(in); }

}  // namespace q4
