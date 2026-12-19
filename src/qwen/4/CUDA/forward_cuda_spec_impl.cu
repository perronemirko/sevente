// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_spec_impl.cu - GpuForwardSpec: N draft paralleli con KV cache separate + stream CUDA.
// Wrappa GpuForward (tronco invariato). Le N corse di draft (1 layer MTP ciascuna) girano su N stream
// separati; ogni lane ha la sua KV cache (kcache/vcache nel layer MTP) e il suo residuo (d_tres).
//
// Design (friend di GpuForward::Impl):
//   - Le N lane draftano dal residuo del TRONCO (stesso d_tres0) con token diversi: il lane j usa
//     il token draft[j-1] (catena) ma il residuo e' quello del tronco (approssimazione: il residuo
//     del draft sarebbe piu' preciso ma richiederebbe una sync tra lane).
//   - Ogni lane ha: KV cache [max_ctx * kvd] (kcache/vcache), residuo [HC], scratch MTP.
//   - Gli stream CUDA lanciano le N corse in parallelo; un solo dsync() dopo l'ultimo lane.
//   - I logits [N * n_vocab] sono su host pinned: un d2h dopo il sync.
//
// C++14 only. Compila anche sotto Q4_CUDA_EMU (emulatore CPU).
#include "forward_cuda_spec.h"
#include "cuda_rt.h"
#include "dequant.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
#include "forward_cuda_impl.h"

namespace q4 {

struct GpuForwardSpec::Impl {
    GpuForward& fw;
    GpuForward::Impl& I;   // friend access
    const Hparams& h;
    int n_lanes;
    int mtp_il;
    int max_ctx;

    // KV cache di draft per lane: [n_lanes] ciascuno [max_ctx * kvd] (kcache/vcache nel layer MTP).
    std::vector<float*> draft_k, draft_v;
    std::vector<uint8_t*> draft_kq8, draft_vq8;
    int kvd = 0, kv_seg = 0;
    bool kv_q8 = false;

    // Residui per lane: [n_lanes * HC] (d_tres per lane).
    float* d_tres_all = nullptr;
    std::vector<float> h_tres_all;

    // Scratch MTP per lane.
    struct LaneScratch {
        float *d_men, *d_mhn, *d_meh, *d_mlogits;
        float *d_cur, *d_res, *d_xn, *d_li, *d_lo, *d_gate, *d_inj, *d_blk;
        float *d_rl, *d_hgu, *d_oexp, *d_gs, *d_us, *d_osh, *d_sg;
        float *d_qf, *d_q, *d_gattn, *d_kraw, *d_vraw, *d_att;
        float *d_pm, *d_pl, *d_pacc;
        int* d_ids;
        float* d_wts;   // pesi del router (K float per layer MTP)
        float* d_emb;
    };
    std::vector<LaneScratch> scratch;

    // Stream CUDA per lane.
#ifndef Q4_CUDA_EMU
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;
#endif

    // Logits host pinned: [n_lanes * n_vocab].
    float* h_logits_all = nullptr;
    std::vector<float> h_emb_all;   // [n_lanes * E]

    Impl(GpuForward& f, int nl)
        : fw(f), I(*f.p_), h(I.h), n_lanes(nl), mtp_il(I.mtp_il), max_ctx(I.max_ctx) {
        if (!I.mtp_on) throw std::runtime_error("spec: MTP non attivo");
    }

    float* dalloc_f(size_t n) {
        void* p = dmalloc(n * sizeof(float));
        dzero(p, n * sizeof(float));
        I.dev_allocs.push_back(p);
        return (float*)p;
    }
    void dfree(void* p) { if (p) I.release(p); }
};

GpuForwardSpec::GpuForwardSpec(const Model& m, int max_ctx, int n_lanes, double expert_vram_pct,
                               const std::string& expert_list, bool kv_host, bool kv_q8, bool kv_q4)
    : n_lanes_(n_lanes) {
    if (n_lanes < 1 || n_lanes > 64) throw std::runtime_error("spec: n_lanes fuori range (1..64)");
    fw_ = new GpuForward(m, max_ctx, expert_vram_pct, expert_list, kv_host, kv_q8, false, kv_q4);
    if (!fw_->mtp_available()) throw std::runtime_error("spec: MTP non attivo (serve Q4_MTP_GPU=1 e modello col blocco nextn)");
    p_ = new Impl(*fw_, n_lanes);
    Impl& S = *p_;
    GpuForward::Impl& I = S.I;
    const Hparams& h = S.h;
    S.kvd = I.kvd;
    S.kv_seg = I.kv_seg;
    S.kv_q8 = I.kv_q8;

    // KV cache di draft per lane: [n_lanes][max_ctx * kvd] (kcache/vcache nel layer MTP).
    // Il layer MTP e' full-attention (non ricorrente), quindi ha kcache/vcache come gli altri.
    S.draft_k.assign(n_lanes, nullptr);
    S.draft_v.assign(n_lanes, nullptr);
    S.draft_kq8.assign(n_lanes, nullptr);
    S.draft_vq8.assign(n_lanes, nullptr);
    for (int j = 0; j < n_lanes; ++j) {
        if (S.kv_q8) {
            const size_t nseg = (size_t)max_ctx * h.n_head_kv;
            const size_t nbytes = nseg * (size_t)S.kv_seg;
            void* kp = dmalloc(nbytes); dzero(kp, nbytes); I.dev_allocs.push_back(kp);
            void* vp = dmalloc(nbytes); dzero(vp, nbytes); I.dev_allocs.push_back(vp);
            S.draft_kq8[j] = (uint8_t*)kp;
            S.draft_vq8[j] = (uint8_t*)vp;
        } else {
            S.draft_k[j] = S.dalloc_f((size_t)max_ctx * S.kvd);
            S.draft_v[j] = S.dalloc_f((size_t)max_ctx * S.kvd);
        }
    }

    // Residui per lane: [n_lanes * HC].
    S.d_tres_all = S.dalloc_f((size_t)n_lanes * I.HC);
    S.h_tres_all.assign((size_t)n_lanes * I.HC, 0.0f);

    // Scratch MTP per lane.
    const int E = I.E, HC = I.HC, FF = h.n_ff_exp, FS = h.n_ff_shexp, NE = h.n_expert, K = h.n_expert_used;
    S.scratch.resize(n_lanes);
    for (int j = 0; j < n_lanes; ++j) {
        Impl::LaneScratch& L = S.scratch[j];
        L.d_men = S.dalloc_f(E);
        L.d_mhn = S.dalloc_f(HC);
        L.d_meh = S.dalloc_f((size_t)2 * E * h.hc);
        L.d_mlogits = S.dalloc_f(h.n_vocab);
        L.d_cur = S.dalloc_f(E);
        L.d_res = S.dalloc_f(HC);
        L.d_xn = S.dalloc_f(HC);
        L.d_li = S.dalloc_f(h.hc_low_rank + HC);
        L.d_lo = S.dalloc_f(h.hc_low_rank);
        L.d_gate = S.dalloc_f(HC);
        L.d_inj = S.dalloc_f(HC);
        L.d_blk = S.dalloc_f(E);
        L.d_rl = S.dalloc_f(NE);
        L.d_hgu = S.dalloc_f((size_t)K * FF);
        L.d_oexp = S.dalloc_f((size_t)K * E);
        L.d_gs = S.dalloc_f(FS);
        L.d_us = S.dalloc_f(FS);
        L.d_osh = S.dalloc_f(E);
        L.d_sg = S.dalloc_f(1);
        L.d_qf = S.dalloc_f(2 * I.qh);
        L.d_q = S.dalloc_f(I.qh);
        L.d_gattn = S.dalloc_f(I.qh);
        L.d_kraw = S.dalloc_f(I.kvd);
        L.d_vraw = S.dalloc_f(I.kvd);
        L.d_att = S.dalloc_f(I.qh);
        L.d_pm = S.dalloc_f((size_t)h.n_head * I.attn_ns);
        L.d_pl = S.dalloc_f((size_t)h.n_head * I.attn_ns);
        L.d_pacc = S.dalloc_f((size_t)h.n_head * I.attn_ns * h.head_dim);
        L.d_ids = (int*)S.dalloc_f(K);
        L.d_wts = S.dalloc_f(K);
        L.d_emb = S.dalloc_f(E);
    }

    // Stream CUDA per lane.
#ifndef Q4_CUDA_EMU
    S.streams.resize(n_lanes);
    S.events.resize(n_lanes);
    for (int j = 0; j < n_lanes; ++j) {
        ck(cudaStreamCreate(&S.streams[j]), "spec stream create");
        ck(cudaEventCreateWithFlags(&S.events[j], cudaEventDisableTiming), "spec event create");
    }
#endif

    // Logits host pinned: [n_lanes * n_vocab].
    void* lp = nullptr;
    float* lhp = (float*)hostalloc_mapped((size_t)n_lanes * h.n_vocab * sizeof(float), &lp);
    I.host_allocs.push_back(lhp);
    S.h_logits_all = (float*)lp;
    S.h_emb_all.assign((size_t)n_lanes * E, 0.0f);
}

GpuForwardSpec::~GpuForwardSpec() {
    delete p_;
    delete fw_;
}

int GpuForwardSpec::spec_draft_parallel(int first_token, int* out) {
    Impl& S = *p_;
    GpuForward::Impl& I = S.I;
    const Hparams& h = S.h;
    const int n = S.n_lanes;
    if (first_token < 0 || first_token >= h.n_vocab) throw std::runtime_error("spec: token fuori vocabolario");
    if (I.mtp_pos + n > I.max_ctx) throw std::runtime_error("spec: draft oltre max_ctx");

    const int mtp_il = S.mtp_il;
    const GpuForward::Impl::LayerDev& L = I.ld[mtp_il];
    const int E = I.E, HC = I.HC;
    const int pos0 = I.mtp_pos;

    // ---- Versioni LANE dei blocchi hc (usano lo scratch del lane, NON quelli del tronco) ----
    // hc_mix del tronco legge d_res/d_xn/d_li/d_lo/d_gate del tronco: tra N lane paralleli sarebbe
    // una race. Queste varianti sono bit-identiche ma puntano allo scratch del lane e al suo residuo
    // accumulatore (d_res del lane). Stessi kernel, stesse grid/block.
    auto hc_mix_lane = [&](Impl::LaneScratch& sc, float* d_res, const float* wn,
                           const Dev* wdi, const Dev* wdown, const Dev& wup, float* cur, float* inj) {
        const int n_inj = wdi ? h.hc : 0;
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, d_res, wn, sc.d_xn, E, E, h.rms_eps);
        I.mv(wdi ? *wdi : *wdown, sc.d_xn, sc.d_li, h.hc_low_rank + n_inj);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, sc.d_li, sc.d_lo, inj, h.hc_low_rank, n_inj, 1.0f / (float)h.hc);
        I.mv(wup, sc.d_lo, sc.d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, sc.d_xn, sc.d_gate, cur, E, h.hc);
    };
    auto hc_combine_lane = [&](Impl::LaneScratch& sc, float* d_res, float* blk, float* inj) {
        Q4_LAUNCH(gk::k_hc_combine, cdiv(E, kSmBlock), kSmBlock, 0, d_res, blk, inj, E, h.hc);
    };

    // ---- KV di draft del lane ----
    // La KV di draft del lane parte FREDDA: il prefisso (prompt + token accettati) vive nella KV di
    // draft del TRONCO (kcache/vcache o kq8/vq8 di mtp_il), scaldata da spec_warm_chunk/mtp_warm.
    // copy_prefix porta il prefisso [0..prefix_len) nella KV del lane j (async sullo stream del lane).
    auto copy_prefix = [&](int j, int prefix_len) {
        if (prefix_len <= 0) return;
#ifndef Q4_CUDA_EMU
        cudaStream_t stream = S.streams[j];
        if (S.kv_q8) {
            const size_t nb = (size_t)prefix_len * h.n_head_kv * S.kv_seg;
            ck(cudaMemcpyAsync(S.draft_kq8[j], I.kq8[mtp_il], nb, cudaMemcpyDefault, stream), "spec kv prefix k");
            ck(cudaMemcpyAsync(S.draft_vq8[j], I.vq8[mtp_il], nb, cudaMemcpyDefault, stream), "spec kv prefix v");
        } else {
            const size_t nb = (size_t)prefix_len * I.kvd * sizeof(float);
            ck(cudaMemcpyAsync(S.draft_k[j], I.kcache[mtp_il], nb, cudaMemcpyDefault, stream), "spec kv prefix k");
            ck(cudaMemcpyAsync(S.draft_v[j], I.vcache[mtp_il], nb, cudaMemcpyDefault, stream), "spec kv prefix v");
        }
#else
        if (S.kv_q8) {
            const size_t nb = (size_t)prefix_len * h.n_head_kv * S.kv_seg;
            memcpy(S.draft_kq8[j], I.kq8[mtp_il], nb);
            memcpy(S.draft_vq8[j], I.vq8[mtp_il], nb);
        } else {
            const size_t nb = (size_t)prefix_len * I.kvd * sizeof(float);
            memcpy(S.draft_k[j], I.kcache[mtp_il], nb);
            memcpy(S.draft_v[j], I.vcache[mtp_il], nb);
        }
#endif
    };
    // La catena del draft: il lane j alla posizione pos legge la K/V del token draftato dal lane
    // i<j alla stessa posizione pos. Ogni lane i, dopo aver scritto la sua K/V, la propaga (async,
    // sullo stream del lane i) verso i lane dst>i. L'evento del lane i e' registrato DOPO queste
    // copie, quindi il lane j (che aspetta l'evento j-1, transitivamente dopo i<j) le vede tutte.
    auto copy_kv_pos = [&](int src, int dst, int pos) {
#ifndef Q4_CUDA_EMU
        cudaStream_t stream = S.streams[src];
        if (S.kv_q8) {
            const size_t off = (size_t)pos * h.n_head_kv * S.kv_seg;
            const size_t nb = (size_t)h.n_head_kv * S.kv_seg;
            ck(cudaMemcpyAsync(S.draft_kq8[dst] + off, S.draft_kq8[src] + off, nb, cudaMemcpyDeviceToDevice, stream), "spec kv prop k");
            ck(cudaMemcpyAsync(S.draft_vq8[dst] + off, S.draft_vq8[src] + off, nb, cudaMemcpyDeviceToDevice, stream), "spec kv prop v");
        } else {
            const size_t off = (size_t)pos * I.kvd;
            const size_t nb = (size_t)I.kvd * sizeof(float);
            ck(cudaMemcpyAsync(S.draft_k[dst] + off, S.draft_k[src] + off, nb, cudaMemcpyDeviceToDevice, stream), "spec kv prop k");
            ck(cudaMemcpyAsync(S.draft_v[dst] + off, S.draft_v[src] + off, nb, cudaMemcpyDeviceToDevice, stream), "spec kv prop v");
        }
#else
        if (S.kv_q8) {
            const size_t off = (size_t)pos * h.n_head_kv * S.kv_seg;
            const size_t nb = (size_t)h.n_head_kv * S.kv_seg;
            memcpy(S.draft_kq8[dst] + off, S.draft_kq8[src] + off, nb);
            memcpy(S.draft_vq8[dst] + off, S.draft_vq8[src] + off, nb);
        } else {
            const size_t off = (size_t)pos * I.kvd;
            const size_t nb = (size_t)I.kvd * sizeof(float);
            memcpy(S.draft_k[dst] + off, S.draft_k[src] + off, nb);
            memcpy(S.draft_v[dst] + off, S.draft_v[src] + off, nb);
        }
#endif
    };

    // ---- Una corsa di draft per il lane j ----
    // TUTTI i lanci usano lo scratch del lane, la KV di draft del lane e lo stream del lane (niente
    // scratch/KV del tronco). Il d2h dei logits e' asincrono sullo stream del lane; la K/V scritta
    // alla posizione del lane viene propagata ai lane successivi (catena) sempre sullo stream del
    // lane; alla fine registra l'evento del lane. L'argmax lo fa il chiamante dopo
    // cudaEventSynchronize (i logits sono in h_logits_all, host pinned).
    auto mtp_run_lane = [&](int j, int token) {
        const int pos = pos0 + j;
        auto& sc = S.scratch[j];

        // Stream del lane (in EMU non esiste q4::cur_stream: i lanci sono sincroni e sequenziali).
#ifndef Q4_CUDA_EMU
        cudaStream_t stream = S.streams[j];
        q4::cur_stream() = stream;
#endif

        float* d_tres = S.d_tres_all + (size_t)j * HC;
        float* kcache_lane = S.draft_k[j];
        float* vcache_lane = S.draft_v[j];
        uint8_t* kq8_lane = S.draft_kq8[j];
        uint8_t* vq8_lane = S.draft_vq8[j];

        // 1. k_mtp_norm_cat (embedding del lane + residuo del tronco del lane).
        const int smem_size = 2 * kSmBlock * sizeof(float);
        Q4_LAUNCH(gk::k_mtp_norm_cat, 3, kSmBlock, smem_size, sc.d_emb, L.enorm, d_tres, L.hnorm, sc.d_men, sc.d_mhn, sc.d_meh, E, HC, h.hc, h.rms_eps);

        // 2. mv(eh_proj): res[s] = eh_proj @ [e ; h_s].
        for (int s = 0; s < h.hc; ++s) I.mv(L.eh_proj, sc.d_meh + (size_t)s * 2 * E, sc.d_res + (size_t)s * E, E);

        // 3. hc_mix (attn) - versione lane.
        hc_mix_lane(sc, sc.d_res, L.hc_attn_norm, &L.hc_attn_di, nullptr, L.hc_attn_up, sc.d_cur, sc.d_inj);

        // 4. full_attn (con la KV di draft del lane).
        {
            const int Dh = h.head_dim, nh = h.n_head, nkv = h.n_head_kv;
            const GpuForward::Impl::Seg sg[3] = {{&L.attn_q, sc.d_qf, 2 * I.qh}, {&L.attn_k, sc.d_kraw, I.kvd}, {&L.attn_v, sc.d_vraw, I.kvd}};
            I.mv_group(sg, 3, sc.d_cur);
            if (S.kv_q8) {
                Q4_LAUNCH(gk::k_attn_prep_q8, nh + nkv, kSmBlock, (size_t)(2 * Dh + 32) * sizeof(float), sc.d_qf, sc.d_kraw, sc.d_vraw, L.qn, L.kn,
                          sc.d_q, sc.d_gattn, kq8_lane, vq8_lane, nh, Dh, I.kvd, h.rope_dim, pos, nullptr, h.rope_base, h.rms_eps, nkv, S.kv_seg);
                Q4_LAUNCH(gk::k_attn_part_q8, dim3(nh, I.attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), sc.d_q, kq8_lane, vq8_lane,
                          sc.d_pm, sc.d_pl, sc.d_pacc, nh, nkv, Dh, pos, (const int*)nullptr, I.attn_ns, 1.0f / sqrtf((float)Dh), S.kv_seg);
                Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(I.attn_ns + 32) * sizeof(float), sc.d_pm, sc.d_pl, sc.d_pacc, sc.d_gattn, sc.d_att, Dh, I.attn_ns);
            } else {
                Q4_LAUNCH(gk::k_attn_prep, nh + nkv, kSmBlock, (size_t)(Dh + 32) * sizeof(float), sc.d_qf, sc.d_kraw, sc.d_vraw, L.qn, L.kn,
                          sc.d_q, sc.d_gattn, kcache_lane, vcache_lane, nh, Dh, I.kvd, h.rope_dim, pos, nullptr, h.rope_base, h.rms_eps);
                Q4_LAUNCH(gk::k_attn_part, dim3(nh, I.attn_ns), kSmBlock, (size_t)(gk::kAttnChunk + Dh + 32) * sizeof(float), sc.d_q, kcache_lane, vcache_lane,
                          sc.d_pm, sc.d_pl, sc.d_pacc, nh, nkv, Dh, I.kvd, pos, (const int*)nullptr, I.attn_ns, 1.0f / sqrtf((float)Dh));
                Q4_LAUNCH(gk::k_attn_comb, nh, kSmBlock, (size_t)(I.attn_ns + 32) * sizeof(float), sc.d_pm, sc.d_pl, sc.d_pacc, sc.d_gattn, sc.d_att, Dh, I.attn_ns);
            }
            I.mv(L.attn_o, sc.d_att, sc.d_blk, E);
        }
        // Propaga la K/V scritta alla posizione del lane verso i lane successivi (catena del draft).
        for (int t = j + 1; t < n; ++t) copy_kv_pos(j, t, pos);
        hc_combine_lane(sc, sc.d_res, sc.d_blk, sc.d_inj);

        // 5. hc_mix (ffn) - versione lane.
        hc_mix_lane(sc, sc.d_res, L.hc_ffn_norm, &L.hc_ffn_di, nullptr, L.hc_ffn_up, sc.d_cur, sc.d_inj);

        // 6. moe (scratch del lane).
        {
            const int NE = h.n_expert, K = h.n_expert_used, FF = h.n_ff_exp, FS = h.n_ff_shexp;
            const GpuForward::Impl::Seg sg[4] = {{&L.gate_inp, sc.d_rl, NE}, {&L.gate_shexp, sc.d_gs, FS}, {&L.up_shexp, sc.d_us, FS},
                                                   {&L.gate_inp_shexp, sc.d_sg, 1}};
            I.mv_group(sg, 4, sc.d_cur);
            Q4_LAUNCH(gk::k_router_topk, 1, kSmBlock, (size_t)(NE + 96) * sizeof(float), sc.d_rl, NE, K, sc.d_ids, sc.d_wts);
            const int nlg = std::min(pick_nl(L.tg, E), pick_nl(L.tu, E)), nld = pick_nl(L.td, FF);
            const int rpbg = (kMvBlock / 32) * (32 / nlg), rpbd = (kMvBlock / 32) * (32 / nld);
            Q4_LAUNCH(gk::k_moe_gate_up, dim3(cdiv(FF, rpbg), K), kMvBlock, xs_bytes(E), L.tg, L.tu, L.gtab, L.utab,
                      sc.d_ids, E, FF, L.rbg, L.rbu, sc.d_cur, sc.d_hgu, nlg);
            Q4_LAUNCH(gk::k_moe_down, dim3(cdiv(E, rpbd), K), kMvBlock, xs_bytes(FF), L.td, L.dtab, sc.d_ids, FF, E,
                      L.rbd, sc.d_hgu, sc.d_oexp, nld);
            Q4_LAUNCH(gk::k_silu_mul, cdiv(FS, kSmBlock), kSmBlock, 0, sc.d_gs, sc.d_us, FS);
            I.mv(L.down_shexp, sc.d_gs, sc.d_osh, E);
            Q4_LAUNCH(gk::k_moe_combine, cdiv(E, kSmBlock), kSmBlock, 0, sc.d_oexp, sc.d_wts, sc.d_osh, sc.d_sg, sc.d_blk, E, K);
        }
        hc_combine_lane(sc, sc.d_res, sc.d_blk, sc.d_inj);

        // 7. testa LM + logits (d2h asincrono sullo stream del lane + evento).
        hc_mix_lane(sc, sc.d_res, L.hh_norm, nullptr, &L.hh_down, L.hh_up, sc.d_cur, nullptr);
        I.mv(I.out_w, sc.d_cur, sc.d_mlogits, h.n_vocab);
#ifndef Q4_CUDA_EMU
        ck(cudaMemcpyAsync(S.h_logits_all + (size_t)j * h.n_vocab, sc.d_mlogits,
                           (size_t)h.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream), "spec logits d2h");
        ck(cudaEventRecord(S.events[j], stream), "spec event record");
        q4::cur_stream() = nullptr;
#else
        d2h(S.h_logits_all + (size_t)j * h.n_vocab, sc.d_mlogits, (size_t)h.n_vocab * sizeof(float));
#endif
    };

    // Copia il residuo del tronco in ogni slot del lane (d_tres_all[j*HC..]): tutti i lane draftano
    // dallo STESSO residuo del tronco (d_tres0), approssimazione documentata in forward_cuda_spec.h.
    for (int j = 0; j < n; ++j)
        d2d(S.d_tres_all + (size_t)j * HC, I.d_tres, (size_t)HC * sizeof(float));

#ifndef Q4_CUDA_EMU
    // ---- N stream paralleli: pipeline asincrona della catena ----
    // Lane 0: embedding noto (first_token). Prefisso KV + h2d + corsa sul suo stream.
    dequant_tensor_row(*I.m.tok_embd, first_token, S.h_emb_all.data());
    copy_prefix(0, pos0);
    ck(cudaMemcpyAsync(S.scratch[0].d_emb, S.h_emb_all.data(), (size_t)I.E * sizeof(float),
                       cudaMemcpyHostToDevice, S.streams[0]), "spec emb h2d");
    mtp_run_lane(0, first_token);

    // Lane j (j>0): aspetta l'evento del lane j-1 (logits d2h + propagazione KV completi), fa
    // argmax, dequant dell'embedding del token draftato, prefisso KV + h2d + corsa sul suo stream.
    // L'host non fa MAI un device-sync per lane: solo cudaEventSynchronize sull'evento del lane
    // precedente, quindi il d2h e' l'unico punto di attesa della catena.
    for (int j = 1; j < n; ++j) {
        ck(cudaEventSynchronize(S.events[j - 1]), "spec wait lane");
        const float* lprev = S.h_logits_all + (size_t)(j - 1) * h.n_vocab;
        out[j - 1] = (int)(std::max_element(lprev, lprev + h.n_vocab) - lprev);
        dequant_tensor_row(*I.m.tok_embd, out[j - 1], S.h_emb_all.data() + (size_t)j * I.E);
        copy_prefix(j, pos0);
        ck(cudaMemcpyAsync(S.scratch[j].d_emb, S.h_emb_all.data() + (size_t)j * I.E, (size_t)I.E * sizeof(float),
                           cudaMemcpyHostToDevice, S.streams[j]), "spec emb h2d");
        mtp_run_lane(j, out[j - 1]);
    }

    // Ultimo lane: argmax dei suoi logits.
    ck(cudaEventSynchronize(S.events[n - 1]), "spec wait last");
    {
        const float* llast = S.h_logits_all + (size_t)(n - 1) * h.n_vocab;
        out[n - 1] = (int)(std::max_element(llast, llast + h.n_vocab) - llast);
    }
    dsync();   // tutto fermo prima di restituire (il verify riusa lo stato del device).
#else
    // ---- Emulatore CPU: sequenziale, copie sincrone, nessun stream ----
    for (int j = 0; j < n; ++j) {
        const int tok = (j == 0) ? first_token : out[j - 1];
        dequant_tensor_row(*I.m.tok_embd, tok, S.h_emb_all.data() + (size_t)j * I.E);
        d2d(S.scratch[j].d_emb, S.h_emb_all.data() + (size_t)j * I.E, (size_t)I.E * sizeof(float));
        copy_prefix(j, pos0);
        mtp_run_lane(j, tok);
        const float* l = S.h_logits_all + (size_t)j * h.n_vocab;
        out[j] = (int)(std::max_element(l, l + h.n_vocab) - l);
    }
#endif

    // ---- Copy-back della catena nella KV di draft del TRONCO ----
    // La catena (K/V dei token [t0..d_{n-1}] alle posizioni [pos0..pos0+n-1]) vive nella KV del lane
    // n-1 (che la ha tutta per propagazione). Nello spec SEQUENZIALE (mtp_run) la catena accumula
    // gia' direttamente nella KV del tronco; qui la replico, cosi':
    //   - la KV del tronco resta la sorgente canonica del prefisso per il copy_prefix della prossima
    //     corsa e per mtp_warm/spec_warm_chunk;
    //   - nel percorso "tutti accettati" (mtp_warm su un solo token) il prefisso della prossima corsa
    //     resta corretto (altrimenti [pos0..pos0+n-1] sarebbe stantio e verrebbe riletto).
    // Nel percorso rifiuto la refeed (spec_warm_chunk) riscrive [pos0..pos0+k] e le posizioni > mtp_pos
    // non si leggono (invariante), quindi lo stantio residuo non interferisce.
    {
        const int last = n - 1;
        if (S.kv_q8) {
            const size_t off = (size_t)pos0 * h.n_head_kv * S.kv_seg;
            const size_t nb = (size_t)n * h.n_head_kv * S.kv_seg;
            d2d(I.kq8[mtp_il] + off, S.draft_kq8[last] + off, nb);
            d2d(I.vq8[mtp_il] + off, S.draft_vq8[last] + off, nb);
        } else {
            const size_t off = (size_t)pos0 * I.kvd;
            const size_t nb = (size_t)n * I.kvd * sizeof(float);
            d2d(I.kcache[mtp_il] + off, S.draft_k[last] + off, nb);
            d2d(I.vcache[mtp_il] + off, S.draft_v[last] + off, nb);
        }
    }

    I.mtp_pos += n;
    return n;
}

const float* GpuForwardSpec::spec_verify(const int* tokens, int n, std::vector<float>& out) {
    // Verifica batchata: prefill dei N+1 token + logits per posizione.
    // Usa fw.prefill_logits_all (gia' implementato in forward_cuda_spec.cu).
    return fw_->prefill_logits_all(tokens, n, out);
}

bool GpuForwardSpec::spec_ckpt_get(SpecCkpt& s) {
    // Checkpoint: stato ricorrente + residuo del tronco.
    GpuForward::SpecCkpt g;
    if (!fw_->spec_ckpt_get(g)) return false;
    s.blob = g.blob;
    s.tres = g.tres;
    return true;
}

bool GpuForwardSpec::spec_ckpt_put(const SpecCkpt& s) {
    // Rollback: ripristina stato + residuo.
    GpuForward::SpecCkpt g;
    g.blob = s.blob;
    g.tres = s.tres;
    return fw_->spec_ckpt_put(g);
}

GpuForwardSpec::Stats GpuForwardSpec::stats() const {
    Stats s;
    s.n_lanes = n_lanes_;
    if (p_) {
        const size_t per_lane_kv = p_->kv_q8
            ? (size_t)p_->max_ctx * p_->h.n_head_kv * 2 * p_->kv_seg
            : (size_t)p_->max_ctx * p_->kvd * 2 * sizeof(float);
        s.draft_kv_bytes = per_lane_kv * n_lanes_;
        size_t per_lane_scratch = 0;
        for (const auto& L : p_->scratch) {
            per_lane_scratch += sizeof(float) * 30;   // stima grossolana
        }
        s.draft_scratch_bytes = per_lane_scratch * n_lanes_;
    }
    return s;
}

void GpuForwardSpec::spec_reset_() {
    // Reset della posizione di draft (le KV di draft non si azzerano).
    p_->I.mtp_pos = p_->I.pos;   // allinea mtp_pos a pos (invariante del draft)
}

}  // namespace q4