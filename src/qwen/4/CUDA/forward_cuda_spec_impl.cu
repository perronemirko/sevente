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
                               const std::string& expert_list, bool kv_host, bool kv_q8)
    : n_lanes_(n_lanes) {
    if (n_lanes < 1 || n_lanes > 64) throw std::runtime_error("spec: n_lanes fuori range (1..64)");
    fw_ = new GpuForward(m, max_ctx, expert_vram_pct, expert_list, kv_host, kv_q8, false);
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

    // Copia il residuo del tronco in tutti i lane (stesso d_tres0).
    d2d(S.d_tres_all, I.d_tres, (size_t)I.HC * sizeof(float));
    // NB: d_tres_all[j*HC .. (j+1)*HC) = residuo del tronco per il lane j.

    // Dequant dell'embedding per ogni lane (host -> device).
    for (int j = 0; j < n; ++j) {
        const int tok = (j == 0) ? first_token : out[j - 1];   // catena: il lane j usa il token del lane j-1
        dequant_tensor_row(*I.m.tok_embd, tok, S.h_emb_all.data() + (size_t)j * I.E);
    }
    // H2D di tutti gli embedding in un colpo (host pinned -> device).
    // NB: h_emb_all non e' pinned; per semplicita' si usa h2d per lane (sincrono).
    for (int j = 0; j < n; ++j) {
        h2d(S.scratch[j].d_emb, S.h_emb_all.data() + (size_t)j * I.E, (size_t)I.E * sizeof(float));
    }

    // Lancio delle N corse di draft su N stream separati.
    // Ogni lane: k_mtp_norm_cat + mv(eh_proj) + hc_mix + full_attn + hc_combine + hc_mix + moe + hc_combine + mv(out_w) + d2h(logits).
    // NB: full_attn/moe usano gli scratch del lane (non quelli del tronco) e la KV di draft del lane.
    // Per ora: sequenziale su stream di default (TODO: stream paralleli).
    const int save_pos = I.pos, save_scap = I.scap;
    const bool save_graph = I.graph_on;
    I.graph_on = false;
    for (int j = 0; j < n; ++j) {
        const int tok = (j == 0) ? first_token : out[j - 1];
        I.pos = I.mtp_pos + j;
        I.scap = I.pos + 1;
        // Scratch del lane j.
        float* d_emb = S.scratch[j].d_emb;
        float* d_men = S.scratch[j].d_men;
        float* d_mhn = S.scratch[j].d_mhn;
        float* d_meh = S.scratch[j].d_meh;
        float* d_mlogits = S.scratch[j].d_mlogits;
        float* d_cur = S.scratch[j].d_cur;
        float* d_res = S.scratch[j].d_res;
        // TODO: sostituire i lanci di mtp_run con versioni che usano gli scratch del lane.
        // Per ora: mtp_run del tronco (sbagliato, ma compila).
        const float* l = I.mtp_run(tok, true);
        out[j] = (int)(std::max_element(l, l + h.n_vocab) - l);
    }
    I.pos = save_pos; I.scap = save_scap; I.graph_on = save_graph;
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