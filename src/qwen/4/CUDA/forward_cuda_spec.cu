// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_spec.cu - speculative multi-token decode (ADDITIVO: nessun metodo esistente cambia).
// Pezzi:
//   - spec_draft_chain(): draft a catena di N token col blocco MTP (la prima corsa usa il residuo del
//     tronco d_tres, le successive incatenano il residuo del draft: d2d d_tres <- d_res).
//   - prefill_logits_all(): prefill batchato + testa LM per TUTTE le posizioni (logits dopo ogni token),
//     per verificare N draft in un solo passaggio invece di N step(). Sync anche d_tres.
//   - spec_prefill_chunk() / spec_warm_chunk() / spec_set_tres_pb(): mattoni per il prefill del prompt
//     col warm della K/V di draft (il draft deve aver visto lo stesso prefisso del tronco).
//   - spec_ckpt_get()/spec_ckpt_put(): checkpoint dello stato ricorrente + residuo del tronco, per il
//     rollback quando la verifica batchata ha consumato piu' token di quanti se ne accettano.
// Invariante del decode spec: pos == mtp_pos (la cache di draft e' posizionale: le posizioni > mtp_pos
// non vengono lette e vengono riscritte alla prossima corsa di draft).
// C++14 only. Compila anche sotto Q4_CUDA_EMU (emulatore CPU dei kernel).
#include "forward_cuda.h"
#include "cuda_rt.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
#include "forward_cuda_impl.h"

namespace q4 {

bool GpuForward::spec_available() const { return p_->mtp_on; }

int GpuForward::spec_draft_chain(int first_token, int n, int* out) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("spec: MTP non attivo (serve Q4_MTP_GPU=1 e un modello col blocco nextn)");
    if (n <= 0) return 0;
    if (first_token < 0 || first_token >= I.h.n_vocab) throw std::runtime_error("spec: token fuori vocabolario");
    if (I.mtp_pos + n > I.max_ctx) throw std::runtime_error("spec: draft oltre max_ctx");
    int tok = first_token;
    for (int i = 0; i < n; ++i) {
        // mtp_run: draft block alla posizione mtp_pos (preserva pos/scap/graph_on del tronco).
        // want_logits=true: d2h dei logits del draft (sync) - il token successivo serve sull'host
        // per l'embedding, quindi il sync per corsa di draft e' inevitabile.
        const float* l = I.mtp_run(tok, true);
        tok = (int)(std::max_element(l, l + I.h.n_vocab) - l);
        out[i] = tok;
        // Catena: la prossima corsa del draft usa il residuo del draft (h del blocco MTP), non piu'
        // il residuo del tronco. d_res e' intatto dopo mtp_run (hc_mix/mv scrivono su d_cur/d_mlogits).
        if (i + 1 < n) d2d(I.d_tres, I.d_res, (size_t)I.HC * sizeof(float));
    }
    return n;
}

void GpuForward::spec_prefill_chunk(const int* tokens, int n) {
    Impl& I = *p_;
    if (n <= 0) return;
    prefill(tokens, n, false);   // batchato, senza testa LM ne' d2h
    if (n > I.pb_cs) throw std::runtime_error("spec: n token > chunk del prefill (residui non tutti in pb_res)");
    if (I.mtp_on) d2d(I.d_tres, I.pb_res + (size_t)(n - 1) * I.HC, (size_t)I.HC * sizeof(float));
}

const float* GpuForward::prefill_logits_all(const int* tokens, int n, std::vector<float>& out) {
    Impl& I = *p_;
    if (n <= 0) return nullptr;
    prefill(tokens, n, false);
    if (n > I.pb_cs) throw std::runtime_error("spec: n token > chunk del prefill (residui non tutti in pb_res)");
    const Hparams& h = I.h;
    const int HC = I.HC, E = I.E, hc_lr = h.hc_low_rank;
    out.resize((size_t)n * h.n_vocab);
    // Testa LM per OGNI posizione (stessa coda di prefill(), ma in loop su pb_res[0..n-1]).
    for (int t = 0; t < n; ++t) {
        d2d(I.d_res, I.pb_res + (size_t)t * HC, (size_t)HC * sizeof(float));
        Q4_LAUNCH(gk::k_rmsnorm_g, h.hc, kSmBlock, gk::kRed, I.d_res, I.out_hc_norm, I.d_xn, E, E, h.rms_eps);
        I.mv(I.out_down, I.d_xn, I.d_li, hc_lr);
        Q4_LAUNCH(gk::k_hc_lo, 1, kSmBlock, 0, I.d_li, I.d_lo, nullptr, hc_lr, 0, 1.0f / (float)h.hc);
        I.mv(I.out_up, I.d_lo, I.d_gate, HC);
        Q4_LAUNCH(gk::k_hc_mix, cdiv(E, kSmBlock), kSmBlock, 0, I.d_xn, I.d_gate, I.d_cur, E, h.hc);
        I.mv(I.out_w, I.d_cur, I.d_logits, h.n_vocab);
        d2h(out.data() + (size_t)t * h.n_vocab, I.d_logits, (size_t)h.n_vocab * sizeof(float));
    }
    // Residuo del tronco dopo l'ultimo token: serve al draft della prossima iterazione (e al mtp_warm
    // sul percorso "tutti accettati").
    if (I.mtp_on) d2d(I.d_tres, I.pb_res + (size_t)(n - 1) * HC, (size_t)HC * sizeof(float));
    return out.data();
}

void GpuForward::spec_warm_chunk(const int* tokens, int n) {
    Impl& I = *p_;
    if (!I.mtp_on) throw std::runtime_error("spec: MTP non attivo");
    if (n <= 0) return;
    if (n > I.pb_cs) throw std::runtime_error("spec: n token > chunk del prefill");
    // Convenzione del warm (come il loop prompt di q4_serve): la corsa di draft alla posizione q usa
    // emb(token_q) + residuo del tronco DOPO il token q (pb_res[q]). mtp_run senza logits: niente d2h.
    for (int j = 0; j < n; ++j) {
        d2d(I.d_tres, I.pb_res + (size_t)j * I.HC, (size_t)I.HC * sizeof(float));
        I.mtp_run(tokens[j], false);
    }
}

void GpuForward::spec_set_tres_pb(int row) {
    Impl& I = *p_;
    if (!I.mtp_on) return;
    if (row < 0 || row >= I.pb_cs) throw std::runtime_error("spec: riga pb_res fuori range");
    d2d(I.d_tres, I.pb_res + (size_t)row * I.HC, (size_t)I.HC * sizeof(float));
}

bool GpuForward::spec_ckpt_get(SpecCkpt& s) {
    Impl& I = *p_;
    if (!p_->state_get_(s.blob)) return false;
    if (I.mtp_on) {
        s.tres.resize(I.HC);
        d2h(s.tres.data(), I.d_tres, (size_t)I.HC * sizeof(float));
    } else {
        s.tres.clear();
    }
    return true;
}

bool GpuForward::spec_ckpt_put(const SpecCkpt& s) {
    Impl& I = *p_;
    if (!p_->state_put_(s.blob)) return false;
    if (I.mtp_on && !s.tres.empty())
        h2d(I.d_tres, s.tres.data(), (size_t)I.HC * sizeof(float));
    return true;
}

}  // namespace q4