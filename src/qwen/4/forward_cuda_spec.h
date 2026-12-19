// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_spec.h - GpuForwardSpec: speculative multi-token decode con N draft VERAMENTE paralleli.
// Wrappa un GpuForward (tronco invariato) e aggiunge:
//   - N KV cache di draft separate (kcache/vcache per lane, nel layer MTP)
//   - N residui trunk separati (d_tres per lane) + N scratch MTP per lane
//   - N CUDA stream: le N corse di draft (1 layer MTP ciascuna) girano in parallelo asincrono
//   - logits [N * n_vocab] su host pinned: un solo d2h dopo l'ultimo sync
//   - spec_ckpt_get/put: checkpoint stato ricorrente + residui per il rollback
//
// Il draft chain NON e' piu' sequenziale: ogni lane j parte dal residuo del tronco (stesso d_tres0)
// e dal token draft[j-1] (il draft del lane precedente, letto da host dopo il sync della catena).
// Per renderle indipendenti si usa la catena "tree-less": il lane j drafta dal token draft[j-1]
// ma parte dal residuo del TRONCO (approssimazione: il residuo del draft sarebbe piu' preciso).
// In alternativa (Q4_SPEC_CHAIN=1) si puo' tenere la catena sequenziale ma su stream separati
// (il lane j parte quando il lane j-1 ha finito: stesso ordine, ma senza sync in mezzo).
//
// C++14 only. Richiede Q4_MTP_GPU=1 e un modello col blocco nextn.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "forward_cuda.h"

namespace q4 {

class GpuForwardSpec {
public:
    // n_lanes: numero di draft paralleli (1..64). Il costruttore alloca le KV di draft per lane
    // (nel layer MTP) e gli scratch; il costo VRAM e' n_lanes * (KV del layer MTP + scratch MTP).
    // Gli altri parametri sono quelli di GpuForward (tronco).
    // kv_q4 (Q4_KV_Q4): KV cache Q4 per segment; ha la precedence su kv_q8 (Q4_KV_Q8).
    GpuForwardSpec(const Model& m, int max_ctx, int n_lanes, double expert_vram_pct = -1.0,
                   const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool kv_q4 = false);
    ~GpuForwardSpec();
    GpuForwardSpec(const GpuForwardSpec&) = delete;
    GpuForwardSpec& operator=(const GpuForwardSpec&) = delete;

    // Tronco: delega a GpuForward (step/prefill/save/restore/mtp_warm invariati).
    GpuForward& trunk() { return *fw_; }
    const GpuForward& trunk() const { return *fw_; }
    void reset() { fw_->reset(); spec_reset_(); }
    int pos() const { return fw_->pos(); }
    bool mtp_available() const { return fw_->mtp_available(); }
    int n_lanes() const { return n_lanes_; }

    // Draft parallelo: N token di draft dal residuo del tronco (d_tres del tronco dopo l'ultimo step).
    // out: [n_lanes] token draft (argmax dei logits di ogni lane). Ritorna n_lanes.
    // Richiede: fw.pos() == fw.mtp_pos() (invariante del draft) e d_tres valido.
    int spec_draft_parallel(int first_token, int* out);

    // Verifica batchata: prefill dei N+1 token [first_token, d1..dN] + logits per posizione.
    // out: [n_lanes * n_vocab] (logits dopo ogni token del feed). Sync di d_tres.
    const float* spec_verify(const int* tokens, int n, std::vector<float>& out);

    // Checkpoint per il rollback: stato ricorrente + residuo del tronco.
    struct SpecCkpt {
        GpuForward::StateBlob blob;
        std::vector<float> tres;
    };
    bool spec_ckpt_get(SpecCkpt& s);
    bool spec_ckpt_put(const SpecCkpt& s);

    // Reset della posizione di draft (le KV di draft non si azzerano: le posizioni > mtp_pos non si leggono).
    void spec_reset() { spec_reset_(); }

    // Stats: byte VRAM delle KV di draft + scratch per lane.
    struct Stats { size_t draft_kv_bytes = 0, draft_scratch_bytes = 0; int n_lanes = 0; };
    Stats stats() const;

private:
    struct Impl;
    Impl* p_;
    GpuForward* fw_;
    int n_lanes_;
    void spec_reset_();
};

}  // namespace q4