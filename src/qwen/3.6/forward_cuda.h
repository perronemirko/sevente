// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.h - forward GPU RESIDENTE per qwen35moe (Qwen3.6-35B-A3B): single-stream pre-norm GDN
// hybrid. Activations, DeltaNet state, KV cache and MoE routing stay on the device; the only sync per
// token is the logits copy. All weights are uploaded to VRAM (the model fits a 24 GB RTX 4090).
// Reuses the arch-agnostic kernels in namespace gk (src/qwen/4/CUDA/forward_cuda_kernels.cu).
// Same public interface as GpuForward (engine.h dispatches by arch). Contexto <= 2048 (attention densa).
// NO hyper-connections, NO PLE. QSA indexer (stage 1-5) port da qwen4: attivo solo con Q4_QSA=1 e se
// il GGUF ha i tensori attention.indexer.* (idx_q_proj/idx_k_proj/idx_q_norm/idx_k_norm per layer full).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "model.h"
// The checkpoint blob type is the shared one: engine.h uses `using StateBlob = GpuForward::StateBlob`
// for BOTH archs, so Q36GpuForward must accept exactly that type (not a look-alike copy).
#include "qwen/4/forward_cuda.h"

namespace q4 {

class Q36GpuForward {
public:
    // max_ctx: maximum context (default 2048).
    // expert_vram_pct: % of TOTAL device VRAM reserved for experts (<0 = auto: free VRAM minus a margin,
    // Q4_VRAM_MARGIN_MB, default 256). Experts that do not fit the budget stay in host pinned+mapped RAM
    // (zero-copy via PCIe/UVA): the MoE kernels read the pointer tables, so no kernel change is needed.
    // expert_list: path to a binary list (see expert_list.h) of the experts ACTUALLY used per layer; only
    // those are promoted to VRAM, the rest stay in host pinned. Empty = greedy fill by budget.
    // kv_host: KV cache of the full-attention layers in host pinned RAM (zero-copy via PCIe) instead of VRAM.
    // kv_q8: KV cache quantized Q8 per segment (head_dim+4 bytes vs 4*head_dim): ~3.7x less VRAM/RAM.
    // kv_q4 (Q4_KV_Q4): KV cache quantized Q4 per segment (head_dim/2+4 bytes vs 4*head_dim): ~6.5x less
    // VRAM/RAM. HA LA PRECEDENCE su kv_q8: si kv_q4 e' true la cache e' Q4 anche si kv_q8 e' true.
    // bulk_vram (--mmap, port da qwen4): push the WHOLE model in VRAM with ONE bulk transfer. cudaHostRegister
    // the mmap'd GGUF data region, cudaMemcpyAsync the entire block into a single device buffer, then repoint
    // every quantized tensor to it. Expert budget/list/spill logic is bypassed: all experts are device-resident
    // and rebalance_experts() becomes a no-op. Requires a GGUFFile-backed model (m.src_ != nullptr).
    Q36GpuForward(const Model& m, int max_ctx = 2048, double expert_vram_pct = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool bulk_vram = false, bool kv_q4 = false);
    ~Q36GpuForward();
    Q36GpuForward(const Q36GpuForward&) = delete;
    Q36GpuForward& operator=(const Q36GpuForward&) = delete;

    void reset();
    const float* step(int token, bool want_logits = true);   // want_logits=false: prefill, ritorna nullptr
    int pos() const;
    const float* prefill(const int* tokens, int n, bool want_logits = true, int chunk_size = 0);

    // Snapshot del estado recurrente (DeltaNet conv + ssm) e del pos, for reusing the prompt prefix.
    // The KV cache is positional and NOT copied: after state_put() it is enough that positions < pos
    // contain the K/V of the same tokens (same contract as GpuForward). state_bytes() = 0 => unsupported.
    bool save_state();
    bool restore_state(int n);
    size_t state_bytes() const;
    bool state_get(GpuForward::StateBlob& out);
    bool state_put(const GpuForward::StateBlob& in);

    // MTP (draft head) sul device: mtp_step(token, res) esegue el block di draft alla position mtp_pos(),
    // accoda K/V alla cache di draft, avanza mtp_pos() e ritorna i logits [n_vocab]; NON tocca el tronco.
    bool mtp_available() const;
    const float* mtp_step(int token, const float* trunk_res = nullptr);
    void mtp_warm(int token, const float* trunk_res = nullptr);
    const float* trunk_res();
    void mtp_reset();
    int mtp_pos() const;

    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res)> on_layer;

    // Solo per test/QSA (port da qwen4): copia su host lo score dei pool dell'ULTIMO layer full eseguito
    // (d_iscore e' scratch condiviso, il parametro il non seleziona il layer). n = ceil(pos()/kp), con
    // pos() gia' incrementato dallo step. Validi solo dopo uno step() con Q4_QSA=1 e graph_on=false.
    // out deve contenere >= n float.
    void qsa_get_score(int il, float* out, int* n) const;

    // Runtime expert promotion (port da qwen4 GpuForward::rebalance_experts): sposta gli esperti tra
    // VRAM e host pinned RAM secondo una nuova lista di calibrazione + priorita' d'uso per layer
    // (contatori route). Il budget usa la STESSA formula del ctor (expert_vram_pct / Q4_EXPERT_VRAM_GB /
    // Q4_VRAM_MARGIN_MB / graph margin), quindi il primo rebalance non muove esperti che il ctor non
    // avrebbe promosso. Chiamato dal daemon ogni Q4_PROMOTE_EVERY token (tools/q4_serve.cpp).
    void rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority);

    // Snapshot of the GPU memory layout (expert/KV/dense VRAM split), same shape as GpuForward::Stats.
    struct Stats { int layers_resident = 0, layers_spilled = 0; int n_layer = 0, n_expert = 0; double expert_vram_gb = 0, expert_pinned_gb = 0, dense_vram_gb = 0, kv_host_gb = 0, kv_q8_gb = 0; bool kv_q8 = false; bool kv_q4 = false; };
    Stats stats() const;

private:
    struct Impl;
    Impl* p_;
};

}  // namespace q4
