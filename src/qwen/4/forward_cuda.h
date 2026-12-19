// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda.h - forward GPU RESIDENTE (un token alla volta, come CpuForward): attivazioni, stati DeltaNet,
// KV cache e routing MoE restano sul device; l'unico sync per token e' la copia dei logits. I pesi non-esperti stanno
// in VRAM; gli esperti dei primi N layer in VRAM, gli altri in memoria host pinned+mappata letta via PCIe (zero-copy).
// Stessa interfaccia di CpuForward (senza MTP). Default contexto 2048 = CONSERVATIVE, NOT a kernel limit:
// the dense decode smem is FIXED (k_attn_part/k_attn_comb); the QSA cross-over is kSelMax=2052 (above it
// the attention is sparse, constant-cost, gated by Q4_QSA=1 + Q4_GRAPH=0). Real ceiling = VRAM, see the ctor preflight.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "model.h"
#include "expert_list.h"

namespace q4 {

class GpuForward {
public:
    // expert_vram_pct < 0: automatic (VRAM free minus a margin, after non-expert weights and states).
    // expert_list: path to a binary list (see expert_list.h) of the experts ACTUALLY used per layer
    // (produced by tools/q4_experts.cpp). If non-empty, only those experts are promoted in VRAM; the
    // rest stay in host pinned (zero-copy via PCIe). If empty, fallback: whole layers in VRAM by budget.
    // kv_host: if true, the KV cache (kcache/vcache) of the full-attention layers stays in host pinned
    // memory (zero-copy via PCIe) instead of VRAM. Frees VRAM for more experts; costs PCIe traffic per token.
    // kv_q8: if true, the KV cache of the full-attention layers is stored quantized Q8 per segment (head_dim):
    // one float scale + int8 per element (head_dim+4 bytes vs 4*head_dim). ~3.7x less VRAM, negligible error.
    // Se anche kv_host e' attivo, il KV quantizzato Q8 sta in host pinned RAM (zero-copy via PCIe) invece che in VRAM.
    // kv_q4 (Q4_KV_Q4): same but Q4 per segment (head_dim): one float scale + one nibble per element
    // (head_dim/2+4 bytes vs 4*head_dim, ~6.5x less VRAM). HA LA PRECEDENCE su kv_q8: si kv_q4 e' true la
    // cache e' Q4 anche si kv_q8 e' true. Error maior (step = amax/7) but still tiny on attention scores.
    // bulk_vram (--mmap): push the WHOLE model in VRAM with ONE bulk transfer. cudaHostRegister the
    // mmap'd GGUF data region, cudaMemcpyAsync the entire block into a single device buffer, then repoint
    // every quantized tensor to it. This is the fastest load path (no per-tensor H2D). token_embd and
    // per_layer_token_embd stay on host (dequantized on host); F32 norms stay on host. When true, the
    // expert budget/list/spill logic is bypassed: all experts are device-resident.
    GpuForward(const Model& m, int max_ctx = 2048, double expert_vram_pct = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool bulk_vram = false, bool kv_q4 = false);
    ~GpuForward();
    GpuForward(const GpuForward&) = delete;
    GpuForward& operator=(const GpuForward&) = delete;

    void reset();
    const float* step(int token, bool want_logits = true);   // want_logits=false: prefill, ritorna nullptr;  logits [n_vocab] sull'host, validi fino al prossimo step()
    int pos() const;
    // Batched prefill (port from Strata): process a chunk of prompt tokens at once.
    // Uses batched matvec (k_matvec_batch) for all projection layers, reducing kernel launch
    // overhead. Sequential parts (DeltaNet state, causal attention, PLE) remain per-token.
    // chunk_size: max tokens per internal chunk (0 = auto: 256). Returns logits of the LAST token.
    // If want_logits=false, skips the final LM head and d2h (pure prefill, no sync).
    const float* prefill(const int* tokens, int n, bool want_logits = true, int chunk_size = 0);
    // Snapshot dello stato ricorrente (DeltaNet, ple_ring, pos) a fine prefill del prompt; la KV cache e' posizionale e non si copia.
    // save_state(): false se non supportato (Q4_QSA=1). restore_state(n): ripristina lo snapshot solo se e' stato preso a pos()==n.
    bool save_state();
    bool restore_state(int n);
    // Checkpoint dello stato ricorrente su host (piu' checkpoint, anche a posizioni diverse). La KV cache e' posizionale e non
    // si copia: dopo state_put basta che le posizioni < pos contengano la KV degli stessi token.

struct StateBlob {
    std::vector<float> data;
    int pos = -1, mtp_pos = 0;
    long long prev1 = -1, prev2 = -1;
    std::vector<float> qsa_raw, qsa_pool;
    int qsa_max_ctx = 0, qsa_idx_dim = 0, qsa_kpool = 0;
};

    size_t state_bytes() const;               // dimensione di un blob in byte; 0 se non supportato (Q4_QSA=1)
    bool state_get(StateBlob& out);           // copia lo stato dal device (e' un sync)
    bool state_put(const StateBlob& in);      // lo riporta sul device e ripristina pos
    // MTP (draft head) sulla GPU: attivo solo con Q4_MTP_GPU=1 e se il modello ha il blocco nextn. Stessa semantica di
    // CpuForward: mtp_step(token, res) esegue il blocco di draft alla posizione mtp_pos(), accoda K/V alla cache di draft,
    // avanza mtp_pos() e ritorna i logits [n_vocab]; NON tocca stato/KV/pos del tronco.
    // res = residuo del tronco [hc*n_embd] dopo l'ultimo step(): nullptr oppure il puntatore di trunk_res() = usa la
    // copia gia' sul device (nessun upload); altro puntatore = lo carica sul device.
    bool mtp_available() const;
    const float* mtp_step(int token, const float* trunk_res_hc = nullptr);
    void mtp_warm(int token, const float* trunk_res_hc = nullptr);   // come mtp_step ma senza logits (solo K/V di draft)
    const float* trunk_res();     // residuo del tronco sull'host (copia dal device, ~32 KB)
    void mtp_reset();
    int mtp_pos() const;

    // ---- Speculative multi-token (ADDITIVO: i metodi esistenti non cambiano; richiede Q4_MTP_GPU=1) ----
    // Checkpoint per il speculative decode: stato ricorrente (StateBlob: pos, mtp_pos, prev1/2, QSA)
    // + residuo del tronco d_tres [HC] al momento del checkpoint. Serve per il rollback dopo una
    // verifica batchata che ha consumato piu' token di quanti ne siano stati accettati.
    struct SpecCkpt {
        StateBlob blob;
        std::vector<float> tres;
    };
    bool spec_available() const;
    // Draft a catena di n token col blocco MTP: la prima corsa consuma first_token con d_tres (residuo
    // del tronco), le successive incatenano il residuo del draft (d2d d_tres <- d_res). mtp_pos avanza di n.
    // Richiede mtp_pos == pos e d_tres valido (residuo del tronco dopo l'ultimo token consumato).
    int spec_draft_chain(int first_token, int n, int* out);
    // Prefill batchato SENZA logits + sync di d_tres (residuo dopo l'ultimo token). n deve stare in un chunk.
    void spec_prefill_chunk(const int* tokens, int n);
    // Prefill batchato + testa LM per TUTTE le posizioni: out [n * n_vocab] (logits dopo ogni token).
    // Sync anche di d_tres. n deve stare in un chunk (il decode spec usa n piccolo).
    const float* prefill_logits_all(const int* tokens, int n, std::vector<float>& out);
    // Warm della K/V di draft su un chunk gia' prefattato: per ogni token j, d_tres := pb_res[j]
    // (residuo del tronco dopo il token j) e mtp_run(token_j, senza logits). mtp_pos avanza di n.
    void spec_warm_chunk(const int* tokens, int n);
    // d_tres := pb_res[row] (residuo della riga `row` dell'ultimo chunk di prefill).
    void spec_set_tres_pb(int row);
    // Checkpoint con residuo (state_get + d2h di d_tres) / ripristino (state_put + h2d di d_tres).
    bool spec_ckpt_get(SpecCkpt& s);
    bool spec_ckpt_put(const SpecCkpt& s);

    // Chiamati DOPO lo step (i dati vengono dal device a fine token).
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    // Debug: se impostato, ogni layer fa un sync e copia la residua (lento).
    std::function<void(int il, const float* res_hc)> on_layer;

    struct Stats { int layers_resident = 0, layers_spilled = 0; int n_layer = 0, n_expert = 0; double expert_vram_gb = 0, expert_pinned_gb = 0, dense_vram_gb = 0, kv_host_gb = 0, kv_q8_gb = 0; bool kv_q8 = false; bool kv_q4 = false; };
    Stats stats() const;

    // Runtime expert promotion: given a new ExpertList (most-used experts) and usage priority
    // counts per layer/expert, move experts between VRAM and host pinned RAM. Frees old blocks,
    // allocates new ones, copies data from the original GGUF source, updates pointer tables.
    // Skips bulk_vram (--mmap) mode. Priority sorts experts by usage count (desc) for VRAM fill.
    void rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority);

    // Solo per test: matvec con i kernel di questo file su un tensore reale (upload temporaneo).
    static void test_matvec(const TensorInfo& w, int64_t row0, int64_t nrows, const float* x, float* y);

    // NUOVO
    // Solo per test/QSA: copia su host lo score dei pool dell'ULTIMO layer full eseguito (d_iscore e' condiviso, il
    // parametro il non seleziona il layer). n = ceil(pos()/kp), con pos() gia' incrementato dallo step.
    // Validi solo dopo uno step() con Q4_QSA=1 e graph_on=false, e prima di una mtp_step. out deve contenere >= n float.
    void qsa_get_score(int il, float* out, int* n) const;

private:
    struct Impl;
    Impl* p_;
    friend class GpuForwardSpec;   // accesso a Impl per i draft paralleli (forward_cuda_spec.h)
};

}  // namespace q4
