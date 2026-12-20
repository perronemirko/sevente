// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// forward_cuda_impl.h - struct GpuForward::Impl: data members + method prototypes.
// The heavy method bodies live in forward_cuda_orchestration.cu (out-of-line).
#pragma once
#include "forward_cuda.h"
#include "cuda_rt.h"
#include "expert_ring.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "forward_cuda_launch.h"
#include "forward_cuda_kernels.h"
namespace q4 {
class GpuForwardSpec;   // friend: accesso a Impl per i draft paralleli (forward_cuda_spec.h)
struct GpuForward::Impl {
    friend class GpuForwardSpec;
    const Model& m;
    const Hparams& h;
    int max_ctx, pos = 0;
    int E, HC, kc, key_dim, val_dim, conv_dim, qh, kvd;

    // memoria
    std::vector<void*> dev_allocs;       // da liberare con dfree
    // libera un blocco e lo toglie da dev_allocs (altrimenti il distruttore fa double free)
    void release(void* ptr) {
        if (!ptr) return;
        dev_allocs.erase(std::remove(dev_allocs.begin(), dev_allocs.end(), ptr), dev_allocs.end());
        dfree(ptr);
    }
    std::vector<void*> host_allocs;      // da liberare con hostfree
    size_t dense_bytes = 0, exp_dev_bytes = 0, exp_host_bytes = 0, kv_host_bytes = 0, kv_q8_bytes = 0, kv_q4_bytes = 0;
    int n_res = 0, n_spill = 0;
    bool kv_host = false;   // KV cache (kcache/vcache) in host pinned RAM (zero-copy) statt VRAM
    bool kv_q8 = false;     // KV cache quantizzato per segment (Q8 o Q4): 1 float scale + int/nibble per element
    bool kv_q4 = false;     // Q4_KV_Q4: format Q4 (1 float scale + nibble per element, seg = head_dim/2+4).
                            // Ha la precedence su Q4_KV_Q8: si kv_q4 e' activo la cache e Q4 (kv_q8 e' flag "quantizzata on").
    double expert_vram_pct = -1.0;  // % of total VRAM for experts (<0 = auto free-margin); stored for runtime rebalance
    int expert_fill = 1;            // Q4_EXPERT_FILL=0: promote ONLY the listed experts (default 1: fill the remaining budget with unlisted ones)
    int kv_seg = 0;         // byte di un segment: Q8 = head_dim + 4, Q4 = head_dim/2 + 4
    std::vector<uint8_t*> kq8, vq8;   // per layer full: [max_ctx * n_head_kv * kv_seg]
    // QSA indexer caches (only for full-attention layers):
    //   idx_raw[il]: [max_ctx * idx_dim] raw indexer key per token (no norm, no rope).
    //   idx_pool[il]: [ceil(max_ctx/kpool) * idx_dim] pooled key per block (mean -> norm -> rope at first member).
    std::vector<float*> idx_raw, idx_pool;
    int idx_dim = 0, idx_n_head = 0, idx_kpool = 0, idx_top_k = 0;
    int idx_pool_cap = 0;   // ceil(max_ctx / idx_kpool): grid fissa di k_idx_score (graph mode)
    size_t idx_bytes = 0;
    bool qsa_on = false;   // Q4_QSA=1: build the indexer caches and score (stage 1; selection/attention still dense)
    // bulk-upload --mmap: ONE cudaMemcpyAsync of the whole GGUF into a single device buffer, then
    // repoint quantized tensors to it. bulk_dev = device buffers mirroring each mmap (for dev_ptr test).
    // bulk_host_reg = host mmaps registered with cudaHostRegister (need cudaHostUnregister on cleanup).
    bool bulk_vram = false;
    // Q4_DENSE_ON_RAM=1: lae lae pesi densi (non-esperti) del tronco in host pinned RAM (zero-copy
    // via PCIe, UVA alias) statt VRAM. Default 0 = VRAM (behavior atual).
    bool dense_on_ram = false;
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

    struct LayerDev {
        float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
        Dev hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
        // deltanet
        Dev qkv_gate, beta_alpha, ssm_out;
        float *conv1d = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
        // attention
        Dev attn_q, attn_k, attn_v, attn_o;
        float *qn = nullptr, *kn = nullptr;
        // QSA indexer (only for full-attention layers)
        Dev idx_q, idx_k;
        float *iqn = nullptr, *ikn = nullptr;
        // ple
        Dev ple_key, ple_value;
        float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr;
        // moe
        Dev gate_inp, gate_shexp, up_shexp, down_shexp, gate_inp_shexp;
        const uint8_t** gtab = nullptr;
        const uint8_t** utab = nullptr;
        const uint8_t** dtab = nullptr;
        int tg = 0, tu = 0, td = 0;
        int64_t rbg = 0, rbu = 0, rbd = 0;
        // expert placement tracking (for runtime rebalance)
        const uint8_t* exp_src[3];       // original GGUF tensor data (source for re-copy)
        int64_t exp_per[3];              // bytes per expert per tensor
        uint8_t* exp_dev[3];             // current device block (nullptr if none)
        uint8_t* exp_host[3];            // current host pinned block (nullptr if none)
        std::vector<uint8_t> exp_slot[3]; // 1=device, 0=host per expert
        // staging DMA del prefill: tabelle alternative in cui gli expert in host puntano al buffer di staging in VRAM
        // (i residenti restano uguali). Il prefill le usa al posto de gtab/utab/dtab; il decode to' only with
        // Q4_DECODE_STAGE=1 and to' SELECTIVE (only the K experti the router selected, see stg_sel_).
        // exp_hi[k][e] = index of expert e inside the packed host block exp_host[k] (-1 = e' in VRAM):
        // serve the destination/source address of a single expert, needed by the selective decode staging.
        std::vector<int> exp_hi[3];
        const uint8_t** gtab_s = nullptr;
        const uint8_t** utab_s = nullptr;
        const uint8_t** dtab_s = nullptr;
        size_t stg_off[3] = {0, 0, 0};   // offset di ogni tensore dentro il buffer di staging
        size_t stg_nb[3] = {0, 0, 0};    // byte host da copiare per tensore
        bool stg_ok = false;             // layer con expert in host che entrano nel buffer
        // Bytes da copiare per token via staging selettivo (T*K expert x (gate+up+down)):
        // compareggiato col bulk (stg_nb[0]+stg_nb[1]+stg_nb[2]) para decidire path per layer.
        int64_t stg_sel_est_bytes = 0;   // K * (per[0]+per[1]+per[2]) (upper bound del selettivo)
        // MTP (solo blocco n_layer)
        Dev eh_proj, hh_down, hh_up;
        float *enorm = nullptr, *hnorm = nullptr, *hh_norm = nullptr;
    };
    std::vector<LayerDev> ld;
    Dev out_down, out_up, out_w;
    float* out_hc_norm = nullptr;

    // stati
    std::vector<float*> st_conv, st_ssm, kcache, vcache;
    float* ple_ring = nullptr;
    float* ple_cw = nullptr;
    int ple_L = 0;
    long long prev1 = -1, prev2 = -1;

    // opzioni (variabili d'ambiente, lette nel costruttore): Q4_FUSE=1 matvec fuse; Q4_GRAPH=1 CUDA graph per bucket di pos.
    // Con Q4_GRAPH nell'emulatore non c'e' cattura: si esegue lo stesso codice (pos da memoria, shared a bucket) in modo diretto.
    bool fuse = false, graph_on = false;
    bool dec_stage = false;   // Q4_DECODE_STAGE=1: staging DMA dei SELECTED expert host nel decode (default off)
    int* d_pos = nullptr;     // posizione corrente sul device (usata solo con graph_on)
    int scap = 0;             // capacita' (in float) della parte "score" della shared di k_attn_decode
    static constexpr int kBucket = 256;
#ifndef Q4_CUDA_EMU
    cudaStream_t gstream = nullptr;
    std::vector<cudaGraphExec_t> gexec;   // un graph per bucket di lunghezza (pos / kBucket)
#endif

    // scratch device
    float *d_emb, *d_res, *d_xn, *d_li, *d_lo, *d_inj, *d_gate, *d_cur, *d_blk, *d_qkvz, *d_ba, *d_beta, *d_g, *d_conv,
        *d_o, *d_fin, *d_qf, *d_q, *d_gattn, *d_kraw, *d_vraw, *d_att, *d_rl, *d_hgu, *d_oexp, *d_gs, *d_us, *d_osh,
        *d_sg, *d_ple_emb, *d_key, *d_value, *d_gated, *d_norm, *d_convp, *d_logits, *d_wts;
    int* d_ids;
    float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr;   // parziali dello split-K dell'attention
    int attn_ns = 0;
    // QSA indexer scratch: raw key (idx_dim), query (n_idx_h*idx_dim), score (n_pool_cap).
    float *d_iqraw = nullptr, *d_iq = nullptr, *d_iscore = nullptr;
    // QSA stage 4/5: selection list (top-k pools -> cells) + sparse attention over them.
    int *d_sel_pool = nullptr, *d_sel_cells = nullptr;
    int *d_sel_n = nullptr;   // [2]: n_top (from k_idx_topk), n_cells (from k_sel_expand)
    int attn_ns_sparse = 0;   // ns for the sparse path (n_sel ceiling, not max_ctx)
    // QSA sparse prefill PER-TOKEN (plans/qsa-prefill-per-token-plan.md): query indexer batched
    // [CS][nh_i*D], score sub-batchata [B][n_pool_cap] (B = budget VRAM / (n_pool_cap*4)),
    // selection per-token [CS][kSelMax] + [CS]. Allocati lazy nel prefill (serve CS).
    float *pb_iqraw = nullptr, *pb_iq = nullptr, *pb_iscore = nullptr;
    int *pb_sel_pool = nullptr, *pb_sel_cells = nullptr, *pb_sel_n = nullptr;
    int qsa_b = 0;   // sub-batch B del path sparse prefill (0 = non allocato)
    std::vector<float> h_emb, h_ple_emb, h_logits, h_wts;
    std::vector<int32_t> h_ids;

    // batched prefill scratch (port from Strata): [chunk_max * size] buffers, allocated lazily
    bool pb_alloc = false;
    int pb_cs = 0;  // chunk size allocated
    float *pb_emb = nullptr, *pb_res = nullptr, *pb_xn = nullptr, *pb_cur = nullptr, *pb_blk = nullptr;
    float *pb_li = nullptr, *pb_lo = nullptr, *pb_inj = nullptr, *pb_gate = nullptr;
    float *pb_qkvz = nullptr, *pb_ba = nullptr, *pb_beta = nullptr, *pb_g = nullptr;
    float *pb_conv = nullptr, *pb_o = nullptr, *pb_fin = nullptr;
    float *pb_qf = nullptr, *pb_q = nullptr, *pb_gattn = nullptr, *pb_kraw = nullptr, *pb_vraw = nullptr, *pb_att = nullptr;
    float *pb_rl = nullptr, *pb_hgu = nullptr, *pb_oexp = nullptr, *pb_gs = nullptr, *pb_us = nullptr, *pb_osh = nullptr, *pb_sg = nullptr;
    // QSA sparse prefill: partial softmax state per token per head (split-K)
    float *pb_pm = nullptr, *pb_pl = nullptr, *pb_pacc = nullptr;
    float *pb_wts = nullptr;
    int *pb_ids = nullptr;
    int *pb_moe = nullptr;   // scratch del MoE raggruppato (eoff, list, tiles, ntiles)
    float *pb_ple = nullptr;
    // embeddings del WHOLE prompt in VRAM: lae uploadada once (bulk H2D) before the chunk loop,
    // then the chunk loop reads from here. Avoids one H2D sync per chunk.
    float *pb_prompt_emb = nullptr;
    int pb_prompt_n = 0;  // riga de' pb_prompt_emb ([pb_prompt_n * E])

    // Expert streaming ring (port da Strata): expert non resident in VRAM, DMA pinned RAM -> device.
    // Env: Q4_PF_STREAM_MIN (floor, default 1024), Q4_PF_RING (slots, 0=auto), Q4_PF_RING_BUDGET (MB, default 512).
    ExpertRing exp_ring;
    bool exp_ring_on = false;       // ring aktif (Q4_PF_RING > 0 o auto)
    bool ring_init_done = false;    // init attempted (prevent retry on every prefill)
    int64_t stream_floor = 1024;    // chunk sotto questo threshold: streaming aktif
    int ring_budget_mb = 512;       // budget VRAM per ring in MB

    // Staging DMA degli expert host nel prefill (Q4_STAGE=0 lo spegne; Q4_STAGE_MAX_MB = tetto per buffer, default 640).
    // I pesi in host pinned vengono copiati a blocchi con cudaMemcpyAsync su uno stream separato in 2 buffer VRAM
    // (layer pari/dispari) e il prefetch del layer successivo si sovrappone al calcolo del corrente.
    bool stg_on = false;
    size_t stg_cap = 0;                       // byte di ciascun buffer
    uint8_t* stg_buf[2] = {nullptr, nullptr};
#ifndef Q4_CUDA_EMU
    cudaStream_t stg_stream = nullptr;
    cudaEvent_t stg_done[2] = {nullptr, nullptr};    // copia del layer finita (attesa dallo stream di calcolo)
    cudaEvent_t stg_freed[2] = {nullptr, nullptr};   // MoE del layer finito (attesa dallo stream di copia)
#endif
    void stg_init_(size_t cap);     // alloca i 2 buffer, lo stream e gli eventi, poi stg_build_()
    void stg_build_();              // ricalcola offset e tabelle alternative dall'attuale piazzamento degli expert
    void stg_issue_(int il);        // accoda la copia host->VRAM del layer il (no-op se non in staging)
    void stg_wait_(int il);         // lo stream di calcolo aspetta la copia del layer il
    void stg_release_(int il);      // segna il buffer del layer il come riutilizzabile
    void stg_sync_();               // aspetta che tutto sia fermo (prima di un rebalance)
    // Chunk TON (T < Q4_PF_STREAM_MIN, es. verifica spec con N piccolo): il prefetch per-layer non
    // copre la DMA. stg_issue_/stg_wait_ sono no-op: il prefill fa staging SELECTIVO per layer dopo
    // il router (solo gli expert selezionati dal router, come il percorso decode). La copia bulk
    // dell'intero host block (15.3 GB) costava ~830ms per chunk: la verifica spec (T=2-3) crollava
    // a 2 tok/s. Con il selettivo il traffico scende a T*K expert unici (~26-45 MB/layer).
    bool ton_pending = false;
    int ton_pending_layer = -1;
    int ton_T = 0;                  // T del chunk corrente (0 = non ancora settato)
    void stg_ton_begin_(int T);     // chiamato a inizio chunk dal prefill: marca il chunk TON se T < floor

    // MTP (Q4_MTP_GPU=1): il blocco di draft e' il layer di indice n_layer (ld/kcache/vcache/kq8/vq8/d_ids hanno n_layer+1 voci).
    // Usa gli stessi scratch del tronco (d_res ecc.): il residuo del tronco va copiato in d_tres a fine step().
    bool mtp_on = false;
    int mtp_il = -1, mtp_pos = 0;
    float *d_tres = nullptr, *d_men = nullptr, *d_mhn = nullptr, *d_meh = nullptr, *d_mlogits = nullptr;
    std::vector<float> h_tres, h_mlogits;
    // Esegue il blocco di draft. Preserva pos/graph_on/scap del tronco.
    const float* mtp_run(int token, bool want_logits = true);

    Impl(const Model& mm, int ctx, bool kvh, bool kq8, bool kq4, bool bulk) : m(mm), h(mm.hp), max_ctx(ctx), kv_host(kvh),
        kv_q8(kq8 || kq4), kv_q4(kq4), bulk_vram(bulk) {}

    // ---------------------------------------------------------------- upload
    float* dalloc_f(size_t n);
    // host pinned + mappata (zero-copy via PCIe): la GPU legge/lae lae memoria RAM con lo
    // same puntatore (UVA). Returne la device pointer; la host pointer e' tracked in host_allocs.
    float* hostalloc_f(size_t n);
    Dev up(const TensorInfo* t);
    float* upvec(const TensorInfo* t);

    // ---------------------------------------------------------------- lancio
    void mv(const Dev& w, const float* x, float* y, int64_t rows, int64_t row0 = 0);

    // Un gruppo di matvec indipendenti sullo stesso x. Fuse (<=4 segmenti, stesso K) o, altrimenti, lanci separati.
    struct Seg { const Dev* w; float* y; int64_t rows; };
    void mv_group(const Seg* sg, int n, const float* x);

    void hc_mix(const float* wn, const Dev* wdi, const Dev* wdown, const Dev& wup, float* cur, float* inj);
    void hc_combine();

    void deltanet(int il);

    // QSA indexer (stage 1: raw key + pooled key + score). Direct exec only (graph_on=false): the pool
    // build and the cache offset depend on the host pos. The selection/attention stay dense (unchanged).
    void qsa_indexer(int il);

    void full_attn(int il);

    void moe(int il);

    void ple_block(int il);

    // Tutti i lanci di un token (dal broadcast dell'embedding ai logits). Solo kernel: nessuna copia/sync, quindi
    // catturabile in un graph. Embedding, ple_gather e upload di d_pos stanno in step(), prima di questo.
    // on_layer != nullptr (debug) fa sync + copia per layer: mai insieme alla cattura.
    void body(const std::function<void(int, const float*)>* on_layer, bool head = true);

#ifndef Q4_CUDA_EMU
    // Esegue il token con un CUDA graph del bucket di pos (catturato alla prima volta che il bucket serve).
    void run_graph(bool head) {
        if (!gstream) ck(cudaStreamCreate(&gstream), "cudaStreamCreate");   // bloccante: ordinato con gli h2d/d2h di default
        const size_t bi = head ? 1 : 0;   // 0 = senza testa LM (prefill), 1 = con
        if (gexec.size() <= bi) gexec.resize(bi + 1, nullptr);
        if (!gexec[bi]) {
            q4::cur_stream() = gstream;
            ck(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
            try {
                body(nullptr, head);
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
                // No headroom for the graph exec (concurrent daemons / tight VRAM). Degrade
                // gracefully: drop the graph and run the same body directly on the default stream.
                cudaGetLastError();
                fprintf(stderr, "[gpu] Q4_GRAPH: instantiate failed (OOM); fallback direct exec\n");
                graph_on = false;
                q4::cur_stream() = nullptr;
                body(nullptr, head);
                return;
            }
        }
        ck(cudaGraphLaunch(gexec[bi], gstream), "GraphLaunch");
    }
#endif

    // Snapshot dello stato ricorrente e delle cache QSA.
    std::vector<float*> sn_conv, sn_ssm;
    std::vector<std::vector<float>> sn_idx_raw, sn_idx_pool;
    float* sn_ple = nullptr;
    bool sn_allocated = false;
    int sn_pos = -1, sn_mtp_pos = 0;
    long long sn_prev1 = -1, sn_prev2 = -1;

    size_t conv_elems() const;

    size_t ssm_elems() const;

    size_t state_base_floats() const;

    size_t qsa_raw_live_floats() const;

    size_t qsa_pool_live_floats() const;

    size_t state_floats() const;

    bool allocate_snapshot_();

    bool save_state_();

    bool restore_state_(int n);

    bool state_get_(StateBlob& o);

    bool state_put_(const StateBlob& in);
    void reset_states_();
    ~Impl() {
#ifndef Q4_CUDA_EMU
        for (cudaGraphExec_t e : gexec) if (e) cudaGraphExecDestroy(e);
        if (gstream) cudaStreamDestroy(gstream);
        for (int b = 0; b < 2; ++b) {
            if (stg_done[b]) cudaEventDestroy(stg_done[b]);
            if (stg_freed[b]) cudaEventDestroy(stg_freed[b]);
        }
        if (stg_stream) cudaStreamDestroy(stg_stream);
#endif
        for (void* p : dev_allocs) dfree(p);
        for (void* p : host_allocs) hostfree(p);
        // bulk-upload --mmap: unpin the registered host mmaps (the GGUFFile munmaps them later).
        // Real CUDA only: the emulator has no pinned-memory runtime (bulk_host_reg stays empty).
#ifndef Q4_CUDA_EMU
        for (auto& r : bulk_host_reg) cudaHostUnregister(r.first);
#endif
    }

    // n-gram hashing e lookup della tabella PLE: sull'host (la tabella da 11.5 GB resta nel mmap)
    void ple_gather(int token);
    // versione pura (niente stato, niente upload): scrive ple_n_heads*ple_head_dim float in out. Usabile da un thread.
    void ple_gather_to(int token, long long pv1, long long pv2, float* out);
};
}  // namespace q4
