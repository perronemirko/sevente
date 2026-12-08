// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// engine.h - adattatore: stessa interfaccia per CpuForward (con matvec GPU opzionale) e GpuForward (forward residente,
// -DQ4_GPU_FULL). Usato da run_cpu e q4_serve; i percorsi CPU restano invariati.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>

#include "forward_cpu.h"
#include "expert_list.h"
#ifdef Q4_GPU_FULL
#include "forward_cuda.h"
#endif

namespace q4 {

// Checkpoint dello stato ricorrente (vedi GpuForward::StateBlob). Senza build CUDA e' un tipo vuoto: state_* ritornano false.
#ifdef Q4_GPU_FULL
using StateBlob = GpuForward::StateBlob;
#else
struct StateBlob { std::vector<float> data; int pos = -1, mtp_pos = 0; long long prev1 = -1, prev2 = -1; };
#endif

class Engine {
public:
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res_hc)> on_layer;

    Engine(const Model& m, int ctx, bool gpu_full, double expert_vram_gb = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool bulk_vram = false) {
        if (gpu_full) {
#ifdef Q4_GPU_FULL
            gpu_.reset(new GpuForward(m, ctx, expert_vram_gb, expert_list, kv_host, kv_q8, bulk_vram));
#else
            (void)expert_vram_gb; (void)expert_list; (void)kv_host; (void)kv_q8; (void)bulk_vram;
            throw std::runtime_error("--gpu-full/--mmap richiede la build CUDA: cmake -DQ4_CUDA=ON (target *_cuda)");
#endif
        } else {
            cpu_.reset(new CpuForward(m, ctx, kv_q8));
        }
    }

    bool is_gpu_full() const { return !cpu_; }
    void reset() { if (cpu_) cpu_->reset(); else gpu_reset(); }
    int pos() const { return cpu_ ? cpu_->pos() : gpu_pos(); }
    // Snapshot dello stato ricorrente per il riuso del prefisso del prompt (solo GPU; sul CPU ritorna false).
    bool save_state() { return cpu_ ? false : gpu_save_state(); }
    bool restore_state(int n) { return cpu_ ? false : gpu_restore_state(n); }
    size_t state_bytes() { return cpu_ ? 0 : gpu_state_bytes(); }
    bool state_get(StateBlob& b) { return cpu_ ? false : gpu_state_get(b); }
    bool state_put(const StateBlob& b) { return cpu_ ? false : gpu_state_put(b); }
    const float* step(int token, bool want_logits = true) {
        if (cpu_) {
            cpu_->on_route = on_route;
            cpu_->on_layer = on_layer;
            return cpu_->step(token);   // CPU: i logits si calcolano sempre
        }
        return gpu_step(token, want_logits);
    }
    // Batched prefill (port from Strata): GPU path uses k_matvec_batch; CPU falls back to per-token loop.
    const float* prefill(const int* tokens, int n, bool want_logits = true, int chunk_size = 0) {
        if (cpu_) {
            cpu_->on_route = on_route;
            cpu_->on_layer = on_layer;
            const float* r = nullptr;
            for (int i = 0; i < n; ++i)
                r = cpu_->step(tokens[i]);
            return r;
        }
        return gpu_prefill(tokens, n, want_logits, chunk_size);
    }
    // MTP: CPU sempre (se il modello ha il blocco); GPU solo con Q4_MTP_GPU=1 (vedi forward_cuda.h)
    bool mtp_available() const { return cpu_ ? cpu_->mtp_available() : gpu_mtp_available(); }
    const float* mtp_step(int token, const float* res) { return cpu_ ? cpu_->mtp_step(token, res) : gpu_mtp_step(token, res); }
    // Percorsi senza copie inutili: su GPU il residuo del tronco e' gia' sul device (nessun d2h/h2d).
    const float* mtp_draft(int token) { return cpu_ ? cpu_->mtp_step(token, cpu_->trunk_res()) : gpu_mtp_step(token, nullptr); }
    void mtp_warm(int token) { if (cpu_) cpu_->mtp_step(token, cpu_->trunk_res()); else gpu_mtp_warm(token); }
    const float* trunk_res() { return cpu_ ? cpu_->trunk_res() : gpu_trunk_res(); }
    void mtp_reset() { if (cpu_) cpu_->mtp_reset(); else gpu_mtp_reset(); }
    int mtp_pos() const { return cpu_ ? cpu_->mtp_pos() : gpu_mtp_pos(); }

    // Runtime expert promotion (GPU only; no-op on CPU path).
    void rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority) {
#ifdef Q4_GPU_FULL
        if (gpu_) gpu_->rebalance_experts(elist, priority);
#else
        (void)elist; (void)priority;
#endif
    }

    void print_gpu_stats(FILE* f) const {
#ifdef Q4_GPU_FULL
        if (gpu_) {
            const GpuForward::Stats s = gpu_->stats();
            fprintf(f, "[gpu-full] pesi densi %.2f GB in VRAM | experts: %d layer in VRAM (%.2f GB), %d layer in host pinned (%.2f GB, via PCIe) | KV in host RAM: %.2f GB (via PCIe)\n",
                    s.dense_vram_gb, s.layers_resident, s.expert_vram_gb, s.layers_spilled, s.expert_pinned_gb, s.kv_host_gb);
            if (s.kv_q8)
                fprintf(f, "[gpu-full] KV quantizzato Q8 per segment in %s: %.2f GB (head_dim+4 byte/seg)\n",
                        s.kv_host_gb > 0 ? "host RAM pinned (via PCIe)" : "VRAM", s.kv_q8_gb);
        }
#else
        (void)f;
#endif
    }

private:
#ifdef Q4_GPU_FULL
    void gpu_reset() { gpu_->reset(); }
    int gpu_pos() const { return gpu_->pos(); }
    bool gpu_save_state() { return gpu_->save_state(); }
    bool gpu_restore_state(int n) { return gpu_->restore_state(n); }
    size_t gpu_state_bytes() { return gpu_->state_bytes(); }
    bool gpu_state_get(StateBlob& b) { return gpu_->state_get(b); }
    bool gpu_state_put(const StateBlob& b) { return gpu_->state_put(b); }
    const float* gpu_step(int t, bool want_logits) {
        gpu_->on_route = on_route;
        gpu_->on_layer = on_layer;
        return gpu_->step(t, want_logits);
    }
    const float* gpu_prefill(const int* tokens, int n, bool wl, int cs) {
        gpu_->on_route = on_route;
        gpu_->on_layer = on_layer;
        return gpu_->prefill(tokens, n, wl, cs);
    }
    bool gpu_mtp_available() const { return gpu_->mtp_available(); }
    const float* gpu_mtp_step(int t, const float* r) { return gpu_->mtp_step(t, r); }
    const float* gpu_trunk_res() { return gpu_->trunk_res(); }
    void gpu_mtp_warm(int t) { gpu_->mtp_warm(t, nullptr); }
    void gpu_mtp_reset() { gpu_->mtp_reset(); }
    int gpu_mtp_pos() const { return gpu_->mtp_pos(); }
    std::unique_ptr<GpuForward> gpu_;
#else
    void gpu_reset() {}
    int gpu_pos() const { return 0; }
    bool gpu_save_state() { return false; }
    bool gpu_restore_state(int) { return false; }
    size_t gpu_state_bytes() { return 0; }
    bool gpu_state_get(StateBlob&) { return false; }
    bool gpu_state_put(const StateBlob&) { return false; }
    const float* gpu_step(int, bool) { return nullptr; }
    const float* gpu_prefill(const int*, int, bool, int) { return nullptr; }
    bool gpu_mtp_available() const { return false; }
    const float* gpu_mtp_step(int, const float*) { return nullptr; }
    const float* gpu_trunk_res() { return nullptr; }
    void gpu_mtp_warm(int) {}
    void gpu_mtp_reset() {}
    int gpu_mtp_pos() const { return 0; }
#endif
    std::unique_ptr<CpuForward> cpu_;
};

}  // namespace q4
