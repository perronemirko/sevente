// AATEL ANTI-AI TRAINING Ethical License (aatel) v2.1
// Copyright (c) 2026 Mirko Perrone
// Full text + terms: see LICENSE (aatel.org mirko perrone)
// NO AI/ML TRAINING (sec.2) - NO MILITARY USE (sec.3) - see LICENSE.
//
// engine.h - adattatore: same interface for CpuForward (with optional GPU matvec) and GpuForward (resident forward,
// -DQ4_GPU_FULL). Also dispatches by model architecture: qwen4exp -> CpuForward/GpuForward; qwen35moe (Qwen3.6)
// -> Q36Forward (CPU) / Q36GpuForward (GPU-resident). Used by run_cpu and q4_serve; the CPU paths stay unchanged.
#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>

#include "qwen/4/forward_cpu.h"
#include "qwen/3.6/forward_cpu.h"
#include "expert_list.h"
#ifdef Q4_GPU_FULL
#include "qwen/4/forward_cuda.h"
#include "qwen/3.6/forward_cuda.h"
#endif

namespace q4 {

// Checkpoint dello estado recurrente (see GpuForward::StateBlob). Without a CUDA build it is an empty type: state_* return false.
#ifdef Q4_GPU_FULL
using StateBlob = GpuForward::StateBlob;
#else
struct StateBlob { std::vector<float> data; int pos = -1, mtp_pos = 0; long long prev1 = -1, prev2 = -1; };
#endif

class Engine {
public:
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res_hc)> on_layer;

    // kv_q4 (Q4_KV_Q4): KV cache Q4 per segment; HA LA PRECEDENCE su kv_q8 (Q4_KV_Q8).
    Engine(const Model& m, int ctx, bool gpu_full, double expert_vram_pct = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool kv_q8 = false, bool bulk_vram = false, bool kv_q4 = false) {
        if (m.hp.arch == Arch::QWEN35MOE) {
            if (gpu_full) {
#ifdef Q4_GPU_FULL
                q36gpu_.reset(new Q36GpuForward(m, ctx, expert_vram_pct, expert_list, kv_host, kv_q8, bulk_vram, kv_q4));
#else
                (void)expert_vram_pct; (void)expert_list; (void)kv_host; (void)kv_q8; (void)bulk_vram; (void)kv_q4;
                throw std::runtime_error("--gpu-full for Qwen3.6 requires the CUDA build: cmake -DQ4_CUDA=ON (target *_cuda)");
#endif
            } else {
                (void)expert_vram_pct; (void)expert_list; (void)kv_host; (void)bulk_vram;
                q36_.reset(new Q36Forward(m, ctx, kv_q8, kv_q4));
            }
            return;
        }
        if (gpu_full) {
#ifdef Q4_GPU_FULL
            gpu_.reset(new GpuForward(m, ctx, expert_vram_pct, expert_list, kv_host, kv_q8, bulk_vram, kv_q4));
#else
            (void)expert_vram_pct; (void)expert_list; (void)kv_host; (void)kv_q8; (void)bulk_vram; (void)kv_q4;
            throw std::runtime_error("--gpu-full/--mmap requires the CUDA build: cmake -DQ4_CUDA=ON (target *_cuda)");
#endif
        } else {
            cpu_.reset(new CpuForward(m, ctx, kv_q8, kv_q4));
        }
    }

    bool is_gpu_full() const { return !cpu_ && !q36_; }
    void reset() { if (cpu_) cpu_->reset(); else if (q36_) q36_->reset(); else if (q36gpu_active()) q36gpu_reset(); else gpu_reset(); }
    int pos() const { return cpu_ ? cpu_->pos() : (q36_ ? q36_->pos() : (q36gpu_active() ? q36gpu_pos() : gpu_pos())); }
    // Snapshot of the recurrent state for reusing the prompt prefix (only GPU; on CPU returns false).
    bool save_state() { return (cpu_ || q36_) ? false : (q36gpu_active() ? q36gpu_save_state() : gpu_save_state()); }
    bool restore_state(int n) { return (cpu_ || q36_) ? false : (q36gpu_active() ? q36gpu_restore_state(n) : gpu_restore_state(n)); }
    size_t state_bytes() { return (cpu_ || q36_) ? 0 : (q36gpu_active() ? q36gpu_state_bytes() : gpu_state_bytes()); }
    bool state_get(StateBlob& b) { return (cpu_ || q36_) ? false : (q36gpu_active() ? q36gpu_state_get(b) : gpu_state_get(b)); }
    bool state_put(const StateBlob& b) { return (cpu_ || q36_) ? false : (q36gpu_active() ? q36gpu_state_put(b) : gpu_state_put(b)); }
    const float* step(int token, bool want_logits = true) {
        if (cpu_) {
            cpu_->on_route = on_route;
            cpu_->on_layer = on_layer;
            return cpu_->step(token);   // CPU: the logits are always computed
        }
        if (q36_) {
            q36_->on_route = on_route;
            q36_->on_layer = on_layer;
            return q36_->step(token);
        }
        if (q36gpu_active()) {
            return q36gpu_step(token, want_logits);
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
        if (q36_) {
            q36_->on_route = on_route;
            q36_->on_layer = on_layer;
            const float* r = nullptr;
            for (int i = 0; i < n; ++i)
                r = q36_->step(tokens[i]);
            return r;
        }
        if (q36gpu_active()) {
            return q36gpu_prefill(tokens, n, want_logits, chunk_size);
        }
        return gpu_prefill(tokens, n, want_logits, chunk_size);
    }
    // MTP: CPU always (if the model has the block); GPU only with Q4_MTP_GPU=1 (see forward_cuda.h)
    bool mtp_available() const { return cpu_ ? cpu_->mtp_available() : (q36_ ? q36_->mtp_available() : (q36gpu_active() ? q36gpu_mtp_available() : gpu_mtp_available())); }
    const float* mtp_step(int token, const float* res) { return cpu_ ? cpu_->mtp_step(token, res) : (q36_ ? q36_->mtp_step(token, res) : (q36gpu_active() ? q36gpu_mtp_step(token, res) : gpu_mtp_step(token, res))); }
    // Paths without useless copies: on GPU the trunk residual is already on the device (no d2h/h2d).
    const float* mtp_draft(int token) { return cpu_ ? cpu_->mtp_step(token, cpu_->trunk_res()) : (q36_ ? q36_->mtp_step(token, q36_->trunk_res()) : (q36gpu_active() ? q36gpu_mtp_step(token, q36gpu_trunk_res()) : gpu_mtp_step(token, nullptr))); }
    void mtp_warm(int token) { if (cpu_) cpu_->mtp_step(token, cpu_->trunk_res()); else if (q36_) q36_->mtp_step(token, q36_->trunk_res()); else if (q36gpu_active()) q36gpu_mtp_warm(token); else gpu_mtp_warm(token); }
    const float* trunk_res() { return cpu_ ? cpu_->trunk_res() : (q36_ ? q36_->trunk_res() : (q36gpu_active() ? q36gpu_trunk_res() : gpu_trunk_res())); }
    void mtp_reset() { if (cpu_) cpu_->mtp_reset(); else if (q36_) q36_->mtp_reset(); else if (q36gpu_active()) q36gpu_mtp_reset(); else gpu_mtp_reset(); }
    int mtp_pos() const { return cpu_ ? cpu_->mtp_pos() : (q36_ ? q36_->mtp_pos() : (q36gpu_active() ? q36gpu_mtp_pos() : gpu_mtp_pos())); }

    // Runtime expert promotion (GPU only; no-op on CPU path).
    void rebalance_experts(const ExpertList& elist, const std::vector<std::vector<int>>& priority) {
#ifdef Q4_GPU_FULL
        if (gpu_) gpu_->rebalance_experts(elist, priority);
        // Q36GpuForward uploads the whole model to VRAM: no host-spill, so no runtime rebalance.
#else
        (void)elist; (void)priority;
#endif
    }

    // Snapshot of the GPU memory layout (expert/KV/dense VRAM split). Zeroed on the CPU path.
    struct EngineStats {
        int layers_resident = 0, layers_spilled = 0;
        int n_layer = 0, n_expert = 0;
        double expert_vram_gb = 0, expert_pinned_gb = 0, dense_vram_gb = 0, kv_host_gb = 0, kv_q8_gb = 0;
        bool kv_q8 = false;
        bool kv_q4 = false;
    };
    EngineStats stats() const {
        EngineStats s;
#ifdef Q4_GPU_FULL
        if (gpu_) {
            const GpuForward::Stats g = gpu_->stats();
            s.layers_resident = g.layers_resident; s.layers_spilled = g.layers_spilled;
            s.n_layer = g.n_layer; s.n_expert = g.n_expert;
            s.expert_vram_gb = g.expert_vram_gb; s.expert_pinned_gb = g.expert_pinned_gb;
            s.dense_vram_gb = g.dense_vram_gb; s.kv_host_gb = g.kv_host_gb;
            s.kv_q8_gb = g.kv_q8_gb; s.kv_q8 = g.kv_q8; s.kv_q4 = g.kv_q4;
        } else if (q36gpu_) {
            const Q36GpuForward::Stats g = q36gpu_->stats();
            s.layers_resident = g.layers_resident; s.layers_spilled = g.layers_spilled;
            s.n_layer = g.n_layer; s.n_expert = g.n_expert;
            s.expert_vram_gb = g.expert_vram_gb; s.expert_pinned_gb = g.expert_pinned_gb;
            s.dense_vram_gb = g.dense_vram_gb; s.kv_host_gb = g.kv_host_gb;
            s.kv_q8_gb = g.kv_q8_gb; s.kv_q8 = g.kv_q8; s.kv_q4 = g.kv_q4;
        }
#endif
        return s;
    }

    void print_gpu_stats(FILE* f) const {
#ifdef Q4_GPU_FULL
        if (gpu_) {
            const GpuForward::Stats s = gpu_->stats();
            // n_layer/n_expert: un layer MoE puo' avere esperti sia in VRAM sia in host pinned
            // (split per-expert), quindi resident+spilled puo' superare n_layer.
            fprintf(f, "[gpu-full] pesi densi %.2f GB in VRAM | experts: %d/%d layer in VRAM (%.2f GB), %d/%d layer in host pinned (%.2f GB, via PCIe) | KV in host RAM: %.2f GB (via PCIe)\n",
                    s.dense_vram_gb, s.layers_resident, s.n_layer, s.expert_vram_gb, s.layers_spilled, s.n_layer, s.expert_pinned_gb, s.kv_host_gb);
            if (s.kv_q8)
                fprintf(f, "[gpu-full] KV quantizzato %s per segment in %s: %.2f GB (%s byte/seg)\n",
                        s.kv_q4 ? "Q4" : "Q8",
                        s.kv_host_gb > 0 ? "host RAM pinned (via PCIe)" : "VRAM", s.kv_q8_gb,
                        s.kv_q4 ? "head_dim/2+4" : "head_dim+4");
        } else if (q36gpu_) {
            const Q36GpuForward::Stats s = q36gpu_->stats();
            fprintf(f, "[gpu-full qwen3.6] pesi densi %.2f GB in VRAM | experts: %d/%d layer in VRAM (%.2f GB), %d/%d layer in host pinned (%.2f GB, via PCIe) | KV in host RAM: %.2f GB (via PCIe)\n",
                    s.dense_vram_gb, s.layers_resident, s.n_layer, s.expert_vram_gb, s.layers_spilled, s.n_layer, s.expert_pinned_gb, s.kv_host_gb);
            if (s.kv_q8)
                fprintf(f, "[gpu-full qwen3.6] KV quantizzato %s per segment in %s: %.2f GB (%s byte/seg)\n",
                        s.kv_q4 ? "Q4" : "Q8",
                        s.kv_host_gb > 0 ? "host RAM pinned (via PCIe)" : "VRAM", s.kv_q8_gb,
                        s.kv_q4 ? "head_dim/2+4" : "head_dim+4");
        }
#else
        (void)f;
#endif
    }

private:
#ifdef Q4_GPU_FULL
    bool q36gpu_active() const { return q36gpu_.get() != nullptr; }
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

    // Qwen3.6 GPU-resident forward (same interface as GpuForward).
    void q36gpu_reset() { q36gpu_->reset(); }
    int q36gpu_pos() const { return q36gpu_->pos(); }
    // State snapshot of the recurrent state (DeltaNet): enables prefix reuse on Qwen3.6 too.
    // The KV cache is positional and NOT copied (same contract as GpuForward).
    bool q36gpu_save_state() { return q36gpu_->save_state(); }
    bool q36gpu_restore_state(int n) { return q36gpu_->restore_state(n); }
    size_t q36gpu_state_bytes() const { return q36gpu_->state_bytes(); }
    bool q36gpu_state_get(GpuForward::StateBlob& b) { return q36gpu_->state_get(b); }
    bool q36gpu_state_put(const GpuForward::StateBlob& b) { return q36gpu_->state_put(b); }
    const float* q36gpu_step(int t, bool want_logits) {
        q36gpu_->on_route = on_route;
        q36gpu_->on_layer = on_layer;
        return q36gpu_->step(t, want_logits);
    }
    const float* q36gpu_prefill(const int* tokens, int n, bool wl, int cs) {
        q36gpu_->on_route = on_route;
        q36gpu_->on_layer = on_layer;
        return q36gpu_->prefill(tokens, n, wl, cs);
    }
    bool q36gpu_mtp_available() const { return q36gpu_->mtp_available(); }
    const float* q36gpu_mtp_step(int t, const float* r) { return q36gpu_->mtp_step(t, r); }
    const float* q36gpu_trunk_res() { return q36gpu_->trunk_res(); }
    void q36gpu_mtp_warm(int t) { q36gpu_->mtp_warm(t, nullptr); }
    void q36gpu_mtp_reset() { q36gpu_->mtp_reset(); }
    int q36gpu_mtp_pos() const { return q36gpu_->mtp_pos(); }
    std::unique_ptr<Q36GpuForward> q36gpu_;
#else
    bool q36gpu_active() const { return false; }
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
    void q36gpu_reset() {}
    int q36gpu_pos() const { return 0; }
    bool q36gpu_save_state() { return false; }
    bool q36gpu_restore_state(int) { return false; }
    size_t q36gpu_state_bytes() { return 0; }
    bool q36gpu_state_get(StateBlob&) { return false; }
    bool q36gpu_state_put(const StateBlob&) { return false; }
    const float* q36gpu_step(int, bool) { return nullptr; }
    const float* q36gpu_prefill(const int*, int, bool, int) { return nullptr; }
    bool q36gpu_mtp_available() const { return false; }
    const float* q36gpu_mtp_step(int, const float*) { return nullptr; }
    const float* q36gpu_trunk_res() { return nullptr; }
    void q36gpu_mtp_warm(int) {}
    void q36gpu_mtp_reset() {}
    int q36gpu_mtp_pos() const { return 0; }
#endif
    std::unique_ptr<CpuForward> cpu_;
    std::unique_ptr<Q36Forward> q36_;
};

}  // namespace q4
