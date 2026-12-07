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
#ifdef Q4_GPU_FULL
#include "forward_cuda.h"
#endif

namespace q4 {

class Engine {
public:
    std::function<void(int il, const int32_t* ids, const float* w, int k)> on_route;
    std::function<void(int il, const float* res_hc)> on_layer;

    Engine(const Model& m, int ctx, bool gpu_full, double expert_vram_gb = -1.0, const std::string& expert_list = std::string(), bool kv_host = false, bool bulk_vram = false) {
        if (gpu_full) {
#ifdef Q4_GPU_FULL
            gpu_.reset(new GpuForward(m, ctx, expert_vram_gb, expert_list, kv_host, bulk_vram));
#else
            (void)expert_vram_gb; (void)expert_list; (void)kv_host; (void)bulk_vram;
            throw std::runtime_error("--gpu-full/--mmap richiede la build CUDA: cmake -DQ4_CUDA=ON (target *_cuda)");
#endif
        } else {
            cpu_.reset(new CpuForward(m, ctx));
        }
    }

    bool is_gpu_full() const { return !cpu_; }
    void reset() { if (cpu_) cpu_->reset(); else gpu_reset(); }
    int pos() const { return cpu_ ? cpu_->pos() : gpu_pos(); }
    const float* step(int token) {
        if (cpu_) {
            cpu_->on_route = on_route;
            cpu_->on_layer = on_layer;
            return cpu_->step(token);
        }
        return gpu_step(token);
    }
    bool mtp_available() const { return cpu_ ? cpu_->mtp_available() : false; }
    const float* mtp_step(int token, const float* res) { return cpu_->mtp_step(token, res); }
    const float* trunk_res() const { return cpu_->trunk_res(); }

    void print_gpu_stats(FILE* f) const {
#ifdef Q4_GPU_FULL
        if (gpu_) {
            const GpuForward::Stats s = gpu_->stats();
            fprintf(f, "[gpu-full] pesi densi %.2f GB in VRAM | experts: %d layer in VRAM (%.2f GB), %d layer in host pinned (%.2f GB, via PCIe) | KV in host RAM: %.2f GB (via PCIe)\n",
                    s.dense_vram_gb, s.layers_resident, s.expert_vram_gb, s.layers_spilled, s.expert_pinned_gb, s.kv_host_gb);
        }
#else
        (void)f;
#endif
    }

private:
#ifdef Q4_GPU_FULL
    void gpu_reset() { gpu_->reset(); }
    int gpu_pos() const { return gpu_->pos(); }
    const float* gpu_step(int t) {
        gpu_->on_route = on_route;
        gpu_->on_layer = on_layer;
        return gpu_->step(t);
    }
    std::unique_ptr<GpuForward> gpu_;
#else
    void gpu_reset() {}
    int gpu_pos() const { return 0; }
    const float* gpu_step(int) { return nullptr; }
#endif
    std::unique_ptr<CpuForward> cpu_;
};

}  // namespace q4
