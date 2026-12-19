#pragma once

#include <cstdint>
#include <string>

namespace q4 {
namespace adaptive {

struct AdaptiveConfig {

    std::uint64_t pcie_limit_mbps = 0;
    std::uint64_t pcie_h2d_limit_mbps = 0;
    std::uint64_t pcie_d2h_limit_mbps = 0;

    unsigned expert_pct = 35;
    unsigned checkpoint_pct = 65;

    bool pcie_adaptive = true;

    bool enabled = true;
    bool observe_only = true;
    bool learning = true;
    bool persist = true;

    unsigned sample_interval_ms = 2000;

    bool auto_expert_residency = true;
    bool auto_kv_placement = true;
    bool checkpoint_host = true;

    std::uint64_t vram_headroom_mb = 1536;
    std::uint64_t pinned_budget_mb = 4096;

    // [runtime] section: engine tuning knobs. Defaults match the daemon defaults so
    // that the conf file is opt-in; the Q4_* env vars override the conf file values
    // (the daemon applies them with setenv(..., overwrite=0) before the engine reads them).
    double expert_vram_pct = -1.0;              // Q4_EXPERT_VRAM_PCT: % of total VRAM for experts (-1 = auto)
    double expert_vram_gb = -1.0;               // Q4_EXPERT_VRAM_GB: absolute GB cap for experts (-1 = auto, overrides pct if set)
    std::uint64_t vram_margin_mb = 256;         // Q4_VRAM_MARGIN_MB: VRAM headroom left after experts
    std::uint64_t graph_margin_mb = 1024;       // Q4_GRAPH_MARGIN_MB: VRAM headroom for CUDA graphs
    double vram_pin_gb = 0.0;                   // Q4_VRAM_PIN_GB: weight-pin cache cap in GB (0 = auto)
    int promote_every = 0;                      // Q4_PROMOTE_EVERY: expert rebalance every N tokens (0 = off)
    std::string promote_path = "used.q4exp";    // Q4_PROMOTE_PATH: expert list path
    bool kv_host = false;                       // Q4_KV_HOST: KV cache in host pinned RAM
    bool kv_q8 = false;                         // Q4_KV_Q8: Q8-quantized KV cache
    bool kv_q4 = false;                         // Q4_KV_Q4: Q4-quantized KV cache (ha la precedence su kv_q8)
    bool dense_on_ram = false;                  // Q4_DENSE_ON_RAM: dense trunk weights in host pinned RAM
    bool fuse = false;                          // Q4_FUSE: fused matvec
    bool graph = false;                         // Q4_GRAPH: CUDA graphs per pos bucket
    bool qsa = false;                           // Q4_QSA: QSA indexer stage 1
    bool mtp_gpu = false;                       // Q4_MTP_GPU: MTP draft block on device
    bool pf_gemm = true;                        // Q4_PF_GEMM: batched GEMM prefill
    bool pf_gemm_diag = false;                  // Q4_PF_GEMM_DIAG: GEMM vs matvec path counts
    bool pf_hc = true;                          // Q4_PF_HC: batched hyper-connections prefill
    bool pf_dn = true;                          // Q4_PF_DN: batched deltanet prefill
    bool pf_att = true;                         // Q4_PF_ATT: batched attention prefill
    bool pf_moe = true;                         // Q4_PF_MOE: grouped MoE prefill
    bool pf_prof = false;                       // Q4_PF_PROF: prefill profiling (slow)
    int pf_ring = 0;                            // Q4_PF_RING: expert ring slots (0 = auto)
    int pf_ring_budget_mb = 0;                  // Q4_PF_RING_BUDGET: ring VRAM budget MB (0 = auto)
    int pf_stream_min = 0;                      // Q4_PF_STREAM_MIN: streaming threshold (0 = auto)
    int prefill_chunk = 0;                      // Q4_PREFILL_CHUNK: tokens per batched launch (0 = 256)
    int prefill_block = 0;                      // Q4_PREFILL_BLOCK: tokens per prefill launch (0 = 4*chunk)
    int batch_prefill = -1;                     // Q4_BATCH_PREFILL: -1 = auto (on iff checkpoints off)
    int ckpt_every = 2048;                      // Q4_CKPT_EVERY: recurrent-state checkpoint every N tokens
    std::uint64_t ckpt_mb = 2048;               // Q4_CKPT_MB: checkpoint RAM budget (MB)
    std::string ckpt_file;                      // Q4_CKPT_FILE: checkpoint persistence path (empty = off)
    int nancheck = 0;                           // Q4_NANCHECK: NaN/Inf check after every block (debug)
    int dbg_res = 0;                            // Q4_DBG_RES: per-layer residual norm log (debug)
    int debug_layer32 = 0;                      // Q4_DEBUG_LAYER32: verbose layer-32 dump (debug)
    int nl_thresh = 16;                         // Q4_NL_THRESH: partial-warp threshold in matvec
    int mv_minblk = 0;                          // Q4_MV_MINBLK: minimum matvec blocks

    static AdaptiveConfig load_ini(
        const std::string& path
    );
};

}
}
