#pragma once

#include <cstdint>
#include <string>

namespace q4::adaptive {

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

    static AdaptiveConfig load_ini(
        const std::string& path
    );
};

}
