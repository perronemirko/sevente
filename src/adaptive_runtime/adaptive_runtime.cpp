
#include "adaptive_runtime/adaptive_runtime.h"

namespace q4 {
namespace adaptive {

namespace {

std::uint64_t mbps_to_bytes_per_second(
    std::uint64_t value
) {
    // Convenzione del progetto:
    // 12000 = 12000 MB/s = 12 GB/s.
    constexpr std::uint64_t MB = 1000000ull;

    if (value >
        UINT64_MAX / MB) {
        return UINT64_MAX;
    }

    return value * MB;
}

}

AdaptiveRuntime::AdaptiveRuntime(
    const AdaptiveConfig& config
)
    : config_(config),
      hardware_(HardwareProfiler::probe()),
      pcie_(
          mbps_to_bytes_per_second(
              config.pcie_h2d_limit_mbps
                  ? config.pcie_h2d_limit_mbps
                  : config.pcie_limit_mbps
          ),
          mbps_to_bytes_per_second(
              config.pcie_d2h_limit_mbps
                  ? config.pcie_d2h_limit_mbps
                  : config.pcie_limit_mbps
          ),
          config.expert_pct,
          config.checkpoint_pct
      ) {
}

MemoryPlan AdaptiveRuntime::plan(
    const MemorySnapshot& snapshot,
    const MemoryRequest& request
) const {
    return MemoryPlanner::make_plan(
        snapshot,
        request,
        config_.vram_headroom_mb * 1024ull * 1024ull,
        config_.pinned_budget_mb * 1024ull * 1024ull
    );
}

}
}
