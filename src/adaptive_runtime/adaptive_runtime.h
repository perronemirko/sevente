#pragma once

#include "adaptive_runtime/adaptive_config.h"
#include "adaptive_runtime/hardware_profiler.h"
#include "adaptive_runtime/memory_planner.h"
#include "adaptive_runtime/pcie_scheduler.h"

namespace q4 {
namespace adaptive {

class AdaptiveRuntime {

public:

    explicit AdaptiveRuntime(
        const AdaptiveConfig& config
    );

    const HardwareProfile& hardware() const {
        return hardware_;
    }

    const AdaptiveConfig& config() const {
        return config_;
    }

    MemoryPlan plan(
        const MemorySnapshot& snapshot,
        const MemoryRequest& request
    ) const;

    PcieScheduler& pcie() {
        return pcie_;
    }

private:

    AdaptiveConfig config_;
    HardwareProfile hardware_;
    PcieScheduler pcie_;
};

}}
