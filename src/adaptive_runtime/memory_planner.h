#pragma once

#include <cstdint>
#include <string>

namespace q4 {
namespace adaptive {

struct MemorySnapshot {

    std::uint64_t vram_total = 0;
    std::uint64_t vram_free = 0;
    std::uint64_t vram_process_used = 0;

    std::uint64_t dense_weights = 0;
    std::uint64_t experts_resident = 0;
    std::uint64_t kv_bytes = 0;

    std::uint64_t qsa_bytes = 0;
    std::uint64_t workspace_bytes = 0;
    std::uint64_t graph_bytes = 0;
    std::uint64_t staging_bytes = 0;

    std::uint64_t ram_available = 0;
    std::uint64_t pinned_used = 0;
};

struct MemoryRequest {

    std::uint64_t desired_experts_vram = 0;
    std::uint64_t desired_kv_vram = 0;
    std::uint64_t desired_checkpoint_pinned = 0;
};

struct MemoryPlan {

    std::uint64_t expert_vram_budget = 0;
    std::uint64_t kv_vram_budget = 0;
    std::uint64_t checkpoint_pinned_budget = 0;

    std::uint64_t estimated_vram_after = 0;

    bool fits_vram = false;
    bool fits_pinned = false;

    std::string explanation;
};

class MemoryPlanner {

public:

    static MemoryPlan make_plan(
        const MemorySnapshot& snapshot,
        const MemoryRequest& request,
        std::uint64_t headroom_bytes,
        std::uint64_t pinned_budget_bytes
    );
};

}}
