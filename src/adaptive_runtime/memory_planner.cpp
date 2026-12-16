#include "adaptive_runtime/memory_planner.h"

#include <algorithm>
#include <sstream>

namespace q4 {
namespace adaptive {

MemoryPlan MemoryPlanner::make_plan(
    const MemorySnapshot& snapshot,
    const MemoryRequest& request,
    std::uint64_t headroom,
    std::uint64_t pinned_cap
) {
    MemoryPlan plan;

    // vram_free include già tutte le allocazioni correnti.
    const std::uint64_t usable_vram =
        snapshot.vram_free > headroom
        ? snapshot.vram_free - headroom
        : 0;

    // Priorità iniziale: expert residency.
    plan.expert_vram_budget =
        std::min(
            request.desired_experts_vram,
            usable_vram
        );

    const std::uint64_t remaining_vram =
        usable_vram - plan.expert_vram_budget;

    // KV utilizza la memoria residua.
    plan.kv_vram_budget =
        std::min(
            request.desired_kv_vram,
            remaining_vram
        );

    plan.fits_vram =
        plan.expert_vram_budget ==
            request.desired_experts_vram &&
        plan.kv_vram_budget ==
            request.desired_kv_vram;

    // Stima delle nuove allocazioni, non delle allocazioni già presenti.
    plan.estimated_vram_after =
        snapshot.vram_process_used +
        plan.expert_vram_budget +
        plan.kv_vram_budget;

    // Budget pinned RAM.
    const std::uint64_t pinned_available =
        snapshot.pinned_used < pinned_cap
        ? pinned_cap - snapshot.pinned_used
        : 0;

    plan.checkpoint_pinned_budget =
        std::min(
            request.desired_checkpoint_pinned,
            pinned_available
        );

    plan.fits_pinned =
        plan.checkpoint_pinned_budget ==
        request.desired_checkpoint_pinned;

    std::ostringstream explanation;

    explanation
        << "VRAM free: " << snapshot.vram_free
        << "; headroom: " << headroom
        << "; expert budget: " << plan.expert_vram_budget
        << "; KV budget: " << plan.kv_vram_budget
        << "; estimated process VRAM after: "
        << plan.estimated_vram_after
        << "; pinned checkpoint budget: "
        << plan.checkpoint_pinned_budget;

    plan.explanation = explanation.str();

    return plan;
}

}}
