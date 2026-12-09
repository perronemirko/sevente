#include "adaptive_runtime/adaptive_config.h"
#include "adaptive_runtime/hardware_profiler.h"
#include "adaptive_runtime/memory_planner.h"
#include "adaptive_runtime/pcie_scheduler.h"
#include "adaptive_runtime/checkpoint_manager.h"
#include "adaptive_runtime/adaptive_runtime.h"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

using namespace q4::adaptive;

static void test_hardware_profiler() {
    auto hw = HardwareProfiler::probe();

    assert(hw.logical_cpus > 0);
    assert(!hw.fingerprint.empty());

    std::cout << "[OK] HardwareProfiler\n";
}

static void test_memory_planner() {
    MemorySnapshot snapshot;

    snapshot.vram_total = 24ull << 30;
    snapshot.vram_free = 10ull << 30;
    snapshot.vram_process_used = 14ull << 30;
    snapshot.experts_resident = 2ull << 30;
    snapshot.kv_bytes = 1ull << 30;
    snapshot.pinned_used = 512ull << 20;

    MemoryRequest request;

    request.desired_experts_vram = 4ull << 30;
    request.desired_kv_vram = 2ull << 30;
    request.desired_checkpoint_pinned = 1ull << 30;

    auto plan = MemoryPlanner::make_plan(
        snapshot,
        request,
        1ull << 30,
        4ull << 30
    );

    assert(plan.expert_vram_budget <= request.desired_experts_vram);
    assert(plan.kv_vram_budget <= request.desired_kv_vram);
    assert(plan.checkpoint_pinned_budget <= request.desired_checkpoint_pinned);
    assert(plan.expert_vram_budget == (4ull << 30));
    assert(plan.kv_vram_budget == (2ull << 30));

    assert(plan.estimated_vram_after ==
        snapshot.vram_process_used +
        (6ull << 30));

    assert(plan.fits_vram);
    assert(plan.fits_pinned);
    std::cout << "[OK] MemoryPlanner\n";
}

static void test_pcie_scheduler() {
    PcieScheduler scheduler(
        1000000,
        2000000
    );

    assert(scheduler.try_admit(
        TransferDirection::H2D,
        TransferClass::Expert,
        500000,
        1000
    ));

    assert(!scheduler.try_admit(
        TransferDirection::H2D,
        TransferClass::Expert,
        600000,
        1000
    ));

    assert(scheduler.try_admit(
        TransferDirection::D2H,
        TransferClass::Checkpoint,
        1500000,
        1000
    ));

    assert(scheduler.try_admit(
        TransferDirection::H2D,
        TransferClass::Expert,
        1000000,
        2000
    ));

    std::cout << "[OK] PcieScheduler\n";
}

static void test_checkpoint_manager() {
    const std::string path = "/tmp/q4_adaptive_test.ckpt";

    CheckpointMetadata metadata;
    metadata.model_id = "test-model";
    metadata.hardware_fingerprint = "test-hardware";
    metadata.state_schema = 1;
    metadata.token_position = 12345;

    std::vector<std::uint8_t> original = {
        1, 2, 3, 4, 5, 6, 7, 8
    };

    std::string error;

    assert(CheckpointManager::save_atomic(
        path,
        metadata,
        original,
        &error
    ));

    CheckpointMetadata restored_metadata;
    std::vector<std::uint8_t> restored;

    assert(CheckpointManager::load(
        path,
        restored_metadata,
        restored,
        &error
    ));

    assert(restored_metadata.model_id == metadata.model_id);
    assert(restored_metadata.hardware_fingerprint ==
           metadata.hardware_fingerprint);
    assert(restored_metadata.token_position ==
           metadata.token_position);

    assert(restored == original);

    std::remove(path.c_str());

    std::cout << "[OK] CheckpointManager\n";
}

static void test_adaptive_config() {
    const std::string path = "/tmp/q4_adaptive_test.ini";

    {
        std::ofstream out(path);

        out << "[pcie]\n";
        out << "limit_mbps=12000\n";
        out << "expert_pct=35\n";
        out << "checkpoint_pct=65\n";

        out << "[adaptive]\n";
        out << "enabled=1\n";
        out << "observe_only=1\n";

        out << "[memory]\n";
        out << "vram_headroom_mb=1536\n";
    }

    auto config = AdaptiveConfig::load_ini(path);

    assert(config.pcie_limit_mbps == 12000);
    assert(config.expert_pct == 35);
    assert(config.checkpoint_pct == 65);
    assert(config.enabled);
    assert(config.observe_only);
    assert(config.vram_headroom_mb == 1536);

    std::remove(path.c_str());

    std::cout << "[OK] AdaptiveConfig\n";
}

int main() {
    test_hardware_profiler();
    test_memory_planner();
    test_pcie_scheduler();
    test_checkpoint_manager();
    test_adaptive_config();

    std::cout << "\nALL ADAPTIVE TESTS PASSED\n";

    return 0;
}