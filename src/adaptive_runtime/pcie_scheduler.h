
#pragma once

#include <cstdint>
#include <deque>
#include <mutex>

namespace q4 {
namespace adaptive {

enum class TransferDirection {
    H2D,
    D2H
};

enum class TransferClass {
    Expert,
    Checkpoint,
    Other
};

struct PcieSchedulerStats {
    std::uint64_t h2d_bytes = 0;
    std::uint64_t d2h_bytes = 0;

    std::uint64_t expert_h2d_bytes = 0;
    std::uint64_t checkpoint_h2d_bytes = 0;

    std::uint64_t expert_d2h_bytes = 0;
    std::uint64_t checkpoint_d2h_bytes = 0;

    std::uint64_t rejected_h2d = 0;
    std::uint64_t rejected_d2h = 0;
};

class PcieScheduler {
public:
    explicit PcieScheduler(
        std::uint64_t h2d_bytes_per_sec = 0,
        std::uint64_t d2h_bytes_per_sec = 0,
        unsigned expert_pct = 35,
        unsigned checkpoint_pct = 65
    );

    bool try_admit(
        TransferDirection direction,
        TransferClass transfer_class,
        std::uint64_t bytes,
        std::uint64_t now_ms
    );

    void set_limits(
        std::uint64_t h2d_bytes_per_sec,
        std::uint64_t d2h_bytes_per_sec
    );

    void set_quotas(
        unsigned expert_pct,
        unsigned checkpoint_pct
    );

    PcieSchedulerStats stats(std::uint64_t now_ms);

private:
    struct Event {
        std::uint64_t timestamp;
        std::uint64_t bytes;
        TransferClass transfer_class;
    };

    struct DirectionState {
        std::deque<Event> events;
        std::uint64_t rejected = 0;
        std::uint64_t last_timestamp = 0;
    };

    static void prune(
        DirectionState& state,
        std::uint64_t now_ms
    );

    static std::uint64_t sum_class(
        const DirectionState& state,
        TransferClass transfer_class
    );

    static std::uint64_t sum_all(
        const DirectionState& state
    );

    static bool admit(
        DirectionState& state,
        std::uint64_t cap,
        unsigned expert_pct,
        unsigned checkpoint_pct,
        TransferClass transfer_class,
        std::uint64_t bytes,
        std::uint64_t now_ms
    );

    mutable std::mutex mutex_;

    DirectionState h2d_;
    DirectionState d2h_;

    std::uint64_t h2d_cap_;
    std::uint64_t d2h_cap_;

    unsigned expert_pct_;
    unsigned checkpoint_pct_;
};

}
}
