
#include "adaptive_runtime/pcie_scheduler.h"

#include <algorithm>
#include <limits>

namespace q4 {
namespace adaptive {

namespace {

std::uint64_t percentage(
    std::uint64_t value,
    unsigned pct
) {
    // Evita overflow nel calcolo value * pct / 100.
    return (value / 100) * pct +
           ((value % 100) * pct) / 100;
}

bool exceeds(
    std::uint64_t used,
    std::uint64_t requested,
    std::uint64_t limit
) {
    return requested > limit ||
           used > limit - requested;
}

}

PcieScheduler::PcieScheduler(
    std::uint64_t h2d_bytes_per_sec,
    std::uint64_t d2h_bytes_per_sec,
    unsigned expert_pct,
    unsigned checkpoint_pct
)
    : h2d_cap_(h2d_bytes_per_sec),
      d2h_cap_(d2h_bytes_per_sec),
      expert_pct_(35),
      checkpoint_pct_(65) {

    set_quotas(expert_pct, checkpoint_pct);
}

void PcieScheduler::set_limits(
    std::uint64_t h2d_bytes_per_sec,
    std::uint64_t d2h_bytes_per_sec
) {
    std::lock_guard<std::mutex> lock(mutex_);

    h2d_cap_ = h2d_bytes_per_sec;
    d2h_cap_ = d2h_bytes_per_sec;
}

void PcieScheduler::set_quotas(
    unsigned expert_pct,
    unsigned checkpoint_pct
) {
    std::lock_guard<std::mutex> lock(mutex_);

    expert_pct = std::min(expert_pct, 100u);
    checkpoint_pct = std::min(checkpoint_pct, 100u);

    // Normalizza le quote se la somma supera 100.
    const unsigned total = expert_pct + checkpoint_pct;

    if (total > 100) {
        expert_pct =
            static_cast<unsigned>(
                (std::uint64_t(expert_pct) * 100) / total
            );

        checkpoint_pct = 100 - expert_pct;
    }

    expert_pct_ = expert_pct;
    checkpoint_pct_ = checkpoint_pct;
}

void PcieScheduler::prune(
    DirectionState& state,
    std::uint64_t now_ms
) {
    // Gestisce un eventuale reset dell'orologio monotono
    // o un timestamp fornito dal chiamante non crescente.
    if (state.last_timestamp != 0 &&
        now_ms < state.last_timestamp) {
        state.events.clear();
    }

    state.last_timestamp = now_ms;

    while (!state.events.empty()) {
        const auto timestamp = state.events.front().timestamp;

        if (now_ms < timestamp ||
            now_ms - timestamp < 1000) {
            break;
        }

        state.events.pop_front();
    }
}

std::uint64_t PcieScheduler::sum_class(
    const DirectionState& state,
    TransferClass transfer_class
) {
    std::uint64_t total = 0;

    for (const auto& event : state.events) {
        if (event.transfer_class == transfer_class) {
            if (event.bytes >
                std::numeric_limits<std::uint64_t>::max() - total) {
                return std::numeric_limits<std::uint64_t>::max();
            }

            total += event.bytes;
        }
    }

    return total;
}

std::uint64_t PcieScheduler::sum_all(
    const DirectionState& state
) {
    std::uint64_t total = 0;

    for (const auto& event : state.events) {
        if (event.bytes >
            std::numeric_limits<std::uint64_t>::max() - total) {
            return std::numeric_limits<std::uint64_t>::max();
        }

        total += event.bytes;
    }

    return total;
}

bool PcieScheduler::admit(
    DirectionState& state,
    std::uint64_t cap,
    unsigned expert_pct,
    unsigned checkpoint_pct,
    TransferClass transfer_class,
    std::uint64_t bytes,
    std::uint64_t now_ms
) {
    prune(state, now_ms);

    if (bytes == 0) {
        return true;
    }

    // Cap zero = nessun limite configurato.
    if (cap == 0) {
        state.events.push_back({
            now_ms,
            bytes,
            transfer_class
        });

        return true;
    }

    const std::uint64_t used_total = sum_all(state);

    // Prima verifica: limite aggregato della direzione.
    if (exceeds(used_total, bytes, cap)) {
        return false;
    }

    const std::uint64_t expert_share =
        percentage(cap, expert_pct);

    const std::uint64_t checkpoint_share =
        percentage(cap, checkpoint_pct);

    const std::uint64_t used_expert =
        sum_class(state, TransferClass::Expert);

    const std::uint64_t used_checkpoint =
        sum_class(state, TransferClass::Checkpoint);

    if (transfer_class == TransferClass::Expert) {

        // Gli expert possono usare la propria quota più
        // la quota checkpoint non ancora utilizzata.
        const std::uint64_t checkpoint_unused =
            checkpoint_share > used_checkpoint
            ? checkpoint_share - used_checkpoint
            : 0;

        const std::uint64_t expert_limit =
            expert_share + checkpoint_unused;

        if (exceeds(used_expert, bytes, expert_limit)) {
            return false;
        }
    }

    else if (transfer_class == TransferClass::Checkpoint) {

        // I checkpoint possono usare la propria quota più
        // la quota expert non ancora utilizzata.
        const std::uint64_t expert_unused =
            expert_share > used_expert
            ? expert_share - used_expert
            : 0;

        const std::uint64_t checkpoint_limit =
            checkpoint_share + expert_unused;

        if (exceeds(
                used_checkpoint,
                bytes,
                checkpoint_limit
            )) {
            return false;
        }
    }

    // Other rispetta solamente il limite aggregato.
    // Non consuma le quote logiche delle due classi.

    state.events.push_back({
        now_ms,
        bytes,
        transfer_class
    });

    return true;
}

bool PcieScheduler::try_admit(
    TransferDirection direction,
    TransferClass transfer_class,
    std::uint64_t bytes,
    std::uint64_t now_ms
) {
    std::lock_guard<std::mutex> lock(mutex_);

    DirectionState& state =
        direction == TransferDirection::H2D
        ? h2d_
        : d2h_;

    const std::uint64_t cap =
        direction == TransferDirection::H2D
        ? h2d_cap_
        : d2h_cap_;

    const bool accepted = admit(
        state,
        cap,
        expert_pct_,
        checkpoint_pct_,
        transfer_class,
        bytes,
        now_ms
    );

    if (!accepted) {
        ++state.rejected;
    }

    return accepted;
}

PcieSchedulerStats PcieScheduler::stats(
    std::uint64_t now_ms
) {
    std::lock_guard<std::mutex> lock(mutex_);

    prune(h2d_, now_ms);
    prune(d2h_, now_ms);

    PcieSchedulerStats result;

    result.h2d_bytes = sum_all(h2d_);
    result.d2h_bytes = sum_all(d2h_);

    result.expert_h2d_bytes =
        sum_class(h2d_, TransferClass::Expert);

    result.checkpoint_h2d_bytes =
        sum_class(h2d_, TransferClass::Checkpoint);

    result.expert_d2h_bytes =
        sum_class(d2h_, TransferClass::Expert);

    result.checkpoint_d2h_bytes =
        sum_class(d2h_, TransferClass::Checkpoint);

    result.rejected_h2d = h2d_.rejected;
    result.rejected_d2h = d2h_.rejected;

    return result;
}

}
}
