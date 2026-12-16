
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {
namespace adaptive {

// Bitmask dei componenti effettivamente inclusi nel payload.
enum CheckpointFlags : std::uint32_t {
    CheckpointFlagNone       = 0,
    CheckpointFlagKvPresent  = 1u << 0,
    CheckpointFlagQsaPresent = 1u << 1,
    CheckpointFlagModelState = 1u << 2,
    CheckpointFlagMtpState   = 1u << 3
};

struct CheckpointMetadata {
    std::string model_id;
    std::string hardware_fingerprint;

    std::uint32_t state_schema = 1;
    std::uint32_t flags = CheckpointFlagNone;

    std::uint64_t token_position = 0;
};

struct CheckpointData {
    CheckpointMetadata metadata;
    std::vector<std::uint8_t> payload;
};

struct CheckpointLoadOptions {
    std::string expected_model_id;
    std::string expected_hardware_fingerprint;

    // Zero = non verificare questo campo.
    std::uint32_t expected_state_schema = 0;

    // Default: massimo 8 GiB di payload.
    std::uint64_t max_payload_bytes =
        8ull * 1024ull * 1024ull * 1024ull;

    // Se true, un fingerprint diverso impedisce il restore.
    // Se false, il fingerprint viene comunque conservato
    // nei metadati ma non blocca il caricamento.
    bool require_hardware_match = false;
};

class CheckpointManager {
public:
    static constexpr std::uint32_t FORMAT_VERSION = 2;

    static bool save(
        const std::string& path,
        const CheckpointMetadata& metadata,
        const void* payload,
        std::size_t payload_size,
        std::string* error = nullptr
    );

    static bool load(
        const std::string& path,
        const CheckpointLoadOptions& options,
        CheckpointData& output,
        std::string* error = nullptr
    );

    static bool load(
        const std::string& path,
        CheckpointData& output,
        std::string* error = nullptr
    );

    static std::uint32_t crc32(
        const void* data,
        std::size_t size
    );
};

}
}
