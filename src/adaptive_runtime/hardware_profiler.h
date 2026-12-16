#pragma once

#include <cstdint>
#include <string>

namespace q4 {
namespace adaptive {

struct HardwareProfile {
    std::string os;
    std::string kernel;
    std::string arch;

    std::uint64_t ram_total_bytes = 0;
    std::uint64_t ram_available_bytes = 0;

    unsigned logical_cpus = 0;

    std::string gpu_name = "unknown";
    std::uint64_t gpu_total_bytes = 0;
    std::string driver_version = "unknown";
    std::string pci_link = "unknown";

    std::string fingerprint;
};

class HardwareProfiler {
public:
    static HardwareProfile probe();

    static std::string make_fingerprint(
        const HardwareProfile& profile
    );
};

}}
