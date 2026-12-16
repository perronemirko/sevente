#include "adaptive_runtime/hardware_profiler.h"

#include <fstream>
#include <sstream>
#include <thread>

#include <sys/utsname.h>
#include <sys/sysinfo.h>

namespace q4 {
namespace adaptive {

namespace {

std::uint64_t fnv1a(const std::string& value) {
    std::uint64_t hash = 1469598103934665603ull;

    for (unsigned char c : value) {
        hash ^= c;
        hash *= 1099511628211ull;
    }

    return hash;
}

}

HardwareProfile HardwareProfiler::probe() {
    HardwareProfile profile;

    struct utsname system_info {};

    if (uname(&system_info) == 0) {
        profile.os = system_info.sysname;
        profile.kernel = system_info.release;
        profile.arch = system_info.machine;
    }

    struct sysinfo memory_info {};

    if (sysinfo(&memory_info) == 0) {
        profile.ram_total_bytes =
            std::uint64_t(memory_info.totalram) *
            memory_info.mem_unit;

        profile.ram_available_bytes =
            std::uint64_t(
                memory_info.freeram +
                memory_info.bufferram
            ) * memory_info.mem_unit;
    }

    profile.logical_cpus =
        std::thread::hardware_concurrency();

    profile.fingerprint =
        make_fingerprint(profile);

    return profile;
}

std::string HardwareProfiler::make_fingerprint(
    const HardwareProfile& profile
) {
    std::ostringstream input;

    input
        << profile.os << '|'
        << profile.kernel << '|'
        << profile.arch << '|'
        << profile.ram_total_bytes << '|'
        << profile.logical_cpus << '|'
        << profile.gpu_name << '|'
        << profile.gpu_total_bytes << '|'
        << profile.driver_version << '|'
        << profile.pci_link;

    std::ostringstream output;

    output << std::hex << fnv1a(input.str());

    return output.str();
}

}
}
