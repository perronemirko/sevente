#include "adaptive_runtime/adaptive_config.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

namespace q4::adaptive {

namespace {

std::string trim(std::string value) {
    auto is_space = [](unsigned char c) {
        return std::isspace(c);
    };

    while (!value.empty() && is_space(value.front())) {
        value.erase(value.begin());
    }

    while (!value.empty() && is_space(value.back())) {
        value.pop_back();
    }

    return value;
}

bool parse_bool(
    const std::string& value,
    bool fallback
) {
    if (value == "1" || value == "true" ||
        value == "yes" || value == "on") {
        return true;
    }

    if (value == "0" || value == "false" ||
        value == "no" || value == "off") {
        return false;
    }

    return fallback;
}

std::uint64_t parse_number(
    const std::string& value,
    std::uint64_t fallback
) {
    try {
        return std::stoull(value);
    } catch (...) {
        return fallback;
    }
}

}

AdaptiveConfig AdaptiveConfig::load_ini(
    const std::string& path
) {
    AdaptiveConfig config;

    std::ifstream input(path);

    std::string line;
    std::string section;

    while (std::getline(input, line)) {

        line = trim(line);

        if (line.empty() ||
            line[0] == '#' ||
            line[0] == ';') {
            continue;
        }

        if (line.front() == '[' &&
            line.back() == ']') {

            section =
                line.substr(1, line.size() - 2);

            continue;
        }

        const auto separator = line.find('=');

        if (separator == std::string::npos) {
            continue;
        }

        const auto key =
            trim(line.substr(0, separator));

        const auto value =
            trim(line.substr(separator + 1));

        if (section == "pcie") {

            if (key == "limit_mbps") {
                config.pcie_limit_mbps =
                    parse_number(value, config.pcie_limit_mbps);
            }

            else if (key == "limit_h2d_mbps") {
                config.pcie_h2d_limit_mbps =
                    parse_number(value, config.pcie_h2d_limit_mbps);
            }

            else if (key == "limit_d2h_mbps") {
                config.pcie_d2h_limit_mbps =
                    parse_number(value, config.pcie_d2h_limit_mbps);
            }

            else if (key == "expert_pct") {
                config.expert_pct =
                    unsigned(parse_number(value, config.expert_pct));
            }

            else if (key == "checkpoint_pct") {
                config.checkpoint_pct =
                    unsigned(parse_number(value, config.checkpoint_pct));
            }

            else if (key == "adaptive") {
                config.pcie_adaptive =
                    parse_bool(value, config.pcie_adaptive);
            }
        }

        else if (section == "adaptive") {

            if (key == "enabled") {
                config.enabled =
                    parse_bool(value, config.enabled);
            }

            else if (key == "observe_only") {
                config.observe_only =
                    parse_bool(value, config.observe_only);
            }

            else if (key == "learning") {
                config.learning =
                    parse_bool(value, config.learning);
            }

            else if (key == "persist") {
                config.persist =
                    parse_bool(value, config.persist);
            }

            else if (key == "sample_interval_ms") {
                config.sample_interval_ms =
                    unsigned(parse_number(value, config.sample_interval_ms));
            }
        }

        else if (section == "memory") {

            if (key == "auto_expert_residency") {
                config.auto_expert_residency =
                    parse_bool(value, config.auto_expert_residency);
            }

            else if (key == "auto_kv_placement") {
                config.auto_kv_placement =
                    parse_bool(value, config.auto_kv_placement);
            }

            else if (key == "checkpoint_host") {
                config.checkpoint_host =
                    parse_bool(value, config.checkpoint_host);
            }

            else if (key == "vram_headroom_mb") {
                config.vram_headroom_mb =
                    parse_number(value, config.vram_headroom_mb);
            }

            else if (key == "pinned_budget_mb") {
                config.pinned_budget_mb =
                    parse_number(value, config.pinned_budget_mb);
            }
        }
    }

    config.expert_pct =
        std::min(config.expert_pct, 100u);

    config.checkpoint_pct =
        std::min(config.checkpoint_pct, 100u);

    return config;
}

}