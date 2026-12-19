#include "adaptive_runtime/adaptive_config.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>

namespace q4 {
namespace adaptive {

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

double parse_double(
    const std::string& value,
    double fallback
) {
    try {
        return std::stod(value);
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

        // strip inline comments (" # ..." or "\t#..."): values never contain '#'
        const auto hash = line.find('#');
        if (hash != std::string::npos) {
            line = trim(line.substr(0, hash));
            if (line.empty()) {
                continue;
            }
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

        else if (section == "runtime") {
            // Engine tuning knobs. Defaults match the daemon defaults; the Q4_* env
            // vars override these values (the daemon applies them with setenv overwrite=0).
            if (key == "expert_vram_pct") {
                config.expert_vram_pct = parse_double(value, config.expert_vram_pct);
            }
            else if (key == "expert_vram_gb") {
                config.expert_vram_gb = parse_double(value, config.expert_vram_gb);
            }
            else if (key == "vram_margin_mb") {
                config.vram_margin_mb = parse_number(value, config.vram_margin_mb);
            }
            else if (key == "graph_margin_mb") {
                config.graph_margin_mb = parse_number(value, config.graph_margin_mb);
            }
            else if (key == "vram_pin_gb") {
                config.vram_pin_gb = parse_double(value, config.vram_pin_gb);
            }
            else if (key == "promote_every") {
                config.promote_every = int(parse_number(value, (std::uint64_t)config.promote_every));
            }
            else if (key == "promote_path") {
                config.promote_path = value;
            }
            else if (key == "kv_host") {
                config.kv_host = parse_bool(value, config.kv_host);
            }
            else if (key == "kv_q8") {
                config.kv_q8 = parse_bool(value, config.kv_q8);
            }
            else if (key == "kv_q4") {
                config.kv_q4 = parse_bool(value, config.kv_q4);
            }
            else if (key == "dense_on_ram") {
                config.dense_on_ram = parse_bool(value, config.dense_on_ram);
            }
            else if (key == "fuse") {
                config.fuse = parse_bool(value, config.fuse);
            }
            else if (key == "graph") {
                config.graph = parse_bool(value, config.graph);
            }
            else if (key == "qsa") {
                config.qsa = parse_bool(value, config.qsa);
            }
            else if (key == "mtp_gpu") {
                config.mtp_gpu = parse_bool(value, config.mtp_gpu);
            }
            else if (key == "pf_gemm") {
                config.pf_gemm = parse_bool(value, config.pf_gemm);
            }
            else if (key == "pf_gemm_diag") {
                config.pf_gemm_diag = parse_bool(value, config.pf_gemm_diag);
            }
            else if (key == "pf_hc") {
                config.pf_hc = parse_bool(value, config.pf_hc);
            }
            else if (key == "pf_dn") {
                config.pf_dn = parse_bool(value, config.pf_dn);
            }
            else if (key == "pf_att") {
                config.pf_att = parse_bool(value, config.pf_att);
            }
            else if (key == "pf_moe") {
                config.pf_moe = parse_bool(value, config.pf_moe);
            }
            else if (key == "pf_prof") {
                config.pf_prof = parse_bool(value, config.pf_prof);
            }
            else if (key == "pf_ring") {
                config.pf_ring = int(parse_number(value, (std::uint64_t)config.pf_ring));
            }
            else if (key == "pf_ring_budget_mb") {
                config.pf_ring_budget_mb = int(parse_number(value, (std::uint64_t)config.pf_ring_budget_mb));
            }
            else if (key == "pf_stream_min") {
                config.pf_stream_min = int(parse_number(value, (std::uint64_t)config.pf_stream_min));
            }
            else if (key == "prefill_chunk") {
                config.prefill_chunk = int(parse_number(value, (std::uint64_t)config.prefill_chunk));
            }
            else if (key == "prefill_block") {
                config.prefill_block = int(parse_number(value, (std::uint64_t)config.prefill_block));
            }
            else if (key == "batch_prefill") {
                config.batch_prefill = int(parse_number(value, (std::uint64_t)(config.batch_prefill < 0 ? 0 : (unsigned)config.batch_prefill)));
                if (value == "auto" || value.empty()) config.batch_prefill = -1;
            }
            else if (key == "ckpt_every") {
                config.ckpt_every = int(parse_number(value, (std::uint64_t)config.ckpt_every));
            }
            else if (key == "ckpt_mb") {
                config.ckpt_mb = parse_number(value, config.ckpt_mb);
            }
            else if (key == "ckpt_file") {
                config.ckpt_file = value;
            }
            else if (key == "nancheck") {
                config.nancheck = int(parse_number(value, (std::uint64_t)config.nancheck));
            }
            else if (key == "dbg_res") {
                config.dbg_res = int(parse_number(value, (std::uint64_t)config.dbg_res));
            }
            else if (key == "debug_layer32") {
                config.debug_layer32 = int(parse_number(value, (std::uint64_t)config.debug_layer32));
            }
            else if (key == "nl_thresh") {
                config.nl_thresh = int(parse_number(value, (std::uint64_t)config.nl_thresh));
            }
            else if (key == "mv_minblk") {
                config.mv_minblk = int(parse_number(value, (std::uint64_t)config.mv_minblk));
            }
        }
    }

    config.expert_pct =
        std::min(config.expert_pct, 100u);

    config.checkpoint_pct =
        std::min(config.checkpoint_pct, 100u);

    return config;
}

}}
