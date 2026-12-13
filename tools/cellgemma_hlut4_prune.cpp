// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 CGH4V002 Layer-Sensitivity Pruner: copies a calibrated WHT128-HLUT4 archive
// while excluding specified sensitive layers (e.g. L41 with layer_scalar=10.4375 or edge layers)
// so those layers remain lossless BF16 in model_spine_bf16.safetensors.
#include "../src/cg_hlut4.hpp"
#include "../src/cg_json.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace cellgemma;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <in.hlut4> <out.hlut4> <comma_separated_layer_indices> [--exclude-down-only]\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    const std::string list_str = argv[3];
    bool down_only = false;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--exclude-down-only") down_only = true;
    }

    std::set<int> excl;
    {
        std::stringstream ss(list_str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) excl.insert(std::atoi(tok.c_str()));
        }
    }

    Hlut4ArchiveFileV2 in;
    in.open(in_path);
    Hlut4ArchiveWriterV2 out;
    int kept = 0, dropped = 0;

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        const bool is_ex = (excl.count(l) > 0);
        const char* suffixes[] = {
            ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight", ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"
        };
        for (const char* suf : suffixes) {
            const std::string nm = p + suf;
            if (!in.has(nm)) continue;
            const bool is_down = (std::string(suf) == ".mlp.down_proj.weight");
            if (is_ex && (!down_only || is_down)) { ++dropped; continue; }
            const auto& e = in.at(nm);
            Hlut4MatrixV2 m;
            m.rows = e.rows;
            m.cols = e.cols;
            m.group_size = e.group_size;
            m.codebook = e.codebook;
            m.mean_sqnr_db = e.sqnr_db;
            m.hess_sqnr_db = e.hess_sqnr_db;
            m.nibbles.assign(e.nibbles, e.nibbles + e.nib_bytes);
            m.scales_f16.assign(e.scales_f16, e.scales_f16 + (e.sc_bytes / 2u));
            out.add_matrix(nm, m);
            ++kept;
        }
    }

    JsonValue meta = JsonValue::object();
    meta["pruned_from"] = in_path;
    meta["excluded_layers"] = list_str;
    meta["exclude_down_only"] = down_only;
    meta["kept_matrices"] = kept;
    meta["dropped_to_bf16"] = dropped;
    out.write(out_path, meta);
    std::printf("[HLUT4-PRUNE] %s -> %s (kept=%d mats, dropped_to_bf16=%d, %.3f GiB)\n",
                in_path.c_str(), out_path.c_str(), kept, dropped, double(out.payload_bytes()) / 1073741824.0);
    return 0;
}
