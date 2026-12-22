// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Unsplit Lossless BF16 Spine Packer for kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4.
// Copies every tensor from upstream google/cellgemma-e4b that is NOT quantized in cellgemma_e4b_wht128_hlut4.hlut4
// (embed_tokens, embed_tokens_per_layer, PLE projections, all 211 RMSNorms, layer_scalars, and any BF16-kept layers)
// into a single 100% unsplit Safetensors file (model_spine_bf16.safetensors) with byte-exact fidelity.
#include "../src/cg_hlut4.hpp"
#include "../src/cg_json.hpp"
#include "../src/cg_safetensors.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace cellgemma;

int main(int argc, char** argv) {
    std::string upstream_dir = "./upstream";
    std::string hlut4_path   = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    std::string out_path     = "./weights/model_spine_bf16.safetensors";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--upstream" && i + 1 < argc) upstream_dir = argv[++i];
        else if (a == "--hlut4" && i + 1 < argc) hlut4_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    SafeTensorsShards sh;
    sh.open_dir(upstream_dir);
    Hlut4ArchiveFileV2 h4;
    h4.open(hlut4_path);

    std::vector<std::string> keep;
    for (const auto& kv : sh.all()) {
        if (!h4.has(kv.first)) keep.push_back(kv.first);
    }
    std::sort(keep.begin(), keep.end());

    // Build exact Safetensors header
    JsonValue hdr = JsonValue::object();
    JsonValue meta = JsonValue::object();
    meta["format"] = "pt";
    meta["upstream_model"] = "google/cellgemma-e4b";
    meta["companion_hlut4"] = "cellgemma_e4b_wht128_hlut4.hlut4";
    meta["license"] = "apache-2.0";
    hdr["__metadata__"] = std::move(meta);

    uint64_t cur_off = 0;
    for (const auto& name : keep) {
        const auto& tv = sh.at(name);
        JsonValue entry = JsonValue::object();
        entry["dtype"] = tv.dtype;
        JsonValue shp = JsonValue::array();
        for (int64_t d : tv.shape) shp.arr_val.push_back(d);
        entry["shape"] = std::move(shp);
        JsonValue offs = JsonValue::array();
        offs.arr_val.push_back(int64_t(cur_off));
        cur_off += uint64_t(tv.nbytes);
        offs.arr_val.push_back(int64_t(cur_off));
        entry["data_offsets"] = std::move(offs);
        hdr[name] = std::move(entry);
    }

    std::string hdr_s = hdr.dumps_compact();
    while ((8u + hdr_s.size()) % 64u != 0u) hdr_s.push_back(' ');
    const uint64_t hdr_len = uint64_t(hdr_s.size());

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to open " + out_path);
    out.write(reinterpret_cast<const char*>(&hdr_len), 8);
    out.write(hdr_s.data(), std::streamsize(hdr_s.size()));

    for (const auto& name : keep) {
        const auto& tv = sh.at(name);
        out.write(reinterpret_cast<const char*>(tv.data), std::streamsize(tv.nbytes));
        if (!out) throw std::runtime_error("Write failed on tensor " + name);
    }
    out.flush();

    std::printf("[PACK-SPINE] Wrote %s: %zu lossless BF16 tensors (%.3f GiB, excluded %zu HLUT4 tensors)\n",
                out_path.c_str(), keep.size(), double(cur_off) / 1073741824.0, h4.num_tensors());
    return 0;
}
