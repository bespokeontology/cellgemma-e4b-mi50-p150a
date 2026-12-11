// SPDX-License-Identifier: Apache-2.0
// Rule-0 Pure-C++17 Safetensors Header, Tokenizer, Decoder & Config Inspector for google/cellgemma-e4b.
#include "../src/cg_json.hpp"
#include "../src/cg_safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::string shape_str(const std::vector<int64_t>& sh) {
    std::string s = "[";
    for (size_t i = 0; i < sh.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(sh[i]);
    }
    s += "]";
    return s;
}

void inspect_tokenizer_json(const std::string& path) {
    std::printf("\n=== TOKENIZER INSPECTION (%s) ===\n", path.c_str());
    const JsonValue tok = JsonParser::parse_file(path);
    for (const char* k : {"normalizer", "pre_tokenizer", "post_processor", "decoder"}) {
        if (tok.has(k)) {
            std::printf("  %s: %s\n", k, tok.at(k).dumps_compact().c_str());
        }
    }
    if (tok.has("added_tokens")) {
        const auto& at = tok.at("added_tokens").arr_val;
        std::printf("  added_tokens count: %zu\n", at.size());
        int shown = 0;
        for (const auto& t : at) {
            const int64_t id = t.at("id").as_int();
            const std::string& content = t.at("content").as_string();
            const bool sp = t.at("special").as_bool();
            if (sp || shown < 25 || id >= 262000) {
                if (shown < 35 || content == "<turn|>" || content == "<|turn>" || content == "<bos>" ||
                    content == "<eos>" || content == "TNF" || content == "HLA-B" || content == "JAK1" ||
                    content == "+TNF" || content == "-TNF") {
                    std::printf("    added[%lld] special=%d norm=%d lstrip=%d rstrip=%d '%s'\n",
                                (long long)id, int(sp), int(t.at("normalized").as_bool()),
                                int(t.at("lstrip").as_bool()), int(t.at("rstrip").as_bool()), content.c_str());
                    ++shown;
                }
            }
        }
    }
    if (tok.has("model")) {
        const auto& m = tok.at("model");
        std::printf("  model.type: %s\n", m.has("type") ? m.at("type").as_string().c_str() : "?");
        for (const auto& kv : m.obj_val) {
            if (kv.first == "vocab" || kv.first == "merges") {
                std::printf("  model.%s: size=%zu\n", kv.first.c_str(),
                            kv.second.is_object() ? kv.second.obj_val.size() : kv.second.arr_val.size());
            } else {
                std::printf("  model.%s: %s\n", kv.first.c_str(), kv.second.dumps_compact().c_str());
            }
        }
        if (m.has("vocab") && m.at("vocab").is_object()) {
            const auto& v = m.at("vocab").obj_val;
            const char* probes[] = {
                "HLA-B", "\xe2\x96\x81HLA-B", "TNF", "\xe2\x96\x81TNF", "JAK1", "\xe2\x96\x81JAK1",
                "JAK2", "TYK2", "STAT1", "\xe2\x96\x81STAT1", "STAT3", "IL17A", "IL17F",
                "IL23R", "RORC", "IFNG", "IL6", "+TNF", "-TNF", "\xe2\x96\x81+TNF", "\xe2\x96\x81-TNF",
                "+", "-", "\xe2\x96\x81+", "\xe2\x96\x81-", "<turn|>", "<|turn>", "<bos>", "<eos>",
                "<0x0A>", "\n", "\xe2\x96\x81"
            };
            std::printf("  vocab probes:\n");
            for (const char* p : probes) {
                auto it = v.find(p);
                if (it != v.end()) {
                    std::printf("    vocab['%s'] = %lld\n", p, (long long)it->second.as_int());
                } else {
                    std::printf("    vocab['%s'] = <ABSENT>\n", p);
                }
            }
        }
    }
}

void inspect_decoders(const std::string& dec_root) {
    std::printf("\n=== STAGE-2 EXPRESSION DECODERS (%s) ===\n", dec_root.c_str());
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dec_root)) {
        if (e.is_directory()) names.push_back(e.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string dir = dec_root + "/" + names[i];
        const JsonValue cfg = JsonParser::parse_file(dir + "/config.json");
        SafeTensorsFile sf;
        sf.open(dir + "/model.safetensors");
        const JsonValue md = JsonParser::parse_file(dir + "/mean_delta_global.json");
        std::printf("  decoder[%-10s] cfg=%s tensors=%zu mean_deltas=%zu\n",
                    names[i].c_str(), cfg.dumps_compact().c_str(), sf.num_tensors(), md.obj_val.size());
        if (i == 0 || names[i] == "tahoe") {
            std::vector<std::string> tnames;
            for (const auto& kv : sf.all()) tnames.push_back(kv.first);
            std::sort(tnames.begin(), tnames.end());
            for (const auto& tn : tnames) {
                const auto& tv = sf.at(tn);
                std::printf("      %-32s %-4s %s (%zu B)\n",
                            tn.c_str(), tv.dtype.c_str(), shape_str(tv.shape).c_str(), tv.nbytes);
            }
        }
    }
}

void inspect_controls_and_kg(const std::string& upstream_dir) {
    std::printf("\n=== CONTROLS & KG SENTENCES ===\n");
    const JsonValue ctrl = JsonParser::parse_file(upstream_dir + "/controls_sample.json");
    for (const auto& kv : ctrl.obj_val) {
        const auto& ds = kv.second;
        const size_t ng = ds.has("genes") ? ds.at("genes").arr_val.size() : 0;
        const size_t nc = ds.has("cells") ? ds.at("cells").arr_val.size() : 0;
        std::string extra;
        if (ds.has("cell_line")) extra += " cell_line=" + ds.at("cell_line").as_string();
        if (ds.has("cell_type")) extra += " cell_type=" + ds.at("cell_type").as_string();
        std::printf("  controls[%-12s]: genes=%zu cells=%zu%s\n", kv.first.c_str(), ng, nc, extra.c_str());
    }
    const JsonValue kg = JsonParser::parse_file(upstream_dir + "/kg_sentences.json");
    std::printf("  kg_sentences total genes: %zu\n", kg.obj_val.size());
    for (const char* g : {"MYC", "TNF", "JAK1", "JAK2", "TYK2", "STAT1", "STAT3", "IL17A", "IL17F", "IL23R", "RORC", "IFNG", "IL6", "HLA-B"}) {
        if (kg.has(g)) {
            const std::string& s = kg.at(g).as_string();
            std::printf("    kg[%-6s]: PRESENT (len=%zu bytes, preview='%.60s')\n", g, s.size(), s.c_str());
        } else {
            std::printf("    kg[%-6s]: ABSENT\n", g);
        }
    }
}

void inspect_main_shards(const std::string& upstream_dir) {
    std::printf("\n=== MAIN SAFETENSORS HEADERS (%s) ===\n", upstream_dir.c_str());
    SafeTensorsShards sh;
    sh.open_dir(upstream_dir);
    std::printf("  shards=%zu tensors=%zu total_bytes=%.3f GiB\n",
                sh.num_shards(), sh.num_tensors(), double(sh.total_bytes()) / 1073741824.0);

    // Inspect key global tensors and representative layers (0, 5, 22, 23, 24, 29, 41)
    const char* key_tensors[] = {
        "model.embed_tokens.weight",
        "model.embed_tokens_per_layer.weight",
        "model.per_layer_model_projection.weight",
        "model.per_layer_projection_norm.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.per_layer_input_gate.weight",
        "model.layers.0.per_layer_projection.weight",
        "model.layers.0.post_per_layer_input_norm.weight",
        "model.layers.0.layer_scalar",
        "model.layers.5.self_attn.q_proj.weight",
        "model.layers.5.self_attn.k_proj.weight",
        "model.layers.5.self_attn.v_proj.weight",
        "model.layers.5.self_attn.o_proj.weight",
        "model.layers.22.self_attn.k_proj.weight",
        "model.layers.23.self_attn.k_proj.weight",
        "model.layers.24.self_attn.q_proj.weight",
        "model.layers.29.self_attn.q_proj.weight",
        "model.layers.41.self_attn.q_proj.weight",
        "model.layers.41.layer_scalar"
    };
    for (const char* name : key_tensors) {
        if (sh.has(name)) {
            const auto& tv = sh.at(name);
            std::printf("  %-46s %-4s %-16s shard=%d\n",
                        name, tv.dtype.c_str(), shape_str(tv.shape).c_str(), tv.shard_idx);
        } else {
            std::printf("  %-46s <MISSING>\n", name);
        }
    }

    // Verify exact KV-sharing indices across all 42 layers!
    std::printf("\n  Layer-by-layer KV presence & layer_scalar audit:\n");
    int stored_sliding = 0, stored_full = 0, shared_sliding = 0, shared_full = 0;
    for (int l = 0; l < 42; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        const bool has_k = sh.has(p + ".self_attn.k_proj.weight");
        const bool has_v = sh.has(p + ".self_attn.v_proj.weight");
        const auto& qtv = sh.at(p + ".self_attn.q_proj.weight");
        const int64_t hd = qtv.shape[0] / 8;
        const bool is_full = (hd == 512);
        if (has_k) { if (is_full) ++stored_full; else ++stored_sliding; }
        else       { if (is_full) ++shared_full; else ++shared_sliding; }
        const auto& sc = sh.at(p + ".layer_scalar");
        float sc_v = (sc.dtype == "BF16") ? bf16_to_f32(sc.as_bf16()[0]) : sc.as_f32()[0];
        const auto& ln = sh.at(p + ".input_layernorm.weight");
        double ln_mean = 0.0;
        for (int i = 0; i < 2560; ++i) ln_mean += bf16_to_f32(ln.as_bf16()[i]);
        ln_mean /= 2560.0;
        std::printf("    L%02d: type=%-7s hd=%3lld has_k=%d has_v=%d layer_scalar=%8.5f in_norm_mean=%7.4f\n",
                    l, is_full ? "full" : "sliding", (long long)hd, int(has_k), int(has_v), sc_v, ln_mean);
    }
    std::printf("  SUMMARY: stored_sliding=%d stored_full=%d shared_sliding=%d shared_full=%d\n",
                stored_sliding, stored_full, shared_sliding, shared_full);
}

} // namespace

int main(int argc, char** argv) {
    std::string dir = "./upstream";
    bool skip_shards = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--skip-shards") skip_shards = true;
        else dir = a;
    }
    inspect_tokenizer_json(dir + "/tokenizer.json");
    inspect_decoders(dir + "/decoders");
    inspect_controls_and_kg(dir);
    if (!skip_shards) inspect_main_shards(dir);
    return 0;
}
