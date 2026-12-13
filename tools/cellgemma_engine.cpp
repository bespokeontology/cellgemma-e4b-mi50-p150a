// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Unified Inference CLI for google/cellgemma-e4b
// Supports --mode mi50-bf16 | mi50-hlut4 | p150 | hybrid with exact Stage-1 Prompt & Stage-2 ExpressionDecoder.
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_json.hpp"
#include "../src/cg_p150_client.hpp"
#include "../src/cg_tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace cellgemma;

int main(int argc, char** argv) {
    std::string mode         = "mi50-bf16";
    std::string upstream_dir = "./upstream";
    std::string hlut4_path   = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    std::string shm_name     = "/cellgemma_p150_ipc";
    std::string dataset      = "tahoe";
    std::string drug_name    = "Panobinostat";
    std::string smiles       = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1";
    std::string conc_um      = "0.5";
    std::string knockdown    = "";
    std::string json_out     = "";
    int device_id            = 0;
    int cell_idx             = 0;
    SamplingParams sp;
    sp.temperature    = 0.0f;
    sp.max_new_tokens = 512;
    sp.seed           = 42ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--upstream" && i + 1 < argc) upstream_dir = argv[++i];
        else if (a == "--hlut4" && i + 1 < argc) hlut4_path = argv[++i];
        else if (a == "--shm" && i + 1 < argc) shm_name = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--dataset" && i + 1 < argc) dataset = argv[++i];
        else if (a == "--cell-idx" && i + 1 < argc) cell_idx = std::atoi(argv[++i]);
        else if (a == "--drug" && i + 1 < argc) drug_name = argv[++i];
        else if (a == "--smiles" && i + 1 < argc) smiles = argv[++i];
        else if (a == "--conc" && i + 1 < argc) conc_um = argv[++i];
        else if (a == "--knockdown" && i + 1 < argc) knockdown = argv[++i];
        else if (a == "--temperature" && i + 1 < argc) sp.temperature = float(std::atof(argv[++i]));
        else if (a == "--max-new-tokens" && i + 1 < argc) sp.max_new_tokens = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) sp.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    CellGemmaTokenizer tok;
    tok.load(upstream_dir + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream_dir + "/controls_sample.json");
    ExpressionDecoder decoder;
    decoder.load(upstream_dir, dataset);
    const auto cell = load_control_cell(controls, dataset, cell_idx, decoder);

    std::string pert_text;
    if (!knockdown.empty()) {
        const JsonValue kg = JsonParser::parse_file(upstream_dir + "/kg_sentences.json");
        pert_text = format_gene_knockdown_perturbation(kg.at(to_upper_ascii(knockdown)).as_string());
    } else {
        pert_text = format_small_molecule_perturbation(drug_name, smiles, conc_um);
    }

    const std::string wire = wrap_gemma4_turn(build_stage1_prompt_body(pert_text, cell.genes, cell.ctrl_expr, cell.baseline));
    const auto prompt_ids = tok.encode(wire);

    mi50::Mi50Runtime::GenerateResult gen;
    double dma_ms = 0.0;
    size_t kv_dma_bytes = 0;

    if (mode == "mi50-bf16" || mode == "mi50-hlut4") {
        mi50::Mi50RuntimeConfig rcfg;
        rcfg.upstream_dir = upstream_dir;
        rcfg.hlut4_path   = hlut4_path;
        rcfg.mode         = (mode == "mi50-hlut4") ? mi50::RuntimeMode::Hlut4 : mi50::RuntimeMode::Bf16;
        rcfg.device_id    = device_id;
        mi50::Mi50Runtime rt(rcfg);
        gen = rt.generate(prompt_ids, sp);
    } else if (mode == "p150") {
        P150Client cli;
        cli.connect(shm_name);
        gen = cli.generate_standalone(prompt_ids, sp);
    } else if (mode == "hybrid") {
        mi50::Mi50RuntimeConfig rcfg;
        rcfg.upstream_dir = upstream_dir;
        rcfg.hlut4_path   = hlut4_path;
        rcfg.mode         = mi50::RuntimeMode::Bf16;
        rcfg.device_id    = device_id;
        mi50::Mi50Runtime rt(rcfg);
        auto snap = rt.export_kv_for_hybrid(prompt_ids);
        kv_dma_bytes = snap.total_kv_bytes();
        P150Client cli;
        cli.connect(shm_name);
        double imp_ms = 0.0;
        gen = cli.generate_hybrid_from_kv(snap, sp, &imp_ms);
        dma_ms = snap.dma_export_ms + imp_ms;
    } else {
        std::fprintf(stderr, "Unknown --mode: %s (expected mi50-bf16|mi50-hlut4|p150|hybrid)\n", mode.c_str());
        return 1;
    }

    const std::string gen_text = tok.decode(gen.generated_ids, true);
    const auto rec = decoder.reconstruct(gen_text, cell);

    // Rank top-20 up and down LFC genes
    std::vector<int> idx(cell.genes.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = int(i);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return rec.predicted_lfc[size_t(a)] > rec.predicted_lfc[size_t(b)];
    });

    JsonValue out = JsonValue::object();
    out["mode"] = mode;
    out["dataset"] = dataset;
    out["cell_idx"] = cell_idx;
    out["prompt_tokens"] = gen.prompt_tokens;
    out["generated_tokens"] = int64_t(gen.generated_ids.size());
    out["prefill_ms"] = gen.prefill_ms;
    out["decode_ms"] = gen.decode_ms;
    out["prefill_tok_s"] = gen.prefill_tok_s;
    out["decode_tok_s"] = gen.decode_tok_s;
    if (kv_dma_bytes > 0) {
        out["hybrid_kv_dma_bytes"] = int64_t(kv_dma_bytes);
        out["hybrid_kv_dma_ms"] = dma_ms;
    }
    out["num_up_genes"] = int64_t(rec.up_genes.size());
    out["num_down_genes"] = int64_t(rec.down_genes.size());
    out["stage1_text"] = gen_text;

    JsonValue top_up = JsonValue::array();
    for (int k = 0; k < std::min<int>(20, int(idx.size())); ++k) {
        const int gi = idx[size_t(k)];
        JsonValue r = JsonValue::object();
        r["gene"] = cell.genes[size_t(gi)];
        r["lfc"] = double(rec.predicted_lfc[size_t(gi)]);
        r["residual"] = double(rec.residual_vec[size_t(gi)]);
        r["pred_expr"] = double(rec.predicted_expr[size_t(gi)]);
        top_up.arr_val.push_back(std::move(r));
    }
    JsonValue top_dn = JsonValue::array();
    for (int k = 0; k < std::min<int>(20, int(idx.size())); ++k) {
        const int gi = idx[idx.size() - 1u - size_t(k)];
        JsonValue r = JsonValue::object();
        r["gene"] = cell.genes[size_t(gi)];
        r["lfc"] = double(rec.predicted_lfc[size_t(gi)]);
        r["residual"] = double(rec.residual_vec[size_t(gi)]);
        r["pred_expr"] = double(rec.predicted_expr[size_t(gi)]);
        top_dn.arr_val.push_back(std::move(r));
    }
    out["top_up_lfc"] = std::move(top_up);
    out["top_down_lfc"] = std::move(top_dn);

    if (!json_out.empty()) {
        std::ofstream f(json_out, std::ios::binary | std::ios::trunc);
        f << out.dumps_pretty(2) << "\n";
    }
    std::printf("[CELLGEMMA] mode=%s prompt=%d gen=%zu prefill=%.1f tok/s decode=%.2f tok/s up=%zu down=%zu\n",
                mode.c_str(), gen.prompt_tokens, gen.generated_ids.size(),
                gen.prefill_tok_s, gen.decode_tok_s, rec.up_genes.size(), rec.down_genes.size());
    std::printf("  stage1 preview: %.200s\n", gen_text.c_str());
    return 0;
}
