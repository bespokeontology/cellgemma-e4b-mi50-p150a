// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Quick Bring-Up Verification for Suites 02, 03, 04, 06 + Live Panobinostat & MYC Generation.
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

int main(int argc, char** argv) {
    std::string upstream = "./upstream";
    bool run_hlut4_kl = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--hlut4-kl") run_hlut4_kl = true;
        else upstream = a;
    }

    ModelConfig::verify_config_json(upstream + "/config.json");
    CellGemmaTokenizer tok;
    tok.load(upstream + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream + "/controls_sample.json");
    const JsonValue kg = JsonParser::parse_file(upstream + "/kg_sentences.json");

    // 1. Suite 02 check: single-token gene encoding + Panobinostat prompt
    std::printf("\n=== SUITE 02: TOKENIZER & PROMPT CHECK ===\n");
    const char* key_genes[] = {"HLA-B","TNF","JAK1","JAK2","TYK2","STAT1","STAT3","IL17A","IL17F","IL23R","RORC","IFNG","IL6"};
    bool s2_ok = true;
    for (const char* g : key_genes) {
        auto ids = tok.encode(g);
        if (ids.size() != 1) { s2_ok = false; std::printf("  FAIL gene %s -> %zu tokens\n", g, ids.size()); }
        else std::printf("  gene %-6s -> 1 token (id=%d, roundtrip='%s')\n", g, ids[0], tok.decode(ids, false).c_str());
    }
    ExpressionDecoder dec_tahoe, dec_k562;
    dec_tahoe.load(upstream, "tahoe");
    dec_k562.load(upstream, "k562");
    const auto cell_tahoe = load_control_cell(controls, "tahoe", 0, dec_tahoe);
    int single_tok_cnt = 0;
    for (const auto& g : cell_tahoe.genes) {
        if (tok.encode(g).size() == 1) ++single_tok_cnt;
    }
    std::printf("  tahoe genes single-token: %d / %zu (%.2f%%)\n",
                single_tok_cnt, cell_tahoe.genes.size(), 100.0 * single_tok_cnt / double(cell_tahoe.genes.size()));

    const std::string pano_body = build_stage1_prompt_body(
        format_small_molecule_perturbation("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5"),
        cell_tahoe.genes, cell_tahoe.ctrl_expr, cell_tahoe.baseline);
    const std::string pano_wire = wrap_gemma4_turn(pano_body);
    const auto pano_ids = tok.encode(pano_wire);
    const std::string pano_rt = tok.decode(pano_ids, false);
    const bool rt_exact = (pano_rt == pano_wire);
    std::printf("  Panobinostat wire: %zu bytes -> %zu tokens (bos=%d, sot=%d, roundtrip_exact=%d)\n",
                pano_wire.size(), pano_ids.size(), pano_ids[0], pano_ids[1], int(rt_exact));
    if (!s2_ok || !rt_exact || pano_ids[0] != ModelConfig::kBosTokenId || pano_ids[1] != ModelConfig::kSotTokenId) {
        std::printf("SUITE 02 FAILED\n");
        return 1;
    }

    // 2. Suite 06 check: all 13 decoders vs FP64 reference + non-negativity
    std::printf("\n=== SUITE 06: STAGE-2 EXPRESSION DECODERS (ALL 13) ===\n");
    double max_abs_dec = 0.0;
    double min_pred_expr = 1e30;
    int dec_cnt = 0;
    for (const auto& e : fs::directory_iterator(upstream + "/decoders")) {
        if (!e.is_directory()) continue;
        ExpressionDecoder dec;
        dec.load(upstream, e.path().filename().string());
        ++dec_cnt;
        for (float ctrl : {0.0f, 1e-4f, 0.5f, 2.5f, 10.0f}) {
            for (float x : {-1000.0f, -50.0f, -1.0f, -1e-4f, 0.0f, 1e-4f, 1.0f, 100.0f}) {
                const float d32 = ExpressionDecoder::soft_clamp_f32(x, ctrl);
                const double d64 = ExpressionDecoder::soft_clamp_f64(double(x), double(ctrl));
                max_abs_dec = std::max(max_abs_dec, std::fabs(double(d32) - d64));
                min_pred_expr = std::min(min_pred_expr, double(ctrl) + double(d32));
            }
        }
        const float f13[13] = {1.0f, 3.0f, 25.0f, 18.0f, 0,0,0,0,0,0,0,1.0f, 1.75f};
        const float y32 = dec.eval_one_f32(f13);
        const double y64 = dec.eval_one_f64(f13);
        max_abs_dec = std::max(max_abs_dec, std::fabs(double(y32) - y64));
    }
    std::printf("  decoders=%d max_abs_diff_f32_vs_f64=%.3e min_predicted_expr=%.3e\n",
                dec_cnt, max_abs_dec, min_pred_expr);
    if (dec_cnt != 13 || max_abs_dec > 1e-5 || min_pred_expr < 0.0) {
        std::printf("SUITE 06 FAILED\n");
        return 1;
    }

    // 3. Suite 03 check: MI50 BF16 vs independent FP32 CPU reference (42 layers + logits!)
    std::printf("\n=== SUITE 03: MI50 BF16 VS CPU FP32 REFERENCE (42 LAYERS + LOGITS) ===\n");
    mi50::Mi50RuntimeConfig bcfg;
    bcfg.upstream_dir = upstream;
    bcfg.mode = mi50::RuntimeMode::Bf16;
    bcfg.device_id = 0;
    mi50::Mi50Runtime rt_bf16(bcfg);

    std::vector<int32_t> short_toks(pano_ids.begin(), pano_ids.begin() + std::min<size_t>(16, pano_ids.size()));
    const auto par = rt_bf16.verify_against_cpu_fp32_ref(short_toks);
    for (int idx : {0, 4, 5, 22, 23, 24, 29, 40, 41}) {
        const auto& r = par.layers[size_t(idx)];
        std::printf("  L%02d (%s, shared=%d): cos=%.8f max_abs=%.4e\n",
                    r.layer_idx, r.is_full ? "full   " : "sliding", int(r.is_kv_shared), r.cosine, r.max_abs_diff);
    }
    std::printf("  MIN_SINGLE_LAYER_COS=%.8f MIN_CHAINED_COS=%.8f FINAL_LOGITS_COS=%.8f top1=(gpu=%d cpu=%d)\n",
                par.min_single_layer_cosine, par.min_chained_layer_cosine, par.final_logits_cosine, par.gpu_top1, par.cpu_top1);
    for (const auto& r : par.layers) {
        if (r.cosine < 0.99999) {
            std::printf("  [BELOW 0.99999] L%02d (%s, shared=%d): cos=%.8f max_abs=%.4e\n",
                        r.layer_idx, r.is_full ? "full" : "sliding", int(r.is_kv_shared), r.cosine, r.max_abs_diff);
        }
    }
    if (par.min_single_layer_cosine < 0.99995 || par.gpu_top1 != par.cpu_top1) {
        std::printf("SUITE 03 FAILED\n");
        return 1;
    }

    // 4. Live Stage-1 + Stage-2 generation smoke on Panobinostat @ 0.5 uM (greedy T=0.0, 256 tokens)
    std::printf("\n=== LIVE BIOLOGICAL GENERATION SMOKE (PANOBINOSTAT @ 0.5 uM, MI50 BF16) ===\n");
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_new_tokens = 256;
    auto gen = rt_bf16.generate(pano_ids, sp);
    const std::string out_txt = tok.decode(gen.generated_ids, true);
    const auto rec = dec_tahoe.reconstruct(out_txt, cell_tahoe);
    std::printf("  prefill=%.1f ms (%.1f tok/s), decode=%.1f ms (%.2f tok/s, %zu toks)\n",
                gen.prefill_ms, gen.prefill_tok_s, gen.decode_ms, gen.decode_tok_s, gen.generated_ids.size());
    std::printf("  parsed genes: up=%zu down=%zu\n", rec.up_genes.size(), rec.down_genes.size());
    std::printf("  preview: %.240s\n", out_txt.c_str());

    if (run_hlut4_kl) {
        std::printf("\n=== QUICK SUITE 04: FULL-VOCAB FP64 D_KL (BF16 vs WHT128-HLUT4) ===\n");
        std::vector<int32_t> k_toks(pano_ids.begin(), pano_ids.begin() + std::min<size_t>(1024, pano_ids.size()));
        std::vector<std::vector<float>> bf16_logits(k_toks.size());
        rt_bf16.prefill_all_positions(k_toks, [&](int pos, const float* lg) {
            bf16_logits[size_t(pos)].assign(lg, lg + ModelConfig::kVocabSize);
        });
        mi50::Mi50RuntimeConfig hcfg;
        hcfg.upstream_dir = upstream;
        hcfg.mode = mi50::RuntimeMode::Hlut4;
        hcfg.device_id = 2; // 32GB MI50 GPU[2] or same device
        mi50::Mi50Runtime rt_h4(hcfg);
        double kl_sum = 0.0;
        int top1_eq = 0;
        rt_h4.prefill_all_positions(k_toks, [&](int pos, const float* lg) {
            const float* ref = bf16_logits[size_t(pos)].data();
            kl_sum += compute_kl_divergence_fp64(ref, lg, ModelConfig::kVocabSize);
            int br = 0, bq = 0;
            for (int v = 1; v < ModelConfig::kVocabSize; ++v) {
                if (ref[v] > ref[br]) br = v;
                if (lg[v]  > lg[bq])  bq = v;
            }
            if (br == bq) ++top1_eq;
        });
        const double mean_kl = kl_sum / double(k_toks.size());
        std::printf("  positions=%zu mean_D_KL=%.6f nats top1_match=%d/%zu (%.2f%%)\n",
                    k_toks.size(), mean_kl, top1_eq, k_toks.size(), 100.0 * top1_eq / double(k_toks.size()));
    }
    return 0;
}
