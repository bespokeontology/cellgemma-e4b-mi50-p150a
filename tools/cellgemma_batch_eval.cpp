// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Batch Evaluation & Measure-Theoretic Kolmogorov Distributional Study Runner for google/cellgemma-e4b.
// Reads structured JSON task manifests from disk (or runs the comprehensive cross-dataset benchmark suite
// drawn from bundled controls_sample.json, kg_sentences.json, and all 13 decoders/*/), executes greedy T=0.0
// + multi-seed Monte Carlo T=0.7 ensembles with 24-layer KV prefill reuse, and emits exact FP64 D_KS, W_1,
// CVaR_0.96, symmetric D_KL, kurtosis/skewness, and pairwise orthogonality JSON + Markdown reports.
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_json.hpp"
#include "../src/cg_p150_client.hpp"
#include "../src/cg_stats.hpp"
#include "../src/cg_tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

namespace {

struct EvalTask {
    std::string id;
    std::string group;     // e.g. "small_molecule_tahoe", "crispr_k562", "custom"
    std::string dataset;   // decoder & control dataset ("tahoe" or "k562")
    int cell_idx = 0;
    std::string pert_text;
};

struct EvalResult {
    EvalTask task;
    int prompt_tokens = 0;
    double prefill_ms = 0.0;
    double prefill_tok_s = 0.0;
    double mean_decode_tok_s = 0.0;

    // Greedy (T=0.0)
    int greedy_tokens = 0;
    int greedy_up = 0;
    int greedy_down = 0;
    std::string greedy_stage1_preview;
    std::string greedy_stage1_full;
    std::vector<float> greedy_lfc;
    std::vector<float> greedy_res;
    DistributionalSummary greedy_lfc_stats;
    DistributionalSummary greedy_res_stats;

    // Monte Carlo Ensemble (N seeds @ T=0.7)
    int mc_seeds = 0;
    double mc_mean_tokens = 0.0;
    double mc_mean_up = 0.0;
    double mc_mean_down = 0.0;
    double mc_mean_seed_cvar96 = 0.0;
    double mc_std_seed_cvar96 = 0.0;
    double mc_mean_seed_kurtosis = 0.0;
    double mc_mean_interseed_dks = 0.0;
    double mc_mean_interseed_pearson = 0.0;
    std::vector<float> mc_mean_lfc;
    std::vector<float> mc_mean_res;
    DistributionalSummary mc_ens_lfc_stats;
    DistributionalSummary mc_ens_res_stats;
    PairwiseKolmogorovMetrics greedy_vs_mc;

    std::vector<std::pair<std::string, double>> top_up_genes;
    std::vector<std::pair<std::string, double>> top_down_genes;
};

std::vector<EvalTask> build_default_tasks(const JsonValue& kg) {
    std::vector<EvalTask> tasks;
    auto add_drug = [&](const std::string& id, const std::string& name, const std::string& sm, const std::string& conc, int cidx = 0) {
        tasks.push_back({id, "small_molecule_tahoe", "tahoe", cidx, format_small_molecule_perturbation(name, sm, conc)});
    };
    auto add_ko = [&](const std::string& id, const std::string& gene, int cidx = 0) {
        const std::string g = to_upper_ascii(gene);
        if (kg.has(g)) {
            tasks.push_back({id, "crispr_k562", "k562", cidx, format_gene_knockdown_perturbation(kg.at(g).as_string())});
        }
    };

    // Orthogonal small-molecule perturbation panel (tahoe A549 single-cell control)
    add_drug("tahoe_panobinostat",  "Panobinostat",  "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5", 0);
    add_drug("tahoe_trametinib",    "Trametinib",    "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "0.5", 0);
    add_drug("tahoe_upadacitinib",  "Upadacitinib",  "CC[C@@H]1CN(C(=O)NCC(F)(F)F)C[C@@H]1c1cnc2cnc3[nH]ccc3n12", "1.0", 0);
    add_drug("tahoe_tofacitinib",   "Tofacitinib",   "C[C@@H]1CCN(C(=O)CC#N)C[C@@H]1N(C)c1ncnc2[nH]ccc12", "1.0", 0);
    add_drug("tahoe_methotrexate",  "Methotrexate",  "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1", "1.0", 0);
    add_drug("tahoe_calcitriol",    "Calcitriol",    "C=C1CC[C@H](O)C/C1=C\\C=C1/CCC[C@]2(C)[C@H]1CC[C@@H]2[C@H](C)CCCC(C)(C)O", "0.1", 0);
    add_drug("tahoe_menadione",     "Menadione",     "CC1=CC(=O)c2ccccc2C1=O", "5.0", 0);
    add_drug("tahoe_dexamethasone", "Dexamethasone", "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO", "1.0", 0);

    // Orthogonal CRISPR genetic knockdown panel (k562 Perturb-seq control + kg_sentences.json)
    add_ko("k562_MYC_ko",   "MYC",   0);
    add_ko("k562_TNF_ko",   "TNF",   0);
    add_ko("k562_JAK1_ko",  "JAK1",  0);
    add_ko("k562_TYK2_ko",  "TYK2",  0);
    add_ko("k562_STAT3_ko", "STAT3", 0);
    add_ko("k562_IL4R_ko",  "IL4R",  0);
    add_ko("k562_ERAP1_ko", "ERAP1", 0);
    add_ko("k562_IL23R_ko", "IL23R", 0);

    return tasks;
}

void append_manifest_tasks(const std::string& path, const JsonValue& kg, std::vector<EvalTask>& tasks) {
    if (!fs::is_regular_file(path)) return;
    const JsonValue j = JsonParser::parse_file(path);
    const auto& arr = j.is_array() ? j.arr_val : j.at("tasks").arr_val;
    for (const auto& it : arr) {
        EvalTask t;
        t.id = it.at("id").as_string();
        t.group = it.has("group") ? it.at("group").as_string() : "custom";
        t.dataset = it.has("dataset") ? it.at("dataset").as_string() : "tahoe";
        t.cell_idx = it.has("cell_idx") ? int(it.at("cell_idx").as_int()) : 0;
        if (it.has("perturbation_text")) {
            t.pert_text = it.at("perturbation_text").as_string();
        } else if (it.has("target_gene")) {
            const std::string g = to_upper_ascii(it.at("target_gene").as_string());
            t.pert_text = format_gene_knockdown_perturbation(kg.at(g).as_string());
        } else {
            t.pert_text = format_small_molecule_perturbation(
                it.at("drug_name").as_string(),
                it.at("smiles").as_string(),
                it.has("concentration_um") ? it.at("concentration_um").as_string() : "1.0");
        }
        tasks.push_back(std::move(t));
    }
}

JsonValue dist_to_json(const DistributionalSummary& s) {
    JsonValue o = JsonValue::object();
    o["n"] = s.n;
    o["nnz_residual"] = s.nnz_residual;
    o["mean"] = s.mean;
    o["stddev"] = s.stddev;
    o["skewness"] = s.skewness;
    o["excess_kurtosis"] = s.excess_kurtosis;
    o["l1_norm"] = s.l1_norm;
    o["l2_norm"] = s.l2_norm;
    o["var_96_abs"] = s.var_96_abs;
    o["cvar_96_abs"] = s.cvar_96_abs;
    o["cvar_96_pos"] = s.cvar_96_pos;
    o["cvar_96_neg"] = s.cvar_96_neg;
    o["p99_abs"] = s.p99_abs;
    o["max_abs"] = s.max_abs;
    return o;
}

JsonValue pair_to_json(const PairwiseKolmogorovMetrics& m) {
    JsonValue o = JsonValue::object();
    o["d_ks_global"] = m.d_ks_global;
    o["w1_global"] = m.w1_global;
    o["d_ks_tail4"] = m.d_ks_tail4;
    o["w1_tail4"] = m.w1_tail4;
    o["sym_d_kl"] = m.sym_d_kl;
    o["pearson_r"] = m.pearson_r;
    o["spearman_rho"] = m.spearman_rho;
    o["cvar_96_a"] = m.cvar_96_a;
    o["cvar_96_b"] = m.cvar_96_b;
    o["cvar_96_diff"] = m.cvar_96_diff;
    o["tail4_jaccard"] = m.tail4_jaccard;
    return o;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode         = "mi50-hlut4";
    std::string upstream_dir = "./upstream";
    std::string hlut4_path   = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    std::string manifest     = "";
    std::string out_json     = "./artifacts/batch_eval_results.json";
    std::string out_md       = "./artifacts/batch_eval_tables.md";
    std::string save_lfc_dir = "";
    std::string mc_group     = "";
    std::string shm_name     = "/cellgemma_p150_ipc";
    int device_id            = 0;
    std::vector<int> devices;
    int mc_seeds             = 32;
    int max_new_tokens       = 512;
    uint64_t base_seed       = 1000ULL;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--upstream" && i + 1 < argc) upstream_dir = argv[++i];
        else if (a == "--hlut4" && i + 1 < argc) hlut4_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--out-md" && i + 1 < argc) out_md = argv[++i];
        else if (a == "--save-lfc-dir" && i + 1 < argc) save_lfc_dir = argv[++i];
        else if (a == "--mc-group" && i + 1 < argc) mc_group = argv[++i];
        else if (a == "--shm" && i + 1 < argc) shm_name = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--devices" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok_d;
            while (std::getline(ss, tok_d, ',')) {
                if (!tok_d.empty()) devices.push_back(std::atoi(tok_d.c_str()));
            }
        }
        else if (a == "--mc-seeds" && i + 1 < argc) mc_seeds = std::atoi(argv[++i]);
        else if (a == "--max-new-tokens" && i + 1 < argc) max_new_tokens = std::atoi(argv[++i]);
        else if (a == "--base-seed" && i + 1 < argc) base_seed = std::strtoull(argv[++i], nullptr, 10);
    }
    if (devices.empty()) devices.push_back(device_id);

    const auto t0 = std::chrono::steady_clock::now();
    ModelConfig::verify_config_json(upstream_dir + "/config.json");
    CellGemmaTokenizer tok;
    tok.load(upstream_dir + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream_dir + "/controls_sample.json");
    const JsonValue kg = JsonParser::parse_file(upstream_dir + "/kg_sentences.json");

    // Preload all 13 bundled ExpressionDecoders
    std::unordered_map<std::string, ExpressionDecoder> decoders;
    std::vector<std::string> decoder_names;
    for (const auto& e : fs::directory_iterator(upstream_dir + "/decoders")) {
        if (!e.is_directory()) continue;
        const std::string nm = e.path().filename().string();
        ExpressionDecoder d;
        d.load(upstream_dir, nm);
        decoders.emplace(nm, std::move(d));
        decoder_names.push_back(nm);
    }
    std::sort(decoder_names.begin(), decoder_names.end());

    std::vector<EvalTask> tasks;
    if (!manifest.empty()) {
        append_manifest_tasks(manifest, kg, tasks);
    } else {
        tasks = build_default_tasks(kg);
        append_manifest_tasks("./custom_eval_manifest.json", kg, tasks);
    }

    std::vector<std::unique_ptr<mi50::Mi50Runtime>> mi50_rts;
    std::unique_ptr<P150Client> p150_cli;
    if (mode == "mi50-bf16" || mode == "mi50-hlut4") {
        for (int dev : devices) {
            mi50::Mi50RuntimeConfig rcfg;
            rcfg.upstream_dir = upstream_dir;
            rcfg.hlut4_path   = hlut4_path;
            rcfg.mode         = (mode == "mi50-hlut4") ? mi50::RuntimeMode::Hlut4 : mi50::RuntimeMode::Bf16;
            rcfg.device_id    = dev;
            rcfg.max_context  = 16384;
            rcfg.max_prefill_chunk = 6144;
            mi50_rts.push_back(std::make_unique<mi50::Mi50Runtime>(rcfg));
        }
    } else if (mode == "p150") {
        p150_cli = std::make_unique<P150Client>();
        p150_cli->connect(shm_name);
    } else {
        throw std::runtime_error("Unsupported --mode for batch_eval: " + mode);
    }

    std::printf("[BATCH-EVAL] mode=%s workers=%zu tasks=%zu mc_seeds=%d max_new_tokens=%d decoders=%zu\n",
                mode.c_str(), mi50_rts.empty() ? size_t(1) : mi50_rts.size(),
                tasks.size(), mc_seeds, max_new_tokens, decoders.size());
    std::fflush(stdout);

    std::vector<EvalResult> results(tasks.size());
    std::atomic<size_t> next_ti{0};
    std::mutex print_mtx;

    auto run_worker = [&](size_t worker_idx) {
        while (true) {
            const size_t ti = next_ti.fetch_add(1u);
            if (ti >= tasks.size()) break;
            const auto& tk = tasks[ti];
            const auto& dec = decoders.at(tk.dataset);
            const std::string ctrl_ds = controls.has(tk.dataset) ? tk.dataset : "tahoe";
            const auto cell = load_control_cell(controls, ctrl_ds, tk.cell_idx, dec);
            const std::string wire = wrap_gemma4_turn(
                build_stage1_prompt_body(tk.pert_text, cell.genes, cell.ctrl_expr, cell.baseline));
            const auto prompt_ids = tok.encode(wire);

            EvalResult er;
            er.task = tk;
            er.prompt_tokens = int(prompt_ids.size());
            const int cond_mc = (mc_group.empty() || tk.group == mc_group) ? mc_seeds : 0;
            er.mc_seeds = cond_mc;

            // Build full sampling schedule: [0] = greedy T=0.0, [1..cond_mc] = T=0.7 Monte Carlo seeds
            std::vector<SamplingParams> schedule;
            schedule.reserve(1u + size_t(cond_mc));
            {
                SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_new_tokens = max_new_tokens;
                sp.seed = base_seed;
                schedule.push_back(sp);
            }
            for (int s = 0; s < cond_mc; ++s) {
                SamplingParams sp;
                sp.temperature = 0.7f;
                sp.top_k = 64;
                sp.top_p = 0.95f;
                sp.max_new_tokens = max_new_tokens;
                sp.seed = base_seed + 1u + uint64_t(s);
                schedule.push_back(sp);
            }

            std::vector<mi50::Mi50Runtime::GenerateResult> runs;
            if (!mi50_rts.empty()) {
                runs = mi50_rts[worker_idx]->generate_multi_seed(prompt_ids, schedule);
            } else {
                runs.reserve(schedule.size());
                for (const auto& sp : schedule) runs.push_back(p150_cli->generate_standalone(prompt_ids, sp));
            }

            er.prefill_ms = runs[0].prefill_ms;
            er.prefill_tok_s = runs[0].prefill_tok_s;
            double dec_tps_sum = 0.0;
            for (const auto& r : runs) dec_tps_sum += r.decode_tok_s;
            er.mean_decode_tok_s = dec_tps_sum / double(runs.size());

            // 1. Greedy reconstruction
            const std::string g_txt = tok.decode(runs[0].generated_ids, true);
            const auto g_rec = dec.reconstruct(g_txt, cell);
            er.greedy_tokens = int(runs[0].generated_ids.size());
            er.greedy_up = int(g_rec.up_genes.size());
            er.greedy_down = int(g_rec.down_genes.size());
            er.greedy_stage1_full = g_txt;
            er.greedy_stage1_preview = g_txt.substr(0, std::min<size_t>(220u, g_txt.size()));
            er.greedy_lfc = g_rec.predicted_lfc;
            er.greedy_res = g_rec.residual_vec;
            er.greedy_lfc_stats = summarize_distribution_fp64(er.greedy_lfc, &er.greedy_res);
            er.greedy_res_stats = summarize_distribution_fp64(er.greedy_res, &er.greedy_res);

            // 2. Monte Carlo ensemble reconstruction & seed dispersion
            const size_t n_genes = cell.genes.size();
            std::vector<double> acc_lfc(n_genes, 0.0), acc_res(n_genes, 0.0);
            std::vector<std::vector<float>> seed_lfcs;
            seed_lfcs.reserve(size_t(cond_mc));
            std::vector<double> seed_cvars;
            seed_cvars.reserve(size_t(cond_mc));

            double mc_tok_sum = 0.0, mc_up_sum = 0.0, mc_dn_sum = 0.0, mc_kurt_sum = 0.0;
            for (int s = 0; s < cond_mc; ++s) {
                const auto& r = runs[size_t(1 + s)];
                const std::string stxt = tok.decode(r.generated_ids, true);
                const auto srec = dec.reconstruct(stxt, cell);
                const auto ssum = summarize_distribution_fp64(srec.predicted_lfc, &srec.residual_vec);
                mc_tok_sum += double(r.generated_ids.size());
                mc_up_sum  += double(srec.up_genes.size());
                mc_dn_sum  += double(srec.down_genes.size());
                mc_kurt_sum += ssum.excess_kurtosis;
                seed_cvars.push_back(ssum.cvar_96_abs);
                for (size_t g = 0; g < n_genes; ++g) {
                    acc_lfc[g] += double(srec.predicted_lfc[g]);
                    acc_res[g] += double(srec.residual_vec[g]);
                }
                seed_lfcs.push_back(srec.predicted_lfc);
            }

            er.mc_mean_lfc.resize(n_genes);
            er.mc_mean_res.resize(n_genes);
            if (cond_mc > 0) {
                const double inv_s = 1.0 / double(cond_mc);
                for (size_t g = 0; g < n_genes; ++g) {
                    er.mc_mean_lfc[g] = float(acc_lfc[g] * inv_s);
                    er.mc_mean_res[g] = float(acc_res[g] * inv_s);
                }
                er.mc_mean_tokens = mc_tok_sum * inv_s;
                er.mc_mean_up     = mc_up_sum * inv_s;
                er.mc_mean_down   = mc_dn_sum * inv_s;
                er.mc_mean_seed_kurtosis = mc_kurt_sum * inv_s;

                double cm = 0.0;
                for (double v : seed_cvars) cm += v;
                cm *= inv_s;
                double cv = 0.0;
                for (double v : seed_cvars) cv += (v - cm) * (v - cm);
                er.mc_mean_seed_cvar96 = cm;
                er.mc_std_seed_cvar96  = std::sqrt(cv * inv_s);

                // Sample inter-seed stability across first min(8, cond_mc) pairs
                int np = 0;
                double dks_s = 0.0, r_s = 0.0;
                const int lim = std::min(8, cond_mc);
                for (int a = 0; a < lim; ++a) {
                    for (int b = a + 1; b < lim; ++b) {
                        const auto pm = compare_distributions_fp64(seed_lfcs[size_t(a)], seed_lfcs[size_t(b)]);
                        dks_s += pm.d_ks_global;
                        r_s   += pm.pearson_r;
                        ++np;
                    }
                }
                if (np > 0) {
                    er.mc_mean_interseed_dks = dks_s / double(np);
                    er.mc_mean_interseed_pearson = r_s / double(np);
                }
            } else {
                er.mc_mean_lfc = er.greedy_lfc;
                er.mc_mean_res = er.greedy_res;
            }

            er.mc_ens_lfc_stats = summarize_distribution_fp64(er.mc_mean_lfc, &er.mc_mean_res);
            er.mc_ens_res_stats = summarize_distribution_fp64(er.mc_mean_res, &er.mc_mean_res);
            er.greedy_vs_mc = compare_distributions_fp64(er.greedy_lfc, er.mc_mean_lfc);

            // Top-15 up and down ensemble LFC genes
            std::vector<int> ord(n_genes);
            for (size_t g = 0; g < n_genes; ++g) ord[g] = int(g);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return er.mc_mean_lfc[size_t(a)] > er.mc_mean_lfc[size_t(b)];
            });
            for (int k = 0; k < std::min<int>(15, int(n_genes)); ++k) {
                const int gu = ord[size_t(k)];
                const int gd = ord[n_genes - 1u - size_t(k)];
                er.top_up_genes.push_back({cell.genes[size_t(gu)], double(er.mc_mean_lfc[size_t(gu)])});
                er.top_down_genes.push_back({cell.genes[size_t(gd)], double(er.mc_mean_lfc[size_t(gd)])});
            }

            {
                std::lock_guard<std::mutex> lk(print_mtx);
                std::printf("  [%2zu/%2zu %-20s GPU%d] prefill=%.0f tok/s dec=%.1f tok/s | greedy_CVaR96=%.4f kurt=%.1f | MC%d_CVaR96=%.4f (seed_std=%.4f, greedy_vs_mc r=%.4f D_KS=%.4f)\n",
                            ti + 1, tasks.size(), tk.id.c_str(),
                            mi50_rts.empty() ? -1 : devices[worker_idx],
                            er.prefill_tok_s, er.mean_decode_tok_s,
                            er.greedy_lfc_stats.cvar_96_abs, er.greedy_lfc_stats.excess_kurtosis,
                            mc_seeds, er.mc_ens_lfc_stats.cvar_96_abs, er.mc_std_seed_cvar96,
                            er.greedy_vs_mc.pearson_r, er.greedy_vs_mc.d_ks_global);
                std::fflush(stdout);
            }
            results[ti] = std::move(er);
        }
    };

    const size_t n_workers = mi50_rts.empty() ? size_t(1) : mi50_rts.size();
    if (n_workers == 1u) {
        run_worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        for (size_t wi = 0; wi < n_workers; ++wi) threads.emplace_back(run_worker, wi);
        for (auto& th : threads) th.join();
    }

    // 3. Cross-Decoder Domain-Transfer Sensitivity Audit across ALL 13 bundled ExpressionDecoders
    JsonValue xdec_arr = JsonValue::array();
    if (!results.empty()) {
        const auto& ref_er = results[0]; // tahoe_panobinostat greedy output
        const auto ref_cell = load_control_cell(controls, "tahoe", 0, decoders.at("tahoe"));
        const auto ref_rec  = decoders.at("tahoe").reconstruct(ref_er.greedy_stage1_full, ref_cell);
        for (const auto& dname : decoder_names) {
            const auto& d = decoders.at(dname);
            // Reconstruct the exact same Stage-1 text under each decoder's MLP & mean_delta_global on tahoe control cell
            ControlCell cc_x = ref_cell;
            for (size_t i = 0; i < cc_x.genes.size(); ++i) {
                float md = 0.0f;
                auto it = d.mean_deltas.find(cc_x.genes[i]);
                if (it != d.mean_deltas.end()) md = it->second;
                cc_x.baseline[i] = std::max(0.0f, cc_x.ctrl_expr[i] + md);
            }
            const auto xrec = d.reconstruct(ref_er.greedy_stage1_full, cc_x);
            const auto xsum = summarize_distribution_fp64(xrec.predicted_lfc, &xrec.residual_vec);
            const auto xcmp = compare_distributions_fp64(ref_rec.predicted_lfc, xrec.predicted_lfc);
            JsonValue row = JsonValue::object();
            row["decoder"] = dname;
            row["mean_delta_vocab_size"] = int64_t(d.mean_deltas.size());
            row["lfc_cvar_96_abs"] = xsum.cvar_96_abs;
            row["lfc_excess_kurtosis"] = xsum.excess_kurtosis;
            row["vs_tahoe_d_ks"] = xcmp.d_ks_global;
            row["vs_tahoe_w1"] = xcmp.w1_global;
            row["vs_tahoe_pearson_r"] = xcmp.pearson_r;
            row["vs_tahoe_sym_d_kl"] = xcmp.sym_d_kl;
            xdec_arr.arr_val.push_back(std::move(row));
        }
    }

    // 4. Pairwise Kolmogorov Distributional Orthogonality Matrices (within each same-dataset group)
    JsonValue pairwise = JsonValue::object();
    for (const auto& kv_grp : std::vector<std::pair<std::string, std::string>>{
             {"small_molecule_tahoe", "tahoe"}, {"crispr_k562", "k562"}}) {
        const std::string& grp = kv_grp.first;
        const std::string& ds  = kv_grp.second;
        std::vector<size_t> gidx;
        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i].task.dataset == ds) gidx.push_back(i);
        }
        JsonValue pairs = JsonValue::array();
        for (size_t a = 0; a < gidx.size(); ++a) {
            for (size_t b = a + 1; b < gidx.size(); ++b) {
                const auto& ra = results[gidx[a]];
                const auto& rb = results[gidx[b]];
                const auto pm_mc = compare_distributions_fp64(ra.mc_mean_lfc, rb.mc_mean_lfc);
                const auto pm_gr = compare_distributions_fp64(ra.greedy_lfc, rb.greedy_lfc);
                JsonValue p = JsonValue::object();
                p["a"] = ra.task.id;
                p["b"] = rb.task.id;
                p["mc_ensemble"] = pair_to_json(pm_mc);
                p["greedy"] = pair_to_json(pm_gr);
                pairs.arr_val.push_back(std::move(p));
            }
        }
        pairwise[grp] = std::move(pairs);
    }

    // Optional binary FP32 LFC/residual vector export for exact cross-silicon triad audit
    if (!save_lfc_dir.empty()) {
        fs::create_directories(save_lfc_dir);
        for (const auto& er : results) {
            auto write_f32 = [&](const std::string& fn, const std::vector<float>& v) {
                std::ofstream f(save_lfc_dir + "/" + fn, std::ios::binary | std::ios::trunc);
                if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
            };
            write_f32(er.task.id + "_greedy_lfc.f32", er.greedy_lfc);
            write_f32(er.task.id + "_greedy_res.f32", er.greedy_res);
            if (er.mc_seeds > 0) {
                write_f32(er.task.id + "_mc_lfc.f32", er.mc_mean_lfc);
                write_f32(er.task.id + "_mc_res.f32", er.mc_mean_res);
            }
        }
    }

    // 5. Write full JSON receipt & Markdown statistical tables
    JsonValue root = JsonValue::object();
    root["schema"] = "cellgemma_e4b_kolmogorov_batch_eval_v1";
    root["model"] = "google/cellgemma-e4b";
    root["mode"] = mode;
    root["mc_seeds"] = mc_seeds;
    root["max_new_tokens"] = max_new_tokens;
    root["elapsed_s"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    JsonValue conds = JsonValue::array();
    for (const auto& er : results) {
        JsonValue c = JsonValue::object();
        c["id"] = er.task.id;
        c["group"] = er.task.group;
        c["dataset"] = er.task.dataset;
        c["cell_idx"] = er.task.cell_idx;
        c["prompt_tokens"] = er.prompt_tokens;
        c["prefill_tok_s"] = er.prefill_tok_s;
        c["mean_decode_tok_s"] = er.mean_decode_tok_s;
        c["greedy_tokens"] = er.greedy_tokens;
        c["greedy_up"] = er.greedy_up;
        c["greedy_down"] = er.greedy_down;
        c["greedy_stage1_preview"] = er.greedy_stage1_preview;
        c["greedy_stage1_full"] = er.greedy_stage1_full;
        c["greedy_lfc_stats"] = dist_to_json(er.greedy_lfc_stats);
        c["greedy_res_stats"] = dist_to_json(er.greedy_res_stats);
        c["mc_seeds"] = er.mc_seeds;
        c["mc_mean_tokens"] = er.mc_mean_tokens;
        c["mc_mean_up"] = er.mc_mean_up;
        c["mc_mean_down"] = er.mc_mean_down;
        c["mc_mean_seed_cvar96"] = er.mc_mean_seed_cvar96;
        c["mc_std_seed_cvar96"] = er.mc_std_seed_cvar96;
        c["mc_mean_seed_kurtosis"] = er.mc_mean_seed_kurtosis;
        c["mc_mean_interseed_dks"] = er.mc_mean_interseed_dks;
        c["mc_mean_interseed_pearson"] = er.mc_mean_interseed_pearson;
        c["mc_ens_lfc_stats"] = dist_to_json(er.mc_ens_lfc_stats);
        c["mc_ens_res_stats"] = dist_to_json(er.mc_ens_res_stats);
        c["greedy_vs_mc"] = pair_to_json(er.greedy_vs_mc);
        JsonValue tu = JsonValue::array(), td = JsonValue::array();
        for (const auto& kv : er.top_up_genes) {
            JsonValue g = JsonValue::object(); g["gene"] = kv.first; g["lfc"] = kv.second; tu.arr_val.push_back(std::move(g));
        }
        for (const auto& kv : er.top_down_genes) {
            JsonValue g = JsonValue::object(); g["gene"] = kv.first; g["lfc"] = kv.second; td.arr_val.push_back(std::move(g));
        }
        c["top_up_lfc"] = std::move(tu);
        c["top_down_lfc"] = std::move(td);
        conds.arr_val.push_back(std::move(c));
    }
    root["conditions"] = std::move(conds);
    root["pairwise_orthogonality"] = std::move(pairwise);
    root["cross_decoder_domain_transfer"] = std::move(xdec_arr);

    fs::create_directories(fs::path(out_json).parent_path());
    {
        std::ofstream fj(out_json, std::ios::binary | std::ios::trunc);
        fj << root.dumps_pretty(2) << "\n";
    }

    // Emit clean Markdown statistical tables
    std::ostringstream md;
    md << "# CellGemma-E4B Kolmogorov Measure-Theoretic Batch Evaluation Tables\n\n";
    md << "- **Mode:** `" << mode << "` | **Monte Carlo Seeds:** `" << mc_seeds
       << "` (`T = 0.7`, `top_k = 64`, `top_p = 0.95`) + Greedy (`T = 0.0`) | **Max New Tokens:** `" << max_new_tokens << "`\n\n";
    md << "## 1. Per-Perturbation Heavy-Tail & Ensemble Stability Summary (`FP64`)\n\n";
    md << "| Condition | Dataset | Prompt Tok | Greedy Tok | MC Mean Tok | `CVaR_0.96(|LFC|)` (MC) | Seed `CVaR_0.96` Mean ± Std | Excess Kurtosis (MC) | Skewness | Inter-Seed `D_KS` | Inter-Seed `r` | Top Up / Down Genes |\n";
    md << "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |\n";
    md << std::fixed << std::setprecision(4);
    for (const auto& er : results) {
        std::string top_s;
        for (size_t k = 0; k < std::min<size_t>(3u, er.top_up_genes.size()); ++k) {
            if (k) top_s += ",";
            top_s += "+" + er.top_up_genes[k].first;
        }
        top_s += " / ";
        for (size_t k = 0; k < std::min<size_t>(3u, er.top_down_genes.size()); ++k) {
            if (k) top_s += ",";
            top_s += "-" + er.top_down_genes[k].first;
        }
        md << "| `" << er.task.id << "` | `" << er.task.dataset << "` | " << er.prompt_tokens
           << " | " << er.greedy_tokens << " | " << std::setprecision(1) << er.mc_mean_tokens
           << " | " << std::setprecision(4) << er.mc_ens_lfc_stats.cvar_96_abs
           << " | " << er.mc_mean_seed_cvar96 << " ± " << er.mc_std_seed_cvar96
           << " | " << std::setprecision(2) << er.mc_ens_lfc_stats.excess_kurtosis
           << " | " << er.mc_ens_lfc_stats.skewness
           << " | " << std::setprecision(4) << er.mc_mean_interseed_dks
           << " | " << er.mc_mean_interseed_pearson
           << " | `" << top_s << "` |\n";
    }

    md << "\n## 2. Pairwise Distributional Orthogonality (`MC` Ensemble `LFC` Vectors)\n\n";
    for (const char* grp_c : {"small_molecule_tahoe", "crispr_k562"}) {
        const std::string grp(grp_c);
        md << "### Group: `" << grp << "`\n\n";
        md << "| Perturbation A | Perturbation B | `D_KS` (Global) | `W_1` (Global) | `D_KS` (Top-4% Tail) | `W_1` (Top-4% Tail) | `D_KL_sym` | Pearson `r` | Spearman `rho` | Top-4% Jaccard |\n";
        md << "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
        for (const auto& p : root.at("pairwise_orthogonality").at(grp).arr_val) {
            const auto& m = p.at("mc_ensemble");
            md << "| `" << p.at("a").as_string() << "` | `" << p.at("b").as_string() << "` | "
               << std::setprecision(5) << m.at("d_ks_global").as_double() << " | "
               << m.at("w1_global").as_double() << " | "
               << m.at("d_ks_tail4").as_double() << " | "
               << m.at("w1_tail4").as_double() << " | "
               << m.at("sym_d_kl").as_double() << " | "
               << std::setprecision(4) << m.at("pearson_r").as_double() << " | "
               << m.at("spearman_rho").as_double() << " | "
               << m.at("tail4_jaccard").as_double() << " |\n";
        }
        md << "\n";
    }

    md << "## 3. Cross-Decoder Domain-Transfer Sensitivity (All `13` Bundled `decoders/*/`, Reference=`tahoe`)\n\n";
    md << "| Decoder | `mean_delta_global` Genes | `CVaR_0.96(|LFC|)` | Excess Kurtosis | `D_KS` vs `tahoe` | `W_1` vs `tahoe` | `D_KL_sym` vs `tahoe` | Pearson `r` vs `tahoe` |\n";
    md << "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& row : root.at("cross_decoder_domain_transfer").arr_val) {
        md << "| `" << row.at("decoder").as_string() << "` | "
           << row.at("mean_delta_vocab_size").as_int() << " | "
           << std::setprecision(4) << row.at("lfc_cvar_96_abs").as_double() << " | "
           << std::setprecision(2) << row.at("lfc_excess_kurtosis").as_double() << " | "
           << std::setprecision(5) << row.at("vs_tahoe_d_ks").as_double() << " | "
           << row.at("vs_tahoe_w1").as_double() << " | "
           << row.at("vs_tahoe_sym_d_kl").as_double() << " | "
           << std::setprecision(4) << row.at("vs_tahoe_pearson_r").as_double() << " |\n";
    }

    {
        std::ofstream fm(out_md, std::ios::binary | std::ios::trunc);
        fm << md.str();
    }
    std::printf("[BATCH-EVAL] DONE in %.1f s -> %s & %s\n",
                root.at("elapsed_s").as_double(), out_json.c_str(), out_md.c_str());
    return 0;
}
