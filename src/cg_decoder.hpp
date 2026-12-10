// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Stage-1 CellGemma Prompt Contract, Stage-2 ExpressionDecoder MLP (FP32 & FP64 Reference),
// Controls / Knowledge-Graph Loader, and Exact Distributional Metrics (D_KS, D_KL, Pearson r).
#pragma once

#include "cg_json.hpp"
#include "cg_safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cellgemma {

inline constexpr const char* kPromptInstruction =
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression.";

inline std::string to_upper_ascii(std::string s) {
    for (char& c : s) c = char(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

inline std::string trim_whitespace(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string format_small_molecule_perturbation(const std::string& drug_name,
                                                      const std::string& smiles,
                                                      const std::string& conc_um) {
    return "Drug name: " + drug_name + "\nDrug SMILES: " + smiles + "\nConcentration: " + conc_um + " uM";
}

inline std::string format_gene_knockdown_perturbation(const std::string& kg_sentence) {
    return "Gene knockdown: " + trim_whitespace(kg_sentence);
}

// Rank top-k expressed genes where expr[i] > 0.0f in descending order.
// Tie-breaking matches numpy.argsort(v)[::-1]: higher index first on exact ties (stable ascending reversed).
inline std::string top_genes_sentence(const std::vector<float>& v,
                                      const std::vector<std::string>& genes,
                                      int k = 1000) {
    std::vector<int> idx;
    idx.reserve(v.size());
    for (int i = 0; i < int(v.size()); ++i) {
        if (v[size_t(i)] > 0.0f) idx.push_back(i);
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (v[size_t(a)] != v[size_t(b)]) return v[size_t(a)] > v[size_t(b)];
        return a > b; // exact match to numpy.argsort(v, kind='stable')[::-1]
    });
    const int n = std::min(k, int(idx.size()));
    std::string out;
    out.reserve(size_t(n) * 7u);
    for (int i = 0; i < n; ++i) {
        if (i > 0) out.push_back(' ');
        out += genes[size_t(idx[size_t(i)])];
    }
    return out;
}

inline std::string build_stage1_prompt_body(const std::string& perturbation_text,
                                            const std::vector<std::string>& genes,
                                            const std::vector<float>& ctrl_expr,
                                            const std::vector<float>& baseline) {
    return std::string(kPromptInstruction) + "\n\n" +
           perturbation_text + "\n\n" +
           "Source: " + top_genes_sentence(ctrl_expr, genes, 1000) + "\n\n" +
           "Mean Global prediction: " + top_genes_sentence(baseline, genes, 1000) + "\n" +
           "Target: ";
}

inline std::string wrap_gemma4_turn(const std::string& prompt_body) {
    return "<bos><|turn>user\n" + prompt_body + "<turn|>\n<|turn>model\n";
}

// Parse generated Stage-1 text into ordered upregulated (+GENE) and downregulated (-GENE) symbols
inline void parse_stage1_genes(const std::string& text,
                               const std::unordered_map<std::string, int>& gene_to_idx,
                               std::vector<std::string>& up_out,
                               std::vector<std::string>& down_out) {
    up_out.clear();
    down_out.clear();
    size_t i = 0, n = text.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && !std::isspace(static_cast<unsigned char>(text[j]))) ++j;
        if (j > i + 1) {
            const char sgn = text[i];
            if (sgn == '+' || sgn == '-') {
                std::string g = to_upper_ascii(text.substr(i + 1, j - i - 1));
                if (gene_to_idx.find(g) != gene_to_idx.end()) {
                    if (sgn == '+') up_out.push_back(std::move(g));
                    else            down_out.push_back(std::move(g));
                }
            }
        }
        i = j;
    }
}

struct ControlCell {
    std::string dataset;
    int cell_idx = 0;
    std::vector<std::string> genes;
    std::unordered_map<std::string, int> gene_to_idx;
    std::vector<float> ctrl_expr;
    std::vector<float> baseline;
};

struct LinearLayerF32 {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> weight; // [out_dim, in_dim]
    std::vector<float> bias;   // [out_dim]
};

// Exact Stage-2 ExpressionDecoder MLP (BatchNorm1d + Linear/ReLU stack + Linear(d,1) + exponential soft-clamp)
class ExpressionDecoder {
public:
    std::string dataset_name;
    int input_dim = 12;
    std::vector<int> hidden_dims;
    float max_exp_arg = 88.0f;

    // Eval-mode BatchNorm1d(input_dim + 1)
    std::vector<float> bn_weight;
    std::vector<float> bn_bias;
    std::vector<float> bn_mean;
    std::vector<float> bn_var;

    std::vector<LinearLayerF32> linears; // hidden layers + final output linear(d, 1)
    std::unordered_map<std::string, float> mean_deltas;

    void load(const std::string& upstream_dir, const std::string& dataset) {
        dataset_name = dataset;
        const std::string dir = upstream_dir + "/decoders/" + dataset;
        const JsonValue cfg = JsonParser::parse_file(dir + "/config.json");
        input_dim = int(cfg.at("input_dim").as_int());
        // The Stage-2 feature contract is fixed at 12 scalar features + 1 control
        // expression (see reconstruct()). Refuse anything else loudly instead of
        // reading past the end of a fixed-size stack array.
        if (input_dim != 12) {
            throw std::runtime_error("ExpressionDecoder: unsupported input_dim " +
                                     std::to_string(input_dim) + " (expected 12)");
        }
        hidden_dims.clear();
        for (const auto& h : cfg.at("hidden_dims").arr_val) hidden_dims.push_back(int(h.as_int()));

        SafeTensorsFile sf;
        sf.open(dir + "/model.safetensors");
        const int d0 = input_dim + 1;
        auto copy_f32 = [&](const std::string& name, int expected) {
            const auto& tv = sf.at(name);
            if (int(tv.numel()) != expected) {
                throw std::runtime_error("ExpressionDecoder: shape mismatch on " + name);
            }
            const float* p = tv.as_f32();
            return std::vector<float>(p, p + expected);
        };
        bn_weight = copy_f32("bn0.weight", d0);
        bn_bias   = copy_f32("bn0.bias", d0);
        bn_mean   = copy_f32("bn0.running_mean", d0);
        bn_var    = copy_f32("bn0.running_var", d0);

        linears.clear();
        int cur_in = d0;
        for (size_t k = 0; k <= hidden_dims.size(); ++k) {
            const int cur_out = (k < hidden_dims.size()) ? hidden_dims[k] : 1;
            const std::string pfx = "mlp." + std::to_string(2 * k + 1);
            LinearLayerF32 lin;
            lin.in_dim = cur_in;
            lin.out_dim = cur_out;
            lin.weight = copy_f32(pfx + ".weight", cur_out * cur_in);
            lin.bias   = copy_f32(pfx + ".bias", cur_out);
            linears.push_back(std::move(lin));
            cur_in = cur_out;
        }

        const JsonValue md = JsonParser::parse_file(dir + "/mean_delta_global.json");
        mean_deltas.clear();
        mean_deltas.reserve(md.obj_val.size());
        for (const auto& kv : md.obj_val) {
            mean_deltas.emplace(to_upper_ascii(kv.first), float(kv.second.as_double()));
        }
    }

    // Exact FP32 soft-clamp matching CellGemma ExpressionDecoder.forward
    static inline float soft_clamp_f32(float x, float ctrl, float max_exp = 88.0f) noexcept {
        constexpr float eps = 1.0e-6f;
        const float ctrl_safe = (x >= 0.0f) ? (ctrl - eps) : (ctrl + eps);
        const float exp_term  = std::min(x / ctrl_safe, max_exp);
        const float neg_delta = ctrl_safe * (std::exp(exp_term) - 1.0f);
        return ((x > 0.0f) ? x : neg_delta) + eps;
    }

    // Double-precision reference soft-clamp for Gate-0 Suite 06 verification
    static inline double soft_clamp_f64(double x, double ctrl, double max_exp = 88.0) noexcept {
        constexpr double eps = 1.0e-6;
        const double ctrl_safe = (x >= 0.0) ? (ctrl - eps) : (ctrl + eps);
        const double exp_term  = std::min(x / ctrl_safe, max_exp);
        const double neg_delta = ctrl_safe * (std::exp(exp_term) - 1.0);
        return ((x > 0.0) ? x : neg_delta) + eps;
    }

    float eval_one_f32(const float* feat13) const {
        const int d0 = input_dim + 1;
        std::vector<float> cur(static_cast<size_t>(d0));
        for (int j = 0; j < d0; ++j) {
            cur[size_t(j)] = bn_weight[size_t(j)] *
                             ((feat13[j] - bn_mean[size_t(j)]) / std::sqrt(bn_var[size_t(j)] + 1.0e-5f)) +
                             bn_bias[size_t(j)];
        }
        std::vector<float> nxt;
        for (size_t k = 0; k < linears.size(); ++k) {
            const auto& L = linears[k];
            nxt.assign(size_t(L.out_dim), 0.0f);
            const bool relu = (k + 1 < linears.size());
            for (int o = 0; o < L.out_dim; ++o) {
                float a = L.bias[size_t(o)];
                const float* wr = L.weight.data() + size_t(o) * size_t(L.in_dim);
                for (int i = 0; i < L.in_dim; ++i) a += wr[i] * cur[size_t(i)];
                nxt[size_t(o)] = (relu && a < 0.0f) ? 0.0f : a;
            }
            cur.swap(nxt);
        }
        return soft_clamp_f32(cur[0], feat13[input_dim], max_exp_arg);
    }

    double eval_one_f64(const float* feat13) const {
        const int d0 = input_dim + 1;
        std::vector<double> cur(static_cast<size_t>(d0));
        for (int j = 0; j < d0; ++j) {
            cur[size_t(j)] = double(bn_weight[size_t(j)]) *
                             ((double(feat13[j]) - double(bn_mean[size_t(j)])) /
                              std::sqrt(double(bn_var[size_t(j)]) + 1.0e-5)) +
                             double(bn_bias[size_t(j)]);
        }
        std::vector<double> nxt;
        for (size_t k = 0; k < linears.size(); ++k) {
            const auto& L = linears[k];
            nxt.assign(size_t(L.out_dim), 0.0);
            const bool relu = (k + 1 < linears.size());
            for (int o = 0; o < L.out_dim; ++o) {
                double a = double(L.bias[size_t(o)]);
                const float* wr = L.weight.data() + size_t(o) * size_t(L.in_dim);
                for (int i = 0; i < L.in_dim; ++i) a += double(wr[i]) * cur[size_t(i)];
                nxt[size_t(o)] = (relu && a < 0.0) ? 0.0 : a;
            }
            cur.swap(nxt);
        }
        return soft_clamp_f64(cur[0], double(feat13[input_dim]), double(max_exp_arg));
    }

    struct ReconstructionResult {
        std::vector<std::string> up_genes;
        std::vector<std::string> down_genes;
        std::vector<float> residual_vec;
        std::vector<float> predicted_expr;
        std::vector<float> predicted_lfc;
    };

    ReconstructionResult reconstruct(const std::string& stage1_text, const ControlCell& cell) const {
        ReconstructionResult res;
        parse_stage1_genes(stage1_text, cell.gene_to_idx, res.up_genes, res.down_genes);
        const size_t n = cell.baseline.size();
        res.residual_vec.assign(n, 0.0f);
        const float n_up = float(res.up_genes.size());
        const float n_dn = float(res.down_genes.size());

        auto run_list = [&](float is_up, const std::vector<std::string>& glist) {
            for (size_t rank = 0; rank < glist.size(); ++rank) {
                const int idx = cell.gene_to_idx.at(glist[rank]);
                std::vector<float> feat(size_t(input_dim + 1), 0.0f);
                feat[0]  = is_up;
                feat[1]  = float(rank);
                feat[2]  = n_up;
                feat[3]  = n_dn;
                feat[11] = 1.0f;
                feat[size_t(input_dim)] = cell.baseline[size_t(idx)];
                res.residual_vec[size_t(idx)] = eval_one_f32(feat.data());
            }
        };
        run_list(1.0f, res.up_genes);
        run_list(0.0f, res.down_genes);

        res.predicted_expr.resize(n);
        res.predicted_lfc.resize(n);
        for (size_t i = 0; i < n; ++i) {
            res.predicted_expr[i] = cell.baseline[i] + res.residual_vec[i];
            res.predicted_lfc[i]  = res.predicted_expr[i] - cell.ctrl_expr[i];
        }
        return res;
    }
};

inline ControlCell load_control_cell(const JsonValue& controls_all,
                                     const std::string& dataset,
                                     int cell_idx,
                                     const ExpressionDecoder& decoder) {
    const auto& ds = controls_all.at(dataset);
    const auto& g_arr = ds.at("genes").arr_val;
    const auto& cells = ds.at("cells").arr_val;
    if (cell_idx < 0 || cell_idx >= int(cells.size())) {
        throw std::runtime_error("load_control_cell: cell_idx out of range");
    }
    const auto& expr_arr = cells[size_t(cell_idx)].at("expression").arr_val;
    if (expr_arr.size() != g_arr.size()) {
        throw std::runtime_error("load_control_cell: expression length mismatch");
    }
    ControlCell cc;
    cc.dataset = dataset;
    cc.cell_idx = cell_idx;
    cc.genes.reserve(g_arr.size());
    cc.gene_to_idx.reserve(g_arr.size() * 2u);
    cc.ctrl_expr.resize(g_arr.size());
    cc.baseline.resize(g_arr.size());
    for (size_t i = 0; i < g_arr.size(); ++i) {
        std::string g = to_upper_ascii(g_arr[i].as_string());
        cc.gene_to_idx[g] = int(i);
        const float cval = float(expr_arr[i].as_double());
        float md = 0.0f;
        auto it = decoder.mean_deltas.find(g);
        if (it != decoder.mean_deltas.end()) md = it->second;
        cc.ctrl_expr[i] = cval;
        cc.baseline[i]  = std::max(0.0f, cval + md);
        cc.genes.push_back(std::move(g));
    }
    return cc;
}

// Exact two-sample Kolmogorov-Smirnov statistic D_KS = sup_x |F_a(x) - F_b(x)|
inline double compute_ks_statistic(std::vector<float> a, std::vector<float> b) {
    if (a.empty() || b.empty()) return 0.0;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const size_t na = a.size(), nb = b.size();
    size_t ia = 0, ib = 0;
    double d_max = 0.0;
    while (ia < na || ib < nb) {
        float x = 0.0f;
        if (ib >= nb || (ia < na && a[ia] < b[ib])) x = a[ia];
        else x = b[ib];
        while (ia < na && a[ia] <= x) ++ia;
        while (ib < nb && b[ib] <= x) ++ib;
        const double fa = double(ia) / double(na);
        const double fb = double(ib) / double(nb);
        const double df = std::fabs(fa - fb);
        if (df > d_max) d_max = df;
    }
    return d_max;
}

// Exact Pearson correlation r between two vectors
inline double compute_pearson_r(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) { sa += a[i]; sb += b[i]; }
    const double ma = sa / double(n), mb = sb / double(n);
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xa = double(a[i]) - ma;
        const double xb = double(b[i]) - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    if (da <= 1e-30 || db <= 1e-30) return (da <= 1e-30 && db <= 1e-30) ? 1.0 : 0.0;
    return num / std::sqrt(da * db);
}

// Exact full-vocabulary FP64-accumulated KL divergence D_KL(P_ref || Q_approx) in nats
inline double compute_kl_divergence_fp64(const float* logits_p, const float* logits_q, int vocab) {
    double mp = -1e300, mq = -1e300;
    for (int i = 0; i < vocab; ++i) {
        if (double(logits_p[i]) > mp) mp = double(logits_p[i]);
        if (double(logits_q[i]) > mq) mq = double(logits_q[i]);
    }
    double sp = 0.0, sq = 0.0;
    for (int i = 0; i < vocab; ++i) {
        sp += std::exp(double(logits_p[i]) - mp);
        sq += std::exp(double(logits_q[i]) - mq);
    }
    const double lzp = mp + std::log(sp);
    const double lzq = mq + std::log(sq);
    double kl = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double logp = double(logits_p[i]) - lzp;
        const double logq = double(logits_q[i]) - lzq;
        const double p = std::exp(logp);
        kl += p * (logp - logq);
    }
    return std::max(0.0, kl);
}

// Cosine similarity between two FP32 vectors
inline double compute_cosine_f64(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / std::sqrt(na * nb);
}

} // namespace cellgemma
