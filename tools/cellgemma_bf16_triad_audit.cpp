// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 3-Backend 100% Lossless BF16 Triad Parity & Paired 8,192-Tok HLUT4 Drift Auditor.
// Reads saved FP32 LFC vectors from:
//   - 2x Blackhole P150A BF16 (artifacts/lfc_vectors/p150a_bf16)
//   - 3x AMD Instinct MI50 BF16 (artifacts/lfc_vectors/mi50_bf16)
//   - Cloud TPU Trillium v6e BF16 (artifacts/lfc_vectors/tpu_bf16)
//   - AMD Instinct MI50 WHT128-HLUT4 8,192-tok (artifacts/lfc_vectors/mi50_hlut4)
// Computes exact FP64 D_KS, W_1, CVaR_0.96, J_4, Pearson r, Spearman rho, kurtosis, and skewness,
// emitting artifacts/bf16_triad_audit_receipt.json & artifacts/bf16_vs_hlut4_8192_drift.json.
#include "../src/cg_json.hpp"
#include "../src/cg_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace cellgemma;

namespace {

std::vector<float> load_f32_vec(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto sz = f.tellg();
    if (sz <= 0) return {};
    f.seekg(0, std::ios::beg);
    std::vector<float> v(size_t(sz) / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

std::vector<float> load_mc_vec(const fs::path& dir, const std::string& id) {
    auto v = load_f32_vec(dir / (id + "_mc_lfc.f32"));
    if (!v.empty()) return v;
    return load_f32_vec(dir / (id + "_mc_mean_lfc.f32"));
}

JsonValue pair_json(const PairwiseKolmogorovMetrics& m) {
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

JsonValue dist_json(const DistributionalSummary& s) {
    JsonValue o = JsonValue::object();
    o["n"] = s.n;
    o["mean"] = s.mean;
    o["stddev"] = s.stddev;
    o["skewness"] = s.skewness;
    o["excess_kurtosis"] = s.excess_kurtosis;
    o["cvar_96_abs"] = s.cvar_96_abs;
    o["cvar_96_pos"] = s.cvar_96_pos;
    o["cvar_96_neg"] = s.cvar_96_neg;
    o["p99_abs"] = s.p99_abs;
    o["max_abs"] = s.max_abs;
    return o;
}

struct AggStats {
    int count = 0;
    double sum_r = 0.0, min_r = 1.0;
    double sum_rho = 0.0;
    double sum_dks = 0.0, max_dks = 0.0;
    double sum_w1 = 0.0, max_w1 = 0.0;
    double sum_cvar_diff = 0.0, max_cvar_diff = 0.0;
    double sum_j4 = 0.0, min_j4 = 1.0;

    void add(const PairwiseKolmogorovMetrics& m) {
        ++count;
        sum_r += m.pearson_r;
        min_r = std::min(min_r, m.pearson_r);
        sum_rho += m.spearman_rho;
        sum_dks += m.d_ks_global;
        max_dks = std::max(max_dks, m.d_ks_global);
        sum_w1 += m.w1_global;
        max_w1 = std::max(max_w1, m.w1_global);
        sum_cvar_diff += m.cvar_96_diff;
        max_cvar_diff = std::max(max_cvar_diff, m.cvar_96_diff);
        sum_j4 += m.tail4_jaccard;
        min_j4 = std::min(min_j4, m.tail4_jaccard);
    }

    JsonValue to_json() const {
        JsonValue o = JsonValue::object();
        const double d = double(std::max(1, count));
        o["count"] = count;
        o["mean_pearson_r"] = sum_r / d;
        o["min_pearson_r"] = (count > 0) ? min_r : 0.0;
        o["mean_spearman_rho"] = sum_rho / d;
        o["mean_d_ks"] = sum_dks / d;
        o["max_d_ks"] = max_dks;
        o["mean_w1"] = sum_w1 / d;
        o["max_w1"] = max_w1;
        o["mean_cvar96_diff"] = sum_cvar_diff / d;
        o["max_cvar96_diff"] = max_cvar_diff;
        o["mean_tail4_jaccard"] = sum_j4 / d;
        o["min_tail4_jaccard"] = (count > 0) ? min_j4 : 0.0;
        return o;
    }
};

} // namespace

int main(int argc, char** argv) {
    fs::path lfc_root = "./artifacts/lfc_vectors";
    fs::path out_triad = "./artifacts/bf16_triad_audit_receipt.json";
    fs::path out_drift = "./artifacts/bf16_vs_hlut4_8192_drift.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--lfc-root" && i + 1 < argc) lfc_root = argv[++i];
        else if (a == "--out-triad" && i + 1 < argc) out_triad = argv[++i];
        else if (a == "--out-drift" && i + 1 < argc) out_drift = argv[++i];
    }

    const fs::path dir_mi50  = lfc_root / "mi50_bf16";
    const fs::path dir_p150  = lfc_root / "p150a_bf16";
    const fs::path dir_tpu   = lfc_root / "tpu_bf16";
    const fs::path dir_hlut4 = lfc_root / "mi50_hlut4";

    std::vector<std::string> task_ids;
    if (fs::is_directory(dir_mi50)) {
        for (const auto& e : fs::directory_iterator(dir_mi50)) {
            const std::string fn = e.path().filename().string();
            const std::string suf = "_greedy_lfc.f32";
            if (fn.size() > suf.size() && fn.substr(fn.size() - suf.size()) == suf) {
                task_ids.push_back(fn.substr(0, fn.size() - suf.size()));
            }
        }
    }
    std::sort(task_ids.begin(), task_ids.end());

    AggStats g_p150_mi50, g_p150_tpu, g_mi50_tpu;
    AggStats mc_p150_mi50, mc_p150_tpu, mc_mi50_tpu;
    AggStats g_bf16_vs_hlut4;

    JsonValue per_task_triad = JsonValue::array();
    JsonValue per_task_drift = JsonValue::array();

    for (const auto& id : task_ids) {
        const auto m_g = load_f32_vec(dir_mi50  / (id + "_greedy_lfc.f32"));
        const auto p_g = load_f32_vec(dir_p150  / (id + "_greedy_lfc.f32"));
        const auto t_g = load_f32_vec(dir_tpu   / (id + "_greedy_lfc.f32"));
        const auto h_g = load_f32_vec(dir_hlut4 / (id + "_greedy_lfc.f32"));

        const auto m_mc = load_mc_vec(dir_mi50, id);
        const auto p_mc = load_mc_vec(dir_p150, id);
        const auto t_mc = load_mc_vec(dir_tpu,  id);

        JsonValue tj = JsonValue::object();
        tj["id"] = id;
        if (!m_g.empty()) tj["mi50_bf16_greedy_dist"]  = dist_json(summarize_distribution_fp64(m_g));
        if (!p_g.empty()) tj["p150a_bf16_greedy_dist"] = dist_json(summarize_distribution_fp64(p_g));
        if (!t_g.empty()) tj["tpu_bf16_greedy_dist"]   = dist_json(summarize_distribution_fp64(t_g));

        if (!p_g.empty() && !m_g.empty()) {
            const auto cmp = compare_distributions_fp64(p_g, m_g);
            g_p150_mi50.add(cmp);
            tj["greedy_p150a_vs_mi50"] = pair_json(cmp);
        }
        if (!p_g.empty() && !t_g.empty()) {
            const auto cmp = compare_distributions_fp64(p_g, t_g);
            g_p150_tpu.add(cmp);
            tj["greedy_p150a_vs_tpu"] = pair_json(cmp);
        }
        if (!m_g.empty() && !t_g.empty()) {
            const auto cmp = compare_distributions_fp64(m_g, t_g);
            g_mi50_tpu.add(cmp);
            tj["greedy_mi50_vs_tpu"] = pair_json(cmp);
        }
        if (!p_mc.empty() && !m_mc.empty()) {
            const auto cmp = compare_distributions_fp64(p_mc, m_mc);
            mc_p150_mi50.add(cmp);
            tj["mc32_p150a_vs_mi50"] = pair_json(cmp);
        }
        if (!p_mc.empty() && !t_mc.empty()) {
            const auto cmp = compare_distributions_fp64(p_mc, t_mc);
            mc_p150_tpu.add(cmp);
            tj["mc32_p150a_vs_tpu"] = pair_json(cmp);
        }
        if (!m_mc.empty() && !t_mc.empty()) {
            const auto cmp = compare_distributions_fp64(m_mc, t_mc);
            mc_mi50_tpu.add(cmp);
            tj["mc32_mi50_vs_tpu"] = pair_json(cmp);
        }
        per_task_triad.arr_val.push_back(std::move(tj));

        if (!m_g.empty() && !h_g.empty()) {
            const auto cmp = compare_distributions_fp64(m_g, h_g);
            g_bf16_vs_hlut4.add(cmp);
            JsonValue dj = JsonValue::object();
            dj["id"] = id;
            dj["bf16_dist"] = dist_json(summarize_distribution_fp64(m_g));
            dj["hlut4_dist"] = dist_json(summarize_distribution_fp64(h_g));
            dj["bf16_vs_hlut4"] = pair_json(cmp);
            per_task_drift.arr_val.push_back(std::move(dj));
        }
    }

    JsonValue triad = JsonValue::object();
    triad["schema"] = "cellgemma_e4b_bf16_triad_audit_v1_1";
    triad["tasks_audited"] = int64_t(task_ids.size());
    triad["greedy_p150a_vs_mi50"] = g_p150_mi50.to_json();
    triad["greedy_p150a_vs_tpu"]  = g_p150_tpu.to_json();
    triad["greedy_mi50_vs_tpu"]   = g_mi50_tpu.to_json();
    triad["mc32_p150a_vs_mi50"]   = mc_p150_mi50.to_json();
    triad["mc32_p150a_vs_tpu"]    = mc_p150_tpu.to_json();
    triad["mc32_mi50_vs_tpu"]     = mc_mi50_tpu.to_json();
    triad["per_task"]             = std::move(per_task_triad);

    JsonValue drift = JsonValue::object();
    drift["schema"] = "cellgemma_e4b_bf16_vs_hlut4_8192_drift_v1_1";
    drift["tasks_compared"] = g_bf16_vs_hlut4.count;
    drift["summary"] = g_bf16_vs_hlut4.to_json();
    drift["per_task"] = std::move(per_task_drift);

    auto write_json = [](const fs::path& p, const JsonValue& j) {
        fs::create_directories(p.parent_path());
        std::string s;
        j.dump_to(s, 2);
        std::ofstream f(p);
        f << s << "\n";
    };
    write_json(out_triad, triad);
    write_json(out_drift, drift);

    std::printf("[TRIAD-AUDIT] tasks=%zu\n", task_ids.size());
    auto pr = [](const char* lbl, const AggStats& a) {
        if (a.count == 0) return;
        std::printf("  %-24s (n=%2d): mean_r=%.5f min_r=%.5f | mean_DKS=%.5f max_DKS=%.5f | mean_W1=%.5f | mean_dCVaR=%.5f | mean_J4=%.4f\n",
                    lbl, a.count, a.sum_r / a.count, a.min_r, a.sum_dks / a.count, a.max_dks,
                    a.sum_w1 / a.count, a.sum_cvar_diff / a.count, a.sum_j4 / a.count);
    };
    pr("Greedy P150A vs MI50",  g_p150_mi50);
    pr("Greedy P150A vs TPU",   g_p150_tpu);
    pr("Greedy MI50  vs TPU",   g_mi50_tpu);
    pr("MC32   P150A vs MI50",  mc_p150_mi50);
    pr("MC32   P150A vs TPU",   mc_p150_tpu);
    pr("MC32   MI50  vs TPU",   mc_mi50_tpu);
    pr("BF16 vs HLUT4 (8192)",  g_bf16_vs_hlut4);
    return 0;
}
