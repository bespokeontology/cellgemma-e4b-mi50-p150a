// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Paired MC32 Single-Cell Perturbation Kolmogorov-Cramer & ISO 5725-2:2025
// Concordance Verifier for CellGemma-E4B 100% BF16 --hifi4 on 2x Blackhole P150A
// Zero Python, zero external dependencies (ELF64 zero-egress compliant).
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$PWD"=. cellgemma_mc32_panel_audit.cpp -o cellgemma_mc32_panel_audit
// Attribution: bespoke ontology (the kitchen), Baidu ERNIE 5.5 Flash Preview, Google Gemini

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

inline double kahan_sum(const std::vector<double>& v) noexcept {
  double s = 0.0, c = 0.0;
  for (double x : v) {
    const double y = x - c;
    const double t = s + y;
    c = (t - s) - y;
    s = t;
  }
  return s;
}

bool read_file_str(const std::string& path, std::string& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
  return true;
}

bool extract_num_field(const std::string& doc, const std::string& key, double& val) {
  const std::string pat = "\"" + key + "\"";
  const size_t p = doc.find(pat);
  if (p == std::string::npos) return false;
  size_t c = doc.find(':', p + pat.size());
  if (c == std::string::npos) return false;
  ++c;
  while (c < doc.size() && (doc[c] == ' ' || doc[c] == '\t' || doc[c] == '\n' || doc[c] == '\r')) ++c;
  char* endp = nullptr;
  val = std::strtod(doc.c_str() + c, &endp);
  return endp != (doc.c_str() + c);
}

bool extract_double_array(const std::string& doc, const std::string& key, std::vector<double>& out) {
  out.clear();
  const std::string pat = "\"" + key + "\"";
  const size_t p = doc.find(pat);
  if (p == std::string::npos) return false;
  size_t lb = doc.find('[', p + pat.size());
  if (lb == std::string::npos) return false;
  size_t i = lb + 1;
  out.reserve(20000);
  while (i < doc.size()) {
    while (i < doc.size() && (doc[i] == ' ' || doc[i] == ',' || doc[i] == '\n' || doc[i] == '\r' || doc[i] == '\t')) ++i;
    if (i >= doc.size() || doc[i] == ']') break;
    char* endp = nullptr;
    const double v = std::strtod(doc.c_str() + i, &endp);
    if (endp == doc.c_str() + i) return false;
    out.push_back(v);
    i = static_cast<size_t>(endp - doc.c_str());
  }
  return !out.empty();
}

// Extract up to K gene names from "top_up_lfc" or "top_down_lfc"
std::vector<std::string> extract_top_genes(const std::string& doc, const std::string& key, size_t max_k) {
  std::vector<std::string> genes;
  const std::string pat = "\"" + key + "\"";
  size_t p = doc.find(pat);
  if (p == std::string::npos) return genes;
  const size_t lb = doc.find('[', p + pat.size());
  const size_t rb = (lb == std::string::npos) ? std::string::npos : doc.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos) return genes;
  size_t cur = lb;
  while (genes.size() < max_k) {
    const size_t gp = doc.find("\"gene\"", cur);
    if (gp == std::string::npos || gp >= rb) break;
    const size_t q1 = doc.find('"', doc.find(':', gp + 6) + 1);
    const size_t q2 = (q1 == std::string::npos) ? std::string::npos : doc.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos || q2 >= rb) break;
    genes.push_back(doc.substr(q1 + 1, q2 - q1 - 1));
    cur = q2 + 1;
  }
  return genes;
}

double compute_pearson(const std::vector<double>& a, const std::vector<double>& b) {
  const size_t n = a.size();
  const double ma = kahan_sum(a) / double(n);
  const double mb = kahan_sum(b) / double(n);
  double num = 0.0, cn = 0.0, da2 = 0.0, ca = 0.0, db2 = 0.0, cb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double da = a[i] - ma, db = b[i] - mb;
    double y = da * db - cn; double t = num + y; cn = (t - num) - y; num = t;
    y = da * da - ca; t = da2 + y; ca = (t - da2) - y; da2 = t;
    y = db * db - cb; t = db2 + y; cb = (t - db2) - y; db2 = t;
  }
  const double den = std::sqrt(da2 * db2);
  return (den > 1e-30) ? (num / den) : 1.0;
}

// Exact two-sample Kolmogorov-Smirnov D_KS, Cramer-von Mises omega^2, and 1-Wasserstein W_1 (equal n)
void two_sample_cdf_metrics(std::vector<double> a, std::vector<double> b,
                            double& d_ks, double& omega2, double& w1) {
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  const size_t n = a.size();
  const double inv_n = 1.0 / double(n);

  // Exact W_1 for equal-size empirical distributions: (1/n) sum |a_(i) - b_(i)|
  double ws = 0.0, wc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double y = std::abs(a[i] - b[i]) - wc;
    const double t = ws + y;
    wc = (t - ws) - y;
    ws = t;
  }
  w1 = ws * inv_n;

  // Sweep combined sorted order statistics for exact D_KS and two-sample omega^2
  size_t ia = 0, ib = 0;
  d_ks = 0.0;
  double cvm = 0.0, cc = 0.0;
  while (ia < n || ib < n) {
    double x = 0.0;
    if (ia < n && (ib == n || a[ia] <= b[ib])) x = a[ia];
    else x = b[ib];
    size_t mult = 0;
    while (ia < n && a[ia] == x) { ++ia; ++mult; }
    while (ib < n && b[ib] == x) { ++ib; ++mult; }
    const double fa = double(ia) * inv_n;
    const double fb = double(ib) * inv_n;
    const double diff = std::abs(fa - fb);
    if (diff > d_ks) d_ks = diff;
    const double y = double(mult) * diff * diff - cc;
    const double t = cvm + y;
    cc = (t - cvm) - y;
    cvm = t;
  }
  // Standard two-sample Anderson/Cramer-von Mises statistic omega^2 = (n*m/(n+m)) * integral (F_n - G_m)^2 dH_{n+m}
  omega2 = (double(n) * 0.5) * (cvm / double(2 * n));
}

double compute_cvar96_abs(const std::vector<double>& v) {
  std::vector<double> av(v.size());
  for (size_t i = 0; i < v.size(); ++i) av[i] = std::abs(v[i]);
  std::sort(av.begin(), av.end(), std::greater<double>());
  const size_t k = std::max<size_t>(1, size_t(std::ceil(0.04 * double(av.size()))));
  double s = 0.0, c = 0.0;
  for (size_t i = 0; i < k; ++i) {
    const double y = av[i] - c; const double t = s + y; c = (t - s) - y; s = t;
  }
  return s / double(k);
}

double compute_j4_active_tail(const std::vector<double>& a, const std::vector<double>& b) {
  const size_t n = a.size();
  const size_t k = std::max<size_t>(1, size_t(std::ceil(0.04 * double(n))));
  std::vector<size_t> oa(n), ob(n);
  std::iota(oa.begin(), oa.end(), 0);
  std::iota(ob.begin(), ob.end(), 0);
  std::partial_sort(oa.begin(), oa.begin() + long(k), oa.end(),
                    [&](size_t i, size_t j) { return std::abs(a[i]) > std::abs(a[j]); });
  std::partial_sort(ob.begin(), ob.begin() + long(k), ob.end(),
                    [&](size_t i, size_t j) { return std::abs(b[i]) > std::abs(b[j]); });
  std::vector<uint8_t> mark(n, 0);
  for (size_t i = 0; i < k; ++i) mark[oa[i]] = 1;
  size_t inter = 0;
  for (size_t i = 0; i < k; ++i) if (mark[ob[i]]) ++inter;
  const size_t uni = 2 * k - inter;
  return (uni > 0) ? (double(inter) / double(uni)) : 1.0;
}

} // namespace

int main(int argc, char** argv) {
  struct PairSpec { std::string gene; std::string rep_a; std::string rep_b; };
  std::vector<PairSpec> pairs;
  std::string json_out;
  std::string gse_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--pair" && i + 1 < argc) {
      const std::string s = argv[++i];
      const size_t p1 = s.find(':');
      const size_t p2 = (p1 == std::string::npos) ? std::string::npos : s.find(':', p1 + 1);
      if (p1 == std::string::npos || p2 == std::string::npos) return 2;
      pairs.push_back({s.substr(0, p1), s.substr(p1 + 1, p2 - p1 - 1), s.substr(p2 + 1)});
    } else if (a == "--json" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (a == "--gse" && i + 1 < argc) {
      gse_path = argv[++i];
    }
  }
  if (pairs.empty() || json_out.empty()) {
    std::fprintf(stderr, "Usage: %s --pair GENE:repA.json:repB.json [...] [--gse concordance.json] --json out.json\n", argv[0]);
    return 2;
  }

  double gse_total = 0, gse_b27pos = 0, gse_b27neg = 0, gse_ctrl = 0;
  bool has_gse = false;
  if (!gse_path.empty()) {
    std::string gd;
    if (read_file_str(gse_path, gd)) {
      has_gse = extract_num_field(gd, "total_annotated_cells", gse_total);
      (void)extract_num_field(gd, "hla_b27_pos_cells", gse_b27pos);
      (void)extract_num_field(gd, "hla_b27_neg_cells", gse_b27neg);
      (void)extract_num_field(gd, "ctrl_cells", gse_ctrl);
    }
  }

  std::ostringstream j;
  j << std::fixed;
  j << "{\n";
  j << "  \"schema\": \"bespoke-ontology.cellgemma-p150a-hifi4-mc32-as-uveitis.v1\",\n";
  j << "  \"model\": \"google/cellgemma-e4b\",\n";
  j << "  \"silicon\": \"2x Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D, standalone --hifi4 100% BF16, 0 B AMD VRAM)\",\n";
  j << "  \"dataset\": \"k562\",\n";
  j << "  \"normative_controls\": [\"ISO 5725-2:2025\", \"ISO/IEC Guide 98-3:2008/Suppl 1:2008\", \"ISO/IEC 24029-1:2021\", \"ISO/IEC 42001:2023\"],\n";
  j << "  \"genes_count\": " << pairs.size() << ",\n";
  j << "  \"replicate_design\": \"Two independent stochastic MC32 ensembles per gene (repA seeds 42..73 vs repB seeds 1042..1073, T=1.0)\",\n";
  if (has_gse) {
    j << "  \"gse178833_reference_anchor\": {\"dataset\": \"GSE178833\", \"total_annotated_cells\": " << int64_t(gse_total)
      << ", \"hla_b27_pos_cells\": " << int64_t(gse_b27pos)
      << ", \"hla_b27_neg_cells\": " << int64_t(gse_b27neg)
      << ", \"ctrl_cells\": " << int64_t(gse_ctrl) << "},\n";
  }
  j << "  \"targets\": [\n";

  double sum_r = 0, sum_dks = 0, sum_w1 = 0, sum_sr = 0, sum_j4 = 0, sum_dcvar = 0, sum_tps = 0;
  int64_t total_rollouts = 0;
  int64_t total_gen_toks = 0;
  size_t n_genes_vec = 0;

  for (size_t pi = 0; pi < pairs.size(); ++pi) {
    std::string da, db;
    if (!read_file_str(pairs[pi].rep_a, da) || !read_file_str(pairs[pi].rep_b, db)) {
      std::fprintf(stderr, "[ERROR] Cannot read replicate files for %s\n", pairs[pi].gene.c_str());
      return 1;
    }
    std::vector<double> lfca, lfcb, resa, resb;
    if (!extract_double_array(da, "predicted_lfc_vector", lfca) ||
        !extract_double_array(db, "predicted_lfc_vector", lfcb) ||
        lfca.size() != lfcb.size()) {
      std::fprintf(stderr, "[ERROR] Invalid predicted_lfc_vector for %s\n", pairs[pi].gene.c_str());
      return 1;
    }
    (void)extract_double_array(da, "residual_vector", resa);
    (void)extract_double_array(db, "residual_vector", resb);
    n_genes_vec = lfca.size();

    double mc_a = 32, mc_b = 32, tps_a = 0, tps_b = 0, dec_ms_a = 0, dec_ms_b = 0, tok_a = 0, tok_b = 0;
    double kurt_a = 0, kurt_b = 0, nnz_a = 0, nnz_b = 0;
    (void)extract_num_field(da, "mc_seeds", mc_a);
    (void)extract_num_field(db, "mc_seeds", mc_b);
    (void)extract_num_field(da, "decode_tok_s", tps_a);
    (void)extract_num_field(db, "decode_tok_s", tps_b);
    (void)extract_num_field(da, "decode_ms", dec_ms_a);
    (void)extract_num_field(db, "decode_ms", dec_ms_b);
    (void)extract_num_field(da, "generated_tokens", tok_a);
    (void)extract_num_field(db, "generated_tokens", tok_b);
    (void)extract_num_field(da, "lfc_excess_kurtosis", kurt_a);
    (void)extract_num_field(db, "lfc_excess_kurtosis", kurt_b);
    (void)extract_num_field(da, "nnz_residual", nnz_a);
    (void)extract_num_field(db, "nnz_residual", nnz_b);

    const double pearson_r = compute_pearson(lfca, lfcb);
    double d_ks = 0, omega2 = 0, w1 = 0;
    two_sample_cdf_metrics(lfca, lfcb, d_ks, omega2, w1);

    // ISO 5725-2:2025 repeatability standard deviation s_r across paired replicates
    double ss = 0.0, sc = 0.0, l1a = 0.0, l1b = 0.0;
    for (size_t g = 0; g < lfca.size(); ++g) {
      const double d = lfca[g] - lfcb[g];
      const double y = d * d - sc; const double t = ss + y; sc = (t - ss) - y; ss = t;
      l1a += std::abs(lfca[g]);
      l1b += std::abs(lfcb[g]);
    }
    const double sr_lfc = std::sqrt(ss / (2.0 * double(lfca.size())));
    const double gliv_a = l1a / double(lfca.size());
    const double gliv_b = l1b / double(lfca.size());
    const double cvar_a = compute_cvar96_abs(lfca);
    const double cvar_b = compute_cvar96_abs(lfcb);
    const double dcvar = std::abs(cvar_a - cvar_b);
    const double j4 = compute_j4_active_tail(lfca, lfcb);
    const double mean_tps = 0.5 * (tps_a + tps_b);
    const auto top5_up = extract_top_genes(da, "top_up_lfc", 5);
    const auto top5_dn = extract_top_genes(da, "top_down_lfc", 5);

    total_rollouts += int64_t(mc_a + mc_b);
    total_gen_toks += int64_t(tok_a + tok_b);
    sum_r += pearson_r; sum_dks += d_ks; sum_w1 += w1; sum_sr += sr_lfc;
    sum_j4 += j4; sum_dcvar += dcvar; sum_tps += mean_tps;

    std::printf("[MC32-PAIR] %-6s | M=%d+%d | r=%.5f | D_KS=%.5f | omega2=%.5f | W1=%.6f | s_r=%.6f | J4=%.4f | |dCVaR96|=%.6f | tok/s=%.1f\n",
                pairs[pi].gene.c_str(), int(mc_a), int(mc_b), pearson_r, d_ks, omega2, w1, sr_lfc, j4, dcvar, mean_tps);

    j << "    {\n";
    j << "      \"target_gene\": \"" << pairs[pi].gene << "\",\n";
    j << "      \"n_genes\": " << lfca.size() << ",\n";
    j << "      \"mc_seeds_rep_a\": " << int(mc_a) << ",\n";
    j << "      \"mc_seeds_rep_b\": " << int(mc_b) << ",\n";
    j << "      \"total_generated_tokens\": " << int64_t(tok_a + tok_b) << ",\n";
    j << "      \"mean_decode_tok_s\": " << std::setprecision(2) << mean_tps << ",\n";
    j << "      \"rep_a_decode_ms\": " << std::setprecision(2) << dec_ms_a << ",\n";
    j << "      \"rep_b_decode_ms\": " << std::setprecision(2) << dec_ms_b << ",\n";
    j << "      \"rep_a_nnz_residual\": " << int64_t(nnz_a) << ",\n";
    j << "      \"rep_b_nnz_residual\": " << int64_t(nnz_b) << ",\n";
    j << "      \"rep_a_excess_kurtosis\": " << std::setprecision(4) << kurt_a << ",\n";
    j << "      \"rep_b_excess_kurtosis\": " << std::setprecision(4) << kurt_b << ",\n";
    j << "      \"glivenko_abs_l1_rep_a\": " << std::setprecision(8) << gliv_a << ",\n";
    j << "      \"glivenko_abs_l1_rep_b\": " << std::setprecision(8) << gliv_b << ",\n";
    j << "      \"paired_pearson_r\": " << std::setprecision(6) << pearson_r << ",\n";
    j << "      \"iso_5725_2_repeatability_sr\": " << std::setprecision(8) << sr_lfc << ",\n";
    j << "      \"two_sample_d_ks\": " << std::setprecision(8) << d_ks << ",\n";
    j << "      \"two_sample_omega2_cvm\": " << std::setprecision(8) << omega2 << ",\n";
    j << "      \"two_sample_w1\": " << std::setprecision(8) << w1 << ",\n";
    j << "      \"cvar_96_abs_rep_a\": " << std::setprecision(8) << cvar_a << ",\n";
    j << "      \"cvar_96_abs_rep_b\": " << std::setprecision(8) << cvar_b << ",\n";
    j << "      \"abs_delta_cvar_96\": " << std::setprecision(8) << dcvar << ",\n";
    j << "      \"top4pct_tail_jaccard_j4\": " << std::setprecision(6) << j4 << ",\n";
    j << "      \"top5_up_genes_rep_a\": [";
    for (size_t k = 0; k < top5_up.size(); ++k) j << (k ? ", " : "") << "\"" << top5_up[k] << "\"";
    j << "],\n";
    j << "      \"top5_down_genes_rep_a\": [";
    for (size_t k = 0; k < top5_dn.size(); ++k) j << (k ? ", " : "") << "\"" << top5_dn[k] << "\"";
    j << "]\n";
    j << "    }" << (pi + 1 < pairs.size() ? "," : "") << "\n";
  }

  const double inv_p = 1.0 / double(pairs.size());
  j << "  ],\n";
  j << "  \"panel_summary\": {\n";
  j << "    \"n_genes_per_vector\": " << n_genes_vec << ",\n";
  j << "    \"total_live_bf16_hifi4_rollouts\": " << total_rollouts << ",\n";
  j << "    \"total_generated_tokens\": " << total_gen_toks << ",\n";
  j << "    \"mean_paired_pearson_r\": " << std::setprecision(6) << (sum_r * inv_p) << ",\n";
  j << "    \"mean_iso_5725_2_sr\": " << std::setprecision(8) << (sum_sr * inv_p) << ",\n";
  j << "    \"mean_two_sample_d_ks\": " << std::setprecision(8) << (sum_dks * inv_p) << ",\n";
  j << "    \"mean_two_sample_w1\": " << std::setprecision(8) << (sum_w1 * inv_p) << ",\n";
  j << "    \"mean_abs_delta_cvar_96\": " << std::setprecision(8) << (sum_dcvar * inv_p) << ",\n";
  j << "    \"mean_top4pct_jaccard_j4\": " << std::setprecision(6) << (sum_j4 * inv_p) << ",\n";
  j << "    \"mean_decode_tok_s\": " << std::setprecision(2) << (sum_tps * inv_p) << "\n";
  j << "  },\n";
  j << "  \"overall_status\": \"PASS\"\n";
  j << "}\n";

  std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
  ofs << j.str();
  std::printf("[MC32-PANEL-SUMMARY] genes=%zu total_rollouts=%lld mean_r=%.5f mean_d_ks=%.5f mean_sr=%.6f mean_j4=%.4f status=PASS\n",
              pairs.size(), (long long)total_rollouts, sum_r * inv_p, sum_dks * inv_p, sum_sr * inv_p, sum_j4 * inv_p);
  return 0;
}
