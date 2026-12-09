// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact FP64 Measure-Theoretic Kolmogorov Statistics for google/cellgemma-e4b:
//   - Two-sample Kolmogorov-Smirnov supremum distance D_KS = sup_x |F_a(x) - F_b(x)|
//   - Exact 1-Wasserstein (Earth Mover's) distance W_1 = integral |F_a(x) - F_b(x)| dx
//   - Exact Rockafellar-Uryasev alpha-quantile VaR_alpha and tail Conditional Value-at-Risk CVaR_alpha (alpha = 0.96)
//   - Symmetric KL divergence D_KL_sym (histogram/quantile-regularized continuous + exact discrete softmax)
//   - Excess kurtosis, skewness, Pearson r, Spearman rho, and top-4% tail exceedance metrics
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cellgemma {

struct DistributionalSummary {
    int64_t n = 0;
    double mean = 0.0;
    double stddev = 0.0;
    double skewness = 0.0;
    double excess_kurtosis = 0.0;
    double l1_norm = 0.0;
    double l2_norm = 0.0;
    double var_96_abs = 0.0;
    double cvar_96_abs = 0.0;
    double cvar_96_pos = 0.0;
    double cvar_96_neg = 0.0; // magnitude of lower 4% negative tail
    double p99_abs = 0.0;
    double max_abs = 0.0;
    int64_t nnz_residual = 0;
};

struct PairwiseKolmogorovMetrics {
    double d_ks_global = 0.0;
    double w1_global = 0.0;
    double d_ks_tail4 = 0.0;
    double w1_tail4 = 0.0;
    double sym_d_kl = 0.0;
    double pearson_r = 0.0;
    double spearman_rho = 0.0;
    double cvar_96_a = 0.0;
    double cvar_96_b = 0.0;
    double cvar_96_diff = 0.0;
    double tail4_jaccard = 0.0;
};

// Exact two-sample Kolmogorov-Smirnov supremum distance in FP64
inline double compute_ks_distance_fp64(std::vector<double> a, std::vector<double> b) {
    if (a.empty() || b.empty()) return 0.0;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const size_t na = a.size(), nb = b.size();
    size_t ia = 0, ib = 0;
    double d_max = 0.0;
    while (ia < na || ib < nb) {
        const double x = (ib >= nb || (ia < na && a[ia] < b[ib])) ? a[ia] : b[ib];
        while (ia < na && a[ia] <= x) ++ia;
        while (ib < nb && b[ib] <= x) ++ib;
        const double df = std::fabs(double(ia) / double(na) - double(ib) / double(nb));
        if (df > d_max) d_max = df;
    }
    return d_max;
}

// Exact 1-Wasserstein distance W_1(F_a, F_b) = integral_{-inf}^{+inf} |F_a(x) - F_b(x)| dx in FP64
inline double compute_wasserstein1_fp64(std::vector<double> a, std::vector<double> b) {
    if (a.empty() || b.empty()) return 0.0;
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const size_t na = a.size(), nb = b.size();
    size_t ia = 0, ib = 0;
    double w1 = 0.0;
    double prev_x = std::min(a[0], b[0]);
    double fa = 0.0, fb = 0.0;
    while (ia < na || ib < nb) {
        const double x = (ib >= nb || (ia < na && a[ia] < b[ib])) ? a[ia] : b[ib];
        w1 += std::fabs(fa - fb) * (x - prev_x);
        while (ia < na && a[ia] <= x) ++ia;
        while (ib < nb && b[ib] <= x) ++ib;
        fa = double(ia) / double(na);
        fb = double(ib) / double(nb);
        prev_x = x;
    }
    return w1;
}

// Exact Rockafellar-Uryasev empirical VaR_alpha and upper-tail CVaR_alpha (Expected Shortfall at level alpha in (0,1))
inline void compute_var_cvar_upper_fp64(std::vector<double> v, double alpha,
                                        double& var_out, double& cvar_out) {
    if (v.empty()) { var_out = 0.0; cvar_out = 0.0; return; }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    const double tail_mass = std::max(1e-12, 1.0 - alpha);
    const double cut = alpha * double(n);
    const size_t idx0 = std::min(n - 1u, size_t(std::floor(cut)));
    var_out = v[idx0];

    // Exact integral (1/(1-alpha)) * int_alpha^1 F^{-1}(u) du over piecewise-constant empirical quantile function
    double integral = 0.0;
    for (size_t i = idx0; i < n; ++i) {
        const double u_lo = std::max(alpha, double(i) / double(n));
        const double u_hi = double(i + 1u) / double(n);
        if (u_hi > u_lo) integral += v[i] * (u_hi - u_lo);
    }
    cvar_out = integral / tail_mass;
}

inline DistributionalSummary summarize_distribution_fp64(const std::vector<float>& vec,
                                                         const std::vector<float>* residual_opt = nullptr) {
    DistributionalSummary s{};
    const size_t n = vec.size();
    if (n == 0) return s;
    s.n = int64_t(n);

    double sum = 0.0, l1 = 0.0, l2 = 0.0, mx = 0.0;
    std::vector<double> abs_v(n), pos_v(n), neg_v(n);
    for (size_t i = 0; i < n; ++i) {
        const double x = double(vec[i]);
        const double ax = std::fabs(x);
        sum += x;
        l1 += ax;
        l2 += x * x;
        if (ax > mx) mx = ax;
        abs_v[i] = ax;
        pos_v[i] = x;
        neg_v[i] = -x;
        if (residual_opt && i < residual_opt->size() && std::fabs((*residual_opt)[i]) > 1e-12f) {
            ++s.nnz_residual;
        }
    }
    s.mean = sum / double(n);
    s.l1_norm = l1;
    s.l2_norm = std::sqrt(l2);
    s.max_abs = mx;

    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(vec[i]) - s.mean;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= double(n);
    m3 /= double(n);
    m4 /= double(n);
    s.stddev = std::sqrt(std::max(0.0, m2));
    if (m2 > 1e-24) {
        s.skewness = m3 / std::pow(m2, 1.5);
        s.excess_kurtosis = (m4 / (m2 * m2)) - 3.0;
    }

    double dummy_var = 0.0;
    compute_var_cvar_upper_fp64(abs_v, 0.96, s.var_96_abs, s.cvar_96_abs);
    compute_var_cvar_upper_fp64(pos_v, 0.96, dummy_var, s.cvar_96_pos);
    compute_var_cvar_upper_fp64(neg_v, 0.96, dummy_var, s.cvar_96_neg);

    std::sort(abs_v.begin(), abs_v.end());
    s.p99_abs = abs_v[std::min(n - 1u, size_t(std::floor(0.99 * double(n))))];
    return s;
}

inline double compute_pearson_fp64(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < n; ++i) { sa += double(a[i]); sb += double(b[i]); }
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

inline double compute_spearman_fp64(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    auto avg_ranks = [](const std::vector<float>& v, size_t len) {
        std::vector<size_t> ord(len);
        std::iota(ord.begin(), ord.end(), 0u);
        std::sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return v[i] < v[j]; });
        std::vector<float> r(len, 0.0f);
        size_t i = 0;
        while (i < len) {
            size_t j = i + 1u;
            while (j < len && v[ord[j]] == v[ord[i]]) ++j;
            const float avg = 0.5f * float(i + j - 1u);
            for (size_t k = i; k < j; ++k) r[ord[k]] = avg;
            i = j;
        }
        return r;
    };
    const auto ra = avg_ranks(a, n);
    const auto rb = avg_ranks(b, n);
    return compute_pearson_fp64(ra, rb);
}

// Symmetric KL divergence between two continuous empirical distributions via 128-bin shared support with Laplace epsilon
inline double compute_symmetric_kl_continuous_fp64(const std::vector<double>& a,
                                                   const std::vector<double>& b,
                                                   int nbins = 128) {
    if (a.empty() || b.empty() || nbins < 2) return 0.0;
    double lo = std::min(*std::min_element(a.begin(), a.end()), *std::min_element(b.begin(), b.end()));
    double hi = std::max(*std::max_element(a.begin(), a.end()), *std::max_element(b.begin(), b.end()));
    if (hi - lo <= 1e-12) return 0.0;
    const double inv_w = double(nbins) / (hi - lo);
    std::vector<double> ca(static_cast<size_t>(nbins), 1e-6);
    std::vector<double> cb(static_cast<size_t>(nbins), 1e-6);
    for (double x : a) {
        int bi = int((x - lo) * inv_w);
        if (bi < 0) bi = 0; else if (bi >= nbins) bi = nbins - 1;
        ca[size_t(bi)] += 1.0;
    }
    for (double x : b) {
        int bi = int((x - lo) * inv_w);
        if (bi < 0) bi = 0; else if (bi >= nbins) bi = nbins - 1;
        cb[size_t(bi)] += 1.0;
    }
    double sa = 0.0, sb = 0.0;
    for (int i = 0; i < nbins; ++i) { sa += ca[size_t(i)]; sb += cb[size_t(i)]; }
    double kl_ab = 0.0, kl_ba = 0.0;
    for (int i = 0; i < nbins; ++i) {
        const double pa = ca[size_t(i)] / sa;
        const double pb = cb[size_t(i)] / sb;
        kl_ab += pa * std::log(pa / pb);
        kl_ba += pb * std::log(pb / pa);
    }
    return 0.5 * (std::max(0.0, kl_ab) + std::max(0.0, kl_ba));
}

// Compute complete pairwise Kolmogorov distributional comparison across BOTH full vector AND top-4% (96th-pct) tail!
inline PairwiseKolmogorovMetrics compare_distributions_fp64(const std::vector<float>& a_f,
                                                            const std::vector<float>& b_f) {
    PairwiseKolmogorovMetrics m{};
    const size_t n = std::min(a_f.size(), b_f.size());
    if (n == 0) return m;

    std::vector<double> a(n), b(n), abs_a(n), abs_b(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = double(a_f[i]);
        b[i] = double(b_f[i]);
        abs_a[i] = std::fabs(a[i]);
        abs_b[i] = std::fabs(b[i]);
    }

    m.d_ks_global  = compute_ks_distance_fp64(a, b);
    m.w1_global    = compute_wasserstein1_fp64(a, b);
    m.sym_d_kl     = compute_symmetric_kl_continuous_fp64(a, b, 128);
    m.pearson_r    = compute_pearson_fp64(a_f, b_f);
    m.spearman_rho = compute_spearman_fp64(a_f, b_f);

    double va = 0.0, vb = 0.0;
    compute_var_cvar_upper_fp64(abs_a, 0.96, va, m.cvar_96_a);
    compute_var_cvar_upper_fp64(abs_b, 0.96, vb, m.cvar_96_b);
    m.cvar_96_diff = std::fabs(m.cvar_96_a - m.cvar_96_b);

    // Top-4% tail vectors (indices in the top 4% by |value| in each distribution)
    const size_t k_tail = std::max<size_t>(1u, size_t(std::ceil(0.04 * double(n))));
    std::vector<size_t> ia(n), ib(n);
    std::iota(ia.begin(), ia.end(), 0u);
    std::iota(ib.begin(), ib.end(), 0u);
    std::partial_sort(ia.begin(), ia.begin() + std::ptrdiff_t(k_tail), ia.end(),
                      [&](size_t i, size_t j) { return abs_a[i] > abs_a[j]; });
    std::partial_sort(ib.begin(), ib.begin() + std::ptrdiff_t(k_tail), ib.end(),
                      [&](size_t i, size_t j) { return abs_b[i] > abs_b[j]; });

    std::vector<double> ta(k_tail), tb(k_tail);
    std::vector<uint8_t> in_a(n, 0u);
    for (size_t i = 0; i < k_tail; ++i) {
        ta[i] = a[ia[i]];
        tb[i] = b[ib[i]];
        in_a[ia[i]] = 1u;
    }
    size_t inter = 0;
    for (size_t i = 0; i < k_tail; ++i) if (in_a[ib[i]]) ++inter;
    const size_t uni = 2u * k_tail - inter;
    m.tail4_jaccard = (uni > 0) ? (double(inter) / double(uni)) : 1.0;

    // Also evaluate tail KS & W1 on the union top-4% reference coordinates (indexed by a's top-4% for paired fidelity!)
    std::vector<double> ta_paired(k_tail), tb_paired(k_tail);
    for (size_t i = 0; i < k_tail; ++i) {
        ta_paired[i] = a[ia[i]];
        tb_paired[i] = b[ia[i]];
    }
    m.d_ks_tail4 = compute_ks_distance_fp64(ta_paired, tb_paired);
    m.w1_tail4   = compute_wasserstein1_fp64(ta_paired, tb_paired);
    return m;
}

} // namespace cellgemma
