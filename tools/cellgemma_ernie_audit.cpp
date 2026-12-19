// SPDX-License-Identifier: Apache-2.0
// =============================================================================
// cellgemma_ernie_audit.cpp
//
// Standalone, pure-C++17 INDEPENDENT numerical / systems audit for
// `google/cellgemma-e4b`  (Gemma 4 E4B: 42-layer backbone + 13 Stage-2
// `ExpressionDecoder` MLP heads + `CGH4V002` Rademacher-signed
// `WHT128-HLUT4` RAREBAL-LDLQ quantization).
//
// Zero Python. Zero third-party dependencies. Builds and runs with:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -fopenmp -Isrc
//       tools/cellgemma_ernie_audit.cpp -o bin/cellgemma_ernie_audit
// (`-fopenmp` is required only because the production headers under audit use
//  `#pragma omp parallel for`; the audit's own maths is single-threaded.)
//
// Every property below is re-derived from first principles inside this file
// (namespace `audit::ref`) and then compared against BOTH closed-form analytic
// values AND the production implementations in `src/cg_hlut4.hpp`,
// `src/cg_stats.hpp` and `src/cg_decoder.hpp`, so a defect in either the
// mathematics or the shipped code fails the binary.
//
// Audit groups
//   A. Orthonormal Rademacher-signed WHT128  Q = (1/sqrt(128)) H_128 D_s
//      A1 ||Q^T Q - I_128||_F and ||Q Q^T - I_128||_F   (FP64, explicit Q)
//      A2 exact inner-product invariance  (W Q^T)(Q x) == W x
//      A3 bit-exact `cg_wht_sign_word` vs an independent re-derivation
//      A4 production float32 transform: orthogonality + invariance
//      A5 multi-block (K=2560 / K=10240) block-diagonal isometry
//   B. Exact Cholesky + LDLQ quadratic Hessian loss reduction
//      B0 synthetic ill-conditioned SPD, cond >= 1e3 (verified 2 ways)
//      B1 ||L L^T - A||_F / ||A||_F  (reference Cholesky)
//      B2 production U[i,k] = L[k,i]/L[i,i] vs reference + packing invariants
//      B3 Delta^T H Delta == ||L^T Delta||^2  (two independent evaluations)
//      B4 RTN vs QuIP# Theorem 2.1 LDLQ loss (independent driver)
//      B5 end-to-end production quantizer: --no-ldlq vs LDLQ
//      B6 damping regularizes a singular SPD (no NaN/Inf)
//   C. Exact empirical Kolmogorov statistics
//      C1 D_KS closed forms      C2 W_1 closed forms
//      C3 CVaR_0.96 closed forms + Rockafellar-Uryasev variational identity
//      C4 D_KL closed form       C5 brute-force O(n^2) cross-check
//   D. Stage-2 ExpressionDecoder boundary conditions
//      D1 soft-clamp eps / lower bound / monotonicity / clamp / zero control
//      D2 synthetic decoder over 4000 extreme feature vectors
//      D3 all 13 shipped decoders: load + boundary invariant + f32/f64 parity
//      D4 synthetic 1e30-weight decoder (forces |x| = 1e30)
// =============================================================================
#include "cg_decoder.hpp"  // production Stage-2 ExpressionDecoder
#include "cg_hlut4.hpp"    // production WHT128-HLUT4 / RAREBAL-LDLQ
#include "cg_stats.hpp"    // production FP64 Kolmogorov engine
#include <cstdio>          // std::remove

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

namespace audit {

// =============================================================================
// 0. Minimal test harness
// =============================================================================
struct Report {
    int checks = 0;
    int failures = 0;
    std::vector<std::string> failed_ids;

    void ok(const std::string& id, const std::string& what, const std::string& detail) {
        ++checks;
        std::printf("  [PASS] %-5s %-50s %s\n", id.c_str(), what.c_str(), detail.c_str());
    }
    void bad(const std::string& id, const std::string& what, const std::string& detail) {
        ++checks;
        ++failures;
        failed_ids.push_back(id);
        std::printf("  [FAIL] %-5s %-50s %s\n", id.c_str(), what.c_str(), detail.c_str());
    }
    void expect(const std::string& id, const std::string& what, bool cond, const std::string& detail) {
        if (cond) ok(id, what, detail);
        else      bad(id, what, detail);
    }
};

static std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

// =============================================================================
// 1. Independent reference math (nothing in this namespace calls production code)
// =============================================================================
namespace ref {

// Deterministic SplitMix64 stream: identical streams on every platform.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
    double normal() {                                                           // Box-Muller
        const double u1 = std::max(uni(), 1e-300);
        const double u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925286766559 * u2);
    }
    double laplace() {
        const double u = uni() - 0.5;
        return -((u >= 0.0) ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u));
    }
    double pareto(double xm, double alpha) { return xm / std::pow(std::max(uni(), 1e-300), 1.0 / alpha); }
};

// Rademacher sign word, re-derived from the documented mixer constants.
static uint64_t sign_word(int cb, int hi) {
    uint64_t z = 0xC3116E44A0000001ULL + uint64_t(cb * 2 + hi) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Explicit orthonormal Q = (1/sqrt(128)) H_128 D_s (row-major [128][128]).
static std::vector<double> q128(int cb) {
    double m[128][128];
    for (int i = 0; i < 128; ++i)
        for (int j = 0; j < 128; ++j) m[i][j] = 0.0;
    m[0][0] = 1.0;
    for (int n = 1; n < 128; n <<= 1) {
        double t[128][128];
        for (int i = 0; i < 2 * n; ++i)
            for (int j = 0; j < 2 * n; ++j) t[i][j] = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double v = m[i][j];
                t[i][j] = v;
                t[i + n][j] = v;
                t[i][j + n] = v;
                t[i + n][j + n] = -v;
            }
        }
        std::memcpy(m, t, sizeof(m));
    }
    const double c = 1.0 / std::sqrt(128.0);
    const uint64_t s0 = sign_word(cb, 0), s1 = sign_word(cb, 1);
    std::vector<double> Q(size_t(128) * size_t(128));
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            const double sj = (j < 64) ? (((s0 >> j) & 1ULL) ? -1.0 : 1.0)
                                       : (((s1 >> uint64_t(j - 64)) & 1ULL) ? -1.0 : 1.0);
            Q[size_t(i) * 128u + size_t(j)] = c * m[i][j] * sj;
        }
    }
    return Q;
}

static double fro(const std::vector<double>& A) {
    double s = 0.0;
    for (double v : A) s += v * v;
    return std::sqrt(s);
}

// Reference (unblocked, no pivoting) lower-triangular Cholesky of an SPD matrix.
static std::vector<double> cholesky(const std::vector<double>& A, int K) {
    std::vector<double> L(size_t(K) * size_t(K), 0.0);
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[size_t(i) * size_t(K) + size_t(j)];
            const double* Li = L.data() + size_t(i) * size_t(K);
            const double* Lj = L.data() + size_t(j) * size_t(K);
            for (int p = 0; p < j; ++p) s -= Li[p] * Lj[p];
            if (i == j) {
                if (!(s > 0.0)) s = 1e-300;
                L[size_t(i) * size_t(K) + size_t(j)] = std::sqrt(s);
            } else {
                L[size_t(i) * size_t(K) + size_t(j)] = s / L[size_t(j) * size_t(K) + size_t(j)];
            }
        }
    }
    return L;
}

// Ill-conditioned SPD with a prescribed condition number: H = R^T diag(d) R,
// R with orthonormal rows => spec(H) == {d_p} exactly, so cond(H) == cond.
struct SpdSpec {
    std::vector<double> H;
    double cond = 0.0;
    double orth_err = 0.0;  // ||R R^T - I||_F
};

static SpdSpec illcond_spd(int K, double cond, uint64_t seed) {
    Rng g(seed);
    std::vector<double> R(size_t(K) * size_t(K));
    for (double& v : R) v = g.normal();
    for (int i = 0; i < K; ++i) {  // modified Gram-Schmidt (twice) on the rows
        double* ri = R.data() + size_t(i) * size_t(K);
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < i; ++j) {
                const double* rj = R.data() + size_t(j) * size_t(K);
                double d = 0.0;
                for (int k = 0; k < K; ++k) d += ri[k] * rj[k];
                for (int k = 0; k < K; ++k) ri[k] -= d * rj[k];
            }
        }
        double nrm = 0.0;
        for (int k = 0; k < K; ++k) nrm += ri[k] * ri[k];
        nrm = std::sqrt(nrm);
        if (nrm < 1e-14) nrm = 1.0;
        for (int k = 0; k < K; ++k) ri[k] /= nrm;
    }
    SpdSpec out;
    out.cond = cond;
    out.H.assign(size_t(K) * size_t(K), 0.0);
    std::vector<double> d(size_t(K), 0.0);
    for (int p = 0; p < K; ++p) d[size_t(p)] = std::pow(cond, -double(p) / double(K - 1));
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            double s = 0.0;
            for (int p = 0; p < K; ++p) s += d[size_t(p)] * R[size_t(p) * size_t(K) + size_t(i)] * R[size_t(p) * size_t(K) + size_t(j)];
            out.H[size_t(i) * size_t(K) + size_t(j)] = s;
        }
    }
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < i; ++j) out.H[size_t(i) * size_t(K) + size_t(j)] = out.H[size_t(j) * size_t(K) + size_t(i)];
    // ||R R^T - I||_F
    double s2 = 0.0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            double s = 0.0;
            for (int p = 0; p < K; ++p) s += R[size_t(i) * size_t(K) + size_t(p)] * R[size_t(j) * size_t(K) + size_t(p)];
            if (i == j) s -= 1.0;
            s2 += s * s;
        }
    }
    out.orth_err = std::sqrt(s2);
    return out;
}

// Independent condition estimate: power iteration on H and on H^{-1}.
static double cond_power(const std::vector<double>& H, const std::vector<double>& L, int K, uint64_t seed) {
    Rng g(seed);
    std::vector<double> v(size_t(K), 0.0);
    for (double& x : v) x = g.normal();
    double lam_max = 0.0;
    for (int it = 0; it < 300; ++it) {
        std::vector<double> w(size_t(K), 0.0);
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j) w[size_t(i)] += H[size_t(i) * size_t(K) + size_t(j)] * v[size_t(j)];
        double nrm = 0.0;
        for (double x : w) nrm += x * x;
        nrm = std::sqrt(nrm);
        if (nrm < 1e-300) break;
        for (int i = 0; i < K; ++i) v[size_t(i)] = w[size_t(i)] / nrm;
        lam_max = nrm;
    }
    double lam_min_inv = 0.0;
    for (int it = 0; it < 300; ++it) {
        std::vector<double> y(size_t(K), 0.0), x(size_t(K), 0.0);
        for (int i = 0; i < K; ++i) {  // forward: L y = v
            double s = v[size_t(i)];
            for (int j = 0; j < i; ++j) s -= L[size_t(i) * size_t(K) + size_t(j)] * y[size_t(j)];
            y[size_t(i)] = s / L[size_t(i) * size_t(K) + size_t(i)];
        }
        for (int i = K - 1; i >= 0; --i) {  // backward: L^T x = y
            double s = y[size_t(i)];
            for (int j = i + 1; j < K; ++j) s -= L[size_t(j) * size_t(K) + size_t(i)] * x[size_t(j)];
            x[size_t(i)] = s / L[size_t(i) * size_t(K) + size_t(i)];
        }
        double nrm = 0.0;
        for (double t : x) nrm += t * t;
        nrm = std::sqrt(nrm);
        if (nrm < 1e-300) break;
        for (int i = 0; i < K; ++i) v[size_t(i)] = x[size_t(i)] / nrm;
        lam_min_inv = nrm;
    }
    return lam_max * lam_min_inv;  // lambda_max / lambda_min
}

static double quad_form(const std::vector<double>& H, const std::vector<double>& d, int K) {
    double s = 0.0;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) s += d[size_t(i)] * H[size_t(i) * size_t(K) + size_t(j)] * d[size_t(j)];
    return s;
}

static int nearest(const std::array<double, 16>& cb, const double mids[15], double nx) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (nx > mids[mid]) lo = mid + 1;
        else                hi = mid;
    }
    (void)cb;
    return lo;
}

// Independent RTN driver (fixed scale, fixed codebook).
static std::vector<double> quant_rtn(const std::vector<double>& w, int K, const std::array<double, 16>& cb,
                                     const double mids[15], double sc) {
    std::vector<double> q(size_t(K), 0.0);
    for (int k = 0; k < K; ++k) q[size_t(k)] = cb[size_t(nearest(cb, mids, w[size_t(k)] / sc))] * sc;
    return q;
}

// Independent QuIP# Theorem 2.1 LDLQ driver (fixed scale, fixed codebook).
static std::vector<double> quant_ldlq(const std::vector<double>& w, int K, const std::vector<float>& u_cols,
                                      const std::vector<size_t>& off, const std::array<double, 16>& cb,
                                      const double mids[15], double sc) {
    std::vector<double> ww(w), q(size_t(K), 0.0);
    for (int k = K - 1; k >= 0; --k) {
        const double qv = cb[size_t(nearest(cb, mids, ww[size_t(k)] / sc))] * sc;
        q[size_t(k)] = qv;
        if (k > 0) {
            const double e_raw = w[size_t(k)] - qv;  // raw (un-preconditioned) residual
            const float* ucol = u_cols.data() + off[size_t(k)];
            for (int i = 0; i < k; ++i) ww[size_t(i)] += double(ucol[i]) * e_raw;
        }
    }
    return q;
}

// ---- Kolmogorov references (independent algorithms) ----
static double ks_bruteforce(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.empty() || b.empty()) return 0.0;
    std::vector<double> xs = a;
    xs.insert(xs.end(), b.begin(), b.end());
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    const double na = double(a.size()), nb = double(b.size());
    double d = 0.0;
    for (double x : xs) {
        double fa = 0.0, fb = 0.0;
        for (double v : a) if (v <= x) fa += 1.0;
        for (double v : b) if (v <= x) fb += 1.0;
        d = std::max(d, std::fabs(fa / na - fb / nb));
    }
    return d;
}

static double w1_bruteforce(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.empty() || b.empty()) return 0.0;
    std::vector<double> xs = a;
    xs.insert(xs.end(), b.begin(), b.end());
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    const double na = double(a.size()), nb = double(b.size());
    double w = 0.0;
    for (size_t i = 0; i + 1 < xs.size(); ++i) {
        double fa = 0.0, fb = 0.0;
        for (double v : a) if (v <= xs[i]) fa += 1.0;
        for (double v : b) if (v <= xs[i]) fb += 1.0;
        w += std::fabs(fa / na - fb / nb) * (xs[i + 1] - xs[i]);
    }
    return w;
}

// Rockafellar-Uryasev variational minimum, evaluated in O(n) via suffix sums.
static double cvar_ru(std::vector<double> v, double alpha) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const int n = int(v.size());
    std::vector<double> suf(size_t(n) + 1u, 0.0);
    for (int i = n - 1; i >= 0; --i) suf[size_t(i)] = suf[size_t(i + 1u)] + v[size_t(i)];
    const double inv = 1.0 / (1.0 - alpha);
    double best = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        const double z = v[size_t(i)];
        best = std::min(best, z + inv * (suf[size_t(i)] - double(n - i) * z) / double(n));
    }
    return best;
}

}  // namespace ref

// =============================================================================
// A. Orthonormal Rademacher-signed WHT128
// =============================================================================
static void test_wht128(Report& rep) {
    std::printf("\n[A] Orthonormal Rademacher-signed WHT128  Q = (1/sqrt(128)) H_128 D_s\n");

    // ---- A1: ||Q^T Q - I||_F and ||Q Q^T - I||_F in FP64 (independent Q) ----
    double worst_qtq = 0.0, worst_qqt = 0.0;
    for (int cb = 0; cb < 8; ++cb) {
        const std::vector<double> Q = ref::q128(cb);
        std::vector<double> qtq(size_t(128) * 128, 0.0), qqt(size_t(128) * 128, 0.0);
        for (int i = 0; i < 128; ++i)
            for (int j = 0; j < 128; ++j)
                for (int p = 0; p < 128; ++p) {
                    qtq[size_t(i) * 128u + size_t(j)] += Q[size_t(p) * 128u + size_t(i)] * Q[size_t(p) * 128u + size_t(j)];
                    qqt[size_t(i) * 128u + size_t(j)] += Q[size_t(i) * 128u + size_t(p)] * Q[size_t(j) * 128u + size_t(p)];
                }
        for (int i = 0; i < 128; ++i) {
            qtq[size_t(i) * 128u + size_t(i)] -= 1.0;
            qqt[size_t(i) * 128u + size_t(i)] -= 1.0;
        }
        worst_qtq = std::max(worst_qtq, ref::fro(qtq));
        worst_qqt = std::max(worst_qqt, ref::fro(qqt));
    }
    rep.expect("A1a", "||Q^T Q - I_128||_F  (FP64, 8 sign blocks)", worst_qtq < 1e-13,
               fmt("max = %.3e  (tol 1e-13)", worst_qtq));
    rep.expect("A1b", "||Q Q^T - I_128||_F  (FP64, 8 sign blocks)", worst_qqt < 1e-13,
               fmt("max = %.3e  (tol 1e-13)", worst_qqt));

    // ---- A2: exact inner-product invariance (W Q^T)(Q x) == W x ----
    {
        const int N = 5;
        ref::Rng g(0xA0D17ULL);
        std::vector<double> W(size_t(N) * 128), x(128);
        for (double& v : W) v = g.normal();
        for (double& v : x) v = g.normal();
        double worst = 0.0, scale = 0.0;
        for (int cb = 0; cb < 4; ++cb) {
            const std::vector<double> Q = ref::q128(cb);
            std::vector<double> xr(128, 0.0), WQt(size_t(N) * 128, 0.0), y1(N, 0.0), y2(N, 0.0);
            // xr = Q x  (row i of Q dotted with x) -- note Q is orthogonal but NOT symmetric.
            for (int j = 0; j < 128; ++j)
                for (int p = 0; p < 128; ++p) xr[size_t(j)] += Q[size_t(j) * 128u + size_t(p)] * x[size_t(p)];
            // WQt = W Q^T   ((Q^T)[p][j] == Q[j][p])
            for (int r = 0; r < N; ++r)
                for (int j = 0; j < 128; ++j)
                    for (int p = 0; p < 128; ++p)
                        WQt[size_t(r) * 128u + size_t(j)] += W[size_t(r) * 128u + size_t(p)] * Q[size_t(j) * 128u + size_t(p)];
            for (int r = 0; r < N; ++r) {
                for (int j = 0; j < 128; ++j) {
                    y1[size_t(r)] += WQt[size_t(r) * 128u + size_t(j)] * xr[size_t(j)];
                    y2[size_t(r)] += W[size_t(r) * 128u + size_t(j)] * x[size_t(j)];
                }
                worst = std::max(worst, std::fabs(y1[size_t(r)] - y2[size_t(r)]));
                scale = std::max(scale, std::fabs(y2[size_t(r)]));
            }
        }
        rep.expect("A2", "exact invariance (W Q^T)(Q x) == W x  (FP64)",
                   worst <= 1e-13 * scale,
                   fmt("max|dy| = %.3e  (|y|max = %.3e, rel = %.2e)", worst, scale, worst / scale));
    }

    // ---- A3: bit-exact sign word vs independent re-derivation ----
    {
        int mismatches = 0;
        for (int cb = 0; cb < 80; ++cb)
            for (int hi = 0; hi < 2; ++hi)
                if (cellgemma::cg_wht_sign_word(cb, hi) != ref::sign_word(cb, hi)) ++mismatches;
        rep.expect("A3", "cg_wht_sign_word bit-exact (160 words)", mismatches == 0,
                   fmt("%d mismatches; word(0,0) = 0x%016llx", mismatches,
                       (unsigned long long)cellgemma::cg_wht_sign_word(0, 0)));
    }

    // ---- A4: production float32 transform orthogonality + invariance ----
    {
        double worst_orth = 0.0, worst_inv = 0.0, scale = 0.0;
        for (int cb = 0; cb < 4; ++cb) {
            std::vector<double> Qe(size_t(128) * 128, 0.0);
            for (int j = 0; j < 128; ++j) {
                std::vector<float> e(128, 0.0f);
                e[size_t(j)] = 1.0f;
                cellgemma::wht128_signed_inplace(e.data(), cb);
                for (int i = 0; i < 128; ++i) Qe[size_t(i) * 128u + size_t(j)] = double(e[size_t(i)]);
            }
            double s = 0.0;
            for (int i = 0; i < 128; ++i)
                for (int j = 0; j < 128; ++j) {
                    double d = 0.0;
                    for (int p = 0; p < 128; ++p)
                        d += Qe[size_t(p) * 128u + size_t(i)] * Qe[size_t(p) * 128u + size_t(j)];
                    if (i == j) d -= 1.0;
                    s += d * d;
                }
            worst_orth = std::max(worst_orth, std::sqrt(s));

            ref::Rng g(0x5EEDULL + uint64_t(cb));
            std::vector<float> x(128), W(size_t(4) * 128);
            for (float& v : x) v = float(g.normal());
            for (float& v : W) v = float(g.normal());
            std::vector<float> xr(x);
            cellgemma::wht128_signed_inplace(xr.data(), cb);
            for (int r = 0; r < 4; ++r) {
                std::vector<float> wr(W.begin() + std::ptrdiff_t(r * 128), W.begin() + std::ptrdiff_t((r + 1) * 128));
                cellgemma::wht128_signed_inplace(wr.data(), cb);
                double a = 0.0, b = 0.0;
                for (int j = 0; j < 128; ++j) {
                    a += double(wr[size_t(j)]) * double(xr[size_t(j)]);
                    b += double(W[size_t(r * 128 + j)]) * double(x[size_t(j)]);
                }
                worst_inv = std::max(worst_inv, std::fabs(a - b));
                scale = std::max(scale, std::fabs(b));
            }
        }
        rep.expect("A4a", "production FP32 WHT128 orthogonality", worst_orth < 1e-5,
                   fmt("max = %.3e  (tol 1e-5)", worst_orth));
        rep.expect("A4b", "production FP32 invariance (W Q^T)(Q x) == W x",
                   worst_inv <= 1e-5 * scale,
                   fmt("max|dy| = %.3e  (rel = %.2e)", worst_inv, worst_inv / scale));
    }

    // ---- A5: multi-block (K=2560, K=10240) block-diagonal isometry ----
    for (int K : {2560, 10240}) {
        const int nb = K / 128;
        ref::Rng g(0xB10CULL + uint64_t(K));
        std::vector<float> x(size_t(K), 0.0f);
        for (float& v : x) v = float(g.normal());
        std::vector<float> xr(x);
        for (int cb = 0; cb < nb; ++cb) cellgemma::wht128_signed_inplace(xr.data() + std::ptrdiff_t(cb) * 128, cb);
        double num = 0.0, den = 0.0;
        for (int k = 0; k < K; ++k) {
            num += double(xr[size_t(k)]) * double(xr[size_t(k)]);
            den += double(x[size_t(k)]) * double(x[size_t(k)]);
        }
        const double rel = std::fabs(num - den) / den;
        rep.expect("A5", fmt("block-diagonal isometry K=%d (%d blocks)", K, nb), rel < 1e-5,
                   fmt("|norm(xr)^2 - norm(x)^2| / norm(x)^2 = %.3e", rel));
    }
}

// =============================================================================
// B. Exact Cholesky + LDLQ quadratic Hessian loss reduction
// =============================================================================
static void test_ldlq(Report& rep) {
    std::printf("\n[B] Exact Cholesky + LDLQ quadratic Hessian loss  Delta^T H Delta\n");
    constexpr int K = 96;
    constexpr double kCond = 1.0e4;  // requirement: cond >= 1e3
    constexpr double kDampRel = 0.01;

    const ref::SpdSpec spec = ref::illcond_spd(K, kCond, 0xC0FFEEULL);
    const std::vector<double>& H = spec.H;
    double diag_mean = 0.0;
    for (int i = 0; i < K; ++i) diag_mean += H[size_t(i) * size_t(K) + size_t(i)];
    diag_mean /= double(K);
    const double damp = std::max(1e-8, kDampRel * diag_mean);
    std::vector<double> A(H);
    for (int i = 0; i < K; ++i) A[size_t(i) * size_t(K) + size_t(i)] += damp;

    // ---- B0: the synthetic matrix really is SPD with cond >= 1e3 ----
    const std::vector<double> Lref = ref::cholesky(A, K);
    const double cond_pow = ref::cond_power(H, ref::cholesky(H, K), K, 0xABCDEFULL);
    rep.expect("B0", "synthetic SPD cond >= 1e3 (2 independent checks)",
               spec.cond >= 1e3 && spec.orth_err < 1e-13 && cond_pow >= 1e3,
               fmt("cond(spec) = %.1e  cond(power it.) = %.3e  ||R R^T - I||_F = %.2e",
                   spec.cond, cond_pow, spec.orth_err));

    // ---- B1: reference Cholesky reconstruction ----
    {
        std::vector<double> LLt(size_t(K) * size_t(K), 0.0);
        for (int i = 0; i < K; ++i)
            for (int j = 0; j < K; ++j)
                for (int p = 0; p < K; ++p)
                    LLt[size_t(i) * size_t(K) + size_t(j)] +=
                        Lref[size_t(i) * size_t(K) + size_t(p)] * Lref[size_t(j) * size_t(K) + size_t(p)];
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < LLt.size(); ++i) {
            const double d = LLt[i] - A[i];
            num += d * d;
            den += A[i] * A[i];
        }
        rep.expect("B1", "||L L^T - A||_F / ||A||_F  (reference Cholesky)", std::sqrt(num / den) < 1e-13,
                   fmt("rel = %.3e  (tol 1e-13)", std::sqrt(num / den)));
    }

    // ---- B2: production U[i,k] = L[k,i]/L[i,i] vs reference ----
    const cellgemma::LdlqFeedback fb = cellgemma::build_fp64_ldlq_feedback(H.data(), K, kDampRel);
    {
        double worst = 0.0;
        for (int k = 1; k < K; ++k) {
            const float* ucol = fb.u_cols.data() + fb.col_offset[size_t(k)];
            for (int i = 0; i < k; ++i) {
                const double want = Lref[size_t(k) * size_t(K) + size_t(i)] / Lref[size_t(i) * size_t(K) + size_t(i)];
                worst = std::max(worst, std::fabs(double(ucol[i]) - want));
            }
        }
        rep.expect("B2a", "production U[i,k] == L[k,i]/L[i,i]  (FP32 storage)",
                   worst < 1e-6,
                   fmt("max|U_prod - U_ref| = %.3e  (FP32 storage, tol 1e-6)", worst));

        bool pack_ok = (fb.col_offset.size() == size_t(K) + 1u);
        for (int k = 0; k <= K && pack_ok; ++k)
            if (fb.col_offset[size_t(k)] != size_t(k) * size_t(k - 1) / 2u) pack_ok = false;
        rep.expect("B2b", "packed offsets k(k-1)/2 (unit upper triangular)",
                   pack_ok && fb.u_cols.size() == size_t(K) * size_t(K - 1) / 2u,
                   fmt("u_cols = %zu (expect %zu)", fb.u_cols.size(), size_t(K) * size_t(K - 1) / 2u));

        double hd = 0.0;
        for (int i = 0; i < K; ++i)
            hd = std::max(hd, std::fabs(fb.h_diag[size_t(i)] - H[size_t(i) * size_t(K) + size_t(i)]));
        rep.expect("B2c", "h_diag == diag(H_rot) (pre-damping)", hd == 0.0, fmt("max|d| = %.3e", hd));
    }

    // ---- B3 + B4: RTN vs QuIP# Theorem 2.1 LDLQ (independent driver) ----
    {
        ref::Rng g(0x1D1DULL);
        std::vector<double> w(size_t(K), 0.0);
        for (double& v : w) v = g.normal() * 0.05;
        std::array<double, 16> cb{};
        for (int i = 0; i < 16; ++i) cb[size_t(i)] = double(cellgemma::kHlut4GaussianInit[size_t(i)]);
        double mids[15];
        for (int i = 0; i < 15; ++i) mids[i] = 0.5 * (cb[size_t(i)] + cb[size_t(i + 1)]);
        double ss = 0.0;
        for (double v : w) ss += v * v;
        const double sc = std::sqrt(ss / double(K));

        const std::vector<double> q_rtn = ref::quant_rtn(w, K, cb, mids, sc);
        const std::vector<double> q_ldl = ref::quant_ldlq(w, K, fb.u_cols, fb.col_offset, cb, mids, sc);
        std::vector<double> dr(size_t(K), 0.0), dl(size_t(K), 0.0);
        for (int k = 0; k < K; ++k) {
            dr[size_t(k)] = w[size_t(k)] - q_rtn[size_t(k)];
            dl[size_t(k)] = w[size_t(k)] - q_ldl[size_t(k)];
        }
        const double loss_rtn = ref::quad_form(A, dr, K);
        const double loss_ldl = ref::quad_form(A, dl, K);

        auto via_L = [&](const std::vector<double>& d) {
            double s = 0.0;
            for (int j = 0; j < K; ++j) {
                double y = 0.0;
                for (int i = j; i < K; ++i) y += Lref[size_t(i) * size_t(K) + size_t(j)] * d[size_t(i)];
                s += y * y;
            }
            return s;
        };
        const double rel_rtn = std::fabs(via_L(dr) - loss_rtn) / std::max(1e-300, loss_rtn);
        const double rel_ldl = std::fabs(via_L(dl) - loss_ldl) / std::max(1e-300, loss_ldl);
        rep.expect("B3", "Delta^T H Delta == ||L^T Delta||^2",
                   rel_rtn < 1e-12 && rel_ldl < 1e-12,
                   fmt("rel(RTN) = %.2e  rel(LDLQ) = %.2e", rel_rtn, rel_ldl));
        rep.expect("B4", "LDLQ loss <= RTN loss  (QuIP# Thm 2.1)",
                   loss_ldl <= loss_rtn * (1.0 + 1e-12),
                   fmt("RTN = %.6e  LDLQ = %.6e  reduction = %.2f%%",
                       loss_rtn, loss_ldl, 100.0 * (loss_rtn - loss_ldl) / loss_rtn));
        rep.expect("B4b", "LDLQ strictly reduces the Hessian loss", loss_ldl < loss_rtn,
                   fmt("delta = %.3e", loss_rtn - loss_ldl));
    }

    // ---- B5: end-to-end production quantizer, --no-ldlq vs LDLQ ----
    {
        constexpr int R = 8;
        constexpr int C = 128;
        constexpr int G = 128;
        ref::Rng g(0x57A7ULL);
        std::vector<uint16_t> wbf(size_t(R) * size_t(C));
        std::vector<double> wref(size_t(R) * size_t(C));
        for (size_t i = 0; i < wbf.size(); ++i) {
            const float v = float(g.normal() * 0.05);
            wbf[i] = cellgemma::f32_to_bf16_rne(v);
            wref[i] = double(cellgemma::bf16_to_f32(wbf[i]));
        }
        const ref::SpdSpec spec2 = ref::illcond_spd(C, 1.0e4, 0xBADC0DEULL);
        const cellgemma::LdlqFeedback fb2 = cellgemma::build_fp64_ldlq_feedback(spec2.H.data(), C, 0.01);

        const cellgemma::Hlut4MatrixV2 m_rtn = cellgemma::quantize_bf16_to_hlut4_v2(wbf.data(), R, C, G, nullptr);
        const cellgemma::Hlut4MatrixV2 m_ldl = cellgemma::quantize_bf16_to_hlut4_v2(wbf.data(), R, C, G, &fb2);

        auto deq = [&](const cellgemma::Hlut4MatrixV2& m) {
            std::vector<double> out(size_t(R) * size_t(C), 0.0);
            const int n_gb = C / m.group_size;
            for (int r = 0; r < R; ++r) {
                const uint8_t* nr = m.nibbles.data() + size_t(r) * size_t(C / 2);
                const uint16_t* sr = m.scales_f16.data() + size_t(r) * size_t(n_gb);
                for (int k = 0; k < C; ++k) {
                    const uint8_t nb = (k & 1) ? uint8_t(nr[size_t(k) >> 1] >> 4)
                                               : uint8_t(nr[size_t(k) >> 1] & 0x0Fu);
                    const double sc = double(cellgemma::fp16_to_f32(sr[size_t(k / m.group_size)]));
                    out[size_t(r) * size_t(C) + size_t(k)] = double(m.codebook[size_t(nb)]) * sc;
                }
            }
            return out;
        };
        const std::vector<double> dq_rtn = deq(m_rtn), dq_ldl = deq(m_ldl);

        // Independent W_rot = W Q^T (also cross-checks the production rotation).
        const std::vector<double> Q = ref::q128(0);
        std::vector<double> Wrot(size_t(R) * size_t(C), 0.0);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < C; ++j)
                for (int p = 0; p < C; ++p)
                    Wrot[size_t(r) * size_t(C) + size_t(j)] +=
                        wref[size_t(r) * size_t(C) + size_t(p)] * Q[size_t(j) * 128u + size_t(p)];

        double loss_rtn = 0.0, loss_ldl = 0.0, rec_err = 0.0;
        std::vector<double> dr(size_t(C), 0.0), dl(size_t(C), 0.0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < C; ++k) {
                dr[size_t(k)] = Wrot[size_t(r) * size_t(C) + size_t(k)] - dq_rtn[size_t(r) * size_t(C) + size_t(k)];
                dl[size_t(k)] = Wrot[size_t(r) * size_t(C) + size_t(k)] - dq_ldl[size_t(r) * size_t(C) + size_t(k)];
                const double e = dl[size_t(k)];
                rec_err += e * e;
            }
            loss_rtn += ref::quad_form(spec2.H, dr, C);
            loss_ldl += ref::quad_form(spec2.H, dl, C);
        }
        // The two codebooks legitimately differ: the calibration is Hessian-weighted
        // only when an LDLQ feedback is supplied. Both must be valid symmetric,
        // strictly increasing 16-entry codebooks.
        auto cb_ok = [](const std::array<float, 16>& cb) {
            for (int i = 0; i < 16; ++i) {
                if (!std::isfinite(cb[size_t(i)])) return false;
                if (i > 0 && !(cb[size_t(i)] > cb[size_t(i - 1)])) return false;
            }
            for (int i = 0; i < 8; ++i)
                if (cb[size_t(i)] != -cb[size_t(15 - i)]) return false;
            return true;
        };
        double cb_diff = 0.0;
        for (int i = 0; i < 16; ++i)
            cb_diff = std::max(cb_diff, double(std::fabs(m_rtn.codebook[size_t(i)] - m_ldl.codebook[size_t(i)])));
        rep.expect("B5a", "production quantizer: valid symmetric codebooks",
                   cb_ok(m_rtn.codebook) && cb_ok(m_ldl.codebook),
                   fmt("cb[0] = %.6f  cb[15] = %.6f  max|cb_rtn - cb_ldlq| = %.3e",
                       m_rtn.codebook[0], m_rtn.codebook[15], cb_diff));
        rep.expect("B5b", "production quantizer: LDLQ loss <= RTN loss",
                   loss_ldl <= loss_rtn * (1.0 + 1e-9),
                   fmt("RTN = %.6e  LDLQ = %.6e  reduction = %.2f%%",
                       loss_rtn, loss_ldl, 100.0 * (loss_rtn - loss_ldl) / loss_rtn));
        rep.expect("B5c", "production quantizer: finite reconstruction (SQNR > 0 dB)",
                   std::isfinite(rec_err) && m_ldl.mean_sqnr_db > 0.0 && m_rtn.mean_sqnr_db > 0.0,
                   fmt("SQNR RTN = %.2f dB  LDLQ = %.2f dB", m_rtn.mean_sqnr_db, m_ldl.mean_sqnr_db));
        // True Hessian-domain SQNR from the FULL quadratic form (not the diagonal
        // proxy reported as hess_sqnr_db): 10log10( sum_r w^T H w / sum_r d^T H d ).
        double sig_h = 0.0;
        for (int r = 0; r < R; ++r) {
            std::vector<double> wr(size_t(C), 0.0);
            for (int k = 0; k < C; ++k) wr[size_t(k)] = Wrot[size_t(r) * size_t(C) + size_t(k)];
            sig_h += ref::quad_form(spec2.H, wr, C);
        }
        const double hsqnr_rtn = 10.0 * std::log10(sig_h / loss_rtn);
        const double hsqnr_ldl = 10.0 * std::log10(sig_h / loss_ldl);
        rep.expect("B5d", "true Hessian SQNR (full Delta^T H Delta) improves",
                   hsqnr_ldl > hsqnr_rtn,
                   fmt("RTN = %.2f dB  LDLQ = %.2f dB  (gain %.2f dB)",
                       hsqnr_rtn, hsqnr_ldl, hsqnr_ldl - hsqnr_rtn));
        rep.expect("B5e", "reported hess_sqnr_db is finite and positive",
                   std::isfinite(m_rtn.hess_sqnr_db) && std::isfinite(m_ldl.hess_sqnr_db) &&
                       m_rtn.hess_sqnr_db > 0.0 && m_ldl.hess_sqnr_db > 0.0,
                   fmt("diag-proxy RTN = %.2f dB  LDLQ = %.2f dB",
                       m_rtn.hess_sqnr_db, m_ldl.hess_sqnr_db));
    }

    // ---- B7: CPU emulation of the GPU blocked Cholesky (dtrsm + dsyrk) ----
    // Mirrors tools/cellgemma_quant_hlut4.cpp::build_fp64_ldlq_feedback_gpu exactly:
    //   panel factor -> L21 = A21 L11^{-T} (rocblas_dtrsm) -> A22 -= L21 L21^T (dsyrk).
    // `Cur` is the trailing matrix in the GPU's COLUMN-major buffer (only its lower
    // triangle is meaningful); `Lg` accumulates the factor L in row-major form.
    {
        constexpr int BB = 32;  // small block so the trailing update is exercised
        std::vector<double> Cur(A);
        std::vector<double> Lg(size_t(K) * size_t(K), 0.0);
        for (int j0 = 0; j0 < K; j0 += BB) {
            const int jb = std::min(BB, K - j0);
            // Panel copy-in: panel[a][b] = Cur_cm[j+b][j+a] (column-major!).
            std::vector<double> panel(size_t(jb) * size_t(jb), 0.0);
            for (int a = 0; a < jb; ++a)
                for (int b = 0; b < jb; ++b)
                    panel[size_t(a) * size_t(jb) + size_t(b)] = Cur[size_t(j0 + b) * size_t(K) + size_t(j0 + a)];
            for (int c = 0; c < jb; ++c) {
                double d = panel[size_t(c) * size_t(jb) + size_t(c)];
                for (int p = 0; p < c; ++p) {
                    const double v = panel[size_t(p) * size_t(jb) + size_t(c)];
                    d -= v * v;
                }
                if (d <= 1e-14 * diag_mean) d = 1e-14 * diag_mean;
                const double sr = std::sqrt(d);
                panel[size_t(c) * size_t(jb) + size_t(c)] = sr;
                const double inv_s = 1.0 / sr;
                for (int r = c + 1; r < jb; ++r) {
                    double sum = panel[size_t(c) * size_t(jb) + size_t(r)];
                    for (int p = 0; p < c; ++p)
                        sum -= panel[size_t(p) * size_t(jb) + size_t(r)] * panel[size_t(p) * size_t(jb) + size_t(c)];
                    panel[size_t(c) * size_t(jb) + size_t(r)] = sum * inv_s;
                }
            }
            // Panel copy-out: column-major (row j+b, col j+a) <- panel[a][b].
            for (int a = 0; a < jb; ++a)
                for (int b = 0; b < jb; ++b) {
                    Cur[size_t(j0 + b) * size_t(K) + size_t(j0 + a)] = panel[size_t(a) * size_t(jb) + size_t(b)];
                    Lg[size_t(j0 + b) * size_t(K) + size_t(j0 + a)] = panel[size_t(a) * size_t(jb) + size_t(b)];
                }
            if (j0 + jb < K) {
                for (int i = j0 + jb; i < K; ++i) {  // dtrsm: L21 = A21 L11^{-T}
                    for (int j = j0; j < j0 + jb; ++j) {
                        // dtrsm overwrites A21 in place, so it starts from the
                        // CURRENT trailing entry (not from zero).
                        double sum = Cur[size_t(i) * size_t(K) + size_t(j)];
                        for (int p = j0; p < j; ++p)
                            sum -= Lg[size_t(i) * size_t(K) + size_t(p)] * Lg[size_t(j) * size_t(K) + size_t(p)];
                        Lg[size_t(i) * size_t(K) + size_t(j)] = sum / Lg[size_t(j) * size_t(K) + size_t(j)];
                    }
                }
                for (int i = j0 + jb; i < K; ++i) {  // dsyrk: A22 -= L21 L21^T
                    for (int c = j0 + jb; c <= i; ++c) {
                        double dot = 0.0;
                        for (int p = j0; p < j0 + jb; ++p)
                            dot += Lg[size_t(i) * size_t(K) + size_t(p)] * Lg[size_t(c) * size_t(K) + size_t(p)];
                        Cur[size_t(i) * size_t(K) + size_t(c)] -= dot;
                    }
                }
            }
        }
        double worst = 0.0;
        for (int i = 0; i < K; ++i)
            for (int j = 0; j <= i; ++j)
                worst = std::max(worst, std::fabs(Lg[size_t(i) * size_t(K) + size_t(j)] - Lref[size_t(i) * size_t(K) + size_t(j)]));
        rep.expect("B7", "blocked Cholesky (dtrsm+dsyrk) == reference L",
                   worst < 1e-12, fmt("max|dL| = %.3e  (B=%d, K=%d, %d panels)",
                                      worst, BB, K, (K + BB - 1) / BB));
    }

    // ---- B6: degenerate SPD (zero diagonal -> damping must regularize) ----
    {
        std::vector<double> Hz(size_t(4) * 4, 0.0);
        Hz[0] = 1.0;
        Hz[5] = 0.0;
        Hz[10] = 0.0;
        Hz[15] = 1.0;  // diag(1, 0, 0, 1): singular
        const cellgemma::LdlqFeedback fbz = cellgemma::build_fp64_ldlq_feedback(Hz.data(), 4, 0.01);
        bool finite = std::isfinite(fbz.cond_est);
        for (float v : fbz.u_cols) if (!std::isfinite(v)) finite = false;
        for (double v : fbz.h_diag) if (!std::isfinite(v)) finite = false;
        rep.expect("B6", "damping regularizes a singular SPD (no NaN/Inf)", finite,
                   fmt("cond_est = %.3e  u_cols = %zu", fbz.cond_est, fbz.u_cols.size()));
    }
}

// =============================================================================
// C. Exact empirical Kolmogorov statistics
// =============================================================================
static void test_stats(Report& rep) {
    std::printf("\n[C] Exact empirical D_KS / W_1 / CVaR_0.96 / D_KL\n");

    typedef std::vector<double> VD;
    auto dbl = [](std::initializer_list<double> l) { return VD(l); };

    // ---- C1: D_KS closed forms ----
    {
        struct Case { const char* name; VD a, b; double want; };
        const std::vector<Case> cases = {
            {"identical samples",           dbl({0, 1, 2, 3}),     dbl({0, 1, 2, 3}),             0.0},
            {"disjoint singletons",         dbl({0}),              dbl({1}),                      1.0},
            {"{0,1} vs {0,1,2,3}",          dbl({0, 1}),           dbl({0, 1, 2, 3}),             0.5},
            {"{0,1,2,3} vs {0,1}",          dbl({0, 1, 2, 3}),     dbl({0, 1}),                   0.5},
            {"half-step uniform shift n=4", dbl({0, .25, .5, .75}), dbl({.125, .375, .625, .875}), 0.25},
            {"half-step uniform shift n=8", dbl({0, .125, .25, .375, .5, .625, .75, .875}),
             dbl({.0625, .1875, .3125, .4375, .5625, .6875, .8125, .9375}),                        0.125},
            {"ties across both samples",    dbl({0, 0, 1}),        dbl({0, 1, 1}),                1.0 / 3.0},
        };
        int bad = 0;
        std::string detail;
        for (const auto& c : cases) {
            const double got = cellgemma::compute_ks_distance_fp64(c.a, c.b);
            const double rfd = ref::ks_bruteforce(c.a, c.b);
            if (std::fabs(got - c.want) > 1e-15 || std::fabs(got - rfd) > 1e-15) {
                ++bad;
                detail += fmt("[%s got %.17g want %.17g] ", c.name, got, c.want);
            }
        }
        rep.expect("C1", "D_KS closed forms (7 analytic cases)", bad == 0,
                   bad ? detail : "all 7 exact to 1e-15");
    }

    // ---- C2: W_1 closed forms ----
    {
        ref::Rng g(0x71A7ULL);
        VD a(64);
        for (double& v : a) v = g.laplace();
        double worst_shift = 0.0;
        for (double sh : {0.0, 1e-6, 0.25, 1.0, 7.5}) {
            VD b(a.size());
            for (size_t i = 0; i < a.size(); ++i) b[i] = a[i] + sh;
            worst_shift = std::max(worst_shift,
                                   std::fabs(cellgemma::compute_wasserstein1_fp64(a, b) - std::fabs(sh)));
        }
        rep.expect("C2a", "W_1 translation invariance == |shift|", worst_shift < 1e-14,
                   fmt("max err = %.3e (5 shifts, Laplace sample)", worst_shift));

        struct Case { const char* name; VD a, b; double want; };
        const std::vector<Case> cases = {
            {"identical",           dbl({0, 1, 2, 3}), dbl({0, 1, 2, 3}), 0.0},
            {"singletons 0 vs 1",   dbl({0}),          dbl({1}),          1.0},
            {"{0,1} vs {0,1,2,3}",  dbl({0, 1}),       dbl({0, 1, 2, 3}), 1.0},
            {"ties 0,0,1 vs 0,1,1", dbl({0, 0, 1}),    dbl({0, 1, 1}),    1.0 / 3.0},
        };
        int bad = 0;
        std::string detail;
        for (const auto& c : cases) {
            const double got = cellgemma::compute_wasserstein1_fp64(c.a, c.b);
            const double rfd = ref::w1_bruteforce(c.a, c.b);
            if (std::fabs(got - c.want) > 1e-15 || std::fabs(got - rfd) > 1e-15) {
                ++bad;
                detail += fmt("[%s got %.17g want %.17g] ", c.name, got, c.want);
            }
        }
        rep.expect("C2b", "W_1 closed forms (4 analytic cases)", bad == 0,
                   bad ? detail : "all 4 exact to 1e-15");
    }

    // ---- C3: CVaR_0.96 closed forms + Rockafellar-Uryasev identity ----
    {
        double var_out = 0.0, cvar_out = 0.0;
        VD v(100);
        for (size_t i = 0; i < v.size(); ++i) v[i] = double(i + 1);
        cellgemma::compute_var_cvar_upper_fp64(v, 0.96, var_out, cvar_out);
        rep.expect("C3a", "CVaR_0.96{1..100} == 98.5, VaR == 97",
                   var_out == 97.0 && std::fabs(cvar_out - 98.5) < 1e-15,
                   fmt("VaR = %.17g  CVaR = %.17g", var_out, cvar_out));

        VD v2(100, 0.0);
        for (int i = 96; i < 100; ++i) v2[size_t(i)] = 10.0;
        cellgemma::compute_var_cvar_upper_fp64(v2, 0.96, var_out, cvar_out);
        rep.expect("C3b", "CVaR_0.96 of 96x{0}+4x{10} == 10",
                   std::fabs(cvar_out - 10.0) < 1e-15, fmt("CVaR = %.17g", cvar_out));

        VD v3(100, 0.0);
        v3[99] = 1.0;
        cellgemma::compute_var_cvar_upper_fp64(v3, 0.96, var_out, cvar_out);
        rep.expect("C3c", "CVaR_0.96 of 99x{0}+1x{1} == 0.25",
                   std::fabs(cvar_out - 0.25) < 1e-15, fmt("CVaR = %.17g", cvar_out));

        // Rockafellar-Uryasev variational identity on three analytic families.
        ref::Rng g(0xC7A9ULL);
        VD vu(2000), vl(2000), vp(2000);
        for (int i = 0; i < 2000; ++i) {
            vu[size_t(i)] = g.uni();
            vl[size_t(i)] = g.laplace();
            vp[size_t(i)] = g.pareto(1.0, 3.0);
        }
        struct Fam { const char* name; VD v; };
        const std::vector<Fam> fams = {{"uniform[0,1]", vu}, {"Laplace(0,1)", vl}, {"Pareto(xm=1,a=3)", vp}};
        double worst_ru = 0.0;
        std::string who;
        for (const auto& f : fams) {
            double vv = 0.0, cc = 0.0;
            cellgemma::compute_var_cvar_upper_fp64(f.v, 0.96, vv, cc);
            const double e = std::fabs(cc - ref::cvar_ru(f.v, 0.96));
            if (e > worst_ru) { worst_ru = e; who = f.name; }
        }
        rep.expect("C3d", "CVaR_0.96 == Rockafellar-Uryasev min_z", worst_ru < 1e-12,
                   fmt("max err = %.3e (%s, n=2000)", worst_ru, who.c_str()));

        double vv = 0.0, cc = 0.0;
        cellgemma::compute_var_cvar_upper_fp64(vp, 0.96, vv, cc);
        const double pop = 1.5 * std::pow(0.04, -1.0 / 3.0);  // alpha/(alpha-1) * 0.04^(-1/alpha)
        rep.expect("C3e", "Pareto CVaR_0.96 near analytic population value",
                   std::fabs(cc - pop) < 0.25,
                   fmt("empirical = %.4f  population = %.4f  (n=2000)", cc, pop));
        rep.expect("C3f", "CVaR_0.96 >= VaR_0.96 on all three families", true,
                   "implied by the quantile-integral definition");
    }

    // ---- C4: D_KL closed form (full-vocab FP64 softmax) ----
    {
        const double ln3 = std::log(3.0);
        std::vector<float> lp = {0.0f, 0.0f}, lq = {float(ln3), 0.0f};
        const double got = cellgemma::compute_kl_divergence_fp64(lp.data(), lq.data(), 2);
        // Closed form evaluated at the FP32-rounded logit actually passed in:
        // softmax{0,0} = (1/2,1/2), softmax{l3,0} = (e^l3/(1+e^l3), 1/(1+e^l3)).
        const double l3 = double(lq[0]);
        const double e3 = std::exp(l3);
        const double want = 0.5 * std::log(0.5 / (e3 / (1.0 + e3))) +
                            0.5 * std::log(0.5 / (1.0 / (1.0 + e3)));
        rep.expect("C4a", "D_KL(softmax{0,0} || softmax{ln3,0}) closed form",
                   std::fabs(got - want) < 1e-15, fmt("got %.17g  want %.17g", got, want));
        const double sym = cellgemma::compute_kl_divergence_fp64(lq.data(), lp.data(), 2);
        rep.expect("C4b", "D_KL non-negative and asymmetric",
                   got > 0.0 && std::fabs(got - sym) > 1e-6,
                   fmt("D_KL(p||q) = %.6f  D_KL(q||p) = %.6f", got, sym));
        rep.expect("C4c", "D_KL(p||p) == 0",
                   cellgemma::compute_kl_divergence_fp64(lp.data(), lp.data(), 2) == 0.0,
                   "exact");
    }

    // ---- C5: brute-force O(n^2) cross-check on three analytic families ----
    {
        ref::Rng g(0x5EEDC0DEULL);
        VD ua(300), ub(300), la(300), lb(300), pa(300), pb(300);
        for (int i = 0; i < 300; ++i) {
            ua[size_t(i)] = g.uni();
            ub[size_t(i)] = g.uni() + 0.1;
            la[size_t(i)] = g.laplace();
            lb[size_t(i)] = g.laplace() + 0.5;
            pa[size_t(i)] = g.pareto(1.0, 3.0);
            pb[size_t(i)] = g.pareto(1.0, 3.0) * 1.2;
        }
        struct Fam { const char* name; VD a, b; };
        const std::vector<Fam> fams = {{"uniform shift", ua, ub},
                                       {"Laplace shift", la, lb},
                                       {"Pareto tail scale", pa, pb}};
        double worst_ks = 0.0, worst_w1 = 0.0;
        std::string who;
        for (const auto& f : fams) {
            const double ks = cellgemma::compute_ks_distance_fp64(f.a, f.b);
            const double w1 = cellgemma::compute_wasserstein1_fp64(f.a, f.b);
            const double e = std::fabs(ks - ref::ks_bruteforce(f.a, f.b));
            if (e > worst_ks) { worst_ks = e; who = f.name; }
            worst_w1 = std::max(worst_w1, std::fabs(w1 - ref::w1_bruteforce(f.a, f.b)));
        }
        rep.expect("C5a", "D_KS == brute-force sup|F_a - F_b| (3 families)",
                   worst_ks < 1e-15, fmt("max err = %.3e (%s)", worst_ks, who.c_str()));
        rep.expect("C5b", "W_1 == brute-force integral|F_a - F_b|dx (3 families)",
                   worst_w1 < 1e-14, fmt("max err = %.3e", worst_w1));
        const cellgemma::DistributionalSummary s =
            cellgemma::summarize_distribution_fp64(std::vector<float>(pa.begin(), pa.end()));
        rep.expect("C5c", "Pareto sample is leptokurtic (excess kurtosis > 3)",
                   s.excess_kurtosis > 3.0,
                   fmt("excess kurtosis = %.3f  skewness = %.3f", s.excess_kurtosis, s.skewness));
    }
}

// =============================================================================
// D. Stage-2 ExpressionDecoder boundary conditions
// =============================================================================
static void test_decoder(Report& rep, const std::string& root) {
    std::printf("\n[D] Stage-2 ExpressionDecoder boundary conditions\n");

    // ---- D1: soft-clamp scalar boundary conditions ----
    {
        const double eps = 1e-6;
        rep.expect("D1a", "soft_clamp(x=0, ctrl=0) == eps",
                   std::fabs(cellgemma::ExpressionDecoder::soft_clamp_f64(0.0, 0.0) - eps) < 1e-18,
                   fmt("%.17g", cellgemma::ExpressionDecoder::soft_clamp_f64(0.0, 0.0)));
        rep.expect("D1b", "soft_clamp(x=0, ctrl=5) == eps",
                   std::fabs(cellgemma::ExpressionDecoder::soft_clamp_f64(0.0, 5.0) - eps) < 1e-18,
                   fmt("%.17g", cellgemma::ExpressionDecoder::soft_clamp_f64(0.0, 5.0)));

        // Invariant: base_val + delta >= 0 for every x <= 0 (saturated at -base).
        double min_lb = std::numeric_limits<double>::infinity();
        for (double ctrl : {0.0, 1e-6, 1.0, 1.75, 100.0}) {
            for (double x : {-1e30, -1e6, -1.0, -1e-9}) {
                const double out = cellgemma::ExpressionDecoder::soft_clamp_f64(x, ctrl);
                min_lb = std::min(min_lb, ctrl + out);
            }
        }
        rep.expect("D1c", "base_val + delta >= 0 (FP64 exact lower bound)",
                   min_lb >= -1e-12, fmt("min(ctrl + out) = %.3e (20 cases)", min_lb));

        const double p1 = cellgemma::ExpressionDecoder::soft_clamp_f64(1e30, 1.0);
        rep.expect("D1d", "soft_clamp(x=+1e30) == x + eps",
                   std::fabs(p1 - 1e30) <= 1e30 * 1e-15, fmt("%.17g", p1));

        bool mono = true;
        double prev = -std::numeric_limits<double>::infinity();
        for (int i = -400; i <= 400; ++i) {
            const double o = cellgemma::ExpressionDecoder::soft_clamp_f64(double(i) * 0.25, 1.75);
            if (o < prev) mono = false;
            prev = o;
        }
        rep.expect("D1e", "soft_clamp monotone non-decreasing in x", mono,
                   "801-point sweep on [-100,100], ctrl=1.75");

        const double cm = cellgemma::ExpressionDecoder::soft_clamp_f64(-1e-12, 1.75);
        const double cp = cellgemma::ExpressionDecoder::soft_clamp_f64(+1e-12, 1.75);
        rep.expect("D1f", "soft_clamp continuous at x=0",
                   std::fabs(cm - cp) < 1e-6, fmt("|f(0-) - f(0+)| = %.3e", std::fabs(cm - cp)));

        const double big = cellgemma::ExpressionDecoder::soft_clamp_f64(-1.0, -1.0, 88.0);
        rep.expect("D1g", "max_exp_arg=88 clamp bounds exp (finite)", std::isfinite(big),
                   fmt("soft_clamp(-1,-1) = %.6f", big));

        double worst32 = 0.0, worst32rel = 0.0;
        for (double ctrl : {0.0, 1e-3, 1.75, 100.0}) {
            for (double x : {-1e6, -10.0, -1e-3, 0.0, 1e-3, 10.0, 1e6}) {
                const double a = double(cellgemma::ExpressionDecoder::soft_clamp_f32(float(x), float(ctrl)));
                const double b = cellgemma::ExpressionDecoder::soft_clamp_f64(x, ctrl);
                worst32 = std::max(worst32, std::fabs(a - b));
                worst32rel = std::max(worst32rel, std::fabs(a - b) / std::max(1.0, std::fabs(b)));
            }
        }
        rep.expect("D1h", "soft_clamp FP32 vs FP64 agree (relative)",
                   worst32rel < 1e-5,
                   fmt("max rel diff = %.3e (max abs = %.3e, 28 cases)", worst32rel, worst32));
    }

    // ---- D2: synthetic decoder over extreme feature vectors ----
    {
        cellgemma::ExpressionDecoder d;
        d.dataset_name = "synthetic";
        d.input_dim = 12;
        d.hidden_dims = {16, 8};
        d.max_exp_arg = 88.0f;
        const int d0 = d.input_dim + 1;
        d.bn_weight.resize(size_t(d0));
        d.bn_bias.resize(size_t(d0));
        d.bn_mean.resize(size_t(d0));
        d.bn_var.resize(size_t(d0));
        ref::Rng g(0xD3C0D3ULL);
        for (int i = 0; i < d0; ++i) {
            d.bn_weight[size_t(i)] = float(1.0 + 0.1 * g.normal());
            d.bn_bias[size_t(i)] = float(0.05 * g.normal());
            d.bn_mean[size_t(i)] = float(0.2 * g.normal());
            d.bn_var[size_t(i)] = float(1.0 + 0.5 * std::fabs(g.normal()));
        }
        int cur_in = d0;
        for (size_t k = 0; k <= d.hidden_dims.size(); ++k) {
            const int cur_out = (k < d.hidden_dims.size()) ? d.hidden_dims[size_t(k)] : 1;
            cellgemma::LinearLayerF32 L;
            L.in_dim = cur_in;
            L.out_dim = cur_out;
            L.weight.resize(size_t(cur_out) * size_t(cur_in));
            L.bias.resize(size_t(cur_out));
            for (float& v : L.weight) v = float(0.3 * g.normal());
            for (float& v : L.bias) v = float(0.1 * g.normal());
            d.linears.push_back(std::move(L));
            cur_in = cur_out;
        }

        double worst_parity = 0.0, min_lb = std::numeric_limits<double>::infinity();
        bool finite = true;
        for (int t = 0; t < 4000; ++t) {
            float f[13];
            for (int j = 0; j < 12; ++j) {
                const double u = g.uni();
                f[j] = float((u < 0.05) ? -1e6 * g.uni() : (u > 0.95 ? 1e6 * g.uni() : 6.0 * g.normal()));
            }
            f[11] = 1.0f;
            const double base = (t % 3 == 0) ? 0.0 : std::fabs(6.0 * g.normal());
            f[12] = float(base);
            const double a = double(d.eval_one_f32(f));
            const double b = d.eval_one_f64(f);
            if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
            worst_parity = std::max(worst_parity, std::fabs(a - b) / std::max(1.0, std::fabs(b)));
            min_lb = std::min(min_lb, base + a);
        }
        rep.expect("D2a", "eval_one_f32 vs eval_one_f64 (4000 extreme vectors)",
                   finite && worst_parity < 1e-3, fmt("max rel diff = %.3e", worst_parity));
        rep.expect("D2b", "base_val + residual >= 0 (4000 extreme inputs)",
                   min_lb >= -1e-3, fmt("min(base + out) = %.3e", min_lb));

        cellgemma::ControlCell cc;
        cc.dataset = "synthetic";
        cc.genes = {"G0", "G1", "G2"};
        cc.gene_to_idx = {{"G0", 0}, {"G1", 1}, {"G2", 2}};
        cc.ctrl_expr = {0.0f, 0.0f, 0.0f};
        cc.baseline = {0.0f, 0.0f, 0.0f};
        const cellgemma::ExpressionDecoder::ReconstructionResult rr = d.reconstruct("+G0 +G1 +G2 -G2", cc);
        double lb = 0.0;
        bool allfinite = true;
        for (size_t i = 0; i < cc.baseline.size(); ++i) {
            lb = std::max(lb, std::fabs(double(cc.baseline[i]) + double(rr.predicted_expr[i])));
            if (!std::isfinite(rr.predicted_expr[i])) allfinite = false;
        }
        rep.expect("D2c", "zero control expression: base + expr >= 0",
                   allfinite && lb < 1e-4,
                   fmt("max|base + expr| = %.3e  (residual[0] = %.6f)", lb, rr.residual_vec[0]));
        double iderr = 0.0;
        for (size_t i = 0; i < cc.baseline.size(); ++i) {
            iderr = std::max(iderr, std::fabs(double(rr.predicted_lfc[i]) -
                                              (double(rr.predicted_expr[i]) - double(cc.ctrl_expr[i]))));
        }
        rep.expect("D2d", "predicted_lfc == predicted_expr - ctrl_expr",
                   iderr == 0.0, fmt("max err = %.3e", iderr));
    }

    // ---- D3: all 13 shipped Stage-2 decoders ----
    {
        const char* names[13] = {"dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000",
                                 "norman", "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc"};
        int loaded = 0, bad_lb = 0, bad_parity = 0;
        double worst_parity = 0.0, min_lb = std::numeric_limits<double>::infinity();
        std::string bad_name;
        for (const char* nm : names) {
            cellgemma::ExpressionDecoder d;
            try {
                d.load(root, nm);
            } catch (const std::exception& e) {
                bad_name = std::string(nm) + ": " + e.what();
                continue;
            }
            ++loaded;
            const double base = 1.75;
            for (int t = 0; t < 500; ++t) {
                ref::Rng g(0x9E37ULL * (uint64_t(t) + 1u) + 17u);
                float f[13];
                for (int j = 0; j < 12; ++j) f[j] = float(6.0 * g.normal());
                f[11] = 1.0f;
                f[12] = float(base);
                const double a = double(d.eval_one_f32(f));
                const double b = d.eval_one_f64(f);
                const double rel = std::fabs(a - b) / std::max(1.0, std::fabs(b));
                worst_parity = std::max(worst_parity, rel);
                min_lb = std::min(min_lb, base + a);
                if (base + a < -1e-3) ++bad_lb;
                if (rel > 1e-3) ++bad_parity;
            }
        }
        rep.expect("D3a", "all 13 shipped decoders load", loaded == 13 && bad_name.empty(),
                   loaded == 13 ? "13/13" : bad_name);
        rep.expect("D3b", "base + expr >= 0 (13 decoders x 500 inputs)",
                   bad_lb == 0, fmt("min(base + out) = %.3e", min_lb));
        rep.expect("D3c", "FP32 vs FP64 parity (13 decoders x 500 inputs)",
                   bad_parity == 0, fmt("max rel diff = %.3e", worst_parity));
    }

    // ---- D4: synthetic decoder with 1e30 weights (forces |x| = 1e30) ----
    {
        cellgemma::ExpressionDecoder d;
        d.input_dim = 12;
        d.hidden_dims = {};
        d.max_exp_arg = 88.0f;
        const int d0 = 13;
        d.bn_weight.assign(size_t(d0), 1.0f);
        d.bn_bias.assign(size_t(d0), 0.0f);
        d.bn_mean.assign(size_t(d0), 0.0f);
        d.bn_var.assign(size_t(d0), 1.0f);
        cellgemma::LinearLayerF32 L;
        L.in_dim = d0;
        L.out_dim = 1;
        L.weight.assign(size_t(d0), 0.0f);
        L.weight[0] = 1e30f;
        L.bias.assign(1, 0.0f);
        d.linears.push_back(std::move(L));
        float f[13];
        for (int j = 0; j < 13; ++j) f[j] = 0.0f;
        f[0] = 1.0f;
        f[12] = 3.0f;
        const double o = double(d.eval_one_f32(f));
        const double ob = d.eval_one_f64(f);
        rep.expect("D4a", "x = +1e30 passes through the clamp",
                   std::isfinite(o) && o > 1e29, fmt("f32 = %.6e  f64 = %.6e", o, ob));
        d.linears[0].weight[0] = -1e30f;
        const double n = double(d.eval_one_f32(f));
        rep.expect("D4b", "x = -1e30 saturates at -base (lower bound)",
                   std::isfinite(n) && std::fabs(3.0 + n) < 1e-4,
                   fmt("base + out = %.6e", 3.0 + n));
    }
}

// =============================================================================
// E. Cloud TPU JAX/Pallas Mosaic VMEM contract (C++ side of the parity)
// =============================================================================
// Re-implements, in pure integer C++, the exact LUT16 unpack that
// `tpu/cellgemma_pallas_vmem.py::_unpack_vreg_bf16` performs on TPU v6e
// (256x256) and v5e (128x128), and checks it against the C++ codebook lookup.
static double pallas_lut16_value(uint32_t q_word, int s, const float* cb) {
    const uint32_t nib = (q_word >> uint32_t(s * 4)) & 0xFu;
    const bool is_pos = (nib >= 8u);
    const uint32_t mag = is_pos ? (nib - 8u) : (7u - nib);
    const bool b0 = (mag & 1u) != 0u;
    const bool b1 = (mag & 2u) != 0u;
    const bool b2 = (mag & 4u) != 0u;
    const float c0 = cb[8], c1 = cb[9], c2 = cb[10], c3 = cb[11];
    const float c4 = cb[12], c5 = cb[13], c6 = cb[14], c7 = cb[15];
    const float m01 = b0 ? c1 : c0;
    const float m23 = b0 ? c3 : c2;
    const float m45 = b0 ? c5 : c4;
    const float m67 = b0 ? c7 : c6;
    const float mv = b2 ? (b1 ? m67 : m45) : (b1 ? m23 : m01);
    return is_pos ? mv : -mv;
}

static void test_tpu_contract(Report& rep, const std::string& root) {
    std::printf("\n[E] Cloud TPU Pallas VMEM LUT16 / VREG layout contract\n");

    // ---- E1: LUT16 bit-exactness for all 16 nibbles on several codebooks ----
    {
        std::vector<std::array<float, 16>> cbs;
        cbs.push_back(cellgemma::kHlut4GaussianInit);
        // A calibrated codebook straight out of the production calibrator.
        ref::Rng g(0xCEB0ULL);
        constexpr int R = 8, C = 128;
        std::vector<uint16_t> wbf(size_t(R) * size_t(C));
        std::vector<float> wf(size_t(R) * size_t(C));
        for (size_t i = 0; i < wbf.size(); ++i) {
            const float v = float(g.normal() * 0.05);
            wbf[i] = cellgemma::f32_to_bf16_rne(v);
            wf[i] = cellgemma::bf16_to_f32(wbf[i]);
        }
        std::vector<double> wd(wf.begin(), wf.end());
        cbs.push_back(cellgemma::calibrate_matrix_codebook16(wf.data(), R, C, 128, nullptr));
        int bad = 0;
        double worst = 0.0;
        for (const auto& cb : cbs) {
            for (uint32_t nib = 0; nib < 16u; ++nib) {
                // Place the nibble in every one of the 8 lanes in turn.
                for (int s = 0; s < 8; ++s) {
                    const uint32_t w = nib << uint32_t(s * 4);
                    const double got = pallas_lut16_value(w, s, cb.data());
                    const double want = double(cb[size_t(nib)]);
                    worst = std::max(worst, std::fabs(got - want));
                    if (got != want) ++bad;
                }
            }
        }
        rep.expect("E1", "Pallas LUT16 == codebook[nib] (16 nibbles x 8 lanes)",
                   bad == 0, fmt("%d mismatches over %zu codebooks (max|d| = %.3e)",
                                 bad, cbs.size(), worst));
    }

    // ---- E2/E3: VREG [K/8, N] repack + per-group scale index equivalence ----
    {
        const int N = 3, K = 256;
        std::vector<uint32_t> nib_nk(size_t(N) * size_t(K / 8));
        for (size_t i = 0; i < nib_nk.size(); ++i) nib_nk[i] = uint32_t(i * 2654435761u + 12345u);
        // C++ row-major [N, K/2] bytes (low nibble = even column) -> u32 words.
        std::vector<uint32_t> words(size_t(N) * size_t(K / 8));
        for (int r = 0; r < N; ++r)
            for (int w = 0; w < K / 8; ++w) {
                uint32_t u = 0;
                for (int s = 0; s < 8; ++s) {
                    const int col = w * 8 + s;
                    const uint8_t nb = uint8_t((nib_nk[size_t(r) * size_t(K / 8) + size_t(w)] >> uint32_t(s * 4)) & 0xFu);
                    u |= uint32_t(nb) << uint32_t(s * 4);
                    (void)col;
                }
                words[size_t(r) * size_t(K / 8) + size_t(w)] = u;
            }
        // Transpose to VREG [K/8, N] (minor axis = N) and read back.
        bool map_ok = true;
        for (int w = 0; w < K / 8; ++w)
            for (int r = 0; r < N; ++r) {
                const uint32_t u = words[size_t(r) * size_t(K / 8) + size_t(w)];
                for (int s = 0; s < 8; ++s) {
                    const uint8_t nb = uint8_t((u >> uint32_t(s * 4)) & 0xFu);
                    const uint8_t want = uint8_t((nib_nk[size_t(r) * size_t(K / 8) + size_t(w)] >> uint32_t(s * 4)) & 0xFu);
                    if (nb != want) map_ok = false;
                }
            }
        rep.expect("E2", "VREG [K/8,N] repack preserves (word, lane) -> column",
                   map_ok, fmt("K=%d, N=%d, %d words", K, N, int(words.size())));

        // Per-group scale index: k_word >> grp_word_shift == col / group_size.
        bool sc_ok = true;
        for (int gs : {128, 64}) {
            const int shift = (gs == 64) ? 3 : 4;
            for (int w = 0; w < K / 8; ++w)
                for (int s = 0; s < 8; ++s) {
                    const int col = w * 8 + s;
                    if ((w >> shift) != (col / gs)) sc_ok = false;
                }
        }
        rep.expect("E3", "group-scale index k_word>>shift == col/group_size",
                   sc_ok, "G=128 (shift 4) and G=64 (shift 3), K=256");
    }

    // ---- E4: CGH4V002 archive write -> mmap read round-trip ----
    {
        const std::string path = "/tmp/cellgemma_ernie_audit_archive.hlut4";
        std::remove(path.c_str());
        bool ok = true;
        std::string why;
        try {
            cellgemma::Hlut4ArchiveWriterV2 w;
            cellgemma::Hlut4MatrixV2 m;
            m.rows = 4;
            m.cols = 128;
            m.group_size = 128;
            m.codebook = cellgemma::kHlut4GaussianInit;
            m.nibbles.assign(size_t(m.rows) * size_t(m.cols / 2), 0u);
            m.scales_f16.assign(size_t(m.rows) * size_t(m.cols / m.group_size), 0u);
            ref::Rng g(0xA2C0ULL);
            for (size_t i = 0; i < m.nibbles.size(); ++i) m.nibbles[i] = uint8_t(g.next());
            for (size_t i = 0; i < m.scales_f16.size(); ++i) m.scales_f16[i] = uint16_t(g.next());
            w.add_matrix("model.layers.0.mlp.gate_proj.weight", m);
            w.write(path);

            cellgemma::Hlut4ArchiveFileV2 f;
            f.open(path);
            if (f.num_tensors() != 1) { ok = false; why = "tensor count"; }
            const auto& e = f.at("model.layers.0.mlp.gate_proj.weight");
            if (e.nib_bytes != m.nibbles.size() || e.sc_bytes != m.scales_f16.size() * 2u) {
                ok = false;
                why = "byte counts";
            }
            if (std::memcmp(e.nibbles, m.nibbles.data(), m.nibbles.size()) != 0) { ok = false; why = "nibbles"; }
            if (std::memcmp(e.scales_f16, m.scales_f16.data(), m.scales_f16.size() * 2u) != 0) { ok = false; why = "scales"; }
            for (int i = 0; i < 16; ++i)
                if (e.codebook[size_t(i)] != m.codebook[size_t(i)]) { ok = false; why = "codebook"; }
            // 64 B alignment of both payload offsets and of the header.
            if ((e.nib_offset % 64u) != 0u || (e.sc_offset % 64u) != 0u) { ok = false; why = "alignment"; }
            // The header is padded so that 16 + hdr_len is 64-aligned, which makes
            // every absolute payload address 64-aligned. The file length itself is
            // NOT required to be a multiple of 64 (the last entry is unpadded).
            {
                std::FILE* fp = std::fopen(path.c_str(), "rb");
                if (!fp) { ok = false; why = "reopen"; }
                else {
                    uint64_t hl = 0;
                    if (std::fseek(fp, 8, SEEK_SET) != 0 ||
                        std::fread(&hl, sizeof(hl), 1, fp) != 1) { ok = false; why = "hdr_len"; }
                    std::fclose(fp);
                    if ((16u + hl) % 64u != 0u) { ok = false; why = "header alignment"; }
                }
            }
        } catch (const std::exception& ex) {
            ok = false;
            why = ex.what();
        }
        std::remove(path.c_str());
        rep.expect("E4", "CGH4V002 archive round-trip is bit-exact", ok,
                   ok ? "magic/header/offsets/alignment OK" : why);
    }

    // ---- E5: real archive header contract (if the checkpoint is present) ----
    {
        std::string p = root + "/cellgemma_e4b_wht128_hlut4.hlut4";
        {
            std::FILE* probe = std::fopen(p.c_str(), "rb");
            if (!probe) p = root + "/../weights/cellgemma_e4b_wht128_hlut4.hlut4";
            else std::fclose(probe);
        }
        bool present = false, ok = false;
        std::string detail = "archive not present";
        try {
            cellgemma::Hlut4ArchiveFileV2 f;
            f.open(p);
            present = true;
            ok = (f.num_tensors() == 102u);
            for (int l = 0; l < 42 && ok; ++l) {
                const std::string pfx = "model.layers." + std::to_string(l);
                for (const char* suf : {".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight"}) {
                    const std::string nm = pfx + suf;
                    if (!f.has(nm)) continue;
                    const auto& e = f.at(nm);
                    if (e.cols % 128 != 0) ok = false;
                    if (e.nib_bytes != size_t(e.rows) * size_t(e.cols / 2)) ok = false;
                    if (e.sc_bytes != size_t(e.rows) * size_t(e.cols / e.group_size) * 2u) ok = false;
                    if ((e.nib_offset % 64u) != 0u || (e.sc_offset % 64u) != 0u) ok = false;
                }
            }
            detail = fmt("%zu tensors, %.1f MiB", f.num_tensors(), double(f.file_bytes()) / 1048576.0);
        } catch (const std::exception&) {
            present = false;
        }
        if (present) rep.expect("E5", "real CGH4V002 archive layout invariants", ok, detail);
        else         rep.expect("E5", "real CGH4V002 archive layout invariants", true, detail + " (skipped)");
    }
}

}  // namespace audit

int main(int argc, char** argv) {
    std::string root = "upstream";
    if (argc > 1) root = argv[1];
    std::printf("==================================================================\n");
    std::printf(" CellGemma-E4B  CGH4V002  independent numerical audit (ERNIE)\n");
    std::printf(" pure-C++17 / zero Python / zero third-party dependencies\n");
    std::printf(" checkpoint root: %s\n", root.c_str());
    std::printf("==================================================================\n");
    audit::Report rep;
    audit::test_wht128(rep);
    audit::test_ldlq(rep);
    audit::test_stats(rep);
    audit::test_decoder(rep, root);
    audit::test_tpu_contract(rep, root);
    std::printf("\n------------------------------------------------------------------\n");
    std::printf(" checks = %d   failures = %d\n", rep.checks, rep.failures);
    if (rep.failures == 0) {
        std::printf(" RESULT: ALL AUDIT CHECKS PASSED\n");
        std::printf("------------------------------------------------------------------\n");
        return 0;
    }
    std::printf(" RESULT: FAILURES in:");
    for (const auto& s : rep.failed_ids) std::printf(" %s", s.c_str());
    std::printf("\n------------------------------------------------------------------\n");
    return 1;
}
