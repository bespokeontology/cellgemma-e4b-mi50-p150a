// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 WHT128-HLUT4 v2 (CGH4V002) Quantizer:
//   - Deterministic Rademacher-signed 128-point orthogonal Walsh-Hadamard transform (H_128 * D_s)
//   - Per-matrix 16-entry non-uniform calibrated HLUT4 codebooks (weighted 1D Lloyd-Max in FP64)
//   - Exact FP64 Cholesky RAREBAL-LDLQ column-wise error compensation (QuIP# Theorem 2.1)
//   - Contiguous 64B-aligned separated nibbles[N, K/2] + scales_f16[N, K/G] layout (4.125 bpw @ G=128, 4.25 bpw @ G=64)
//     optimal for both gfx906 v_dot2_f32_f16 coalesced uint32 loads AND Cloud TPU JAX/Pallas VMEM tiles.
#pragma once

#include "cg_config.hpp"
#include "cg_json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cellgemma {

// Base 16-level unit-variance Gaussian Lloyd-Max codebook (initializer for per-matrix calibration)
inline constexpr std::array<float, 16> kHlut4GaussianInit = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

// Deterministic zero-memory Rademacher sign bitmask for WHT128 block cb (hi=0 -> elems 0..63, hi=1 -> 64..127)
inline constexpr uint64_t cg_wht_sign_word(int cb, int hi) noexcept {
    uint64_t z = 0xC3116E44A0000001ULL + uint64_t(cb * 2 + hi) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Orthonormal Rademacher-signed 128-point Walsh-Hadamard transform: y = (1/sqrt(128)) * H_128 * D_s * x
// Note: Q = (1/sqrt(128)) * H_128 * D_s satisfies Q^T Q = I_128, so (W Q^T)(Q x) = W x identically!
inline void wht128_signed_inplace(float* x, int cb) noexcept {
    const uint64_t s0 = cg_wht_sign_word(cb, 0);
    const uint64_t s1 = cg_wht_sign_word(cb, 1);
    for (int i = 0; i < 64; ++i) {
        if ((s0 >> i) & 1ULL) x[i] = -x[i];
        if ((s1 >> i) & 1ULL) x[64 + i] = -x[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

inline void build_codebook_mids(const float cb[16], float mids[15]) noexcept {
    for (int i = 0; i < 15; ++i) mids[i] = 0.5f * (cb[i] + cb[i + 1]);
}

inline uint8_t hlut4_nearest_idx_cb(float nx, const float mids[15]) noexcept {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (nx > mids[mid]) lo = mid + 1;
        else hi = mid;
    }
    return uint8_t(lo);
}

// Compute exact unit-normalized FP64 Cholesky LDLQ feedback table U_cols from full rotated Hessian H_rot [K, K].
// H_rot = L L^T -> U[i, k] = L[k, i] / L[i, i] for i < k.
// Stored packed by column k: u_cols_off[k] = k*(k-1)/2, length = k*(k-1)/2 (half the memory, 100% contiguous AXPY!).
struct LdlqFeedback {
    int K = 0;
    std::vector<float> u_cols;       // packed lower-index rows i=0..k-1 for each column k=0..K-1
    std::vector<size_t> col_offset;  // col_offset[k] = size_t(k) * size_t(k - 1) / 2
    std::vector<double> h_diag;      // diagonal of H_rot for importance-weighted codebook calibration
    double cond_est = 1.0;
};

inline LdlqFeedback build_fp64_ldlq_feedback(const double* H_rot, int K, double damp_rel = 0.01) {
    LdlqFeedback fb;
    fb.K = K;
    fb.h_diag.resize(static_cast<size_t>(K));
    double diag_mean = 0.0;
    for (int i = 0; i < K; ++i) {
        const double d = std::max(0.0, H_rot[size_t(i) * size_t(K) + size_t(i)]);
        fb.h_diag[size_t(i)] = d;
        diag_mean += d;
    }
    diag_mean = (diag_mean > 0.0) ? (diag_mean / double(K)) : 1.0;
    const double damp = std::max(1e-8, damp_rel * diag_mean);

    // Copy lower triangle into A [K, K] with Levenberg-Marquardt damping
    std::vector<double> L(size_t(K) * size_t(K), 0.0);
    for (int i = 0; i < K; ++i) {
        const double* hrow = H_rot + size_t(i) * size_t(K);
        double* lrow = L.data() + size_t(i) * size_t(K);
        for (int j = 0; j <= i; ++j) lrow[j] = hrow[j];
        lrow[i] += damp;
    }

    // Blocked right-looking Cholesky L L^T = A (panel size B = 64 for high cache/AVX2 throughput on EPYC)
    constexpr int B = 64;
    for (int j0 = 0; j0 < K; j0 += B) {
        const int jb = std::min(B, K - j0);
        // 1. Factor diagonal panel [j0..j0+jb-1, j0..j0+jb-1]
        for (int j = j0; j < j0 + jb; ++j) {
            double d = L[size_t(j) * size_t(K) + size_t(j)];
            const double* lj = L.data() + size_t(j) * size_t(K);
            for (int p = j0; p < j; ++p) d -= lj[p] * lj[p];
            if (d <= 1e-14 * diag_mean) d = 1e-14 * diag_mean;
            const double s = std::sqrt(d);
            L[size_t(j) * size_t(K) + size_t(j)] = s;
            const double inv_s = 1.0 / s;
            for (int i = j + 1; i < j0 + jb; ++i) {
                double sum = L[size_t(i) * size_t(K) + size_t(j)];
                const double* li = L.data() + size_t(i) * size_t(K);
                for (int p = j0; p < j; ++p) sum -= li[p] * lj[p];
                L[size_t(i) * size_t(K) + size_t(j)] = sum * inv_s;
            }
        }
        // 2. Triangular solve on panel below diagonal [j0+jb..K-1, j0..j0+jb-1]
        if (j0 + jb < K) {
            #pragma omp parallel for schedule(static)
            for (int i = j0 + jb; i < K; ++i) {
                double* li = L.data() + size_t(i) * size_t(K);
                for (int j = j0; j < j0 + jb; ++j) {
                    double sum = li[j];
                    const double* lj = L.data() + size_t(j) * size_t(K);
                    for (int p = j0; p < j; ++p) sum -= li[p] * lj[p];
                    li[j] = sum / lj[j];
                }
            }
            // 3. Symmetric rank-B trailing update: A[i, c] -= sum_{p=j0..j0+jb-1} L[i, p] * L[c, p] for i >= c >= j0+jb
            #pragma omp parallel for schedule(dynamic, 16)
            for (int i = j0 + jb; i < K; ++i) {
                double* li = L.data() + size_t(i) * size_t(K);
                const double* lip = li + j0;
                for (int c = j0 + jb; c <= i; ++c) {
                    const double* lcp = L.data() + size_t(c) * size_t(K) + j0;
                    double dot = 0.0;
                    for (int p = 0; p < jb; ++p) dot += lip[p] * lcp[p];
                    li[c] -= dot;
                }
            }
        }
    }

    // Condition estimate from diagonal of L
    double dmin = 1e300, dmax = 0.0;
    std::vector<double> inv_diag(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        const double d = L[size_t(i) * size_t(K) + size_t(i)];
        dmin = std::min(dmin, d);
        dmax = std::max(dmax, d);
        inv_diag[size_t(i)] = (d > 1e-15) ? (1.0 / d) : 0.0;
    }
    fb.cond_est = (dmin > 1e-15) ? ((dmax / dmin) * (dmax / dmin)) : 1e12;

    // Pack U_col[k][i] = L[k, i] / L[i, i] for 0 <= i < k (contiguous in i for fast AVX2 AXPY!)
    fb.col_offset.resize(static_cast<size_t>(K) + 1u, 0u);
    for (int k = 0; k < K; ++k) fb.col_offset[size_t(k + 1)] = fb.col_offset[size_t(k)] + size_t(k);
    fb.u_cols.resize(fb.col_offset[size_t(K)]);
    #pragma omp parallel for schedule(static)
    for (int k = 1; k < K; ++k) {
        const double* lk = L.data() + size_t(k) * size_t(K);
        float* dst = fb.u_cols.data() + fb.col_offset[size_t(k)];
        for (int i = 0; i < k; ++i) dst[i] = float(lk[i] * inv_diag[size_t(i)]);
    }
    return fb;
}

// Per-matrix 16-entry non-uniform calibrated HLUT4 codebook (symmetric 1D weighted Lloyd-Max on normalized W_rot)
inline std::array<float, 16> calibrate_matrix_codebook16(
    const float* W_rot, int rows, int cols, int group_size,
    const double* h_diag_opt = nullptr)
{
    std::array<float, 16> cb = kHlut4GaussianInit;
    const int n_gb = cols / group_size;

    // Subsample rows if huge (keeps calibration < 20 ms while sampling >= 2M weights per matrix!)
    const int row_step = std::max(1, rows / 512);
    std::vector<float> z_vals;
    std::vector<float> z_wts;
    z_vals.reserve(size_t((rows + row_step - 1) / row_step) * size_t(cols));
    z_wts.reserve(z_vals.capacity());

    double h_mean = 1.0;
    if (h_diag_opt) {
        double s = 0.0;
        for (int c = 0; c < cols; ++c) s += h_diag_opt[c];
        h_mean = std::max(1e-12, s / double(cols));
    }

    for (int r = 0; r < rows; r += row_step) {
        const float* wr = W_rot + size_t(r) * size_t(cols);
        for (int gb = 0; gb < n_gb; ++gb) {
            const int c0 = gb * group_size;
            double ss = 0.0;
            for (int k = 0; k < group_size; ++k) ss += double(wr[c0 + k]) * double(wr[c0 + k]);
            const float sc = std::sqrt(float(ss / double(group_size)));
            if (sc < 1e-8f) continue;
            const float inv_sc = 1.0f / sc;
            for (int k = 0; k < group_size; ++k) {
                z_vals.push_back(wr[c0 + k] * inv_sc);
                const float w = h_diag_opt ? float(std::sqrt((h_diag_opt[c0 + k] + 0.05 * h_mean) / (1.05 * h_mean))) : 1.0f;
                z_wts.push_back(w);
            }
        }
    }
    if (z_vals.size() < 256u) return cb;

    // 10 iterations of symmetric 16-level weighted Lloyd-Max (8 positive bins + mirrored negative bins)
    // Symmetry preserves zero-mean bias-free quantization and halves overfitting variance!
    std::array<double, 8> pos_lv{};
    for (int i = 0; i < 8; ++i) pos_lv[size_t(i)] = double(cb[size_t(8 + i)]);

    for (int it = 0; it < 10; ++it) {
        double th[7];
        for (int i = 0; i < 7; ++i) th[i] = 0.5 * (pos_lv[size_t(i)] + pos_lv[size_t(i + 1)]);
        double sum_v[8] = {}, sum_w[8] = {};
        const size_t n = z_vals.size();
        for (size_t i = 0; i < n; ++i) {
            const double az = std::fabs(double(z_vals[i]));
            const double wt = double(z_wts[i]);
            int b = 0;
            if (az >= th[3]) {
                if (az >= th[5]) b = (az >= th[6]) ? 7 : 6;
                else             b = (az >= th[4]) ? 5 : 4;
            } else {
                if (az >= th[1]) b = (az >= th[2]) ? 3 : 2;
                else             b = (az >= th[0]) ? 1 : 0;
            }
            sum_v[b] += wt * az;
            sum_w[b] += wt;
        }
        for (int b = 0; b < 8; ++b) {
            if (sum_w[b] > 1e-6) pos_lv[size_t(b)] = sum_v[b] / sum_w[b];
        }
        // Keep strictly monotone & normalized to unit RMS scale (matches FP16 dynamic range cleanly)
        for (int b = 1; b < 8; ++b) {
            if (pos_lv[size_t(b)] <= pos_lv[size_t(b - 1)] + 1e-3) {
                pos_lv[size_t(b)] = pos_lv[size_t(b - 1)] + 0.05;
            }
        }
    }
    // Scale levels so outer level stays well within FP16 safe range and RMS matches Gaussian init (~1.0)
    double wtot = 0.0, rms2 = 0.0;
    double th[7];
    for (int i = 0; i < 7; ++i) th[i] = 0.5 * (pos_lv[size_t(i)] + pos_lv[size_t(i + 1)]);
    for (size_t i = 0; i < z_vals.size(); ++i) {
        const double az = std::fabs(double(z_vals[i]));
        int b = 0;
        while (b < 7 && az >= th[b]) ++b;
        rms2 += pos_lv[size_t(b)] * pos_lv[size_t(b)];
        wtot += 1.0;
    }
    const double norm_s = (wtot > 0.0 && rms2 > 1e-12) ? (1.0 / std::sqrt(rms2 / wtot)) : 1.0;
    for (int b = 0; b < 8; ++b) {
        const float lv = float(pos_lv[size_t(b)] * norm_s);
        cb[size_t(8 + b)] = lv;
        cb[size_t(7 - b)] = -lv;
    }
    return cb;
}

struct Hlut4MatrixV2 {
    int rows = 0;
    int cols = 0;
    int group_size = 128; // 128 (4.125 bpw) or 64 (4.25 bpw)
    std::array<float, 16> codebook = kHlut4GaussianInit;
    std::vector<uint8_t>  nibbles;    // [rows * (cols / 2)] contiguous
    std::vector<uint16_t> scales_f16; // [rows * (cols / group_size)] contiguous
    double mean_sqnr_db = 0.0;
    double hess_sqnr_db = 0.0;
};

// Quantize a [rows, cols] BF16 matrix into CGH4V002 WHT128-HLUT4 with:
//   - Rademacher-signed WHT128 rotation along K
//   - Per-matrix 16-entry calibrated non-uniform codebook
//   - Exact FP64 Cholesky RAREBAL-LDLQ error compensation (if ldlq != nullptr)
//   - Closed-form per-group optimal FP16 scale refinement on error-updated blocks
inline Hlut4MatrixV2 quantize_bf16_to_hlut4_v2(
    const uint16_t* w_bf16, int rows, int cols,
    int group_size = 128,
    const LdlqFeedback* ldlq = nullptr)
{
    if (cols % 128 != 0) throw std::runtime_error("WHT128-HLUT4 requires cols % 128 == 0");
    if (group_size != 128 && group_size != 64) throw std::runtime_error("group_size must be 128 or 64");
    if (ldlq && ldlq->K != cols) throw std::runtime_error("LDLQ K mismatch");

    Hlut4MatrixV2 m;
    m.rows = rows;
    m.cols = cols;
    m.group_size = group_size;
    const int n_gb = cols / group_size;
    const int n_wht = cols / 128;
    m.nibbles.assign(size_t(rows) * size_t(cols / 2), uint8_t(0));
    m.scales_f16.assign(size_t(rows) * size_t(n_gb), uint16_t(0));

    // 1. Rotate entire weight matrix into W_rot [rows, cols] with Rademacher-signed WHT128
    std::vector<float> W_rot(size_t(rows) * size_t(cols));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w_bf16 + size_t(r) * size_t(cols);
        float* dst = W_rot.data() + size_t(r) * size_t(cols);
        for (int cb = 0; cb < n_wht; ++cb) {
            float* blk = dst + size_t(cb) * 128u;
            for (int k = 0; k < 128; ++k) blk[k] = bf16_to_f32(wr[size_t(cb * 128 + k)]);
            wht128_signed_inplace(blk, cb);
        }
    }

    // 2. Calibrate per-matrix 16-entry non-uniform HLUT4 codebook
    m.codebook = calibrate_matrix_codebook16(
        W_rot.data(), rows, cols, group_size,
        (ldlq && !ldlq->h_diag.empty()) ? ldlq->h_diag.data() : nullptr);
    float mids[15];
    build_codebook_mids(m.codebook.data(), mids);

    // 3. Quantize every row in parallel with exact RAREBAL-LDLQ (or closed-form RTN if ldlq==nullptr)
    double sig_pow = 0.0, err_pow = 0.0;
    double h_sig_pow = 0.0, h_err_pow = 0.0;

    #pragma omp parallel for reduction(+:sig_pow,err_pow,h_sig_pow,h_err_pow) schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* w_orig = W_rot.data() + size_t(r) * size_t(cols);
        uint8_t* nib_row = m.nibbles.data() + size_t(r) * size_t(cols / 2);
        uint16_t* sc_row = m.scales_f16.data() + size_t(r) * size_t(n_gb);

        std::vector<float> w_work(w_orig, w_orig + cols);
        std::vector<uint8_t> q_idx(static_cast<size_t>(cols), uint8_t(0));

        // Process scale groups from right to left (gb = n_gb - 1 down to 0)
        for (int gb = n_gb - 1; gb >= 0; --gb) {
            const int c0 = gb * group_size;
            const int c1 = c0 + group_size;

            // Compute optimal FP16 scale on the LDLQ-updated group [c0..c1-1] (3-iter closed-form refinement!)
            double ss = 0.0;
            for (int k = c0; k < c1; ++k) ss += double(w_work[size_t(k)]) * double(w_work[size_t(k)]);
            float sc = std::sqrt(float(ss / double(group_size)));
            if (sc < 1e-7f) sc = 1e-7f;
            for (int iter = 0; iter < 3; ++iter) {
                const float inv_sc = 1.0f / sc;
                double num = 0.0, den = 0.0;
                for (int k = c0; k < c1; ++k) {
                    const uint8_t q = hlut4_nearest_idx_cb(w_work[size_t(k)] * inv_sc, mids);
                    const double c = double(m.codebook[q]);
                    num += double(w_work[size_t(k)]) * c;
                    den += c * c;
                }
                if (den > 1e-15 && num > 0.0) {
                    sc = float(num / den);
                    if (sc < 1e-7f) sc = 1e-7f;
                }
            }
            const uint16_t sc16 = f32_to_fp16_rne(sc);
            const float sc_q = fp16_to_f32(sc16);
            const float inv_sc = (sc_q > 1e-8f) ? (1.0f / sc_q) : 0.0f;
            sc_row[size_t(gb)] = sc16;

            // Quantize columns c1-1 down to c0 with exact LDLQ error propagation!
            for (int k = c1 - 1; k >= c0; --k) {
                const float target = w_work[size_t(k)];
                const uint8_t q = hlut4_nearest_idx_cb(target * inv_sc, mids);
                q_idx[size_t(k)] = q;
                const float qv = m.codebook[q] * sc_q;

                // Track both unweighted weight SQNR and Hessian-weighted weight SQNR.
                // Both use the RAW weight error dw = w_orig - qv so that the reported
                // hess_sqnr_db measures the same quantity (and is directly comparable)
                // for RTN and for LDLQ. Using the LDLQ target residual here instead
                // made hess_sqnr_db mode-dependent and systematically pessimistic.
                const double dw = double(w_orig[k]) - double(qv);
                sig_pow += double(w_orig[k]) * double(w_orig[k]);
                err_pow += dw * dw;
                const double hd = (ldlq && !ldlq->h_diag.empty()) ? ldlq->h_diag[size_t(k)] : 1.0;
                h_sig_pow += hd * double(w_orig[k]) * double(w_orig[k]);
                h_err_pow += hd * dw * dw;

                if (ldlq && k > 0) {
                    // Exact QuIP# LDLQ Theorem 2.1: propagate RAW residual e_k = w_orig[k] - q_k!
                    const float e_raw = w_orig[k] - qv;
                    const float* ucol = ldlq->u_cols.data() + ldlq->col_offset[size_t(k)];
                    float* ww = w_work.data();
                    for (int i = 0; i < k; ++i) ww[i] += ucol[i] * e_raw;
                }
            }
        }

        // Pack nibbles [cols / 2] (low nibble = even col, high nibble = odd col)
        for (int k = 0; k < cols; k += 2) {
            nib_row[k >> 1] = uint8_t(q_idx[size_t(k)] | (q_idx[size_t(k + 1)] << 4));
        }
    }

    m.mean_sqnr_db = (err_pow > 0.0 && sig_pow > 0.0) ? (10.0 * std::log10(sig_pow / err_pow)) : 99.0;
    m.hess_sqnr_db = (h_err_pow > 0.0 && h_sig_pow > 0.0) ? (10.0 * std::log10(h_sig_pow / h_err_pow)) : 99.0;
    return m;
}

// Single-file unsplit CGH4V002 archive ("CGH4V002" magic + uint64 hdr_len + JSON + 64B-aligned separated payloads)
struct Hlut4TensorEntryV2 {
    std::string name;
    int rows = 0;
    int cols = 0;
    int group_size = 128;
    std::array<float, 16> codebook = kHlut4GaussianInit;
    size_t nib_offset = 0;
    size_t nib_bytes = 0;
    size_t sc_offset = 0;
    size_t sc_bytes = 0;
    double sqnr_db = 0.0;
    double hess_sqnr_db = 0.0;
    const uint8_t*  nibbles = nullptr;
    const uint16_t* scales_f16 = nullptr;
};

class Hlut4ArchiveWriterV2 {
public:
    void add_matrix(const std::string& name, const Hlut4MatrixV2& mat) {
        Hlut4TensorEntryV2 e;
        e.name = name;
        e.rows = mat.rows;
        e.cols = mat.cols;
        e.group_size = mat.group_size;
        e.codebook = mat.codebook;
        e.sqnr_db = mat.mean_sqnr_db;
        e.hess_sqnr_db = mat.hess_sqnr_db;

        auto append_aligned = [&](const void* src, size_t nbytes) -> size_t {
            const size_t pad = (64u - (payload_.size() % 64u)) % 64u;
            payload_.insert(payload_.end(), pad, uint8_t(0));
            const size_t off = payload_.size();
            const uint8_t* p = static_cast<const uint8_t*>(src);
            payload_.insert(payload_.end(), p, p + nbytes);
            return off;
        };

        e.nib_bytes  = mat.nibbles.size();
        e.nib_offset = append_aligned(mat.nibbles.data(), e.nib_bytes);
        e.sc_bytes   = mat.scales_f16.size() * sizeof(uint16_t);
        e.sc_offset  = append_aligned(mat.scales_f16.data(), e.sc_bytes);
        entries_.push_back(std::move(e));
    }

    void write(const std::string& path, const JsonValue& meta = JsonValue::object()) const {
        JsonValue hdr = JsonValue::object();
        hdr["format"] = "cellgemma-e4b-wht128-hlut4-v2";
        hdr["wht_signed_rademacher"] = true;
        hdr["wht_seed_hex"] = "0xC3116E44A0000001";
        hdr["metadata"] = meta;

        JsonValue tensors = JsonValue::object();
        for (const auto& e : entries_) {
            JsonValue t = JsonValue::object();
            t["rows"] = e.rows;
            t["cols"] = e.cols;
            t["group_size"] = e.group_size;
            t["nib_offset"] = int64_t(e.nib_offset);
            t["nib_bytes"]  = int64_t(e.nib_bytes);
            t["sc_offset"]  = int64_t(e.sc_offset);
            t["sc_bytes"]   = int64_t(e.sc_bytes);
            t["sqnr_db"]    = e.sqnr_db;
            t["hess_sqnr_db"] = e.hess_sqnr_db;
            JsonValue cb = JsonValue::array();
            for (int i = 0; i < 16; ++i) cb.arr_val.push_back(double(e.codebook[size_t(i)]));
            t["codebook"] = std::move(cb);
            tensors[e.name] = std::move(t);
        }
        hdr["tensors"] = std::move(tensors);
        std::string hdr_s = hdr.dumps_compact();
        while ((16u + hdr_s.size()) % 64u != 0u) hdr_s.push_back(' ');

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("Hlut4ArchiveWriterV2: failed to open " + path);
        const char magic[8] = {'C','G','H','4','V','0','0','2'};
        const uint64_t hdr_len = uint64_t(hdr_s.size());
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&hdr_len), 8);
        f.write(hdr_s.data(), std::streamsize(hdr_s.size()));
        f.write(reinterpret_cast<const char*>(payload_.data()), std::streamsize(payload_.size()));
        if (!f) throw std::runtime_error("Hlut4ArchiveWriterV2: write failed on " + path);
    }

    size_t payload_bytes() const noexcept { return payload_.size(); }
    size_t num_matrices() const noexcept { return entries_.size(); }

private:
    std::vector<Hlut4TensorEntryV2> entries_;
    std::vector<uint8_t> payload_;
};

class Hlut4ArchiveFileV2 {
public:
    Hlut4ArchiveFileV2() = default;
    ~Hlut4ArchiveFileV2() { close(); }
    Hlut4ArchiveFileV2(const Hlut4ArchiveFileV2&) = delete;
    Hlut4ArchiveFileV2& operator=(const Hlut4ArchiveFileV2&) = delete;

    void open(const std::string& path) {
        close();
        path_ = path;
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Hlut4ArchiveFileV2: failed to open " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 64) {
            close();
            throw std::runtime_error("Hlut4ArchiveFileV2: invalid stat on " + path);
        }
        file_bytes_ = size_t(st.st_size);
        void* p = ::mmap(nullptr, file_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            throw std::runtime_error("Hlut4ArchiveFileV2: mmap failed on " + path);
        }
        base_ = static_cast<const uint8_t*>(p);
        if (std::memcmp(base_, "CGH4V002", 8) != 0) {
            close();
            throw std::runtime_error("Hlut4ArchiveFileV2: expected CGH4V002 magic on " + path);
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_ + 8, 8);
        if (16u + hdr_len > file_bytes_) {
            close();
            throw std::runtime_error("Hlut4ArchiveFileV2: bad header length");
        }
        payload_off_ = 16u + size_t(hdr_len);
        const JsonValue hdr = JsonParser::parse(reinterpret_cast<const char*>(base_ + 16), size_t(hdr_len));
        const auto& tensors = hdr.at("tensors").obj_val;
        entries_.reserve(tensors.size());
        for (const auto& kv : tensors) {
            Hlut4TensorEntryV2 e;
            e.name       = kv.first;
            e.rows       = int(kv.second.at("rows").as_int());
            e.cols       = int(kv.second.at("cols").as_int());
            e.group_size = int(kv.second.at("group_size").as_int());
            e.nib_offset = size_t(kv.second.at("nib_offset").as_int());
            e.nib_bytes  = size_t(kv.second.at("nib_bytes").as_int());
            e.sc_offset  = size_t(kv.second.at("sc_offset").as_int());
            e.sc_bytes   = size_t(kv.second.at("sc_bytes").as_int());
            e.sqnr_db    = kv.second.has("sqnr_db") ? kv.second.at("sqnr_db").as_double() : 0.0;
            e.hess_sqnr_db = kv.second.has("hess_sqnr_db") ? kv.second.at("hess_sqnr_db").as_double() : 0.0;
            const auto& cb = kv.second.at("codebook").arr_val;
            if (cb.size() != 16u) throw std::runtime_error("Hlut4ArchiveFileV2: codebook size != 16");
            for (int i = 0; i < 16; ++i) e.codebook[size_t(i)] = float(cb[size_t(i)].as_double());
            if (payload_off_ + e.nib_offset + e.nib_bytes > file_bytes_ ||
                payload_off_ + e.sc_offset + e.sc_bytes > file_bytes_) {
                close();
                throw std::runtime_error("Hlut4ArchiveFileV2: out-of-range tensor " + kv.first);
            }
            e.nibbles    = base_ + payload_off_ + e.nib_offset;
            e.scales_f16 = reinterpret_cast<const uint16_t*>(base_ + payload_off_ + e.sc_offset);
            entries_.emplace(e.name, std::move(e));
        }
    }

    void close() noexcept {
        entries_.clear();
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), file_bytes_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        file_bytes_ = 0;
        payload_off_ = 0;
    }

    bool has(const std::string& name) const noexcept { return entries_.find(name) != entries_.end(); }
    const Hlut4TensorEntryV2& at(const std::string& name) const {
        auto it = entries_.find(name);
        if (it == entries_.end()) throw std::runtime_error("Hlut4ArchiveFileV2: missing " + name);
        return it->second;
    }
    size_t num_tensors() const noexcept { return entries_.size(); }
    size_t file_bytes() const noexcept { return file_bytes_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_bytes_ = 0;
    size_t payload_off_ = 0;
    std::unordered_map<std::string, Hlut4TensorEntryV2> entries_;
};

} // namespace cellgemma
