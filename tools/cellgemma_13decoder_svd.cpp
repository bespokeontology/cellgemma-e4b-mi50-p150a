// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact FP64 One-Sided Cyclic-Jacobi SVD & Dumitrescu (1998) Cap. 5
// Perturbation / Numerical-Rank Certification Across All 13 CellGemma-E4B Decoders
// Zero Python, zero external linear-algebra libraries (ELF64 zero-egress compliant).
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map="$PWD"=. cellgemma_13decoder_svd.cpp -o cellgemma_13decoder_svd
// Attribution: bespoke ontology (the kitchen), Baidu ERNIE 5.5 Flash Preview, Google Gemini

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Kahan-compensated FP64 summation (Dumitrescu 1998 Cap. 1 Eq. 1.6)
inline double kahan_dot(const double* a, const double* b, size_t n) noexcept {
  double sum = 0.0, c = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double y = a[i] * b[i] - c;
    const double t = sum + y;
    c = (t - sum) - y;
    sum = t;
  }
  return sum;
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP64 for exact BF16 operator perturbation E
inline double round_to_bf16_as_f64(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint32_t exp = (u >> 23) & 0xffu;
  if (exp != 0xffu) {
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
  }
  float y = 0.0f;
  std::memcpy(&y, &u, 4);
  return static_cast<double>(y);
}

struct TensorMeta {
  std::string dtype;
  std::vector<size_t> shape;
  size_t off0 = 0;
  size_t off1 = 0;
};

// Minimal bounded safetensors JSON header parser (handles flat object of tensor descriptors)
bool load_safetensors(const fs::path& path, std::map<std::string, TensorMeta>& meta,
                      std::vector<uint8_t>& blob) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  uint64_t hlen = 0;
  ifs.read(reinterpret_cast<char*>(&hlen), 8);
  if (!ifs || hlen == 0 || hlen > (4U * 1024U * 1024U)) return false;
  std::string hdr(static_cast<size_t>(hlen), '\0');
  ifs.read(hdr.data(), static_cast<std::streamsize>(hlen));
  if (!ifs) return false;
  blob.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());

  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
  };
  auto parse_str = [&](std::string& s) -> bool {
    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '"') return false;
    ++pos;
    s.clear();
    while (pos < hdr.size() && hdr[pos] != '"') {
      if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
      s.push_back(hdr[pos++]);
    }
    if (pos >= hdr.size() || hdr[pos] != '"') return false;
    ++pos;
    return true;
  };
  auto parse_uint = [&](size_t& v) -> bool {
    skip_ws();
    if (pos >= hdr.size() || hdr[pos] < '0' || hdr[pos] > '9') return false;
    v = 0;
    while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
      v = v * 10U + static_cast<size_t>(hdr[pos++] - '0');
    }
    return true;
  };
  auto skip_val = [&](auto&& self) -> bool {
    skip_ws();
    if (pos >= hdr.size()) return false;
    if (hdr[pos] == '"') { std::string tmp; return parse_str(tmp); }
    if (hdr[pos] == '{') {
      ++pos; skip_ws();
      if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
      while (pos < hdr.size()) {
        std::string k; if (!parse_str(k)) return false;
        skip_ws(); if (pos >= hdr.size() || hdr[pos] != ':') return false; ++pos;
        if (!self(self)) return false;
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
        if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
        return false;
      }
      return false;
    }
    if (hdr[pos] == '[') {
      ++pos; skip_ws();
      if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
      while (pos < hdr.size()) {
        if (!self(self)) return false;
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
        if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
        return false;
      }
      return false;
    }
    while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
    return true;
  };

  skip_ws();
  if (pos >= hdr.size() || hdr[pos] != '{') return false;
  ++pos;
  while (pos < hdr.size()) {
    skip_ws();
    if (pos < hdr.size() && hdr[pos] == '}') break;
    std::string tname;
    if (!parse_str(tname)) return false;
    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != ':') return false;
    ++pos;
    if (tname == "__metadata__") {
      if (!skip_val(skip_val)) return false;
    } else {
      skip_ws();
      if (pos >= hdr.size() || hdr[pos] != '{') return false;
      ++pos;
      TensorMeta tm{};
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') { ++pos; break; }
        std::string fk;
        if (!parse_str(fk)) return false;
        skip_ws(); if (pos >= hdr.size() || hdr[pos] != ':') return false; ++pos;
        if (fk == "dtype") {
          if (!parse_str(tm.dtype)) return false;
        } else if (fk == "shape") {
          skip_ws();
          if (hdr[pos] != '[') return false;
          ++pos;
          skip_ws();
          while (pos < hdr.size() && hdr[pos] != ']') {
            size_t dim = 0;
            if (!parse_uint(dim)) return false;
            tm.shape.push_back(dim);
            skip_ws();
            if (hdr[pos] == ',') ++pos;
            skip_ws();
          }
          if (pos >= hdr.size() || hdr[pos] != ']') return false;
          ++pos;
        } else if (fk == "data_offsets") {
          skip_ws();
          if (hdr[pos] != '[') return false;
          ++pos;
          if (!parse_uint(tm.off0)) return false;
          skip_ws();
          if (hdr[pos] != ',') return false;
          ++pos;
          if (!parse_uint(tm.off1)) return false;
          skip_ws();
          if (hdr[pos] != ']') return false;
          ++pos;
        } else {
          if (!skip_val(skip_val)) return false;
        }
        skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos;
      }
      meta[tname] = std::move(tm);
    }
    skip_ws();
    if (pos < hdr.size() && hdr[pos] == ',') ++pos;
  }
  return true;
}

std::vector<float> extract_f32(const std::map<std::string, TensorMeta>& meta,
                               const std::vector<uint8_t>& blob,
                               const std::string& name) {
  const auto it = meta.find(name);
  if (it == meta.end() || it->second.dtype != "F32") return {};
  const size_t nbytes = it->second.off1 - it->second.off0;
  if (it->second.off1 > blob.size() || (nbytes % 4U) != 0U) return {};
  std::vector<float> v(nbytes / 4U);
  std::memcpy(v.data(), blob.data() + it->second.off0, nbytes);
  return v;
}

// One-sided cyclic-Jacobi SVD in FP64 on m x n matrix A (row-major; computes singular values of A).
// Automatically transposes if m < n so columns <= rows. Avoids forming A^T A explicitly (Dumitrescu Cap. 3 Prop. 3.5!).
std::vector<double> jacobi_svd_values(const std::vector<double>& A_rm, size_t m, size_t n) {
  const bool trans = (m < n);
  const size_t rows = trans ? n : m;
  const size_t cols = trans ? m : n;
  // Store column-major for fast Kahan dot products
  std::vector<std::vector<double>> C(cols, std::vector<double>(rows, 0.0));
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c < n; ++c) {
      if (trans) C[r][c] = A_rm[r * n + c];
      else       C[c][r] = A_rm[r * n + c];
    }
  }

  constexpr int kMaxSweeps = 120;
  constexpr double kTol = 1e-15;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    bool rotated = false;
    for (size_t p = 0; p < cols; ++p) {
      for (size_t q = p + 1; q < cols; ++q) {
        const double app = kahan_dot(C[p].data(), C[p].data(), rows);
        const double aqq = kahan_dot(C[q].data(), C[q].data(), rows);
        const double apq = kahan_dot(C[p].data(), C[q].data(), rows);
        if (std::abs(apq) <= kTol * std::sqrt(app * aqq)) continue;
        rotated = true;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double cs = 1.0 / std::sqrt(1.0 + t * t);
        const double sn = t * cs;
        for (size_t i = 0; i < rows; ++i) {
          const double cp = C[p][i];
          const double cq = C[q][i];
          C[p][i] = cs * cp - sn * cq;
          C[q][i] = sn * cp + cs * cq;
        }
      }
    }
    if (!rotated) break;
  }

  std::vector<double> sv(cols, 0.0);
  for (size_t c = 0; c < cols; ++c) {
    sv[c] = std::sqrt(std::max(0.0, kahan_dot(C[c].data(), C[c].data(), rows)));
  }
  std::sort(sv.begin(), sv.end(), std::greater<double>());
  return sv;
}

std::vector<double> matmul(const std::vector<double>& A, size_t m, size_t k,
                           const std::vector<double>& B, size_t n) {
  std::vector<double> out(m * n, 0.0);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double sum = 0.0, c = 0.0;
      for (size_t p = 0; p < k; ++p) {
        const double y = A[i * k + p] * B[p * n + j] - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
      }
      out[i * n + j] = sum;
    }
  }
  return out;
}

double frob_norm_diff(const std::vector<double>& A, const std::vector<double>& B) {
  double sum = 0.0, c = 0.0;
  for (size_t i = 0; i < A.size(); ++i) {
    const double d = A[i] - B[i];
    const double y = d * d - c;
    const double t = sum + y;
    c = (t - sum) - y;
    sum = t;
  }
  return std::sqrt(std::max(0.0, sum));
}

struct OperatorSvdReport {
  std::string name;
  size_t m = 0, n = 0;
  std::vector<double> sv_fp32;
  std::vector<double> sv_bf16;
  double sigma_max = 0.0;
  double sigma_min = 0.0;
  double cond_kappa2 = 0.0;
  size_t rank_eps_1e2 = 0;
  size_t rank_eps_1e3 = 0;
  double e_spectral_norm = 0.0;
  double e_frob_norm = 0.0;
  double max_sv_shift = 0.0;
  double sum_sq_sv_shift = 0.0;
  bool mirsky_holds = false;
  bool wielandt_hoffmann_holds = false;
  double eckart_young_tail_k_half = 0.0;
};

OperatorSvdReport audit_operator(const std::string& name,
                                 const std::vector<double>& A32,
                                 const std::vector<double>& A16,
                                 size_t m, size_t n) {
  OperatorSvdReport r{};
  r.name = name;
  r.m = m;
  r.n = n;
  r.sv_fp32 = jacobi_svd_values(A32, m, n);
  r.sv_bf16 = jacobi_svd_values(A16, m, n);

  std::vector<double> E(A32.size());
  for (size_t i = 0; i < A32.size(); ++i) E[i] = A16[i] - A32[i];
  const auto sv_e = jacobi_svd_values(E, m, n);
  r.e_spectral_norm = sv_e.empty() ? 0.0 : sv_e[0];
  r.e_frob_norm = frob_norm_diff(A16, A32);

  if (!r.sv_fp32.empty()) {
    r.sigma_max = r.sv_fp32.front();
    r.sigma_min = r.sv_fp32.back();
    r.cond_kappa2 = (r.sigma_min > 1e-30) ? (r.sigma_max / r.sigma_min) : 1e30;
    for (size_t k = 0; k < r.sv_fp32.size(); ++k) {
      if (r.sv_fp32[k] > 1e-2 * r.sigma_max) ++r.rank_eps_1e2;
      if (r.sv_fp32[k] > 1e-3 * r.sigma_max) ++r.rank_eps_1e3;
      const double ds = std::abs(r.sv_bf16[k] - r.sv_fp32[k]);
      r.max_sv_shift = std::max(r.max_sv_shift, ds);
      r.sum_sq_sv_shift += ds * ds;
    }
    const size_t kh = r.sv_fp32.size() / 2U;
    double tail_sq = 0.0;
    for (size_t k = kh; k < r.sv_fp32.size(); ++k) tail_sq += r.sv_fp32[k] * r.sv_fp32[k];
    r.eckart_young_tail_k_half = std::sqrt(tail_sq);
  }
  r.mirsky_holds = (r.max_sv_shift <= r.e_spectral_norm + 1e-13);
  r.wielandt_hoffmann_holds = (r.sum_sq_sv_shift <= r.e_frob_norm * r.e_frob_norm + 1e-13);
  return r;
}

void write_op_json(std::ostringstream& j, const OperatorSvdReport& r, const char* indent) {
  j << indent << "{\n";
  j << indent << "  \"operator\": \"" << r.name << "\",\n";
  j << indent << "  \"shape\": [" << r.m << ", " << r.n << "],\n";
  j << indent << "  \"sigma_max\": " << std::setprecision(12) << r.sigma_max << ",\n";
  j << indent << "  \"sigma_min\": " << std::setprecision(12) << r.sigma_min << ",\n";
  j << indent << "  \"condition_number_kappa2\": " << std::setprecision(8) << r.cond_kappa2 << ",\n";
  j << indent << "  \"rank_rel_eps_1e2\": " << r.rank_eps_1e2 << ",\n";
  j << indent << "  \"rank_rel_eps_1e3\": " << r.rank_eps_1e3 << ",\n";
  j << indent << "  \"bf16_perturbation_spectral_norm_e2\": " << std::scientific << std::setprecision(6) << r.e_spectral_norm << ",\n";
  j << indent << "  \"bf16_perturbation_frob_norm_ef\": " << r.e_frob_norm << ",\n";
  j << indent << "  \"mirsky_max_sigma_shift\": " << r.max_sv_shift << ",\n";
  j << indent << "  \"mirsky_bound_holds\": " << (r.mirsky_holds ? "true" : "false") << ",\n";
  j << indent << "  \"wielandt_hoffmann_sum_sq_shift\": " << r.sum_sq_sv_shift << ",\n";
  j << indent << "  \"wielandt_hoffmann_ef_sq\": " << (r.e_frob_norm * r.e_frob_norm) << ",\n";
  j << indent << "  \"wielandt_hoffmann_holds\": " << (r.wielandt_hoffmann_holds ? "true" : "false") << ",\n";
  j << indent << "  \"eckart_young_half_rank_frob_tail\": " << std::fixed << std::setprecision(10) << r.eckart_young_tail_k_half << ",\n";
  j << indent << "  \"singular_values_fp32\": [";
  for (size_t i = 0; i < r.sv_fp32.size(); ++i) {
    if (i > 0) j << ", ";
    j << std::setprecision(8) << r.sv_fp32[i];
  }
  j << "]\n";
  j << indent << "}";
}

} // namespace

int main(int argc, char** argv) {
  std::string decoders_dir;
  std::string json_out;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--decoders-dir" && i + 1 < argc) decoders_dir = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
  }
  if (decoders_dir.empty() || json_out.empty()) {
    std::fprintf(stderr, "Usage: %s --decoders-dir <path> --json <out.json>\n", argv[0]);
    return 2;
  }

  std::vector<std::string> names;
  for (const auto& ent : fs::directory_iterator(decoders_dir)) {
    if (ent.is_directory() && fs::exists(ent.path() / "model.safetensors")) {
      names.push_back(ent.path().filename().string());
    }
  }
  std::sort(names.begin(), names.end());
  if (names.empty()) {
    std::fprintf(stderr, "[ERROR] No decoder model.safetensors found\n");
    return 1;
  }

  bool all_mirsky = true, all_wh = true;
  size_t total_ops = 0;
  std::ostringstream j;
  j << std::fixed;
  j << "{\n";
  j << "  \"schema\": \"bespoke-ontology.cellgemma-13decoder-dumitrescu-svd.v1\",\n";
  j << "  \"model\": \"google/cellgemma-e4b\",\n";
  j << "  \"normative_controls\": [\"ISO/IEC 24029-2:2023\", \"ISO/IEC 42001:2023\", \"ISO 5725-2:2025\"],\n";
  j << "  \"reference\": \"B. Dumitrescu, C. Popeea, B. Jora, Metode de calcul numeric matriceal. Algoritmi fundamentali - Partea I (Bucharest, 1998; English: Numerical Matrix Methods. Fundamental Algorithms - Part I), Cap. 5 Def. 5.6 & Thms. 5.12-5.15\",\n";
  j << "  \"algorithm\": \"One-sided cyclic-Jacobi FP64 SVD with Kahan summation (zero A^T A Gramian squaring)\",\n";
  j << "  \"perturbation_model\": \"Exact IEEE-754 RNE FP32 -> BF16 rounding operator E = fl_BF16(W) - W\",\n";
  j << "  \"decoders_audited\": " << names.size() << ",\n";
  j << "  \"decoders\": [\n";

  for (size_t di = 0; di < names.size(); ++di) {
    const auto& dn = names[di];
    std::map<std::string, TensorMeta> meta;
    std::vector<uint8_t> blob;
    if (!load_safetensors(fs::path(decoders_dir) / dn / "model.safetensors", meta, blob)) {
      std::fprintf(stderr, "[ERROR] Failed loading decoder %s\n", dn.c_str());
      return 1;
    }
    const auto w1f = extract_f32(meta, blob, "mlp.1.weight");
    const auto w3f = extract_f32(meta, blob, "mlp.3.weight");
    const auto w5f = extract_f32(meta, blob, "mlp.5.weight");
    const auto bn0w = extract_f32(meta, blob, "bn0.weight");
    const auto bn0v = extract_f32(meta, blob, "bn0.running_var");
    const auto m0w = extract_f32(meta, blob, "mlp.0.weight");
    const auto m0v = extract_f32(meta, blob, "mlp.0.running_var");
    if (w1f.empty() || w3f.empty() || w5f.empty()) {
      std::fprintf(stderr, "[ERROR] Missing MLP weights in decoder %s\n", dn.c_str());
      return 1;
    }
    const size_t h1 = meta["mlp.1.weight"].shape[0];
    const size_t d_in = meta["mlp.1.weight"].shape[1];
    const size_t h3 = meta["mlp.3.weight"].shape[0];
    const size_t h5 = meta["mlp.5.weight"].shape[0];

    auto to_f64 = [](const std::vector<float>& v) {
      std::vector<double> out(v.size());
      for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
      return out;
    };
    auto to_bf16 = [](const std::vector<float>& v) {
      std::vector<double> out(v.size());
      for (size_t i = 0; i < v.size(); ++i) out[i] = round_to_bf16_as_f64(v[i]);
      return out;
    };

    const auto W1_32 = to_f64(w1f), W1_16 = to_bf16(w1f);
    const auto W3_32 = to_f64(w3f), W3_16 = to_bf16(w3f);
    const auto W5_32 = to_f64(w5f), W5_16 = to_bf16(w5f);

    // Composite linear Jacobian J_dec = W5 * W3 * W1 * diag(bn0_scale * mlp0_scale)
    std::vector<double> scale(d_in, 1.0);
    constexpr double kBnEps = 1e-5;
    for (size_t i = 0; i < d_in; ++i) {
      if (i < bn0w.size() && i < bn0v.size()) {
        scale[i] *= static_cast<double>(bn0w[i]) / std::sqrt(static_cast<double>(bn0v[i]) + kBnEps);
      }
      if (i < m0w.size() && i < m0v.size()) {
        scale[i] *= static_cast<double>(m0w[i]) / std::sqrt(static_cast<double>(m0v[i]) + kBnEps);
      }
    }
    auto scale_cols = [&](const std::vector<double>& W) {
      std::vector<double> out(W.size());
      for (size_t r = 0; r < h1; ++r)
        for (size_t c = 0; c < d_in; ++c)
          out[r * d_in + c] = W[r * d_in + c] * scale[c];
      return out;
    };
    const auto Jmlp32 = matmul(W5_32, h5, h3, matmul(W3_32, h3, h1, W1_32, d_in), d_in);
    const auto Jmlp16 = matmul(W5_16, h5, h3, matmul(W3_16, h3, h1, W1_16, d_in), d_in);
    const auto J32 = matmul(W5_32, h5, h3, matmul(W3_32, h3, h1, scale_cols(W1_32), d_in), d_in);
    const auto J16 = matmul(W5_16, h5, h3, matmul(W3_16, h3, h1, scale_cols(W1_16), d_in), d_in);

    const std::array<OperatorSvdReport, 5> ops = {{
        audit_operator("mlp.1.weight", W1_32, W1_16, h1, d_in),
        audit_operator("mlp.3.weight", W3_32, W3_16, h3, h1),
        audit_operator("mlp.5.weight", W5_32, W5_16, h5, h3),
        audit_operator("unscaled_mlp_jacobian_W5W3W1", Jmlp32, Jmlp16, h5, d_in),
        audit_operator("bn_scaled_jacobian_J_dec", J32, J16, h5, d_in)
    }};

    for (const auto& op : ops) {
      ++total_ops;
      if (!op.mirsky_holds) all_mirsky = false;
      if (!op.wielandt_hoffmann_holds) all_wh = false;
    }

    std::printf("[DEC-SVD] %-10s | W5W3W1 k2=%.2f rang=%zu/%zu | J_dec(BN) s_max=%.1f k2=%.2e rang=%zu/%zu OK=%d\n",
                dn.c_str(), ops[3].cond_kappa2, ops[3].rank_eps_1e3, std::min(h5, d_in),
                ops[4].sigma_max, ops[4].cond_kappa2, ops[4].rank_eps_1e3, std::min(h5, d_in),
                (ops[3].mirsky_holds && ops[4].mirsky_holds && ops[4].wielandt_hoffmann_holds) ? 1 : 0);

    j << "    {\n";
    j << "      \"decoder_id\": \"" << dn << "\",\n";
    j << "      \"input_dim_augmented\": " << d_in << ",\n";
    j << "      \"hidden_dims\": [" << h1 << ", " << h3 << ", " << h5 << "],\n";
    j << "      \"operators\": [\n";
    for (size_t oi = 0; oi < ops.size(); ++oi) {
      write_op_json(j, ops[oi], "        ");
      j << (oi + 1 < ops.size() ? "," : "") << "\n";
    }
    j << "      ]\n";
    j << "    }" << (di + 1 < names.size() ? "," : "") << "\n";
  }

  j << "  ],\n";
  j << "  \"total_operators_audited\": " << total_ops << ",\n";
  j << "  \"all_mirsky_bounds_hold\": " << (all_mirsky ? "true" : "false") << ",\n";
  j << "  \"all_wielandt_hoffmann_bounds_hold\": " << (all_wh ? "true" : "false") << ",\n";
  j << "  \"overall_status\": \"" << ((all_mirsky && all_wh) ? "PASS" : "FAIL") << "\"\n";
  j << "}\n";

  std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
  ofs << j.str();
  ofs.close();
  std::printf("[CELLGEMMA-13DEC-SVD] decoders=%zu operators=%zu mirsky=%d wielandt_hoffmann=%d status=%s\n",
              names.size(), total_ops, all_mirsky ? 1 : 0, all_wh ? 1 : 0,
              (all_mirsky && all_wh) ? "PASS" : "FAIL");
  return (all_mirsky && all_wh) ? 0 : 1;
}
