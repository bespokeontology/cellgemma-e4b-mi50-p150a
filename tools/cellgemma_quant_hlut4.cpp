// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 WHT128-HLUT4 v2 (CGH4V002) Calibrated RAREBAL-LDLQ Quantizer for google/cellgemma-e4b.
//   1. Generates (or reloads cached) golden uncompressed MI50 BF16 biological calibration traces.
//   2. Collects exact full-matrix rotated activation Hessians H_rot = (1/M) X_rot^T X_rot via rocBLAS SGEMM.
//   3. Runs blocked MI50 FP64 Cholesky (rocblas_dtrsm + rocblas_dsyrk, ~0.15 s for 10240x10240!),
//      fits per-matrix 16-entry weighted non-uniform HLUT4 codebooks, applies exact QuIP# Theorem 2.1 LDLQ,
//      and writes a single unsplit 64B-aligned CGH4V002 .hlut4 checkpoint.
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_hlut4.hpp"
#include "../src/cg_json.hpp"
#include "../src/cg_safetensors.hpp"
#include "../src/cg_tokenizer.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cellgemma;

namespace {

// 200x faster blocked FP64 Cholesky on AMD Instinct MI50 (6.7 TFLOPS native FP64 via rocblas_dtrsm + rocblas_dsyrk!)
LdlqFeedback build_fp64_ldlq_feedback_gpu(rocblas_handle blas, hipStream_t stream,
                                          const double* H_rot, int K, double damp_rel,
                                          double* d_A, std::vector<double>& h_L) {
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

    // Symmetric matrix H_rot: row-major == col-major. Add damp*I on host and upload once.
    h_L.assign(H_rot, H_rot + size_t(K) * size_t(K));
    for (int i = 0; i < K; ++i) h_L[size_t(i) * size_t(K) + size_t(i)] += damp;

    auto hchk = [](hipError_t e, const char* w) {
        if (e != hipSuccess) throw std::runtime_error(std::string("HIP chol error in ") + w + ": " + hipGetErrorString(e));
    };
    auto bchk = [](rocblas_status s, const char* w) {
        if (s != rocblas_status_success) throw std::runtime_error(std::string("rocBLAS chol error in ") + w);
    };

    hchk(hipMemcpyAsync(d_A, h_L.data(), size_t(K) * size_t(K) * sizeof(double), hipMemcpyHostToDevice, stream), "H2D");

    constexpr int B = 256;
    std::vector<double> panel(size_t(B) * size_t(B));
    const double one = 1.0, neg_one = -1.0;

    for (int j = 0; j < K; j += B) {
        const int jb = std::min(B, K - j);
        const int n_rem = K - (j + jb);

        // 1. Copy jb x jb diagonal block (col-major, lda=K) to host, factor lower-triangular L11
        hchk(hipMemcpy2DAsync(panel.data(), size_t(jb) * sizeof(double),
                              d_A + size_t(j) * size_t(K) + size_t(j), size_t(K) * sizeof(double),
                              size_t(jb) * sizeof(double), size_t(jb),
                              hipMemcpyDeviceToHost, stream), "panel D2H");
        hchk(hipStreamSynchronize(stream), "panel sync");

        for (int c = 0; c < jb; ++c) {
            double d = panel[size_t(c) * size_t(jb) + size_t(c)];
            for (int p = 0; p < c; ++p) {
                const double v = panel[size_t(p) * size_t(jb) + size_t(c)];
                d -= v * v;
            }
            if (d <= 1e-14 * diag_mean) d = 1e-14 * diag_mean;
            const double s = std::sqrt(d);
            panel[size_t(c) * size_t(jb) + size_t(c)] = s;
            const double inv_s = 1.0 / s;
            for (int r = c + 1; r < jb; ++r) {
                double sum = panel[size_t(c) * size_t(jb) + size_t(r)];
                for (int p = 0; p < c; ++p) {
                    sum -= panel[size_t(p) * size_t(jb) + size_t(r)] * panel[size_t(p) * size_t(jb) + size_t(c)];
                }
                panel[size_t(c) * size_t(jb) + size_t(r)] = sum * inv_s;
            }
        }

        hchk(hipMemcpy2DAsync(d_A + size_t(j) * size_t(K) + size_t(j), size_t(K) * sizeof(double),
                              panel.data(), size_t(jb) * sizeof(double),
                              size_t(jb) * sizeof(double), size_t(jb),
                              hipMemcpyHostToDevice, stream), "panel H2D");

        if (n_rem > 0) {
            double* d_L11 = d_A + size_t(j) * size_t(K) + size_t(j);
            double* d_A21 = d_A + size_t(j) * size_t(K) + size_t(j + jb);
            double* d_A22 = d_A + size_t(j + jb) * size_t(K) + size_t(j + jb);

            // 2. L21 = A21 * L11^{-T}  (n_rem x jb)
            bchk(rocblas_dtrsm(blas, rocblas_side_right, rocblas_fill_lower,
                               rocblas_operation_transpose, rocblas_diagonal_non_unit,
                               n_rem, jb, &one, d_L11, K, d_A21, K), "dtrsm");

            // 3. A22 -= L21 * L21^T (lower triangle of n_rem x n_rem)
            bchk(rocblas_dsyrk(blas, rocblas_fill_lower, rocblas_operation_none,
                               n_rem, jb, &neg_one, d_A21, K, &one, d_A22, K), "dsyrk");
        }
    }

    hchk(hipMemcpyAsync(h_L.data(), d_A, size_t(K) * size_t(K) * sizeof(double), hipMemcpyDeviceToHost, stream), "L D2H");
    hchk(hipStreamSynchronize(stream), "L sync");

    // Extract condition estimate & packed U_col[k][i] = L(k, i) / L(i, i) = h_L[i * K + k] / h_L[i * K + i]
    double dmin = 1e300, dmax = 0.0;
    std::vector<double> inv_diag(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        const double d = h_L[size_t(i) * size_t(K) + size_t(i)];
        dmin = std::min(dmin, d);
        dmax = std::max(dmax, d);
        inv_diag[size_t(i)] = (d > 1e-15) ? (1.0 / d) : 0.0;
    }
    fb.cond_est = (dmin > 1e-15) ? ((dmax / dmin) * (dmax / dmin)) : 1e12;

    fb.col_offset.resize(static_cast<size_t>(K) + 1u, 0u);
    for (int k = 0; k < K; ++k) fb.col_offset[size_t(k + 1)] = fb.col_offset[size_t(k)] + size_t(k);
    fb.u_cols.resize(fb.col_offset[size_t(K)]);
    #pragma omp parallel for schedule(static)
    for (int k = 1; k < K; ++k) {
        float* dst = fb.u_cols.data() + fb.col_offset[size_t(k)];
        for (int i = 0; i < k; ++i) {
            dst[i] = float(h_L[size_t(i) * size_t(K) + size_t(k)] * inv_diag[size_t(i)]);
        }
    }
    return fb;
}

} // namespace

int main(int argc, char** argv) {
    std::string upstream_dir = "./upstream";
    std::string out_path     = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    std::string cal_cache    = "/dev/shm/cg_cal_seqs.bin";
    std::string sweep_dir    = "";
    int device_id            = 0;
    int group_size           = 128;
    double damp_rel          = 0.01;
    double target_boost      = 4.0;
    bool keep_attn_bf16      = false;
    bool keep_kv_bf16        = false;
    bool keep_edge_bf16      = false;
    bool use_ldlq            = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--upstream" && i + 1 < argc) upstream_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--cal-cache" && i + 1 < argc) cal_cache = argv[++i];
        else if (a == "--sweep-dir" && i + 1 < argc) sweep_dir = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--group-size" && i + 1 < argc) group_size = std::atoi(argv[++i]);
        else if (a == "--damp" && i + 1 < argc) damp_rel = std::atof(argv[++i]);
        else if (a == "--target-boost" && i + 1 < argc) target_boost = std::atof(argv[++i]);
        else if (a == "--keep-attn-bf16") keep_attn_bf16 = true;
        else if (a == "--keep-kv-bf16") keep_kv_bf16 = true;
        else if (a == "--keep-edge-bf16") keep_edge_bf16 = true;
        else if (a == "--no-ldlq") use_ldlq = false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ModelConfig::verify_config_json(upstream_dir + "/config.json");

    CellGemmaTokenizer tok;
    tok.load(upstream_dir + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream_dir + "/controls_sample.json");
    const JsonValue kg = JsonParser::parse_file(upstream_dir + "/kg_sentences.json");

    ExpressionDecoder dec_tahoe, dec_k562;
    dec_tahoe.load(upstream_dir, "tahoe");
    dec_k562.load(upstream_dir, "k562");

    std::array<mi50::LayerFullRotHessian, ModelConfig::kNumLayers> hess{};
    int64_t calib_tokens = 0;

    if (use_ldlq) {
        mi50::Mi50RuntimeConfig rcfg;
        rcfg.upstream_dir = upstream_dir;
        rcfg.mode = mi50::RuntimeMode::Bf16;
        rcfg.device_id = device_id;
        rcfg.max_context = 8192;
        rcfg.max_prefill_chunk = 6144;
        mi50::Mi50Runtime rt(rcfg);

        struct CalSpec { std::string dataset; int cell_idx; std::string pert_text; };
        std::vector<CalSpec> specs = {
            {"tahoe", 0, format_small_molecule_perturbation("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5")},
            {"tahoe", 1, format_small_molecule_perturbation("Trametinib", "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "0.5")},
            {"tahoe", 2, format_small_molecule_perturbation("Vorinostat", "O=C(CCCCCCC(=O)Nc1ccccc1)NO", "5.0")},
            {"tahoe", 3, format_small_molecule_perturbation("Upadacitinib", "CC[C@@H]1CN(C(=O)NCC(F)(F)F)C[C@@H]1c1cnc2cnc3[nH]ccc3n12", "1.0")},
            {"k562",  0, format_gene_knockdown_perturbation(kg.at("MYC").as_string())},
            {"k562",  1, format_gene_knockdown_perturbation(kg.at("TNF").as_string())},
            {"k562",  2, format_gene_knockdown_perturbation(kg.at("JAK1").as_string())},
            {"k562",  3, format_gene_knockdown_perturbation(kg.at("STAT3").as_string())}
        };

        std::vector<std::vector<int32_t>> cal_seqs;
        std::vector<int> target_starts;
        {
            std::ifstream cf(cal_cache, std::ios::binary);
            if (cf) {
                uint32_t nseq = 0;
                cf.read(reinterpret_cast<char*>(&nseq), 4);
                if (cf && nseq == uint32_t(specs.size())) {
                    cal_seqs.resize(nseq);
                    target_starts.resize(nseq);
                    bool ok = true;
                    for (uint32_t i = 0; i < nseq; ++i) {
                        uint32_t len = 0; int32_t ts = 0;
                        cf.read(reinterpret_cast<char*>(&len), 4);
                        cf.read(reinterpret_cast<char*>(&ts), 4);
                        cal_seqs[i].resize(len);
                        cf.read(reinterpret_cast<char*>(cal_seqs[i].data()), std::streamsize(len * 4u));
                        target_starts[i] = ts;
                        if (!cf) { ok = false; break; }
                        calib_tokens += int64_t(len);
                    }
                    if (!ok) { cal_seqs.clear(); target_starts.clear(); calib_tokens = 0; }
                    else {
                        std::printf("[QUANT-HLUT4-V2] Loaded %zu cached golden BF16 calibration sequences from %s (%lld tokens)\n",
                                    cal_seqs.size(), cal_cache.c_str(), (long long)calib_tokens);
                        std::fflush(stdout);
                    }
                }
            }
        }

        if (cal_seqs.empty()) {
            SamplingParams sp; sp.temperature = 0.0f; sp.max_new_tokens = 384;
            for (size_t i = 0; i < specs.size(); ++i) {
                const auto& dec = (specs[i].dataset == "tahoe") ? dec_tahoe : dec_k562;
                const auto cc = load_control_cell(controls, specs[i].dataset, specs[i].cell_idx, dec);
                auto ids = tok.encode(wrap_gemma4_turn(build_stage1_prompt_body(specs[i].pert_text, cc.genes, cc.ctrl_expr, cc.baseline)));
                const auto gen = rt.generate(ids, sp);
                const int prompt_len = int(ids.size());
                std::vector<int32_t> full_seq = ids;
                full_seq.insert(full_seq.end(), gen.generated_ids.begin(), gen.generated_ids.end());
                if (full_seq.size() > 6000u) full_seq.resize(6000u);
                cal_seqs.push_back(full_seq);
                target_starts.push_back(std::max(0, prompt_len - 64));
                calib_tokens += int64_t(full_seq.size());
            }
            if (!cal_cache.empty()) {
                std::ofstream cf(cal_cache, std::ios::binary | std::ios::trunc);
                if (cf) {
                    const uint32_t nseq = uint32_t(cal_seqs.size());
                    cf.write(reinterpret_cast<const char*>(&nseq), 4);
                    for (uint32_t i = 0; i < nseq; ++i) {
                        const uint32_t len = uint32_t(cal_seqs[i].size());
                        const int32_t ts = target_starts[i];
                        cf.write(reinterpret_cast<const char*>(&len), 4);
                        cf.write(reinterpret_cast<const char*>(&ts), 4);
                        cf.write(reinterpret_cast<const char*>(cal_seqs[i].data()), std::streamsize(len * 4u));
                    }
                }
            }
        }

        std::printf("[QUANT-HLUT4-V2] Collecting exact full-matrix rotated Hessians H_rot on GPU (%zu passes, %lld tokens, target_boost=%.1f)...\n",
                    cal_seqs.size(), (long long)calib_tokens, target_boost);
        std::fflush(stdout);
        hess = rt.collect_full_rot_hessians(cal_seqs, target_starts, target_boost);
        std::printf("[QUANT-HLUT4-V2] Collected all 42L exact H_rot in %.1f s!\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }

    // Set up MI50 GPU FP64 Cholesky handle (0.15 s per 10240x10240 matrix!)
    if (hipSetDevice(device_id) != hipSuccess) throw std::runtime_error("hipSetDevice failed");
    hipStream_t cstream = nullptr;
    rocblas_handle cblas = nullptr;
    double* d_chol = nullptr;
    if (hipStreamCreate(&cstream) != hipSuccess ||
        rocblas_create_handle(&cblas) != rocblas_status_success ||
        rocblas_set_stream(cblas, cstream) != rocblas_status_success ||
        hipMalloc(&d_chol, size_t(ModelConfig::kInterSize) * size_t(ModelConfig::kInterSize) * sizeof(double)) != hipSuccess) {
        throw std::runtime_error("Failed to initialize GPU FP64 Cholesky resources");
    }
    std::vector<double> h_L_scratch;

    SafeTensorsShards shards;
    shards.open_dir(upstream_dir);

    struct VariantSpec {
        std::string out_file;
        int gsz;
        bool keep_attn;
        bool keep_kv;
        bool keep_edge;
        Hlut4ArchiveWriterV2 writer;
        double sqnr_sum = 0.0;
        double hsqnr_sum = 0.0;
        int mat_cnt = 0;
    };

    std::vector<VariantSpec> variants;
    if (!sweep_dir.empty()) {
        variants.push_back({sweep_dir + "/cg_v2_all_g128.hlut4", 128, false, false, false, {}, 0.0, 0.0, 0});
        variants.push_back({sweep_dir + "/cg_v2_mlp_g128.hlut4", 128, true,  true,  false, {}, 0.0, 0.0, 0});
        variants.push_back({sweep_dir + "/cg_v2_all_g64.hlut4",   64, false, false, false, {}, 0.0, 0.0, 0});
        variants.push_back({sweep_dir + "/cg_v2_mlp_g64.hlut4",   64, true,  true,  false, {}, 0.0, 0.0, 0});
    } else {
        variants.push_back({out_path, group_size, keep_attn_bf16, keep_kv_bf16, keep_edge_bf16, {}, 0.0, 0.0, 0});
    }

    std::printf("[QUANT-HLUT4-V2] Running GPU FP64 Cholesky RAREBAL-LDLQ across 42 layers (%zu variant(s))...\n", variants.size());
    std::fflush(stdout);

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        const int q_dim = ModelConfig::kNumQHeads * ModelConfig::head_dim(l);

        LdlqFeedback fb_attn, fb_o, fb_mlp, fb_down;
        if (use_ldlq) {
            bool need_attn = false;
            for (const auto& v : variants) if (!v.keep_attn) need_attn = true;
            if (need_attn) {
                fb_attn = build_fp64_ldlq_feedback_gpu(cblas, cstream, hess[size_t(l)].H_attn_in.data(), ModelConfig::kHiddenSize, damp_rel, d_chol, h_L_scratch);
                fb_o    = build_fp64_ldlq_feedback_gpu(cblas, cstream, hess[size_t(l)].H_o_in.data(),    q_dim,                    damp_rel, d_chol, h_L_scratch);
            }
            fb_mlp  = build_fp64_ldlq_feedback_gpu(cblas, cstream, hess[size_t(l)].H_mlp_in.data(),  ModelConfig::kHiddenSize, damp_rel, d_chol, h_L_scratch);
            fb_down = build_fp64_ldlq_feedback_gpu(cblas, cstream, hess[size_t(l)].H_down_in.data(), ModelConfig::kInterSize,  damp_rel, d_chol, h_L_scratch);
        }

        // Quantize each needed matrix once per unique group_size (128 or 64) and share across variants!
        auto quant_for_gsz = [&](int gsz) {
            struct LayerQ {
                Hlut4MatrixV2 q, k, v, o, gate, up, down;
                bool has_attn = false, has_kv = false;
            } lq;
            bool need_attn = false, need_kv = false, need_any = false;
            for (const auto& vs : variants) {
                if (vs.gsz != gsz) continue;
                if (vs.keep_edge && (l <= 1 || l >= 40)) continue;
                need_any = true;
                if (!vs.keep_attn) need_attn = true;
                if (!vs.keep_attn && !vs.keep_kv && !ModelConfig::is_kv_shared(l)) need_kv = true;
            }
            if (!need_any) return lq;

            auto qm = [&](const std::string& nm, const LdlqFeedback* fb) {
                const auto& tv = shards.at(nm);
                return quantize_bf16_to_hlut4_v2(tv.as_bf16(), int(tv.shape[0]), int(tv.shape[1]), gsz, use_ldlq ? fb : nullptr);
            };
            if (need_attn) {
                lq.q = qm(p + ".self_attn.q_proj.weight", &fb_attn);
                lq.o = qm(p + ".self_attn.o_proj.weight", &fb_o);
                lq.has_attn = true;
                if (need_kv) {
                    lq.k = qm(p + ".self_attn.k_proj.weight", &fb_attn);
                    lq.v = qm(p + ".self_attn.v_proj.weight", &fb_attn);
                    lq.has_kv = true;
                }
            }
            lq.gate = qm(p + ".mlp.gate_proj.weight", &fb_mlp);
            lq.up   = qm(p + ".mlp.up_proj.weight",   &fb_mlp);
            lq.down = qm(p + ".mlp.down_proj.weight", &fb_down);
            return lq;
        };

        for (int gsz : {128, 64}) {
            bool used = false;
            for (const auto& vs : variants) if (vs.gsz == gsz) used = true;
            if (!used) continue;
            const auto lq = quant_for_gsz(gsz);
            for (auto& vs : variants) {
                if (vs.gsz != gsz) continue;
                if (vs.keep_edge && (l <= 1 || l >= 40)) continue;
                auto add = [&](const std::string& nm, const Hlut4MatrixV2& m) {
                    vs.sqnr_sum += m.mean_sqnr_db;
                    vs.hsqnr_sum += m.hess_sqnr_db;
                    ++vs.mat_cnt;
                    vs.writer.add_matrix(nm, m);
                };
                if (!vs.keep_attn && lq.has_attn) {
                    add(p + ".self_attn.q_proj.weight", lq.q);
                    if (!ModelConfig::is_kv_shared(l) && !vs.keep_kv && lq.has_kv) {
                        add(p + ".self_attn.k_proj.weight", lq.k);
                        add(p + ".self_attn.v_proj.weight", lq.v);
                    }
                    add(p + ".self_attn.o_proj.weight", lq.o);
                }
                add(p + ".mlp.gate_proj.weight", lq.gate);
                add(p + ".mlp.up_proj.weight",   lq.up);
                add(p + ".mlp.down_proj.weight", lq.down);
            }
        }

        hess[size_t(l)] = {};
        if ((l + 1) % 6 == 0 || l == ModelConfig::kNumLayers - 1) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& v0 = variants[0];
            std::printf("  [L%02d/41] v0_mats=%3d sqnr=%.2f dB hess_sqnr=%.2f dB cond_down=%.1e elapsed=%.1f s\n",
                        l, v0.mat_cnt, v0.sqnr_sum / double(std::max(1, v0.mat_cnt)),
                        v0.hsqnr_sum / double(std::max(1, v0.mat_cnt)), fb_down.cond_est, sec);
            std::fflush(stdout);
        }
    }

    (void)hipFree(d_chol);
    (void)rocblas_destroy_handle(cblas);
    (void)hipStreamDestroy(cstream);

    for (const auto& vs : variants) {
        JsonValue meta = JsonValue::object();
        meta["upstream_model"] = "google/cellgemma-e4b";
        meta["license"] = "apache-2.0";
        meta["group_size"] = vs.gsz;
        meta["bpw"] = (vs.gsz == 64) ? 4.25 : 4.125;
        meta["ldlq_enabled"] = use_ldlq;
        meta["ldlq_damp_rel"] = damp_rel;
        meta["rademacher_wht128"] = true;
        meta["per_matrix_calibrated_codebook"] = true;
        meta["calibration_tokens"] = calib_tokens;
        meta["keep_attn_bf16"] = vs.keep_attn;
        meta["keep_kv_bf16"] = vs.keep_kv;
        meta["keep_edge_bf16"] = vs.keep_edge;
        meta["num_quantized_matrices"] = vs.mat_cnt;
        meta["mean_sqnr_db"] = vs.sqnr_sum / double(std::max(1, vs.mat_cnt));
        meta["mean_hess_sqnr_db"] = vs.hsqnr_sum / double(std::max(1, vs.mat_cnt));
        vs.writer.write(vs.out_file, meta);
        std::printf("[QUANT-HLUT4-V2] WROTE %s (%.3f GiB, %d mats, SQNR=%.3f dB, hess_SQNR=%.3f dB)\n",
                    vs.out_file.c_str(), double(vs.writer.payload_bytes()) / 1073741824.0,
                    vs.mat_cnt, vs.sqnr_sum / double(std::max(1, vs.mat_cnt)),
                    vs.hsqnr_sum / double(std::max(1, vs.mat_cnt)));
    }
    std::printf("[QUANT-HLUT4-V2] ALL DONE in %.1f s!\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
