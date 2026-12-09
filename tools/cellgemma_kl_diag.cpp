// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 WHT128-HLUT4 v2 Kernel Parity & Full-Vocab FP64 D_KL (1,024+ Biological Output Positions) Diagnostic.
#include "../mi50/cg_kernels.hpp"
#include "../mi50/cg_mi50_runtime.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_hlut4.hpp"
#include "../src/cg_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace cellgemma;

int main(int argc, char** argv) {
    const std::string upstream = "./upstream";
    std::string hlut4_path = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    if (argc > 1) hlut4_path = argv[1];

    SafeTensorsShards sh;
    sh.open_dir(upstream);

    // 1. Exact CGH4V002 GPU fdot2 + unpack vs CPU reference check
    const auto& tv = sh.at("model.layers.0.mlp.gate_proj.weight");
    const int N = int(tv.shape[0]), K = int(tv.shape[1]); // 10240 x 2560
    auto qm = quantize_bf16_to_hlut4_v2(tv.as_bf16(), N, K, 128, nullptr);

    std::vector<uint16_t> x_bf16(static_cast<size_t>(K));
    std::vector<float> x_f32(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        x_f32[size_t(k)] = std::sin(float(k) * 0.13f) * 3.5f;
        x_bf16[size_t(k)] = f32_to_bf16_rne(x_f32[size_t(k)]);
        x_f32[size_t(k)] = bf16_to_f32(x_bf16[size_t(k)]);
    }

    std::vector<float> x_rot = x_f32;
    for (int cb = 0; cb < K / 128; ++cb) wht128_signed_inplace(x_rot.data() + cb * 128, cb);
    std::vector<float> y_cpu_h4(static_cast<size_t>(N), 0.0f), y_cpu_bf16(static_cast<size_t>(N), 0.0f);
    for (int r = 0; r < N; ++r) {
        double a_h4 = 0.0, a_bf = 0.0;
        const uint16_t* wr = tv.as_bf16() + size_t(r) * size_t(K);
        for (int k = 0; k < K; ++k) a_bf += double(x_f32[size_t(k)]) * double(bf16_to_f32(wr[k]));
        const uint8_t* nr = qm.nibbles.data() + size_t(r) * size_t(K / 2);
        const uint16_t* sr = qm.scales_f16.data() + size_t(r) * size_t(K / qm.group_size);
        for (int k = 0; k < K; k += 2) {
            const uint8_t b = nr[k >> 1];
            const float sc = fp16_to_f32(sr[k / qm.group_size]);
            a_h4 += (double(qm.codebook[b & 0x0Fu]) * double(x_rot[size_t(k)]) +
                     double(qm.codebook[b >> 4])    * double(x_rot[size_t(k + 1)])) * double(sc);
        }
        y_cpu_h4[size_t(r)] = float(a_h4);
        y_cpu_bf16[size_t(r)] = float(a_bf);
    }

    auto chk = [](hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); };
    chk(hipSetDevice(0));
    hipStream_t st = nullptr; chk(hipStreamCreate(&st));
    uint16_t *dx = nullptr, *dx_f16 = nullptr, *dx_bf = nullptr, *dw_u = nullptr, *dy = nullptr, *dw_sc = nullptr;
    float *dx_sc = nullptr, *dw_cb = nullptr;
    uint8_t *dw_nib = nullptr;
    chk(hipMalloc(&dx, size_t(K) * 2u));
    chk(hipMalloc(&dx_f16, size_t(K) * 2u));
    chk(hipMalloc(&dx_bf, size_t(K) * 2u));
    chk(hipMalloc(&dx_sc, size_t(K / 128) * sizeof(float)));
    chk(hipMalloc(&dw_nib, qm.nibbles.size()));
    chk(hipMalloc(&dw_sc, qm.scales_f16.size() * 2u));
    chk(hipMalloc(&dw_cb, 16u * sizeof(float)));
    chk(hipMalloc(&dw_u, size_t(N) * size_t(K) * 2u));
    chk(hipMalloc(&dy, size_t(N) * 2u));
    chk(hipMemcpy(dx, x_bf16.data(), size_t(K) * 2u, hipMemcpyHostToDevice));
    chk(hipMemcpy(dw_nib, qm.nibbles.data(), qm.nibbles.size(), hipMemcpyHostToDevice));
    chk(hipMemcpy(dw_sc, qm.scales_f16.data(), qm.scales_f16.size() * 2u, hipMemcpyHostToDevice));
    chk(hipMemcpy(dw_cb, qm.codebook.data(), 16u * sizeof(float), hipMemcpyHostToDevice));

    mi50::launch_wht128_bf16_to_f16_scaled(dx, dx_f16, dx_sc, 1, K, st);
    mi50::launch_hlut4_gemv_fdot2(dx_f16, dx_sc, dw_nib, dw_sc, dw_cb, dy, 1, N, K, qm.group_size, 1.0f, 0, st);
    std::vector<uint16_t> y_gpu_u16(static_cast<size_t>(N));
    chk(hipMemcpyAsync(y_gpu_u16.data(), dy, size_t(N) * 2u, hipMemcpyDeviceToHost, st));
    chk(hipStreamSynchronize(st));
    std::vector<float> y_gpu(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) y_gpu[size_t(r)] = bf16_to_f32(y_gpu_u16[size_t(r)]);

    mi50::launch_wht128_bf16_to_bf16(dx, dx_bf, 1, K, st);
    mi50::launch_hlut4_unpack_bf16(dw_nib, dw_sc, dw_cb, dw_u, N, K, qm.group_size, st);
    mi50::launch_bf16_gemv_m(dx_bf, dw_u, dy, 1, N, K, 1.0f, 0, st);
    chk(hipMemcpyAsync(y_gpu_u16.data(), dy, size_t(N) * 2u, hipMemcpyDeviceToHost, st));
    chk(hipStreamSynchronize(st));
    std::vector<float> y_gpu_unp(static_cast<size_t>(N));
    for (int r = 0; r < N; ++r) y_gpu_unp[size_t(r)] = bf16_to_f32(y_gpu_u16[size_t(r)]);

    std::printf("[DIAG-KERNEL-V2] L0.gate_proj SQNR=%.2f dB\n", qm.mean_sqnr_db);
    std::printf("  cos(cpu_bf16, cpu_h4)    = %.8f\n", compute_cosine_f64(y_cpu_bf16.data(), y_cpu_h4.data(), N));
    std::printf("  cos(cpu_h4, gpu_fdot2)   = %.8f\n", compute_cosine_f64(y_cpu_h4.data(), y_gpu.data(), N));
    std::printf("  cos(cpu_h4, gpu_unpack)  = %.8f\n", compute_cosine_f64(y_cpu_h4.data(), y_gpu_unp.data(), N));

    // 2. Evaluate full-vocab FP64 D_KL across 1,024 held-out biological output tokens (4 perturbations x 256 toks)
    CellGemmaTokenizer tok; tok.load(upstream + "/tokenizer.json");
    const JsonValue controls = JsonParser::parse_file(upstream + "/controls_sample.json");
    const JsonValue kg = JsonParser::parse_file(upstream + "/kg_sentences.json");
    ExpressionDecoder dec_tahoe, dec_k562;
    dec_tahoe.load(upstream, "tahoe");
    dec_k562.load(upstream, "k562");

    mi50::Mi50RuntimeConfig bcfg; bcfg.upstream_dir = upstream; bcfg.mode = mi50::RuntimeMode::Bf16; bcfg.device_id = 0;
    mi50::Mi50Runtime rt_bf16(bcfg);
    mi50::Mi50RuntimeConfig hcfg; hcfg.upstream_dir = upstream; hcfg.hlut4_path = hlut4_path; hcfg.mode = mi50::RuntimeMode::Hlut4; hcfg.device_id = 2;
    mi50::Mi50Runtime rt_h4(hcfg);

    struct EvalCase { std::string name; std::string ds; int cidx; std::string pert; };
    std::vector<EvalCase> cases = {
        {"Panobinostat(tahoe)", "tahoe", 10, format_small_molecule_perturbation("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", "0.5")},
        {"Trametinib(tahoe)",   "tahoe", 12, format_small_molecule_perturbation("Trametinib", "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1", "0.5")},
        {"Methotrexate(tahoe)", "tahoe", 11, format_small_molecule_perturbation("Methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1", "1.0")},
        {"MYC_KO(k562)",        "k562",  10, format_gene_knockdown_perturbation(kg.at("MYC").as_string())},
        {"TNF_KO(k562)",        "k562",  12, format_gene_knockdown_perturbation(kg.at("TNF").as_string())},
        {"ERAP1_KO(k562)",      "k562",  11, format_gene_knockdown_perturbation(kg.at("ERAP1").as_string())}
    };

    double tot_kl = 0.0;
    int tot_pos = 0, tot_top1 = 0, tot_pol_ok = 0, tot_pol = 0;
    std::vector<float> lb(ModelConfig::kVocabSize), lh(ModelConfig::kVocabSize);

    for (const auto& c : cases) {
        const auto& dec = (c.ds == "tahoe") ? dec_tahoe : dec_k562;
        const auto cell = load_control_cell(controls, c.ds, c.cidx, dec);
        const std::string wire = wrap_gemma4_turn(build_stage1_prompt_body(c.pert, cell.genes, cell.ctrl_expr, cell.baseline));
        const auto pids = tok.encode(wire);

        SamplingParams sp; sp.temperature = 0.0f; sp.max_new_tokens = 256;
        auto gb = rt_bf16.generate(pids, sp);
        auto gh = rt_h4.generate(pids, sp);
        const auto rec_b = dec.reconstruct(tok.decode(gb.generated_ids, true), cell);
        const auto rec_h = dec.reconstruct(tok.decode(gh.generated_ids, true), cell);
        const double r_lfc = compute_pearson_r(rec_b.predicted_lfc, rec_h.predicted_lfc);
        const double d_ks  = compute_ks_statistic(rec_b.predicted_lfc, rec_h.predicted_lfc);

        rt_bf16.prefill(pids, lb);
        rt_h4.prefill(pids, lh);
        double case_kl = 0.0;
        int case_t1 = 0;
        const int n_eval = int(gb.generated_ids.size());
        for (int s = 0; s < n_eval; ++s) {
            case_kl += compute_kl_divergence_fp64(lb.data(), lh.data(), ModelConfig::kVocabSize);
            int br = 0, bq = 0;
            for (int v = 1; v < ModelConfig::kVocabSize; ++v) {
                if (lb[size_t(v)] > lb[size_t(br)]) br = v;
                if (lh[size_t(v)] > lh[size_t(bq)]) bq = v;
            }
            if (br == bq) ++case_t1;
            const std::string sr = tok.decode_token(br, false), sq = tok.decode_token(bq, false);
            if (sr.find('+') != std::string::npos || sr.find('-') != std::string::npos) {
                ++tot_pol;
                if ((sr.find('+') != std::string::npos) == (sq.find('+') != std::string::npos) &&
                    (sr.find('-') != std::string::npos) == (sq.find('-') != std::string::npos)) ++tot_pol_ok;
            }
            if (s + 1 < n_eval) {
                rt_bf16.decode_step(gb.generated_ids[size_t(s)], lb);
                rt_h4.decode_step(gb.generated_ids[size_t(s)], lh);
            }
        }
        tot_kl += case_kl; tot_pos += n_eval; tot_top1 += case_t1;
        std::printf("  [%-20s] pos=%3d D_KL=%.6f nats top1=%3d/%3d | BF16=%.1f HLUT4=%.1f tok/s | Stage2 r=%.5f D_KS=%.5f\n",
                    c.name.c_str(), n_eval, case_kl / double(n_eval), case_t1, n_eval,
                    gb.decode_tok_s, gh.decode_tok_s, r_lfc, d_ks);
    }
    std::printf("\n[TOTAL HELD-OUT BIOLOGICAL %d POSITIONS] mean_D_KL=%.6f nats top1=%d/%d (%.2f%%) polarity=%d/%d (%.2f%%)\n",
                tot_pos, tot_kl / double(tot_pos), tot_top1, tot_pos, 100.0 * tot_top1 / double(tot_pos),
                tot_pol_ok, tot_pol, tot_pol ? (100.0 * tot_pol_ok / double(tot_pol)) : 100.0);
    return 0;
}
