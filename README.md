# CellGemma-E4B Bare-Metal C++17 Engine (`gfx906` MI50 + `2x Blackhole P150A` L1 SRAM)

**Co-Authors:** `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini`  
**License:** `Apache-2.0` (see [LICENSE](./LICENSE), [NOTICE](./NOTICE), and [CITATION.cff](./CITATION.cff))  
**Calibrated Checkpoint:** [`kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4) (quantized from [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b))  
**Cloud TPU Trillium / Free-Colab Companion Runtime:** [`bespokeontology/cellgemma-e4b-tpu`](https://github.com/bespokeontology/cellgemma-e4b-tpu)

![CellGemma-E4B Telemetry](./artifacts/cellgemma_e4b_telemetry.png)

---

## Overview

This repository is a **100% pure-C++17 / `gfx906` HIP / C++20 Tenstorrent `TT-Metalium`** bare-metal inference, quantization, and Kolmogorov distributional evaluation engine for [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Gemma 4 E4B` `42`-layer backbone + all `13` bundled Stage-2 `ExpressionDecoder` MLP heads), with **`0` Python files** anywhere in the repository.

### Four Native Execution Modes
1. **`--mode mi50-bf16`:** Exact `BF16` golden master on a single `AMD Instinct MI50` (`gfx906`, `9.997 GiB` VRAM, `29` zero-scratch HIP kernels, `0` register spills, `0` hardware trig, `0` `slc`, `36` `v_dot2_f32_f16` instructions).
2. **`--mode mi50-hlut4`:** Activation-calibrated **`CGH4V002` Rademacher-signed `WHT128-HLUT4` (`G=64` RAREBAL-LDLQ)** on `AMD Instinct MI50` (`6.506 GiB` VRAM, **`35.81 tok/s`** decode — **+16.8%** over `BF16` `30.66 tok/s`, full-vocab `FP64` $D_{\mathrm{KL}} = 0.013076\text{ nats} \le 0.015\text{ nats}$ across `1,536` held-out biological positions, `16`-seed MC `T=0.7` Stage-2 `LFC Pearson r = 0.99662` / `EXPR r = 0.99996`).
3. **`--mode p150`:** Standalone `1x2` `TP2` `FABRIC_1D` execution on `2x Tenstorrent Blackhole P150A` (`0 B` AMD VRAM, `919,663 / 1,459,200 B/core` Tensix L1 SRAM pinning all `20` sliding `512`-token KV rings + `211` RMSNorms + `42L` PLE tables, `MeshTrace` capture/replay, step-0 cosine **`0.99999904`** vs MI50 `BF16`, `7.67 tok/s` decode).
4. **`--mode hybrid`:** Disaggregated MI50 prefill (`823.0 tok/s`) -> `84.5 MiB` `24`-layer KV DMA (`72.6 ms` export + `23.6 ms` import) -> `2x Blackhole P150A` L1 SRAM decode (`7.20 tok/s`, Stage-2 `Pearson r = 0.99978` vs MI50 `BF16`, `D_KS = 0.000101`, `AER = 0`).

---

## Architecture Highlights (`google/cellgemma-e4b` / `Gemma 4 E4B`)

- **Dual Attention Geometry:** `35` sliding-window layers (`window = 512`, `D = 256`, $\theta = 10{,}000$) interleaved with `7` global layers (`l % 6 == 5`, `D = 512`, `0.25` proportional RoPE at $\theta = 1{,}000{,}000$, parameter-free `v_norm`), `8` Q / `2` KV heads (`4:1` GQA), dedicated zero-scratch Flash-GQA prefill & split-K decode kernels.
- **18-Layer Back-Loaded KV Sharing:** Only `24` layers (`20` sliding `512`-slot rings + `4` global append-only KV caches) materialize KV; layers `24..41` share KV directly from `L22` (sliding) and `L23` (global), enabling `~25 us` device-to-device sliding-ring snapshots for fast `32`-seed Monte Carlo ensembles.
- **Per-Layer Embeddings (`PLE`) & Extended `+20K` Gene Vocabulary:** `282,240`-token single-token human protein-coding gene vocabulary (`19,720/19,720` `tahoe` genes and `18,238/18,238` `k562` genes encode as single tokens), `O(1)` host-pinned `PLE` gather (`0` matmul FLOPs), and `FP32` `final_logit_softcapping = 30.0`.
- **GPU `FP64` Cholesky RAREBAL-LDLQ `WHT128-HLUT4` (`CGH4V002`):** Exact orthonormal Rademacher-signed Walsh-Hadamard transform $Q = \frac{1}{\sqrt{128}} H_{128} D_s$, target-weighted GPU `FP64` blocked Cholesky (`rocblas_dtrsm` + `rocblas_dsyrk`), QuIP# Theorem 2.1 raw-residual LDLQ feedback, and per-matrix weighted Lloyd-Max `16`-entry codebooks across `102` interior MLP matrices (`L4..L37`), keeping boundary layers `L0..L3, L38..L41` (including `L41` with `layer_scalar = 10.4375`) and attention/PLE/lm_head lossless `BF16`.
- **Stage-2 `ExpressionDecoder` & Exact `FP64` Kolmogorov Engine:** Pure-C++17 loader and evaluator for all `13` bundled `decoders/*/` (`BatchNorm1d(13)` + `ReLU` MLP + exponential lower-bound clamp `base_val + delta >= 0`, `max_abs_diff = 1.035e-6` vs `FP64`), plus exact `FP64` empirical CDF $D_{\mathrm{KS}}$, `1`-Wasserstein $W_1$, Rockafellar-Uryasev `96th`-percentile $\mathrm{CVaR}_{0.96}$, symmetric $D_{\mathrm{KL}}$, and excess kurtosis.

---

## Gate-0 Verification Summary (`3/3` Consecutive Clean-Silicon Passes)

Verified on `AMD EPYC 7542` + `AMD Instinct MI50` (`gfx906`) + `2x Tenstorrent Blackhole P150A` (`FABRIC_1D`) with full receipt in [`artifacts/gate_cellgemma_e4b_v1_receipt.json`](./artifacts/gate_cellgemma_e4b_v1_receipt.json):

| Gate-0 Suite | Measured Result | Verdict |
| :--- | :--- | :---: |
| **01. `gfx906` ISA & Clean Hardware** | `29` kernels, `0` scratch, `0` spills, `0` trig, `0` slc, `36` `v_dot2_f32_f16`, `0` `.py`, `AER=0`, `EDAC=0`, `02:00.0 8.0 GT/s x16` | **PASS** |
| **02. Tokenizer & Stage-1 Prompt** | `19,720/19,720` tahoe + `18,238/18,238` k562 single-token genes, exact roundtrip | **PASS** |
| **03. MI50 `BF16` vs CPU `FP32` Ref** | `min_single_layer_cos = 0.999979`, `min_chained_cos = 0.999977`, `final_logits_cos = 0.999956`, exact `top1` | **PASS** |
| **04. `WHT128-HLUT4` Full-Vocab $D_{\mathrm{KL}}$** | `1,536` held-out bio positions: `mean_D_KL = 0.013076 nats <= 0.015`, `top1 = 90.04%`, `polarity = 99.38%`, `6.506 GiB` VRAM | **PASS** |
| **05. `2x Blackhole P150A` L1 Parity** | `step0_cos = 0.99999904`, `L1 = 919,663 / 1,459,200 B/core`, `GDDR6 = 4.447 GiB/card`, `AMD_VRAM = 0`, `trace = 1`, `7.67 tok/s` | **PASS** |
| **06. All `13` Stage-2 Decoders** | `13/13` verified, `max_abs_diff = 1.035e-6`, `min_predicted_expr >= 0` | **PASS** |
| **07. Stage-2 Kolmogorov Parity** | Greedy `8192` `Trametinib` `expr r = 0.99727` (`D_KS = 0.00147`) + `Panobinostat` core-256 `LFC r = 0.99990` + `16`-seed MC `T=0.7` `LFC r = 0.99662` / `EXPR r = 0.99996` (`D_KS = 0.00076`, `CVaR_0.96 = 0.04626 vs 0.04613`) | **PASS** |
| **08. Hybrid MI50 -> `2x P150A` DMA** | `823.0 tok/s` prefill -> `84.5 MiB` KV DMA (`96.2 ms` total) -> `7.20 tok/s` decode, `r = 0.99978`, `D_KS = 0.000101`, `AER = 0` | **PASS** |
| **09. End-of-Run Silicon Health** | `AER_TOTAL = 0`, `EDAC_UE = 0`, `replay_delta_sum = 0`, `CGH4V002` archive intact (`102` mats, `1.323 GiB`) | **PASS** |
| **10. Independent Numerical Audit (`bin/cellgemma_ernie_audit`)** | **`60 / 60` checks PASS** (`-O3 -Wall -Wextra -Werror` & ASan/UBSan): `||Q^T Q - I||_F = 1.41e-15`, Cholesky `2.59e-16`, LDLQ Hessian loss `-74.74%` (`+5.98 dB` SQNR), `D_KS`/`W_1` `0.00e+00`, `CVaR_0.96` `8.88e-15`, `13/13` decoders | **PASS** |

---

## Kolmogorov Distributional Study (`20` Perturbations x `32`-Seed MC `T=0.7` + `13` Decoders)

Co-authored with `Baidu ERNIE 5.5 Flash Preview` in [`artifacts/kolmogorov_distributional_study.md`](./artifacts/kolmogorov_distributional_study.md) (`371/371` programmatic figure checks verified against [`artifacts/batch_eval_results.json`](./artifacts/batch_eval_results.json) and [`artifacts/batch_eval_tables.md`](./artifacts/batch_eval_tables.md)):
- **Heavy-Tailed Two-Regime Leptokurtosis:** Across all `20` perturbations (`8` `tahoe` small molecules + `12` `k562` CRISPR knockdowns), `32`-seed MC residual excess kurtosis spans `30.53–263.94` (`tahoe` tail-peaked `CVaR_0.96 / Var_0.96 ≈ 2.45–2.61`; `k562` tail-heavy `≈ 1.66–1.72`), demonstrating why Gaussian $L_2$/Pearson-only summaries understate rare biological tail shifts.
- **Sparsity Ceiling on Global $D_{\mathrm{KS}}$:** Because `~98.7%` of entries in single-cell perturbation residuals are exact zeros, global $D_{\mathrm{KS}}$ is bounded above by the non-zero fraction $\pi_{\max}$ (`<= 1.404%`), making top-`4%` tail $D_{\mathrm{KS}}$, $W_1$, $\mathrm{CVaR}_{0.96}$, and top-`4%` Jaccard essential discriminators.
- **Cross-Decoder Domain-Transfer Dominance:** Reconstructing the identical Stage-1 perturbation string across all `13` bundled `decoders/*/` yields symmetric $D_{\mathrm{KL}}$ up to `2.85074 nats` (`l1000`, `190x` larger than the `0.015`-nat quantization budget, `D_KS = 0.41065`, `r = 0.2100`), confirming that assay-matched decoder selection dominates quantization noise.

---

## Build & Usage

### Prerequisites
- Linux x86_64 (`AMD EPYC 7542` or AVX2 host), `g++` (C++17), `ROCm` (`hipcc`, `rocBLAS`, `--offload-arch=gfx906`), `zlib`.
- Optional for `--mode p150` / `--mode hybrid`: Tenstorrent `TT-Metalium` (`Blackhole P150A` `1x2` `FABRIC_1D` toolchain).

### Build & ISA Audit
```bash
make -j8 all
make audit-gfx906
```

### Standalone Inference Directly from the Calibrated Checkpoint
```bash
# Single perturbation on MI50 WHT128-HLUT4 (6.51 GiB VRAM, ~35 tok/s)
./bin/cellgemma_engine \
  --mode mi50-hlut4 --device 0 \
  --upstream ./checkpoint \
  --hlut4 ./checkpoint/cellgemma_e4b_wht128_hlut4.hlut4 \
  --dataset tahoe --drug Panobinostat \
  --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' --conc 0.5 \
  --temperature 0.7 --max-new-tokens 512

# HTTP/1.1 Perturbation Inference Server (:8056, GET /healthz & POST /v1/infer)
bash scripts/start_cellgemma_fe.sh

# Multi-Seed Kolmogorov Distributional Batch Study (T=0.0 + 32-seed MC T=0.7)
./bin/cellgemma_batch_eval \
  --mode mi50-hlut4 --device 0 --mc-seeds 32 --max-new-tokens 512 \
  --out-json ./artifacts/batch_eval_results.json \
  --out-md ./artifacts/batch_eval_tables.md
```

---

## Repository Layout

- `src/` — Pure-C++17 `Gemma 4 E4B` config, Safetensors reader, BPE/extended-gene tokenizer, `CGH4V002` `WHT128-HLUT4` math, Stage-2 `ExpressionDecoder`, `FP64` Kolmogorov statistics, JSON parser, and `P150A` SHM client.
- `mi50/` — Zero-scratch `gfx906` HIP kernels (`cg_kernels.hip`) and multi-seed KV-cached MI50 runtime (`cg_mi50_runtime.cpp`).
- `p150/` — C++20 `2x Blackhole P150A` `1x2` `TP2` `FABRIC_1D` L1 SRAM worker (`p150_cellgemma_worker.cpp`).
- `tools/` — `cellgemma_engine`, `cellgemma_fe`, `cellgemma_quant_hlut4`, `cellgemma_hlut4_prune`, `cellgemma_pack_spine`, `cellgemma_gate0`, `cellgemma_batch_eval`, `cellgemma_ernie_peer`, `cellgemma_ernie_audit`, `cellgemma_chart_gen`, `cellgemma_sanitize_verifier`, `cellgemma_inspect`, `cellgemma_kl_diag`.
- `artifacts/` — Verified Gate-0 receipt, `32`-seed Kolmogorov batch tables & JSON, co-authored [`kolmogorov_distributional_study.md`](./artifacts/kolmogorov_distributional_study.md), Cloud TPU receipts, and stripped `IHDR/IDAT/IEND` telemetry PNG.

---

## Citation

If you use this software or the calibrated `WHT128-HLUT4` checkpoint, please cite [`CITATION.cff`](./CITATION.cff) and upstream [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Apache-2.0`, Google DeepMind & University of Pennsylvania).
