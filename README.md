# CellGemma-E4B Bare-Metal C++17/C++20 Engine (`2x Blackhole P150A` `100%` `BF16` + `AMD MI50` `gfx906`)

**Release:** `v1.1.0-bf16-triad` | **License:** `Apache-2.0` ([LICENSE](./LICENSE), [NOTICE](./NOTICE), [CITATION.cff](./CITATION.cff))  
**Co-Authors:** `bespoke ontology`, `Baidu ERNIE 5.5 Flash Preview`, and `Google Gemini`  
**Hugging Face Hub:** [`kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4)  
**Cloud TPU Companion:** [`bespokeontology/cellgemma-e4b-tpu`](https://github.com/bespokeontology/cellgemma-e4b-tpu)

![CellGemma-E4B Telemetry](./artifacts/cellgemma_e4b_telemetry.png)

---

## Why Sparse Heavy-Tail Perturbation Work Requires Full BF16 Precision

This release (`v1.1.0-bf16-triad`) provides **both** `100%` lossless `BF16` multi-silicon execution **and** the unsplit `1.323 GiB` calibrated `WHT128-HLUT4` (`CGH4V002`) archive (for `16 GB` Free-Colab `TPU v5e-1` exploratory screening). However, our measure-theoretic 20-condition Kolmogorov audit demonstrates why **definitive quantitative single-cell perturbation work must run in `100%` lossless `BF16`**:

1. **Dirac-Atom Sparsity (`98.6%–99.0%` Exact Zeros):** Only `183–256` out of `18,238–19,720` genes (`1.003%–1.404%`) carry non-zero Stage-1 residuals in core rollouts, pinning global two-sample $D_{\mathrm{KS}} \le \pi_{\max} \le 0.01404$ and concentrating biological signal strictly inside the extreme `1%–4%` tail (`CVaR_0.96`, `J_4`).
2. **Extreme Leptokurtosis (`44.9–263.9` Excess Kurtosis vs. Gaussian `0`):** Active perturbation residuals reach `15.7x–29.8x` $\sigma$ (`3.5x–6.7x` above the Gaussian maximum ceiling), where tiny Stage-1 logit perturbations swap near-tied genes entering the Stage-2 `ExpressionDecoder` conditioning prefix.
3. **3-Rung Hardware Precision & Verification Ladder (`PDCA-14` / `PDCA-15`, Deming SPC Tail Audit):**
   - **Rung 1 — 4-bit `WHT128-HLUT4` (`0.01308 nats` mean $D_{\mathrm{KL}}$):** Per-perturbation spikes reach `0.01885 nats` (`MYC_ko`), `0.02261 nats` (`TNF_ko`), and `0.03142 nats` (`ERAP1_ko`, `2.09x` above budget); untruncated `8,192`-token natural-EOS `20/20` single-pass concordance drops to mean Pearson `r = 0.6568` (min `r = 0.1725`, top-4% active-tail Jaccard `J_4 = 0.5133`, mean `|ΔCVaR_0.96| = 0.1205`), while `32`-seed MC ensembles keep pathway rankings decision-invariant.
   - **Rung 2 — 7-bit `SrcB` Tensix `HiFi2` & `PDCA-15` SPC Catch (`-1` dropped `SrcB` LSB + masked `cb_m_cur` wraparound):** Under `HiFi2` (`7-bit SrcB`, `-1` mantissa LSB), `suite05` 256-tok single-pass `r` drops to `0.9719` (`cos = 0.9999965`), while Deming SPC on `8,192`-token `tahoe_panobinostat` (`MC32_CVaR96 = 0.1348 ± 0.0030` vs. `0.1669` MI50 / `0.1665` TPU, `10.7σ`) and `tahoe_trametinib` (`0.0490` vs. `0.0678`, `9.9σ`) drove `PDCA-14 -> PDCA-15`: isolating `--hifi4` (`0.1364`) falsified a single-cause `HiFi2`-only explanation and exposed a silent `tt-metal` circular-buffer wraparound in `cg_p150_fused_attn_compute.cpp` (`cb_m_cur` mixing `reserve(1)` + `reserve(2)` inside a 4-tile CB, smashing `cb_m_prev` on 50% of global-attention tiles past `4,096` tokens). Fixing `cb_m_cur -> cb_tmp` collapsed logit MAD `21x` (`9.64 -> 0.46`, `cos = 0.9999998`).
   - **Rung 3 — Full `8×8`-bit IEEE `BF16` / Tensix `HiFi4` (`--hifi4` + `PDCA-15` fix, `cos = 0.9999998` 7-nines):** Locks tight cross-architecture triad convergence across `AMD Instinct MI50 HBM2`, `Cloud TPU Trillium v6e`, and `2x Blackhole P150A`, eliminating both quantization jitter and long-context kernel drift for reproducible perturbation biology.

**Publication Monograph (Zero-PII 10/10 Verified):**
- **Compiled 4-Page PDF Monograph:** [`docs/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf`](./docs/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf)
- **Full Markdown Monograph:** [`docs/kolmogorov_distributional_study.md`](./docs/kolmogorov_distributional_study.md)

### Pure-Vector Report Plates (`:8054 baidu/Unlimited-SVG` Verified, `0` Raster `<image>`, `min SSIM = 1.0000`)

| Plate 1: Dirac Sparsity & Leptokurtosis | Plate 2: 8,192-Tok BF16 vs. HLUT4 Horizon |
| :---: | :---: |
| ![Plate 1](./docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.svg) | ![Plate 2](./docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.svg) |

| Plate 3: 3-Silicon BF16 Triad Topology | Plate 4: 13-Decoder Domain-Shift Matrix |
| :---: | :---: |
| ![Plate 3](./docs/figures/fig_svg_03_bf16_triad_silicon_topology.svg) | ![Plate 4](./docs/figures/fig_svg_04_13decoder_domain_shift_matrix.svg) |

## `v1.1.0-bf16-triad` Multi-Silicon Performance & Parity Summary

| Silicon Backend | Mode / Precision | Memory Footprint | Prefill (`tok/s`) | Decode / Batch (`tok/s`) | Verified Parity Receipt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`2x Blackhole P150A` (`FABRIC_1D` Primary)** | **`100%` Lossless `BF16`** (`MeshTrace`, `0` host barriers) | `4.575 GiB/card` GDDR6 + `14.22 MiB/card` L1 (`135560 B/core`, `0 B` AMD VRAM) | **`2587.8`** | **`62.96`** (`M=1`) | `step0_cos = 0.9999965`, Greedy vs MI50 `r = 0.6681`, MC32 `r = 0.9834` |
| **`3x AMD Instinct MI50` (`gfx906` Ref)** | **`100%` Lossless `BF16`** (`29` zero-scratch HIP kernels) | `9.997 GiB` HBM2/GPU (`0` spills) | `658.9` | `27.11` (`M=1`) | `min_layer_cos = 0.999979` vs FP32, Greedy vs TPU `r = 0.6598`, MC32 `r = 0.9817` |
| **Cloud TPU Trillium `v6e-1` (All-HBM)** | **`100%` Lossless `BF16`** (JAX/Pallas, zero-cache `/dev/shm`) | `14.44 GiB` weights / `26.35 GiB` peak (`31.25 GiB` HBM) | **`23761.4`** (`M=512`) / **`48647`** (long) | **`103.8`** (`M=1`) / **`927.4`** (`MC32`) | Greedy vs P150A `r = 0.6442`, MC32 `r = 0.9814`, `13/13` decoders |
| **`MI50 -> 2x Blackhole P150A` Hybrid** | Disaggregated `24`-layer KV DMA (`84.5 MiB`) | `9.997 GiB` + `4.57 GiB/card` | `635.9` | `62.38` (`M=1`) | Stage-2 `EXPR r = 0.99980`, `AER = 0`, `EDAC UE = 0` |
| **`AMD Instinct MI50` (`WHT128-HLUT4`)** | 4-bit Exploratory (`L4..L37`, `G=64`, `v_dot2_f32_f16`) | `6.509 GiB` HBM2 (`1.323 GiB` archive) | `610.8` | `32.27` (`M=1`) | `D_KL = 0.01308 nats` (`ERAP1 = 0.03142`), 8,192 EOS `r = 0.6568` |
| **Free-Colab `TPU v5e-1` (`WHT128-HLUT4`)** | Native Pallas Mosaic `VMEM + SMEM` (`16 GB` HBM) | `5.348 GiB` All-HBM (`< 8.5 GB` gate) | `3,432.8` (`M=512`) | `14.24` (`M=1`) / `569.9` (`M=32`) | `cos = 0.99999330`, `13/13` decoders, `hf_cache_dir_created = false` |

## Pure-C++17/C++20 Engineering Highlights (`0` Python Files in Repository)

- **`2x Blackhole P150A` Primary `100%` `BF16` Engine (`p150/`):** Single-trace end-to-end 42-layer `MeshTrace` (`0` mid-token host barriers, `1` replay/token), dedicated post-loop `cb_peer_m_out (c_13)` multi-core circular-buffer barrier (`step0_cos = 0.9999965`, 7-nines under `--hifi4`), `2587.8 tok/s` prefill and `62.96 tok/s` decode (`8.5x` decode / `36.2x` prefill speedup over `v1.0.0`), `135560 / 1,459,200 B/core` Tensix L1 SRAM, `0 B` AMD VRAM, plus co-resident shared-`MeshDevice` hosting alongside ERNIE 5.5.
- **`AMD Instinct MI50` (`gfx906` HIP, `mi50/`):** `29` zero-scratch HIP kernels (`0` spills, `0` hw trig, `0` `slc`, `36` `v_dot2_f32_f16`), verified `3/3` consecutive Gate-0 `9/9 PASS` (`AER = 0`, `EDAC UE = 0`, host `AMD EPYC 7542`).
- **Standalone Verification & Monograph Toolchain (`tools/`):** `make audit-numerics` (`60/60 PASS`), `make audit-gfx906`, `make audit-bf16-triad`, `bin/cellgemma_svg_plates` (`dlopen` `librsvg`/`libcairo` + live `:8054` `baidu/Unlimited-SVG`), `bin/cellgemma_pdf_monograph` (exact 4-page metadata-scrubbed PDF), `bin/cellgemma_trace_export`, and 10-layer Zero-PII `bin/cellgemma_sanitize_verifier`.

## Build & Run

```bash
make -j && make p150
make audit-gfx906 && make audit-numerics
./scripts/start_cellgemma_fe.sh   # defaults to --mode p150 (100% lossless BF16 on 2x Blackhole P150A)
```
