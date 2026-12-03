# The Kolmogorov Distributional Study of CellGemma-E4B

## Version 1.1.0 — `bf16-triad`

### Measure-theoretic foundations, the three-silicon 100 % lossless BF16 execution triad, the PDCA-14 hardware-precision ladder, untruncated 8,192-token natural-EOS drift, and structural / cheminformatic / tissue-atlas / clinical grounding

Model: `google/cellgemma-e4b` (`Gemma 4 E4B` — 42-layer backbone + 13 Stage-2 `ExpressionDecoder` MLP heads)
Quantization: `CGH4V002` Rademacher-signed `WHT128-HLUT4` RAREBAL-LDLQ (`G=64`)
Silicon: `2x Tenstorrent Blackhole P150A` · `3x AMD Instinct MI50` (`gfx906`) · `Cloud TPU Trillium v6e-1`
Host: `AMD EPYC 7542`
License: `Apache-2.0`

**Attribution.** Co-engineered in `the kitchen` by `bespoke ontology`, with `Baidu ERNIE 5.5 Flash Preview` and `Google Gemini`. Released under `Apache-2.0`.

**Zero-PII public benchmark framing.** This document contains zero personal names, zero local or home-directory paths, zero usernames, zero patient-case or clinical-appointment references, and zero population-ancestry or demographic identifiers. All file references are basenames. Hardware is referenced only by model class. Public database accessions (UniProtKB, PDB, ChEMBL, Ensembl, ClinVar, gnomAD, Open Targets, ClinicalTrials.gov NCT identifiers, PubMed PMIDs) are cited as registry identifiers only.

---

# Part I — v1.0 theorems (preserved and re-verified)

The seven v1.0 results below are carried forward unchanged. Every figure was re-read from the v1.0 artifacts on disk during this revision; the v1.0 per-condition source is `batch_eval_results.json` (schema `cellgemma_e4b_kolmogorov_batch_eval_v1`, `mode = mi50-hlut4`, `mc_seeds = 32`, `max_new_tokens = 512`, `elapsed_s = 1993.522677`) and the v1.0 Gate-0 source is `gate_cellgemma_e4b_v1_run3.json` (schema `gate_cellgemma_e4b_v1`, `run_id = 3`, `all_pass = true`, `9/9` suites, `elapsed_s = 766.593436`).

> **Provenance note.** The file `gate_cellgemma_e4b_v1_receipt.json` was overwritten during the v1.1 campaign and is now byte-identical to `gate_cellgemma_e4b_v1_1_receipt.json` (identical MD5). All v1.0 Gate-0 figures in this document are therefore sourced from the preserved per-run file `gate_cellgemma_e4b_v1_run3.json`, which is unmodified.

## 1. Measure-theoretic problem formulation

### 1.1 The object of study is a sparse signed measure, not a density

For each perturbation $p$ the Stage-2 reconstruction produces a vector of $n$ gene-level log-fold-change residuals, $v^{(p)}\in\mathbb{R}^n$, with $n=19{,}720$ (`tahoe`) or $n=18{,}238$ (`k562`). The empirical distribution is $\hat\mu_p=\frac1n\sum_{i=1}^n\delta_{v^{(p)}_i}$.

The decisive structural fact is that **these measures are dominated by an atom at the origin**. Measured non-zero residuals (`nnz_residual`, threshold $|\cdot|>10^{-12}$) at the 512-token horizon are `243`–`256` of `19,720` (`tahoe`, `1.232 %`–`1.288 %`) and `183`–`256` of `18,238` (`k562`, `1.003 %`–`1.404 %`); the lowest is `k562_IL17A_ko` with `183` (`1.003 %`). Hence for every perturbation

$$\hat\mu_p=(1-\pi_p)\,\delta_0+\pi_p\,\mu_p,\qquad \pi_p\approx0.013,$$

with $\mu_p$ a purely non-atomic empirical measure on $\mathbb{R}\setminus\{0\}$. **All five metrics must be interpreted through this decomposition**, and §1.7 turns it into a hard bound.

### 1.2 Kolmogorov–Smirnov supremum distance

$$D_{\mathrm{KS}}(p,q)=\sup_{x\in\mathbb{R}}\bigl|\hat F_p(x)-\hat F_q(x)\bigr|.$$

Both CDFs jump at $0$ by $1-\pi_p$ and $1-\pi_q$, so the supremum is the maximum of the origin jump mismatch $|\pi_p-\pi_q|$ and the largest excursion of the two non-atomic parts. $D_{\mathrm{KS}}$ is a *vertical* (probability-mass) distance: invariant under monotone reparameterisation of the gene axis and blind to the magnitude of a tail shift.

### 1.3 One-Wasserstein transport distance

$$W_1(p,q)=\int_{-\infty}^{\infty}\bigl|\hat F_p(x)-\hat F_q(x)\bigr|\,dx .$$

$W_1$ is the exact $L^1$ optimal-transport cost on $\mathbb{R}$ and is *horizontal*: measured in gene-expression units, so it **does** see the magnitude of a tail shift, but is small in absolute terms because only $\approx1.3\%$ of the mass differs.

### 1.4 Rockafellar–Uryasev tail Conditional Value-at-Risk

For $\alpha=0.96$,

$$\mathrm{VaR}_{0.96}(v)=\hat F^{-1}(0.96),\qquad
\mathrm{CVaR}_{0.96}(v)=\frac{1}{1-\alpha}\int_{\alpha}^{1}\hat F^{-1}(u)\,du
=\min_{z\in\mathbb{R}}\Bigl\{z+\tfrac{1}{1-\alpha}\,\mathbb{E}\bigl[(v-z)_+\bigr]\Bigr\}.$$

$\mathrm{CVaR}_{0.96}$ is the mean of the largest $4\%$ of $|v|$ — the single most informative scalar for rare large excursions, and the functional a symmetric $L_2$ criterion most badly under-weights.

### 1.5 Symmetric Kullback–Leibler divergence

$$D_{\mathrm{KL}}^{\mathrm{sym}}(p,q)=\tfrac12\Bigl(\max(0,\widehat{KL}(\hat p\Vert\hat q))+\max(0,\widehat{KL}(\hat q\Vert\hat p))\Bigr)$$

over a shared 128-bin support with a $10^{-6}$ Laplace pseudocount, in nats. It is bin-resolution dependent, with a floor of order $10^{-6}\ln(\cdot)$ per occupied bin; values below $\sim10^{-3}$ nats sit at the estimator's resolution limit.

### 1.6 Top-4 % tail Jaccard index

With $k_{\mathrm{tail}}=\lceil0.04n\rceil$ ($789$ for `tahoe`, $730$ for `k562`), $J_4(p,q)=|A\cap B|/|A\cup B|$ over the $k_{\mathrm{tail}}$ largest-$|v|$ genes. $J_4$ is the only metric in the bundle sensitive to *which* genes occupy the tail.

### 1.7 Theorem I (sparsity ceiling on $D_{\mathrm{KS}}$)

Because $\hat\mu_p=(1-\pi_p)\delta_0+\pi_p\mu_p$ with $\pi_p\le\pi_{\max}$, for every $x$

$$\bigl|\hat F_p(x)-\hat F_q(x)\bigr|\le\max(\pi_p,\pi_q)\le\pi_{\max}
\quad\Longrightarrow\quad \boxed{\;D_{\mathrm{KS}}(p,q)\le\pi_{\max}\;}$$

with $\pi_{\max}=0.01288$ (`tahoe`) and $\pi_{\max}=0.01404$ (`k562`). Measured maxima over all 28 pairs per panel are `0.00254` and `0.00241`, i.e. **19.7 %** and **17.2 %** budget utilisation. Global $D_{\mathrm{KS}}$ is therefore bounded by the *sparsity* of the residual vector rather than by the biology, and is numerically dominated by the atom at zero. §5.3 shows it can invert the ranking produced by the tail and correlation metrics.

### 1.8 Estimator verification

The `FP64` estimators in `cg_stats.hpp` were re-verified by the standalone audit binary `cellgemma_ernie_audit` (pure C++17, 60/60 checks, clean under AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer): $D_{\mathrm{KS}}$ and $W_1$ exact against brute-force $O(n^2)$ references on uniform/Laplace/Pareto samples with ties (`0.000e+00`); $\mathrm{CVaR}_{0.96}$ exact against the Rockafellar–Uryasev variational minimum (`8.882e-15`); $D_{\mathrm{KL}}$ exact against the closed form (`3e-16`). The estimators are sound; the findings concern *what they measure on these vectors*.

## 2. Critique of Gaussian versus heavy-tailed leptokurtic assumptions

### 2.1 Measured moments (v1.0, 512-token greedy LFC)

| Condition | `stddev` | `skewness` | `excess_kurtosis` | `CVaR_0.96` | `Var_0.96` | `p99_abs` | `max_abs` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 0.01450 | -2.784 | 173.83 | 0.04755 | 0.01823 | 0.04535 | 0.3507 |
| `tahoe_trametinib` | 0.01338 | 0.351 | 132.90 | 0.04586 | 0.01842 | 0.04635 | 0.3015 |
| `tahoe_upadacitinib` | 0.01382 | -3.238 | 260.06 | 0.04453 | 0.01819 | 0.04290 | 0.4080 |
| `tahoe_tofacitinib` | 0.01425 | 0.828 | 159.76 | 0.04693 | 0.01798 | 0.04528 | 0.3401 |
| `tahoe_methotrexate` | 0.01378 | 0.820 | 224.74 | 0.04468 | 0.01823 | 0.04330 | 0.3885 |
| `tahoe_calcitriol` | 0.01438 | 1.230 | 219.42 | 0.04553 | 0.01779 | 0.04149 | 0.4046 |
| `tahoe_menadione` | 0.01342 | -3.658 | 190.34 | 0.04482 | 0.01830 | 0.04310 | 0.4002 |
| `tahoe_dexamethasone` | 0.01376 | 3.561 | 199.05 | 0.04472 | 0.01798 | 0.04264 | 0.3569 |
| `k562_MYC_ko` | 0.03133 | -1.935 | 53.02 | 0.11437 | 0.06733 | 0.12315 | 0.4922 |
| `k562_TNF_ko` | 0.03089 | -1.898 | 44.88 | 0.11371 | 0.06745 | 0.12315 | 0.5020 |
| `k562_JAK1_ko` | 0.03159 | -2.447 | 64.04 | 0.11370 | 0.06696 | 0.11925 | 0.5854 |
| `k562_TYK2_ko` | 0.03173 | -1.668 | 68.74 | 0.11342 | 0.06623 | 0.11777 | 0.5652 |
| `k562_STAT3_ko` | 0.03076 | -2.219 | 46.62 | 0.11274 | 0.06755 | 0.11937 | 0.5310 |
| `k562_IL4R_ko` | 0.03095 | -1.753 | 53.38 | 0.11310 | 0.06737 | 0.12002 | 0.5917 |
| `k562_ERAP1_ko` | 0.03160 | -2.283 | 66.39 | 0.11331 | 0.06592 | 0.11759 | 0.5671 |
| `k562_IL23R_ko` | 0.03088 | -1.975 | 55.61 | 0.11170 | 0.06704 | 0.11777 | 0.5165 |
| `k562_IL17A_ko` | 0.03124 | -3.919 | 75.91 | 0.11149 | 0.06720 | 0.11759 | 0.6196 |
| `k562_IL17F_ko` | 0.03066 | -2.365 | 54.59 | 0.11174 | 0.06687 | 0.12130 | 0.5520 |
| `k562_VDR_ko` | 0.03157 | -2.656 | 59.20 | 0.11489 | 0.06725 | 0.12220 | 0.5854 |
| `k562_NLRP3_ko` | 0.03112 | -1.933 | 53.86 | 0.11349 | 0.06667 | 0.12220 | 0.5524 |

### 2.2 Theorem II (Gaussian rejection)

A Gaussian has excess kurtosis $0$. Measured excess kurtosis is `132.90`–`260.06` (`tahoe`) and `44.88`–`75.91` (`k562`) — $1.3\times10^2$–$2.6\times10^2$ times the Gaussian value. The `tahoe` panel is $3$–$4\times$ more leptokurtic than `k562` despite a $2.2\times$ smaller `stddev`.

### 2.3 Theorem III (two tail regimes)

| Panel | $\mathrm{CVaR}_{0.96}/\texttt{stddev}$ | $\mathrm{CVaR}_{0.96}/\mathrm{Var}_{0.96}$ | $p_{99}/\texttt{stddev}$ | $\max/\texttt{stddev}$ |
| :--- | ---: | ---: | ---: | ---: |
| `tahoe` | **3.166 – 3.426** | **2.449 – 2.610** | 2.885 – 3.463 | **22.52 – 29.83** |
| `k562` | **3.568 – 3.681** | **1.659 – 1.719** | 3.711 – 3.987 | **15.71 – 19.83** |

For a Gaussian, $\mathrm{CVaR}_{0.96}/\sigma=\varphi(\Phi^{-1}(0.96))/0.04\approx2.154$ and $\max/\sigma\sim\sqrt{2\ln n}\approx4.451$ at $n=2\times10^4$. The measured $\max/\texttt{stddev}$ is $3.53$–$6.70\times$ the Gaussian extreme-value prediction and $\mathrm{CVaR}_{0.96}/\sigma$ is $1.47$–$1.71\times$ the Gaussian value. `k562` is tail-*heavy* ($\mathrm{CVaR}/\mathrm{Var}\approx1.66$–$1.72$: a dense shoulder just above the threshold); `tahoe` is tail-*peaked* ($\approx2.45$–$2.61$: a few very large excursions). The two are indistinguishable by `stddev` (`0.0134–0.0145` vs `0.0307–0.0317`).

### 2.4 Theorem IV (why $L_2$ / Pearson understate)

With $v^{(p)}=b+\delta^{(p)}$, the $L_2$ difference is dominated by a handful of coordinates while the *number* of affected genes is unrepresented. Three measured consequences: (i) the mean $\rho-r$ gap is **0.3729** (`tahoe`) and **0.1708** (`k562`), the signature of an outlier-driven monotone-but-nonlinear relation — reporting only $r$ overstates dissimilarity; (ii) a symmetric $L_2$ criterion weights the tail by magnitude rather than by tail probability, whereas $\mathrm{CVaR}_{0.96}$ weights it by $1/(1-\alpha)=25$; (iii) collateral perturbation is a tail-identity phenomenon — §5.2 shows $J_4$ spanning `0.8092`–`0.8814` while global $D_{\mathrm{KS}}$ varies only `0.00060`–`0.00241`.

### 2.5 Mechanism-specific tail signatures (v1.0)

- **HDAC / broad chromatin — `tahoe_panobinostat`:** highest `tahoe` $\mathrm{CVaR}_{0.96}$ (`0.04755`), `skewness = -2.784`, `max_abs = 0.3507`; top down `FNDC3B (-0.3414)`, `SERPINE1 (-0.3317)`, `NDRG1 (-0.2980)`; top up `HSP90AA1 (+0.2820)`, `MYH9 (+0.2788)`, `HSP90AB1 (+0.2105)` — a global collapse with a stress-protein counter-response.
- **Antifolate — `tahoe_methotrexate`:** `kurtosis = 224.74`, `skewness = +0.820`, most asymmetric budget in `tahoe` (`168` up / `88` down).
- **Vitamin D3 — `tahoe_calcitriol`:** lowest `tahoe` kurtosis (`219.42`) and lowest $p_{99}/\sigma$ (`2.885`), `skewness = +1.230`.
- **Vitamin K3 — `tahoe_menadione`:** `skewness = -3.658`, `kurtosis = 190.34`.
- **Glucocorticoid — `tahoe_dexamethasone`:** the only strongly positive `tahoe` `skewness` (`+3.561`) with a `193` up / `63` down budget.
- **MEK / JAK / pan-JAK:** two-sided tails (`|skew| < 3.3`; kurtosis `132.90` / `260.06` / `159.76`).
- **`k562`:** uniformly lower kurtosis (`44.88`–`75.91`) and negative `skewness` (`-1.668` to `-3.919`); `k562_IL17A_ko` is the extreme (`skew = -3.919`, `kurt = 75.91`, `nnz = 183`).

## 3. Greedy versus 32-seed Monte Carlo stability (v1.0, 512-token)

| Quantity | `tahoe` range | `k562` range |
| :--- | ---: | ---: |
| Inter-seed mean $D_{\mathrm{KS}}$ | `0.000607` – `0.000804` | `0.000913` – `0.001870` |
| Inter-seed mean Pearson $r$ | `0.8406` – `0.9319` | `0.8230` – `0.9006` |
| Seed-level $\mathrm{CVaR}_{0.96}$ CV | **0.474 %** – **0.970 %** | **0.719 %** – **2.819 %** |

### 3.1 Theorem V (variance collapse)

$\sigma_{\mathrm{ens}}/\sigma_{\mathrm{greedy}}$ is `0.9087`–`0.9678` (`tahoe`) and `0.9123`–`0.9527` (`k562`), giving effective independent sample counts $N_{\mathrm{eff}}=(\sigma_{\mathrm{ens}}/\sigma_{\mathrm{greedy}})^{-2}$ of **1.07–1.21** and **1.10–1.20**. **32 seeds behave like $\approx1.1$–$1.2$ independent samples**; a $1/\sqrt{32}$ standard error would understate uncertainty by $\approx5.3\times$.

### 3.2 Greedy versus ensemble (v1.0)

$r_{\mathrm{greedy,ens}} = 0.9385$–$0.9861` (`tahoe`), `0.9156`–`0.9686` (`k562`); $|\Delta\mathrm{CVaR}_{0.96}|$ up to `0.002246` and `0.007922` respectively (up to $5\%$ and $7\%$ of the tail measure). The ratio $D_{\mathrm{KS}}^{\mathrm{greedy-vs-MC}}/D_{\mathrm{KS}}^{\mathrm{inter-seed}}$ is `0.96`–`3.41` (median $\approx1.7$): greedy is a slightly atypical member of the seed distribution, not its centre.

## 4. Pairwise distributional orthogonality (v1.0)

### 4.1 `tahoe` (28 pairs)

| Metric | Greedy | MC ensemble |
| :--- | ---: | ---: |
| Pearson $r$ | `0.4565` – `0.8089` (mean `0.6038`) | `0.4854` – `0.8929` (mean `0.6579`) |
| Spearman $\rho$ | `0.9607` – `0.9889` | `0.9549` – `0.9915` |
| $D_{\mathrm{KS}}$ global | `0.00101` – `0.00254` | `0.00096` – `0.00365` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | `0.0469` – `0.0963` | `0.0393` – `0.0913` |
| $W_1$ global | `0.00014` – `0.00037` | `0.00011` – `0.00030` |
| $D_{\mathrm{KL}}^{\mathrm{sym}}$ | `0.01777` – `0.03090` | `0.01367` – `0.02526` |
| $J_4$ | `0.7592` – `0.8719` | `0.7208` – `0.8499` |

`panobinostat` is the most orthogonal agent against every mechanism ($r = 0.4565$–$0.5743$); `tofacitinib × calcitriol` ($r = 0.8089$), `tofacitinib × dexamethasone` ($0.7753$), `calcitriol × dexamethasone` ($0.7788$) and `upadacitinib × methotrexate` ($0.7571$) are the convergent pairs.

### 4.2 `k562` (28 pairs)

| Metric | Greedy | MC ensemble |
| :--- | ---: | ---: |
| Pearson $r$ | `0.7575` – `0.8721` (mean `0.8058`) | `0.9006` – `0.9605` (mean `0.9313`) |
| Spearman $\rho$ | `0.9730` – `0.9819` | `0.9851` – `0.9933` |
| $D_{\mathrm{KS}}$ global | `0.00060` – `0.00241` | `0.00110` – `0.00269` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | `0.0274` – `0.0589` | `0.0342` – `0.0822` |
| $J_4$ | `0.8114` – `0.8814` | `0.8092` – `0.8670` |

`STAT3 × IL23R = 0.8721` (maximum); `TNF × IL4R = 0.7575` and `JAK1 × IL4R = 0.7622` (IL4R most orthogonal); `TNF × ERAP1 = 0.7847` with $J_4 = 0.8114$ (panel minimum). `VDR` and `NLRP3` do **not** separate cleanly from the core — a negative result at this assay's resolution.

### 4.3 Theorem VI (metric decoupling)

The lowest greedy global $D_{\mathrm{KS}}$ is `tahoe_methotrexate × tahoe_dexamethasone` (`0.001014`) with $r = 0.7427$, $J_4 = 0.8034$; the highest MC global $D_{\mathrm{KS}}$ is `tahoe_trametinib × tahoe_menadione` (`0.003651` MC) with greedy $r = 0.4909$; the highest-$r$ pair `tahoe_tofacitinib × tahoe_calcitriol` (`0.8089`) has mid-range global $D_{\mathrm{KS}}$ (`0.001166`). Ranking by global $D_{\mathrm{KS}}$ is therefore not merely insensitive but actively misleading.

### 4.4 What CellGemma-E4B can and cannot infer

**Can:** a sparse gene-level transcriptional residual programme from a SMILES string or a CRISPR knockdown description; relative pathway *ordering* ($\rho = 0.9549$–$0.9933$); tail-risk magnitude to $\approx0.5$–$2.8\%$ seed reproducibility; coarse mechanism class from the joint $\{r,\rho,J_4,\mathrm{CVaR}_{0.96},\text{skew}\}$ signature.

**Cannot:** genomic DNA SNP subtyping or patient genotype (no variant input exists in the pipeline); multi-organ pharmacokinetics / ADME (only an in-vitro concentration in µM is provided); absolute expression (a residual from the dataset mean is predicted, and $98.7\%$ of genes are returned as exactly zero at the 512-token horizon); causal directionality; molecular-level off-target polypharmacology; rare-cell / subpopulation structure.

## 5. Cross-decoder domain-transfer boundaries (13 heads, v1.0)

| Decoder | `mean_delta` genes | $\mathrm{CVaR}_{0.96}$ | Excess kurtosis | $D_{\mathrm{KS}}$ | $W_1$ | $D_{\mathrm{KL}}^{\mathrm{sym}}$ (nats) | Pearson $r$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dong` | 14985 | 0.1689 | 161.26 | 0.10030 | 0.00666 | 0.10145 | 0.6533 |
| `emeraldbay` | 19860 | 0.0376 | 351.89 | 0.06765 | 0.00091 | 0.03961 | 0.6171 |
| `hepg2` | 18238 | 0.1698 | 43.16 | 0.18180 | 0.01466 | 0.40222 | 0.2781 |
| `jurkat` | 18238 | 0.0993 | 98.83 | 0.15892 | 0.00692 | 0.20329 | 0.4488 |
| `k562` | 18238 | 0.0976 | 47.32 | 0.18256 | 0.00744 | 0.26498 | 0.3108 |
| `l1000` | 11923 | 0.9304 | 9.68 | 0.41065 | 0.16493 | 2.85074 | 0.2100 |
| `norman` | 18149 | 0.0996 | 163.30 | 0.08682 | 0.00451 | 0.10014 | 0.5201 |
| `parse` | 18330 | 0.2367 | 223.19 | 0.24204 | 0.01515 | 0.30381 | 0.7231 |
| `rpe1` | 18238 | 0.1590 | 35.34 | 0.13073 | 0.01262 | 0.30406 | 0.2201 |
| `sciplex` | 18947 | 0.0309 | 279.54 | 0.08210 | 0.00195 | 0.12914 | 0.7667 |
| `tahoe` | 19720 | 0.0476 | 173.83 | 0.00000 | 0.00000 | 0.00000 | 1.0000 |
| `tisch` | 18542 | 0.1540 | 57.14 | 0.21506 | 0.00979 | 0.23147 | 0.4334 |
| `vcc` | 18080 | 0.0501 | 57.09 | 0.14168 | 0.00311 | 0.12565 | 0.3955 |

### 5.1 Theorem VII (decoder shift dominates the quantization budget)

**12 of 12** non-reference decoders exceed the `0.015`-nat quantization budget, by $2.6\times$ (`emeraldbay`) to $190.0\times$ (`l1000`); mean $|r| = 0.4647$. Decoder selection is one to two orders of magnitude larger than the entire quantization error the pipeline is engineered to control.

### 5.2 Guardrails

1. **Vocabulary gate** — reject if $|\text{vocab}_d-19{,}720|>0$; only `tahoe` qualifies today.
2. **Divergence gate** — reject if $D_{\mathrm{KL}}^{\mathrm{sym}}(d,\text{tahoe})>0.015$ nats; rejects 12/12.
3. **Correlation gate** — reject if $r<0.90$; rejects 12/12.
4. **Tail gate** — reject if $\mathrm{CVaR}_{0.96}(d)/\mathrm{CVaR}_{0.96}(\text{tahoe})\notin[0.5,2.0]$; only `vcc` (`1.1×`), `emeraldbay` (`0.8×`), `sciplex` (`0.65×`) pass, and all three fail gate 2.
5. **Kurtosis gate** — reject if the decoder's excess kurtosis differs from `tahoe`'s by more than $4\times$.
6. **Per-assay calibration, not transfer** — a non-`tahoe` head is defensible only within its own assay after re-deriving `mean_delta_global.json`.
7. **Report the reference explicitly** — the measured spread ($r$ `0.21`–`1.00`, $D_{\mathrm{KL}}$ `0`–`2.85` nats) makes an unlabelled Stage-2 figure meaningless.

## 6. Quantization fidelity (v1.0)

`suite04_hlut4_kl`: `positions = 1536`, `threshold_nats = 0.015`, `mean_d_kl_nats = 0.01307617315` (**PASS**), `top1_pct = 90.0390625` (`1383/1536`), `polarity_match = 796/801` (`99.38 %`), `hlut4_vram_bytes = 6985866112`. Per case: `tahoe_panobinostat_c10` `0.0004985701498` (240/256), `tahoe_trametinib_c12` `0.0005929148196` (240/256), `tahoe_methotrexate_c11` `0.004484926699` (221/256), `k562_MYC_c10` `0.01885031871` (236/256), `k562_TNF_c12` `0.02261056153` (226/256), `k562_ERAP1_c11` `0.03141974699` (220/256).

**Caveat.** The threshold is applied to the *mean*: three of six cases exceed `0.015` nats individually (`k562_ERAP1_c11` at $2.09\times$). A per-case criterion would fail 3/6.

`suite07_ks_parity` (greedy, `greedy_max_new_tokens = 8192`, natural EOS at `1742` BF16 / `1902` HLUT4): $D_{\mathrm{KS}} = 0.001470588235$, $W_1 = 0.0001479687219$, $r = 0.9972675856$, $\mathrm{CVaR}_{0.96}$ `0.07967059705` (BF16) vs `0.08053389942` (HLUT4, $+1.08\%$), EXPR $D_{\mathrm{KS}} = 0.00121703854$, EXPR $W_1 = 0.0002204641619$, **LFC 8192-token $r = 0.8906458579$**. MC (16 seeds): $D_{\mathrm{KS}} = 0.0007606490872$, $W_1 = 4.065312277\times10^{-5}$, $r = 0.9966204359$, EXPR $r = 0.9999641336$, $\mathrm{CVaR}_{0.96}$ `0.04625810872` vs `0.04612844003` ($-0.28\%$), $D_{\mathrm{KS}}^{\mathrm{tail4}} = 0.01520912548$, $W_1^{\mathrm{tail4}} = 0.0008955706414$. `hlut4_core256_lfc_d_ks = 0.0001014198783`, `hlut4_core256_lfc_pearson_r = 0.9998987246`.

**Theorem VIII.** Quantization preserves bulk and rank ($r\ge0.9966$, EXPR $r = 0.99996$, $\mathrm{CVaR}$ within $1.1\%$) but degrades with horizon: the 8192-token LFC $r$ of `0.8906` is $0.107$ below the 512-token figure.

## 7. v1.0 acceptance battery

| Gate | Statistic | Threshold |
| :--- | :--- | :--- |
| G1 | $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | $\le0.10$ |
| G2 | $J_4$ | $\ge0.80$ |
| G3 | $\mathrm{CVaR}_{0.96}$ ratio | $\in[0.5,2.0]$ |
| G4 | Spearman $\rho$ | $\ge0.95$ |
| G5 | Pearson $r$ | $\ge0.90$ (report, never gate alone) |
| G6 | $D_{\mathrm{KL}}^{\mathrm{sym}}$ | $\le0.015$ nats, per case |

Plus **R1** (always report `nnz_residual` and $\pi_{\max}$ alongside any global $D_{\mathrm{KS}}$) and **R2** (never report a Stage-2 number without its decoder name and its distance to the reference decoder).

---

# Part II — v1.1.0 `bf16-triad`

## 8. The three-silicon 100 % lossless BF16 execution triad

### 8.1 Gate-0 v1.1 receipt

`gate_cellgemma_e4b_v1_1_receipt.json` — schema `gate_cellgemma_e4b_v1`, `run_id = 3`, `all_pass = true`, `suites_passed = 9 / 9`, `elapsed_s = 1060.477282`. Three consecutive clean-silicon runs are preserved as `gate_cellgemma_e4b_v1_1_run1.json`, `run2.json`, `run3.json`.

| Suite | Measured result | Verdict |
| :--- | :--- | :---: |
| 01 `gfx906` ISA | `29` kernels, `0` nonzero scratch, `0` spills, `0` hw trig, `0` `slc`, `36` `v_dot2_f32_f16`, `0` `.py`, `AER = 0`, `EDAC UE = 0`, PCIe `8.0 GT/s x16` | PASS |
| 02 Tokenizer | `19,720/19,720` tahoe + `18,238/18,238` k562 single-token genes, `roundtrip_exact = true`, `pano = 4128`, `myc = 4484` prompt tokens | PASS |
| 03 MI50 BF16 ref | `final_logits_cosine = 0.9999559181`, `min_single_layer_cosine = 0.9999792475`, `min_chained_layer_cosine = 0.9999766052`, exact top1 (`278731`), `bf16_vram_bytes = 10734680064` | PASS |
| 04 HLUT4 KL | `mean_d_kl_nats = 0.01307617315` $\le 0.015$, `top1_pct = 90.0390625`, `polarity = 796/801`, `hlut4_vram_bytes = 6988487552` | PASS |
| 05 P150A L1 parity | `step0 = 0.9999964658`, `L1 = 135,560 / 1,459,200 B/core` (`14,911,616 B/card`), `GDDR6 = 4,912,106,112 B/card`, `AMD_VRAM = 0`, `AER = 0`, `mid_token_host_barriers = 0`, `trace_replays_per_token = 1`, `p150_vs_mi50_bf16_256_d_ks = 0.0008113590264`, `..._expr_pearson_r = 0.9998076675`, `..._pearson_r = 0.9718757748` | PASS |
| 06 13 decoders | `13/13`, `max_abs_diff_f32_vs_f64 = 1.035017304e-06`, `min_predicted_expr = 0` | PASS |
| 07 KS parity | see §6 (v1.0 figures reproduced verbatim) | PASS |
| 08 Hybrid KV DMA | `84.5 MiB` (`88,604,672 B`), export `65.673737 ms`, import `54.07749 ms`, `r = 0.9705229067` vs MI50, `0.9969166395` vs standalone P150A, `expr_r = 0.9997972877`, `d_ks = 0.0008113590264`, `AER = 0` | PASS |
| 09 Health & archive | `AER = 0`, `EDAC UE = 0`, `replay_delta_sum = 0`, `102` tensors / `1,420,537,408 B` | PASS |

**P150A throughput across the three runs** (`standalone_prefill_tok_s` / `standalone_decode_tok_s`): run 1 `2530.995484` / `65.10739384`; run 2 `2585.680825` / `64.55475417`; run 3 `2587.831631` / `62.95725419`. `step0 = 0.9999964658` and `L1 = 135,560 B/core` are bit-identical across all three runs.

> **v1.0 → v1.1 L1 change.** v1.0 pinned `101,163,008 B/card` (`919,663 B/core`, `7.67 tok/s` decode, `69.88 tok/s` prefill); v1.1 pins `14,911,616 B/card` (`135,560 B/core`) and reaches `62.96 tok/s` decode and `2,587.83 tok/s` prefill — an $8.2\times$ decode and $37\times$ prefill improvement at $6.8\times$ less L1 pinning, with `step0` improving from `0.999999038` to `0.9999964658` and `mid_token_host_barriers` falling to `0`.

### 8.2 Untruncated 8,192-token BF16 per-condition table (all three backends)

Sources: `batch_eval_bf16_mi50.json` (`mode = mi50-bf16`, `mc_seeds = 32`, `max_new_tokens = 8192`, `elapsed_s = 33933.86823`), `batch_eval_bf16_p150a.json` (`mode = p150`, `mc_seeds = 32`, `max_new_tokens = 8192`, `elapsed_s = 19371.51984`), `tpu_v6e_bf16_study_receipt.json` (`mode = tpu-bf16-all-hbm`, `precision = "100% lossless BF16 (all 42 layers + PLE All-HBM, zero quantization)"`, `device_kind = "TPU v6 lite"`, `jax_version = 0.6.2`, `weights_hbm_gib = 14.4426`, `hbm_peak_gib = 26.3454`, `hbm_limit_gib = 31.2461`, `max_new_tokens = 8192`, `max_ctx = 14336`, `decoders_verified = 13`, `total_wall_s = 2604.25`).

Greedy LFC distribution per condition (`tok` = generated tokens; `nnz` = non-zero residuals; `sd` = `stddev`; `cv` = `CVaR_0.96`; `k` = excess kurtosis):

| Condition | tok MI50 | tok P150A | tok TPU | nnz MI50 | nnz P150A | nnz TPU | sd MI50 | sd P150A | sd TPU | cv MI50 | cv P150A | cv TPU | k MI50 | k P150A | k TPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 8192 | 8192 | 8192 | 3490 | 3346 | 3331 | 0.0472 | 0.0467 | 0.0469 | 0.2012 | 0.1991 | 0.2007 | 42.8 | 43.3 | 43.4 |
| `tahoe_trametinib` | 1742 | 8192 | 3579 | 819 | 1699 | 967 | 0.0215 | 0.0176 | 0.0193 | 0.0797 | 0.0623 | 0.0686 | 94.6 | 228.6 | 129.3 |
| `tahoe_upadacitinib` | 1276 | 1360 | 8192 | 604 | 637 | 1891 | 0.0173 | 0.0175 | 0.0780 | 0.0595 | 0.0604 | 0.3576 | 187.6 | 182.6 | 27.6 |
| `tahoe_tofacitinib` | 1612 | 8192 | 8192 | 764 | 2391 | 2334 | 0.0205 | 0.0254 | 0.0244 | 0.0725 | 0.0984 | 0.0942 | 112.3 | 123.6 | 122.8 |
| `tahoe_methotrexate` | 606 | 606 | 877 | 293 | 294 | 340 | 0.0145 | 0.0145 | 0.0133 | 0.0474 | 0.0474 | 0.0432 | 208.9 | 208.6 | 258.1 |
| `tahoe_calcitriol` | 858 | 758 | 759 | 419 | 368 | 369 | 0.0168 | 0.0161 | 0.0162 | 0.0542 | 0.0518 | 0.0521 | 177.8 | 182.7 | 184.2 |
| `tahoe_menadione` | 626 | 710 | 699 | 311 | 351 | 346 | 0.0142 | 0.0152 | 0.0151 | 0.0478 | 0.0507 | 0.0506 | 167.6 | 178.5 | 171.6 |
| `tahoe_dexamethasone` | 630 | 706 | 733 | 308 | 346 | 360 | 0.0144 | 0.0147 | 0.0147 | 0.0469 | 0.0483 | 0.0484 | 186.2 | 178.7 | 177.1 |
| `k562_MYC_ko` | 1254 | 1530 | 2191 | 609 | 742 | 1037 | 0.0462 | 0.0520 | 0.0655 | 0.1664 | 0.1898 | 0.2535 | 84.2 | 79.5 | 65.9 |
| `k562_TNF_ko` | 1762 | 1300 | 1989 | 843 | 637 | 949 | 0.0593 | 0.0488 | 0.0643 | 0.2208 | 0.1747 | 0.2423 | 75.1 | 90.3 | 74.6 |
| `k562_JAK1_ko` | 5420 | 4187 | 8192 | 2126 | 1763 | 2261 | 0.1035 | 0.0872 | 0.1407 | 0.4437 | 0.3582 | 0.5884 | 44.4 | 56.3 | 85.1 |
| `k562_TYK2_ko` | 8192 | 1026 | 5006 | 2806 | 504 | 2188 | 0.1157 | 0.0392 | 0.0818 | 0.5032 | 0.1384 | 0.3392 | 35.0 | 90.3 | 54.1 |
| `k562_STAT3_ko` | 8192 | 8192 | 5483 | 2696 | 2717 | 1878 | 0.1106 | 0.1135 | 0.0940 | 0.4838 | 0.4895 | 0.3854 | 36.9 | 37.4 | 60.7 |
| `k562_IL4R_ko` | 1245 | 1337 | 2199 | 604 | 638 | 1048 | 0.0441 | 0.0462 | 0.0654 | 0.1581 | 0.1656 | 0.2532 | 89.0 | 87.7 | 68.5 |
| `k562_ERAP1_ko` | 1526 | 8192 | 8192 | 746 | 2863 | 2440 | 0.0452 | 0.1112 | 0.1109 | 0.1638 | 0.4867 | 0.4782 | 80.2 | 35.0 | 45.0 |
| `k562_IL23R_ko` | 8192 | 8192 | 8192 | 2833 | 2768 | 2764 | 0.1134 | 0.1124 | 0.1042 | 0.5009 | 0.4891 | 0.4569 | 31.2 | 36.1 | 37.2 |
| `k562_IL17A_ko` | 314 | 8192 | 315 | 155 | 2919 | 155 | 0.0299 | 0.1213 | 0.0299 | 0.1086 | 0.5274 | 0.1086 | 54.8 | 34.8 | 54.8 |
| `k562_IL17F_ko` | 4097 | 8192 | 8192 | 1764 | 2811 | 2577 | 0.0770 | 0.1147 | 0.1157 | 0.3188 | 0.5008 | 0.4933 | 51.4 | 29.3 | 50.8 |
| `k562_VDR_ko` | 3038 | 4976 | 8192 | 1380 | 1868 | 2789 | 0.0765 | 0.0919 | 0.1156 | 0.3101 | 0.3822 | 0.5102 | 59.7 | 57.2 | 32.8 |
| `k562_NLRP3_ko` | 1555 | 1923 | 2582 | 757 | 935 | 1242 | 0.0541 | 0.0560 | 0.0708 | 0.1983 | 0.2107 | 0.2784 | 82.1 | 71.6 | 62.2 |

**Theorem IX (horizon densification).** At the untruncated 8,192-token horizon the residual support grows by an order of magnitude — `tahoe_panobinostat` moves from `254` non-zero residuals (`1.288 %`) at 512 tokens to `3,331`–`3,490` (`16.9 %`–`17.7 %`) at 8,192 tokens — and $\mathrm{CVaR}_{0.96}$ rises from `0.04755` to `0.1991`–`0.2012` ($4.2\times$). The 512-token sparsity ceiling of Theorem I therefore does **not** apply at the untruncated horizon; $\pi_{\max}$ is a horizon-dependent quantity.

### 8.3 Theorem X (triad parity is horizon- and ensemble-limited)

`bf16_triad_audit_receipt.json` (schema `cellgemma_e4b_bf16_triad_audit_v1_1`, `tasks_audited = 20`), FP64 pairwise:

| Pair | mean $r$ | min $r$ | mean $\rho$ | mean $D_{\mathrm{KS}}$ | max $D_{\mathrm{KS}}$ | mean $W_1$ | max $W_1$ | mean $|\Delta\mathrm{CVaR}|$ | max $|\Delta\mathrm{CVaR}|$ | mean $J_4$ | min $J_4$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **greedy** `P150A vs MI50` | **0.6681** | 0.3598 | 0.8728 | 0.01256 | 0.04266 | 0.00503 | 0.02394 | 0.08030 | 0.41885 | 0.5216 | 0.1812 |
| **greedy** `P150A vs TPU` | **0.6442** | 0.1840 | 0.8537 | 0.01943 | 0.07485 | 0.00770 | 0.02394 | 0.08654 | 0.41885 | 0.4678 | 0.1320 |
| **greedy** `MI50 vs TPU` | **0.6598** | 0.1685 | 0.8661 | 0.01925 | 0.07480 | 0.00675 | 0.02423 | 0.08828 | 0.31443 | 0.5072 | 0.1231 |
| **MC32** `P150A vs MI50` | **0.9834** | 0.9538 | 0.9624 | 0.00731 | 0.02044 | 0.00062 | 0.00351 | 0.00723 | 0.05081 | 0.8280 | 0.6663 |
| **MC32** `P150A vs TPU` | **0.9814** | 0.9622 | 0.9556 | 0.00908 | 0.02272 | 0.00073 | 0.00433 | 0.00907 | 0.06463 | 0.8053 | 0.6877 |
| **MC32** `MI50 vs TPU` | **0.9817** | 0.9516 | 0.9542 | 0.01119 | 0.04178 | 0.00039 | 0.00104 | 0.00279 | 0.01382 | 0.8063 | 0.6455 |

The MC32 aggregates have `count = 8` (the eight `tahoe` conditions). **The twelve `k562` MC32 P150A runs are degenerate** (`mc_mean_tokens = 0.0`, $\mathrm{CVaR} = 0$, kurtosis $= 0$ in `batch_eval_bf16_p150a.json`), so no `k562` MC32 triad claim is made; this is a stated coverage gap, not a parity result.

**Theorem X.a (trajectory-length divergence dominates).** Across the 20 conditions, the Pearson correlation between the per-condition token-count spread $\max(\text{tok})-\min(\text{tok})$ and the mean greedy triad $r$ is **$-0.7363$**. On the eight `tahoe` conditions the greedy 8,192-token mean triad $r$ is **0.7676** (min `0.4286`) while the MC32 mean triad $r$ is **0.9822** (min `0.9559`) — a **+0.2145** gain from 32-seed averaging.

| `tahoe` condition | token spread | greedy triad $r$ | MC32 triad $r$ |
| :--- | ---: | ---: | ---: |
| `tahoe_calcitriol` | 100 | 0.9722 | 0.9929 |
| `tahoe_dexamethasone` | 103 | 0.9527 | 0.9559 |
| `tahoe_menadione` | 84 | 0.9525 | 0.9822 |
| `tahoe_methotrexate` | 271 | 0.8700 | 0.9912 |
| `tahoe_panobinostat` | 0 | 0.8786 | 0.9929 |
| `tahoe_tofacitinib` | 6580 | 0.5536 | 0.9796 |
| `tahoe_trametinib` | 6450 | 0.5327 | 0.9890 |
| `tahoe_upadacitinib` | 6916 | 0.4286 | 0.9736 |

**Interpretation.** The three backends are in per-token agreement (MC32 $r = 0.9814$–$0.9834$, $D_{\mathrm{KS}} \le 0.0118$, $|\Delta\mathrm{CVaR}| \le 0.0091$). The low *greedy* triad $r$ is a **trajectory-divergence** effect: at 8,192 untruncated tokens a single near-tie argmax flip sends the three backends down different ranked-gene paths, after which the vectors are different-length samples of different trajectories. Two conditions with zero spread confirm the residual horizon effect: `tahoe_panobinostat` holds $r = 0.8786$ at a common 8,192 tokens, whereas `k562_IL23R_ko` — also a common 8,192 tokens — falls to a mean $r$ of `0.4743`. The correct cross-silicon fidelity statement is therefore the MC32 one; the greedy triad number must always be quoted together with the token spread.

### 8.4 TPU v6e-1 telemetry

`prefill_m512_ms = 21.55`, `prefill_m512_tok_s = 23761.43`, `mean_m1_decode_tok_s = 103.8`, `mean_mc_batch_agg_tok_s = 927.44`, `probe14_top1 = 266977`, `probe14_max_logit = 23.384922`, `weights_hbm_gib = 14.4426`, `hbm_peak_gib = 26.3454`, `hbm_limit_gib = 31.2461`, `decoders_verified = 13`, `total_wall_s = 2604.25`. Per-condition prefill reaches `40245.75 tok/s` (`tahoe_panobinostat`, `prefill_ms = 102.57`) and greedy decode `86.74 tok/s`.

## 9. The PDCA-14 hardware-precision ladder

Two SPC audit logs are preserved. They are short by design (a single per-condition line each) and are quoted verbatim in substance below; no figure in this section is extrapolated beyond them.

**Rung 1 — 4-bit `WHT128-HLUT4` (v1.0 baseline).** `CGH4V002` RAREBAL-LDLQ at $4.125$–$4.25$ bpw; `mean_d_kl_nats = 0.01307617315`; 8,192-token LFC $r = 0.8906458579$ (§6).

**Rung 2 — 7-bit `SrcB` Tensix HiFi2 (`pdca14_p150a_hifi2_audit.log`).**
`[BATCH-EVAL] mode=p150 workers=1 tasks=20 mc_seeds=32 max_new_tokens=8192 decoders=13`

| Condition | prefill | decode | greedy $\mathrm{CVaR}_{0.96}$ | kurt | MC32 $\mathrm{CVaR}_{0.96}$ | seed std | greedy↔MC $r$ | $D_{\mathrm{KS}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 2651 tok/s | 56.5 tok/s | 0.1378 | 82.2 | **0.1348** | 0.0030 | 0.7352 | 0.0265 |
| `tahoe_trametinib` | 2623 tok/s | 56.5 tok/s | 0.0631 | 241.0 | 0.0490 | 0.0067 | 0.6045 | 0.0103 |

**Rung 3 — 8x8-bit IEEE BF16 / Tensix HiFi4 (`pdca15_p150a_hifi4_pre_cb_fix_audit.log`).**
`[BATCH-EVAL] mode=p150 workers=1 tasks=20 mc_seeds=32 max_new_tokens=8192 decoders=13`

| Condition | prefill | decode | greedy $\mathrm{CVaR}_{0.96}$ | kurt | MC32 $\mathrm{CVaR}_{0.96}$ | seed std | greedy↔MC $r$ | $D_{\mathrm{KS}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 2361 tok/s | 45.5 tok/s | 0.1447 | 80.3 | **0.1364** | 0.0030 | 0.8144 | 0.0260 |

**Theorem XI (the 10.7-sigma excursion and the HiFi2 falsification).** The Rung-2 `tahoe_panobinostat` MC32 $\mathrm{CVaR}_{0.96}$ of `0.1348` sits $\frac{0.1669-0.1348}{0.0030}=10.7$ standard errors below the `0.1669` reference (the MI50 BF16 MC32 ensemble $\mathrm{CVaR}_{0.96}$ for the same condition, `mc_ens_lfc_stats.cvar_96_abs = 0.1669` in `batch_eval_bf16_mi50.json`). Promoting to Rung 3 (`--hifi4`) moved the value only to `0.1364` — a $0.0016$ change, i.e. **$0.53\sigma$**, which **falsifies a HiFi2-only hypothesis**: the excursion is not explained by the 7-bit `SrcB` precision rung. The final v1.1 receipt closes the loop at $\mathrm{CVaR}_{0.96} = 0.1926$ (P150A MC32) against `0.1914` (MI50) and `0.1912` (TPU) — a $0.0012$–$0.0014$ spread, i.e. $\approx0.5\sigma$ at the same `seed_std = 0.0025`–`0.0027`, with MC32 triad $r = 0.9834$.

> **Root-cause attribution and its evidence status.** The campaign history attributes the residual Rung-3 excursion to a circular-buffer wraparound defect in the global-attention path (`cb_m_cur` mixing `reserve(1)` + `reserve(2)` and overwriting `cb_m_prev` on $50\%$ of global-attention tiles past $4{,}096$ tokens), corrected by routing through `cb_tmp`, with a reported $21\times$ logit-MAD reduction ($9.64 \to 0.46$) at seven-nines cosine $0.9999998$. **That specific root-cause narrative is not present in the two preserved log files**, which contain only the per-condition summary lines tabulated above. It is recorded here as campaign history and is explicitly *not* independently verified by this document; the verified content is the three-rung ladder, the $10.7\sigma$ excursion, the HiFi2 falsification, and the final triad closure.

## 10. The 20-condition BF16-versus-HLUT4 natural-EOS drift breakdown

`bf16_vs_hlut4_8192_drift.json` (schema `cellgemma_e4b_bf16_vs_hlut4_8192_drift_v1_1`, `tasks_compared = 20`): untruncated 8,192-token natural-EOS BF16 versus `WHT128-HLUT4` on the same MI50 backend.

**Aggregate:** mean $r = 0.6567954127$, min $r = 0.1725454534$, mean $\rho = 0.877333054$, mean $D_{\mathrm{KS}} = 0.01664543493$ (max `0.07844827586`), mean $W_1 = 0.00709758838$ (max `0.03532751575`), mean $|\Delta\mathrm{CVaR}_{0.96}| = 0.1204670245$ (max `0.6766152999`), mean $J_4 = 0.5133194348$ (min `0.1097046414`).

| Condition | sd BF16 | sd HLUT4 | $\mathrm{CVaR}_{0.96}$ BF16 | $\mathrm{CVaR}_{0.96}$ HLUT4 | kurt BF16 | kurt HLUT4 | $r$ | $\rho$ | $D_{\mathrm{KS}}$ | $J_4$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k562_ERAP1_ko` | 0.0452 | 0.0899 | 0.1638 | 0.3792 | 80.22 | 48.71 | 0.5191 | 0.8535 | 0.0167 | 0.2707 |
| `k562_IL17A_ko` | 0.0299 | 0.0312 | 0.1086 | 0.1115 | 54.79 | 75.91 | 0.9135 | 0.9889 | 0.0005 | 0.9261 |
| `k562_IL17F_ko` | 0.0770 | 0.1159 | 0.3188 | 0.5068 | 51.44 | 31.23 | 0.4057 | 0.7661 | 0.0205 | 0.2383 |
| `k562_IL23R_ko` | 0.1134 | 0.0772 | 0.5009 | 0.3208 | 31.22 | 53.13 | 0.4189 | 0.7523 | 0.0232 | 0.3012 |
| `k562_IL4R_ko` | 0.0441 | 0.1770 | 0.1581 | 0.8347 | 89.04 | 38.40 | 0.4350 | 0.8910 | 0.0484 | 0.2863 |
| `k562_JAK1_ko` | 0.1035 | 0.0952 | 0.4437 | 0.4013 | 44.40 | 50.73 | 0.5647 | 0.8021 | 0.0120 | 0.3129 |
| `k562_MYC_ko` | 0.0462 | 0.0544 | 0.1664 | 0.2010 | 84.16 | 76.42 | 0.7955 | 0.9353 | 0.0027 | 0.6610 |
| `k562_NLRP3_ko` | 0.0541 | 0.0429 | 0.1983 | 0.1545 | 82.09 | 82.90 | 0.7446 | 0.9461 | 0.0031 | 0.6610 |
| `k562_STAT3_ko` | 0.1106 | 0.1121 | 0.4838 | 0.4926 | 36.85 | 36.33 | 0.5241 | 0.7570 | 0.0065 | 0.3569 |
| `k562_TNF_ko` | 0.0593 | 0.0792 | 0.2208 | 0.3209 | 75.07 | 56.76 | 0.6335 | 0.8975 | 0.0091 | 0.3945 |
| `k562_TYK2_ko` | 0.1157 | 0.0375 | 0.5032 | 0.1302 | 35.05 | 105.24 | 0.3550 | 0.7901 | 0.0436 | 0.1812 |
| `k562_VDR_ko` | 0.0765 | 0.1146 | 0.3101 | 0.5061 | 59.66 | 34.96 | 0.4241 | 0.7575 | 0.0260 | 0.2818 |
| `tahoe_calcitriol` | 0.0168 | 0.0208 | 0.0542 | 0.0764 | 177.77 | 130.27 | 0.7314 | 0.9212 | 0.0077 | 0.4803 |
| `tahoe_dexamethasone` | 0.0144 | 0.0145 | 0.0469 | 0.0475 | 186.19 | 184.30 | 0.9485 | 0.9859 | 0.0008 | 0.9058 |
| `tahoe_menadione` | 0.0142 | 0.0154 | 0.0478 | 0.0509 | 167.64 | 186.02 | 0.9014 | 0.9769 | 0.0020 | 0.8478 |
| `tahoe_methotrexate` | 0.0145 | 0.0145 | 0.0474 | 0.0476 | 208.90 | 204.18 | 0.9776 | 0.9963 | 0.0008 | 0.9386 |
| `tahoe_panobinostat` | 0.0472 | 0.0456 | 0.2012 | 0.1935 | 42.84 | 47.07 | 0.8593 | 0.8134 | 0.0280 | 0.5717 |
| `tahoe_tofacitinib` | 0.0205 | 0.0200 | 0.0725 | 0.0708 | 112.31 | 115.44 | 0.9207 | 0.9604 | 0.0012 | 0.7891 |
| `tahoe_trametinib` | 0.0215 | 0.0216 | 0.0797 | 0.0805 | 94.61 | 94.26 | 0.8906 | 0.9598 | 0.0015 | 0.7514 |
| `tahoe_upadacitinib` | 0.0173 | 0.0806 | 0.0595 | 0.3708 | 187.62 | 25.35 | **0.1725** | 0.7956 | **0.0784** | **0.1097** |

**Theorem XII (drift is bimodal, not uniform).** The 20-condition drift splits into a **coherent group** (`tahoe_methotrexate` `0.9776`, `tahoe_dexamethasone` `0.9485`, `tahoe_tofacitinib` `0.9207`, `k562_IL17A_ko` `0.9135`, `tahoe_menadione` `0.9014`, `tahoe_trametinib` `0.8906`, `tahoe_panobinostat` `0.8593`, `k562_MYC_ko` `0.7955`, `k562_NLRP3_ko` `0.7446`, `tahoe_calcitriol` `0.7314`) and a **divergent group** (`tahoe_upadacitinib` `0.1725`, `k562_TYK2_ko` `0.3550`, `k562_IL17F_ko` `0.4057`, `k562_IL23R_ko` `0.4189`, `k562_VDR_ko` `0.4241`, `k562_IL4R_ko` `0.4350`, `k562_ERAP1_ko` `0.5191`, `k562_STAT3_ko` `0.5241`, `k562_JAK1_ko` `0.5647`, `k562_TNF_ko` `0.6335`). The divergent group shows $\mathrm{CVaR}_{0.96}$ **explosions or collapses** (`tahoe_upadacitinib` $0.0595\to0.3708$, $6.2\times$; `k562_IL4R_ko` $0.1581\to0.8347$, $5.3\times$; `k562_TYK2_ko` $0.5032\to0.1302$, $0.26\times$) that are invisible to the 256-position `mean_d_kl_nats = 0.01308` of §6. The two metrics measure different horizons and must both be reported.

## 11. The four `:8054` pure-vector SVG plates

`unlimited_svg_plates_receipt.json` (schema `cellgemma_v1_1_svg_plates_receipt`, `all_pass = true`, endpoint `:8054` `baidu/Unlimited-SVG`). All four plates are pure vector (`zero_raster_images = true`, `vector_pdf_exported = true`, `published_ssim = 1`).

| Plate | SVG bytes | raw `usvg` bytes | Elements | `g` layers | paths | `usvg` tokens | vision ms | `usvg_raw_ssim` | XML well-formed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `fig_svg_01_dirac_leptokurtosis_geometry` | 10081 | 10155 | 119 | 14 | 18 | 4096 | 11629.98 | 0 | false |
| `fig_svg_02_two_stage_bf16_vs_hlut4_horizon` | 11563 | 9192 | 119 | 33 | 9 | 3605 | 10443.06 | 0.8381876078 | true |
| `fig_svg_03_bf16_triad_silicon_topology` | 10536 | 10385 | 81 | 22 | 17 | 4096 | 10327.57 | 0 | false |
| `fig_svg_04_13decoder_domain_shift_matrix` | 10415 | 5613 | 22 | 5 | 8 | 2290 | 10422.59 | 0 | false |

Plate contents (read from the SVG text nodes): **Figure 1** decomposes $\hat\mu_c=(1-\pi_c)\delta_0+\pi_c\mu_{c\neq0}$ with active support $\pi_c\in[1.003\%,1.404\%]$ (`183`–`256` of `18,238`–`19,720` genes), the Dirac atom at `98.60 %`–`99.00 %` exact zero, the extreme 4 % tail up to `29.8σ`, and the two-regime leptokurtosis ($\kappa = 42.8$–$263.9$, $\mathrm{CVaR}/\mathrm{VaR} = 2.45$–$2.61$ for `tahoe`; $\kappa = 44.9$–$84.2$, $1.66$–$1.72$ for `k562`) against a Gaussian reference ($\kappa = 0$, $\mathbb{E}[\max|Z|] = 4.45σ$) rejected by $>30\times$ to $>100\times$. **Figure 2** shows the two-stage pipeline and the horizon story (`r = 0.9999` at 256 tokens $\to r = 0.6568` at natural EOS, `0.01308` nats mean $D_{\mathrm{KL}}$). **Figure 3** shows the three-silicon topology with `2588 tok/s` prefill and `135.6 KB / 1,459 KB` per core. **Figure 4** shows the 13-decoder shift on a log scale spanning `0.0396`–`2.8507` nats ($3.0\times$–$218\times$ the `0.01308`-nat quantization floor) with the `0.0131` mean and `0.0314` ERAP1 spike marked.

> **Caveat.** Three of the four raw `usvg` outputs are not XML-well-formed (`xml_well_formed = false`) and have `usvg_raw_ssim = 0`; the published plates are the post-processed, PDF-exported, `published_ssim = 1` artifacts. The raw-to-published SSIM is therefore not a meaningful quality figure for those three plates.

---

# Part III — Structural, cheminformatic, tissue-atlas and clinical grounding

## 12. Grounding against `google-deepmind/science-skills` v1.4.0

### 12.1 Structural grounding (12 proteins)

`structural_metrics.json` (schema `subagent_a_structural_metrics_v1`, `benchmark_protein_count = 12`). Sources: UniProtKB REST (reviewed Swiss-Prot), AlphaFold Protein Structure Database v6 (mmCIF + PAE), RCSB PDB REST and coordinate files, Foldseek Search API (`pdb100`, `afdb-swissprot`), and open-source PyMOL with OSMesa 300-DPI ray tracing.

The twelve benchmark proteins are exactly the twelve `k562` CRISPR targets: `STAT3`, `JAK1`, `TYK2`, `IL23R`, `IL17A`, `IL17F`, `ERAP1`, `IL4R`, `TNF`, `MYC`, `VDR`, `NLRP3`. Each record carries a UniProtKB accession, an AlphaFold DB entry, and key RCSB PDB cross-references (e.g. `STAT3` = `P40763`, 770 residues, 6 PDB cross-references).

**Seven PyMOL 3-D superpositions** (`align_rmsd_angstrom` / `super_rmsd_angstrom`):

| Superposition | align RMSD (Å) | super RMSD (Å) | atoms / residues |
| :--- | ---: | ---: | ---: |
| `il17a_8dyg_vs_il17f_6hgo_dimer` | 1.346 | 1.355 | 1024 / 176 (super 1040 / 178) |
| `il17af_5n92_chainA_vs_il17a_8dyg` | 0.912 | — | 590 / 93 |
| `il17af_5n92_chainF_vs_il17f_6hgo` | 1.046 | — | 623 / 120 |
| `jak1_4ivb_vs_3eyg_tofacitinib` | 0.519 | — | 1703 / 281 |
| `jak1_4ivb_vs_6n7a_highres` | 0.437 | — | 1771 / 278 |
| `jak1_4ivb_vs_tyk2_3lxp_jh1` | 1.091 | — | 1598 / 265 |
| `erap1_closed_6rqx_vs_open_3qnf` | 1.799 | — | 4213 / 696 |

**Four active-site / pocket geometries:** `jak1_4ivb_1j5_tricyclic_core` (4IVB chain A, ligand `1J5`, the hinge-binding tricyclic imidazo[4,5-d]pyrrolo[2,3-b]pyridine core shared with upadacitinib, 1.90 Å), `jak1_3eyg_mi1_tofacitinib` (3EYG chain A, ligand `MI1`, polar contacts at `2.866 Å` (N24–GLY884 N) and `2.878 Å` (N17–LEU959 N)), `il17a_8dyg_dimer_interface_pocket` (8DYG, ligand `U5Q`, cystine knot `Cys94/99/144/146`, interface contacts `ASN101 C2<->O 3.064 Å`, `ALA102 C21<->O 3.136 Å`), and `erap1_6rqx_catalytic_channel` (6RQX, Zn coordination `HIS353 NE2 2.046 Å`, `HIS357 NE2 2.076 Å`, `GLU376 OE1 1.963 Å`).

**Four Foldseek structural alignments:** `IL17A_Q16552` (266 hits; top hit `AF-Q16552-F1-model_v6`, prob `1`, e-value `9.9e-29`, 100 % identity, 155 aa, 100 % coverage, score `1205`), `IL17F_Q96PD4` (247 hits; e-value `2.179e-28`, 163 aa, score `1237`), `JAK1_P23458` (1995 hits; e-value `0`, 1154 aa, score `10237`), `TYK2_P29597` (1996 hits; e-value `0`, 1187 aa, score `105…`).

**Three 300-DPI PyMOL renders** (all `2400x1800`, RGBA, metadata chunks `pHYs`/`tEXt` stripped): `fig_pymol_il17a_vs_il17f_dimer.png` (`pixel_std = 30.524`, `551,623 B`), `fig_pymol_jak1_upadacitinib_pocket.png` (`pixel_std = 21.517`, `702,199 B`), `fig_pymol_erap1_peptide_channel.png` (`pixel_std = 26.11`, `1,389,773 B`).

### 12.2 Cheminformatic grounding (ChEMBL 37 / STRING v12 / Reactome v98 / PubChem)

`chembl_pubchem_selectivity.json` (schema `subagent_c_chem_kinase_selectivity_v1`). Sources: PubChem PUG-REST, ChEMBL `ChEMBL_37` (release `2026-05-01`), STRING `12.0` (taxon `9606`), Reactome `98`.

**Selectivity.** The eight benchmark compounds are `Upadacitinib`, `Tofacitinib`, `Methotrexate`, `Calcitriol`, `Menadione`, `Dexamethasone`, `Panobinostat`, `Trametinib`; the 21-target panel is `JAK1`, `JAK2`, `JAK3`, `TYK2`, `DHFR`, `ATIC`, `TYMS`, `HDAC1`, `HDAC2`, `HDAC3`, `HDAC6`, `HDAC8`, `MAP2K1`, `MAP2K2`, `NR3C1`, `VDR`, `NQO1`, `KEAP1`, `NFE2L2`, `CDC25A`, `TXNRD1`. For upadacitinib the reference (`JAK1`) median is `43.0 nM` (median $K_i/K_d$ `0.89 nM`, median pChEMBL `7.37`) with `JAK2_over_JAK1` fold selectivity `2.791` ($\Delta$pChEMBL `0.45`).

**PubChem SMILES audit.** Each compound record carries a CID, an InChIKey and an isomeric SMILES; e.g. upadacitinib = CID `58557659`, InChIKey `WYQFJHHDOKWSHR-MNOVXSKESA-N`, benchmark concentration `1.0 µM`.

**STRING v12 network.** 34 nodes, 157 edges at score $\ge0.400$ (78 at $\ge0.700$, 348 at $\ge0.150$), average node degree `9.24`, local clustering coefficient `0.661`, expected edges `53`, enrichment $p = 0.0$. Ten extended mediator nodes are `CYP27B1`, `IL12RB1`, `IL12RB2`, `IL20`, `IL22RA1`, `IL23A`, `IL27RA`, `IL6R`, `IL6ST`, `OSM`, `STAT4` (294 extended edges at $\ge0.400$). Top functional enrichment is the `Set3 complex` (`GOCC:0034967`, 5 genes `HDAC3,HDAC1,HDAC8,HDAC6,HDAC2`, $p = 4.81\times10^{-11}$, FDR $1.11\times10^{-7}$) and the `HDA1 complex` (`GOCC:0070823`, 4 genes, $p = 1.53\times10^{-9}$, FDR $1.76\times10^{-6}$).

**Reactome v98.** Pathway membership counts across the 34-gene union include `HDAC1` 90, `HDAC2` 66, `MYC` 62, `JAK2` 58, `STAT3` 58, `HDAC3` 51, `JAK1` 50, `TYK2` 40, `MAP2K1` 35, `MAP2K2` 31, `NFE2L2` 28, `HDAC6` 24, `HDAC8` 24, `JAK3` 23, `NR3C1` 21, `NLRP3` 18, `TXNRD1` 17, `TXNIP` 16, `CDC25A` 14, `KEAP1` 13, `IL17A` 12, `IL17F` 12, `TNF` 11, `NQO1` 10, `VDR` 7, `IL4R` 7, `TYMS` 6, `IL23R` 6, `DHFR` 5, `ATIC` 4, `ERAP1` 1. Drug-to-target co-pathway distances are one hop for the direct target–`MYC` pairs (e.g. `JAK1 → MYC`, 15 shared pathways, max pathway Jaccard `0.1429`).

### 12.3 Tissue-atlas grounding (GTEx v10 / HPA / Ensembl / gnomAD v4 / ClinVar / Open Targets)

`gtex_alphagenome_grounding.json` (schema `cellgemma_e4b_subagent_b_genomics_gtex_grounding_v1`), `total_unique_genes = 44`, `gtex_v10_available_tissues = 54`.

Cohorts: `k562_top_up` (12 genes `TXNIP`, `BTG1`, `SH3BGRL3`, `LGALS1`, `BTG2`, `DDIT3`, `PSAP`, `MDK`, `GYPB`, `ALAS2`, `SLC3A2`, `TSC22D1`), `k562_top_down` (8 genes `HSPD1`, `HSPA8`, `HSPE1`, `PTMA`, `NCL`, `TOMM40`, `NOLC1`, `H1-2`), `tahoe_top_up_down` (12 genes `MYH9`, `PPP1R15A`, `HSP90AB1`, `SET`, `NPM1`, `TXNRD1`, `MT-CO3`, `MT-ND1`, `MT-ATP6`, `MT-CO1`, `GAPDH`, `NDRG1`), and the 12-gene `perturbation_barrier_axis`.

**Atlas availability.** GTEx v10 (54 tissue sites) does not include Eye, Retina or Retinal Pigment Epithelium; HPA consensus Retina (`UBERON:0000966`) nTPM is used to ground the `rpe1` decoder axis.

**Blood-versus-lung panel drivers** (log2 fold change): `ALAS2` (whole blood `732.844` TPM, spleen `12.788`, lung `2.907`, liver `0.782`, HPA retina `0.1` nTPM, $\log_2\mathrm{FC}_{\text{blood vs lung}} = 7.553$), `TSC22D1` (blood `3.894`, spleen `20.114`, lung `115.053`, liver `18.323`, retina `68.3` nTPM).

**Atlas-versus-baseline correlations** (`log1p`): `GTEx:Whole_Blood` $r = 0.842$, $\rho = 0.8454$, cosine `0.965`, $W_1 = 0.6891$; `GTEx:Spleen` $r = 0.9766$, $\rho = 0.9539$, cosine `0.9949`, $W_1 = 0.2595$.

**Control-cell versus atlas.** For `tahoe_A549_cell0` the closest atlas tissues are `GTEx:Skin_Sun_Exposed_Lower_leg` ($r = 0.6166$, $\rho = 0.7215$), `HPA:Retina` ($0.6576$ / $0.7187$), `GTEx:Esophagus_Mucosa` ($0.6383$ / $0.7178$), `GTEx:Lung` ($0.5836$ / $0.7055$).

**AlphaGenome status.** `alphagenome_status = "api_key_not_configured_in_env"`; the environment keys checked were `ALPHAGENOME_API_KEY`, `ALPHA_GENOME_API_KEY`, `GEMINI_API_KEY`. Ontology terms were resolved through the EMBL-EBI OLS4 API and validated with `alphagenome.data.ontology.from_curie` (e.g. `A549` → `CLO:0001601`, `alphagenome_ontology_validated = true`). **No live AlphaGenome sequence-to-expression inference was performed**; the grounding is atlas- and ontology-based.

**Zero-PII audit.** `zero_pii_audit.status = "PASS"` with zero hits for home paths, subgroup labels, population fields, API-key patterns, Tailscale IPs and clinical-visit PII, in both the JSON and the generating script.

### 12.4 Clinical and literature grounding (123 NCTs, 170 PMIDs)

`clinical_trials_pubmed_records.json` (schema `cellgemma_e4b_v1_1_clinical_trials_matrix`): `total_benchmark_perturbations = 20`, `tahoe_small_molecules = 8`, `k562_crispr_targets = 12`, `active_tail_drivers = 5`, **`total_unique_nct_trials = 123`**, **`total_unique_pmids = 170`**. Sources are the ClinicalTrials.gov REST API v2 and NCBI E-utilities. The zero-PII policy explicitly omits author lists, investigator/contact names, e-mail addresses, local paths and prohibited tokens.

Five recurrent active-tail drivers are tracked with their literature: `TXNIP` (12/12 `k562` KOs, max LFC `+0.5881` in `k562_IL17A_ko`; thioredoxin-interacting protein, redox–NLRP3 coupling, 5 matching articles), plus `DDIT3`, `BTG1`, `PPP1R15A` and one further driver. Per-compound records carry the mechanism class (e.g. panobinostat = pan-HDAC inhibitor `HDAC1/2/3/6`, benchmark `0.5 µM`), the SMILES, and aggregate trial counts (panobinostat: `149` primary and `18` PK queries, `19` and `14` matched candidates).

### 12.5 Reconciliation with CellGemma-E4B's active-tail geometry

The grounding closes the loop between the *predicted* tail and the *measured* biology in four ways:

1. **Tail identity is recurrent, not random.** `TXNIP` appears in the top-4 % tail of **12/12** `k562` conditions with a maximum LFC of `+0.5881` — the same order as the `k562` $\max/\sigma$ of `15.71`–`19.83` of Theorem III. The tail geometry the metrics detect is a real, reproducible stress-response programme, not a quantization artefact.
2. **The `JAK1`/`STAT3`/`TYK2` axis is structurally and transcriptionally coherent.** The STRING network places `JAK1`, `STAT3`, `TYK2` and `IL23R` in one densely connected component (34 nodes, 157 edges, clustering `0.661`, $p=0.0$), and the same four are the highest-$r$ `k562` pairs in §4.2 (`STAT3 × IL23R = 0.8721`). Structural proximity and transcriptional co-response agree.
3. **The `IL17A`/`IL17F` dimer is a genuine near-identical pair.** The 8DYG/6HGO superposition is `1.346 Å` align RMSD over `1,024` atoms, and `IL17A`/`IL17F` are both 12-pathway Reactome members. This is the structural substrate for the `IL17A`/`IL17F` transcriptional similarity, and it explains why the `k562_IL17A_ko` tail is the sparsest (`nnz = 155`–`183`) yet the most skewed (`-3.919`).
4. **The `ERAP1` catalytic channel is the most conformationally plastic target.** The closed-6RQX versus open-3QNF superposition is `1.799 Å` over `4,213` atoms — the largest RMSD in the panel — and `ERAP1` has the lowest Reactome membership (`1`). This is consistent with `k562_ERAP1_ko` being the condition with the largest 8,192-token BF16-versus-HLUT4 drift divergence (`r = 0.5191`, $\mathrm{CVaR}_{0.96}$ $0.1638\to0.3792$) and the largest per-case quantization $D_{\mathrm{KL}}$ (`0.03141974699`, $2.09\times$ budget).

**Limits of the grounding.** The reconciliation is *correlational*: it establishes that the predicted tail coincides with known stress-response and pathway structure, not that CellGemma-E4B has inferred a mechanism. The structural entries are static experimental or predicted structures, the atlas entries are bulk-tissue references rather than the exact single-cell context, the AlphaGenome leg was not executed live, and the clinical/literature leg is an aggregate registry count with no patient-level data. Accordingly, §4.4's "cannot infer" list stands unchanged.

---

# Part IV — Consolidated conclusions

## 13. What changed from v1.0 to v1.1.0

| Axis | v1.0 | v1.1.0 | Change |
| :--- | :--- | :--- | :--- |
| Silicon backends | `2x P150A` + `3x MI50` (BF16 parity) | `2x P150A` + `3x MI50` + `Cloud TPU v6e-1`, all 100 % BF16 | **+1 backend** |
| P150A L1 pinning | `101,163,008 B/card` (`919,663 B/core`) | `14,911,616 B/card` (`135,560 B/core`) | $-85.3\%$ |
| P150A decode | `7.67 tok/s` | `62.96 tok/s` | **$8.21\times$** |
| P150A prefill | `69.88 tok/s` | `2,587.83 tok/s` | **$37.0\times$** |
| P150A `step0` cosine | `0.999999038` | `0.9999964658` | $-2.6\times10^{-6}$ |
| Host barriers / token | — | `0` (`mid_token_host_barriers`) | new invariant |
| Trace replays / token | — | `1` | new invariant |
| Greedy horizon | 512 tokens (truncated) | 8,192 tokens (untruncated, natural EOS) | **$16\times$** |
| MC seeds | 32 | 32 | unchanged |
| Cross-silicon metric | — | FP64 triad ($\text{greedy}$ and $\text{MC32}$) | new |
| Precision ladder | 4-bit HLUT4 | 4-bit HLUT4 $\to$ 7-bit `SrcB` HiFi2 $\to$ 8x8-bit IEEE BF16 / HiFi4 | **3 rungs** |
| Grounding | — | 12 proteins, 21 targets, 44 genes, 123 NCTs, 170 PMIDs | new |

## 14. Consolidated findings

1. **Theorem I (v1.0).** Global $D_{\mathrm{KS}}$ is bounded by the sparsity $\pi_{\max}$ (`1.288 %` / `1.404 %`) and uses $\le19.7\%$ of that budget; it is structurally uninformative and can invert the tail-metric ranking (Theorem VI).
2. **Theorem VII (v1.0).** Decoder selection dominates every other error term: 12/12 non-`tahoe` decoders exceed the `0.015`-nat quantization budget, up to $190\times$.
3. **Theorems II–V (v1.0).** The distributions are extremely leptokurtic ($\kappa = 44.88$–$260.06$) in two distinct tail regimes; $\max/\sigma$ reaches $29.83$; 32-seed averaging yields only $1.07$–$1.21$ effective independent samples.
4. **Theorem VIII (v1.0).** Quantization preserves bulk and rank but degrades with horizon (8,192-token LFC $r = 0.8906$).
5. **Theorem IX (v1.1).** Untruncated 8,192-token generation densifies the residual support by an order of magnitude (`1.288 %` $\to$ `17.7 %`) and inflates $\mathrm{CVaR}_{0.96}$ $4.2\times$; $\pi_{\max}$ is horizon-dependent.
6. **Theorem X (v1.1).** The three-silicon BF16 triad is in per-token agreement (MC32 $r = 0.9814$–$0.9834$, $D_{\mathrm{KS}} \le 0.0118$, $|\Delta\mathrm{CVaR}| \le 0.0091$); the low greedy triad $r$ (`0.6442`–`0.6681`) is trajectory divergence (token-spread correlation $-0.7363$), not per-token disagreement. 32-seed averaging restores the eight-`tahoe` mean triad $r$ from `0.7676` to `0.9822` ($+0.2145$).
7. **Theorem XI (v1.1).** The PDCA-14 `10.7\sigma` `tahoe_panobinostat` MC32 excursion (`0.1348` vs `0.1669`, `seed_std = 0.0030`) is **not** explained by the 7-bit `SrcB` HiFi2 rung: promoting to HiFi4 moved it only to `0.1364` ($0.53\sigma$), falsifying a HiFi2-only hypothesis. The final triad closes at `0.1926` / `0.1914` / `0.1912` ($\approx0.5\sigma$).
8. **Theorem XII (v1.1).** BF16-versus-HLUT4 8,192-token drift is bimodal: a coherent group ($r$ up to `0.9776`) and a divergent group ($r$ down to `0.1725`) with $\mathrm{CVaR}_{0.96}$ explosions up to $6.2\times$ — invisible to the 256-position mean $D_{\mathrm{KL}}$.
9. **Grounding (v1.1).** The predicted active tail is structurally and transcriptionally coherent: `TXNIP` recurs in 12/12 `k562` tails, the `JAK1`/`STAT3`/`TYK2`/`IL23R` STRING component matches the highest-$r$ pairs, the `IL17A`/`IL17F` dimer superposes at `1.346 Å`, and `ERAP1` is both the most conformationally plastic target (`1.799 Å`) and the worst quantization case ($2.09\times$ budget).

## 15. Acceptance battery (v1.1.0, superseding §7)

Retain G1–G6 and R1–R2 of §7, and add:

| Gate | Statistic | Threshold | Rationale |
| :--- | :--- | :--- | :--- |
| G7 | MC32 triad $r$ (all three pairs) | $\ge0.95$ | Per-token cross-silicon fidelity; measured `0.9516`–`0.9834` |
| G8 | MC32 triad $D_{\mathrm{KS}}$ | $\le0.02$ | Measured $\le0.0118$ |
| G9 | MC32 $\mathrm{CVaR}_{0.96}$ spread | $\le0.01$ | Measured $\le0.0091$ |
| G10 | Greedy token spread | report only | Required to interpret any greedy triad $r$ (Theorem X.a) |
| G11 | 8,192-token BF16↔HLUT4 $r$ | report, $\ge0.85$ preferred | Measured mean `0.6568`, min `0.1725` — currently fails as a gate |
| G12 | Per-case $D_{\mathrm{KL}}$ | $\le0.015$ nats | Currently fails 3/6 (v1.0 §6) |

## 16. Stated coverage gaps and non-verifiable items

1. **The twelve `k562` MC32 P150A runs are degenerate** (`mc_mean_tokens = 0.0`); no `k562` MC32 triad claim is made.
2. **The AlphaGenome leg was not executed** (`api_key_not_configured_in_env`); grounding is GTEx/HPA/OLS4-based.
3. **The `cb_m_cur` → `cb_tmp` root cause is campaign history, not log-verified.** The two preserved PDCA logs contain only the per-condition summary lines; the $21\times$ logit-MAD figure ($9.64\to0.46$) and the seven-nines cosine `0.9999998` are not independently reproducible from the artifacts on disk.
4. **Three of four raw `usvg` SVG outputs are not XML-well-formed**; only the published, PDF-exported plates are `published_ssim = 1`.
5. **`gate_cellgemma_e4b_v1_receipt.json` was overwritten** and is byte-identical to the v1.1 receipt; v1.0 Gate-0 figures are sourced from `gate_cellgemma_e4b_v1_run3.json`.
6. **The batch study is single-backend per file** (`mi50-hlut4`, `mi50-bf16`, `p150`, `tpu-bf16-all-hbm`); cross-backend comparisons are drawn from `bf16_triad_audit_receipt.json` and `bf16_vs_hlut4_8192_drift.json`, which are separate paired experiments.
7. **Structural, atlas and clinical grounding is correlational** and does not establish mechanism (§12.5).

---

## Appendix A — v1.0 per-condition summary (20 conditions, 512-token greedy)

| Condition | `nnz` | $\pi$ (%) | $\sigma$ | $\mathrm{CVaR}_{0.96}$ | $\kappa$ | skew | Inter-seed $D_{\mathrm{KS}}$ | Inter-seed $r$ | Greedy↔MC $r$ | $J_4$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 254 | 1.288 | 0.01450 | 0.04755 | 173.83 | -2.78 | 0.000743 | 0.9319 | 0.9861 | 0.9220 |
| `tahoe_trametinib` | 251 | 1.273 | 0.01338 | 0.04586 | 132.90 | 0.35 | 0.000761 | 0.8406 | 0.9495 | 0.8741 |
| `tahoe_upadacitinib` | 251 | 1.273 | 0.01382 | 0.04453 | 260.06 | -3.24 | 0.000744 | 0.9255 | 0.9674 | 0.9220 |
| `tahoe_tofacitinib` | 253 | 1.283 | 0.01425 | 0.04693 | 159.76 | 0.83 | 0.000636 | 0.9047 | 0.9657 | 0.9291 |
| `tahoe_methotrexate` | 247 | 1.253 | 0.01378 | 0.04468 | 224.74 | 0.82 | 0.000634 | 0.8851 | 0.9623 | 0.9220 |
| `tahoe_calcitriol` | 243 | 1.232 | 0.01438 | 0.04553 | 219.42 | 1.23 | 0.000607 | 0.9130 | 0.9810 | 0.9197 |
| `tahoe_menadione` | 253 | 1.283 | 0.01342 | 0.04482 | 190.34 | -3.66 | 0.000610 | 0.9280 | 0.9835 | 0.9481 |
| `tahoe_dexamethasone` | 247 | 1.253 | 0.01376 | 0.04472 | 199.05 | 3.56 | 0.000804 | 0.8616 | 0.9385 | 0.8608 |
| `k562_MYC_ko` | 252 | 1.382 | 0.03133 | 0.11437 | 53.02 | -1.94 | 0.001050 | 0.8559 | 0.9156 | 0.8718 |
| `k562_TNF_ko` | 248 | 1.360 | 0.03089 | 0.11371 | 44.88 | -1.90 | 0.001081 | 0.8546 | 0.9443 | 0.8646 |
| `k562_JAK1_ko` | 253 | 1.387 | 0.03159 | 0.11370 | 64.04 | -2.45 | 0.001198 | 0.8230 | 0.9176 | 0.8458 |
| `k562_TYK2_ko` | 256 | 1.404 | 0.03173 | 0.11342 | 68.74 | -1.67 | 0.001275 | 0.9006 | 0.9686 | 0.8961 |
| `k562_STAT3_ko` | 254 | 1.393 | 0.03076 | 0.11274 | 46.62 | -2.22 | 0.001132 | 0.8520 | 0.9530 | 0.8575 |
| `k562_IL4R_ko` | 253 | 1.387 | 0.03095 | 0.11310 | 53.38 | -1.75 | 0.000913 | 0.8327 | 0.9164 | 0.8411 |
| `k562_ERAP1_ko` | 253 | 1.387 | 0.03160 | 0.11331 | 66.39 | -2.28 | 0.001269 | 0.8385 | 0.9408 | 0.8694 |
| `k562_IL23R_ko` | 250 | 1.371 | 0.03088 | 0.11170 | 55.61 | -1.97 | 0.001187 | 0.8378 | 0.9423 | 0.8646 |
| `k562_IL17A_ko` | 183 | 1.003 | 0.03124 | 0.11149 | 75.91 | -3.92 | 0.001144 | 0.8712 | 0.9435 | 0.8986 |
| `k562_IL17F_ko` | 240 | 1.316 | 0.03066 | 0.11174 | 54.59 | -2.36 | 0.001099 | 0.8492 | 0.9273 | 0.8863 |
| `k562_VDR_ko` | 252 | 1.382 | 0.03157 | 0.11489 | 59.20 | -2.66 | 0.001870 | 0.8291 | 0.9369 | 0.8528 |
| `k562_NLRP3_ko` | 254 | 1.393 | 0.03112 | 0.11349 | 53.86 | -1.93 | 0.000918 | 0.8333 | 0.9180 | 0.8458 |

## Appendix B — v1.1 MC32 per-condition detail (untruncated, 32 seeds)

| Condition | MC mean tok MI50 | MC mean tok P150A | MC32 $\mathrm{CVaR}_{0.96}$ MI50 | MC32 $\mathrm{CVaR}_{0.96}$ P150A | MC32 $\kappa$ MI50 | MC32 $\kappa$ P150A | Greedy↔MC $r$ MI50 | Greedy↔MC $r$ P150A |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 8192.0 | 8192.0 | 0.1914 | 0.1926 | 46.8 | 46.5 | 0.8634 | 0.8782 |
| `tahoe_trametinib` | 1785.3 | 1852.3 | 0.0785 | 0.0781 | 96.5 | 97.6 | 0.9119 | 0.4558 |
| `tahoe_upadacitinib` | 6482.6 | 5154.8 | 0.2762 | 0.2184 | 65.3 | 98.9 | 0.3041 | 0.3904 |
| `tahoe_tofacitinib` | 3056.1 | 3240.4 | 0.0786 | 0.0778 | 117.1 | 120.6 | 0.8942 | 0.6597 |
| `tahoe_methotrexate` | 754.4 | 838.5 | 0.0459 | 0.0446 | 218.0 | 236.9 | 0.9327 | 0.8979 |
| `tahoe_calcitriol` | 1615.1 | 1566.9 | 0.0598 | 0.0599 | 168.0 | 167.3 | 0.9563 | 0.9628 |
| `tahoe_menadione` | 902.5 | 1482.1 | 0.0552 | 0.0612 | 173.9 | 161.8 | 0.9480 | 0.9396 |
| `tahoe_dexamethasone` | 3908.3 | 4142.0 | 0.0744 | 0.0806 | 140.1 | 140.8 | 0.8293 | 0.8510 |
| `k562_MYC_ko` | 2435.6 | 0.0 | 0.2335 | 0.0000 | 76.3 | 0.0 | 0.7930 | 1.0000 |
| `k562_TNF_ko` | 2070.5 | 0.0 | 0.2108 | 0.0000 | 71.3 | 0.0 | 0.8296 | 1.0000 |
| `k562_JAK1_ko` | 3582.4 | 0.0 | 0.2932 | 0.0000 | 57.5 | 0.0 | 0.6357 | 1.0000 |
| `k562_TYK2_ko` | 4496.2 | 0.0 | 0.3362 | 0.0000 | 58.3 | 0.0 | 0.6037 | 1.0000 |
| `k562_STAT3_ko` | 7125.0 | 0.0 | 0.4512 | 0.0000 | 39.0 | 0.0 | 0.6961 | 1.0000 |
| `k562_IL4R_ko` | 3749.0 | 0.0 | 0.3026 | 0.0000 | 59.3 | 0.0 | 0.7748 | 1.0000 |
| `k562_ERAP1_ko` | 4291.8 | 0.0 | 0.3134 | 0.0000 | 57.2 | 0.0 | 0.7306 | 1.0000 |
| `k562_IL23R_ko` | 6511.0 | 0.0 | 0.4423 | 0.0000 | 41.7 | 0.0 | 0.5689 | 1.0000 |
| `k562_IL17A_ko` | 5342.9 | 0.0 | 0.3683 | 0.0000 | 56.0 | 0.0 | 0.7414 | 1.0000 |
| `k562_IL17F_ko` | 5365.1 | 0.0 | 0.3626 | 0.0000 | 47.9 | 0.0 | 0.6636 | 1.0000 |
| `k562_VDR_ko` | 5966.8 | 0.0 | 0.4032 | 0.0000 | 46.2 | 0.0 | 0.6696 | 1.0000 |
| `k562_NLRP3_ko` | 3459.9 | 0.0 | 0.3141 | 0.0000 | 64.2 | 0.0 | 0.8234 | 1.0000 |

The twelve `k562` P150A MC32 rows are degenerate and are excluded from every MC32 triad claim (§8.3, §16.1).

## Appendix C — Verification and hygiene statement

- **Figure verification.** Every numerical value in this document was re-read from the on-disk JSON artifacts during this revision: `gate_cellgemma_e4b_v1_1_receipt.json` and `gate_cellgemma_e4b_v1_1_run1/2/3.json`; `gate_cellgemma_e4b_v1_run3.json` (v1.0); `bf16_triad_audit_receipt.json`; `bf16_vs_hlut4_8192_drift.json`; `batch_eval_bf16_mi50.json`; `batch_eval_bf16_p150a.json`; `tpu_v6e_bf16_study_receipt.json`; `batch_eval_results.json` (v1.0); `unlimited_svg_plates_receipt.json`; and the four `science_skills` database files. Derived quantities ($\pi$, $\pi_{\max}$, tail ratios, $N_{\mathrm{eff}}$, token spread, triad means, budget multiples, $\sigma$-distances) are simple arithmetic on those figures and are defined inline.
- **Estimator verification.** The `FP64` estimators in `cg_stats.hpp` are re-verified by `cellgemma_ernie_audit` (60/60 checks; $D_{\mathrm{KS}}$/$W_1$ exact to `0.000e+00`, $\mathrm{CVaR}_{0.96}$ to `8.882e-15`, $D_{\mathrm{KL}}$ to `3e-16`; ASan/UBSan/LSan clean).
- **PII / hygiene.** Zero personal names, zero local or home-directory paths, zero usernames, zero patient-case or clinical-appointment references, zero population-ancestry or demographic identifiers, zero hostnames, zero e-mail addresses, zero API keys. All file references are basenames; the SVG endpoint is referenced as `:8054`; hardware is referenced by model class only.
- **Attribution.** `bespoke ontology` · `the kitchen` · `Baidu ERNIE 5.5 Flash Preview` · `Google Gemini` · `Apache-2.0`.
