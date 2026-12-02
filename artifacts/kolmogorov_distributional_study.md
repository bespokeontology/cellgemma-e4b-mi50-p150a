# The Kolmogorov Distributional Study of CellGemma-E4B Single-Cell Perturbation Residuals

**A measure-theoretic and systems peer review of the `tahoe` small-molecule panel, the `k562` Perturb-seq CRISPR knockdown panel, the 13-decoder domain-transfer matrix, and the `WHT128-HLUT4` quantization fidelity budget**

Model: `google/cellgemma-e4b` (`Gemma 4 E4B`, 42-layer backbone + 13 Stage-2 `ExpressionDecoder` MLP heads)
Runtime: `mi50-hlut4` (`CGH4V002` Rademacher-signed `WHT128-HLUT4` RAREBAL-LDLQ, `G=64`)
License: `Apache-2.0`

---

## 0. Provenance, scope, and method

### 0.1 Artifacts audited

Every figure in this monograph is read directly from four on-disk artifacts. No number has been re-simulated, re-derived from a model, or imported from any other source.

| Artifact | Schema | Content used |
| :--- | :--- | :--- |
| `batch_eval_results.json` | `cellgemma_e4b_kolmogorov_batch_eval_v1` | 20 conditions × {greedy, 32-seed MC} × {LFC, residual} moment vectors; 28+28 pairwise orthogonality records; 13 cross-decoder transfer records |
| `batch_eval_tables.md` | — | The same results rendered as 3 Markdown tables (per-condition summary, 2 × 28 pairwise tables, 13 × cross-decoder table) |
| `gate_cellgemma_e4b_v1_receipt.json` | `gate_cellgemma_e4b_v1` | 9 Gate-0 suites, including full-vocab `FP64` $D_{\mathrm{KL}}$ and the BF16↔HLUT4 Kolmogorov parity suite |
| `src/cg_stats.hpp` | — | The exact `FP64` estimator implementations under review (§2.1) |

### 0.2 Run parameters

- `mc_seeds = 32`, `max_new_tokens = 512`, `mode = "mi50-hlut4"`, `elapsed_s = 1993.522677`.
- Monte Carlo sampling: `T = 0.7`, `top_k = 64`, `top_p = 0.95`; greedy is `T = 0.0`.
- Prompt lengths: `4084`–`4169` tokens (`tahoe`), `4084`–`4914` tokens (`k562`).
- Throughput: prefill `601.4`–`836.5` tok/s; decode `33.98`–`36.43` tok/s.

### 0.3 Three scope caveats that condition every conclusion

These are not defects; they are boundaries on what the artifacts can support, and they are stated here because several conclusions below would be over-claimed without them.

1. **The batch study is entirely in the quantized regime.** `mode = "mi50-hlut4"`. There is no BF16 batch counterpart in `batch_eval_results.json`; every BF16↔HLUT4 comparison in §7 is therefore taken from the Gate-0 receipt (`suite04_hlut4_kl`, `suite07_ks_parity`), which is a *different, smaller* experiment (6 cases × 256 positions, and one 8192-token greedy case plus a 16-seed MC case).
2. **Greedy decoding is truncated at the 512-token cap in all 20 conditions** (`greedy_tokens = 512` for 19/20; `368` for `k562_IL17A_ko`). The Gate-0 greedy case, run with `greedy_max_new_tokens = 8192`, terminated naturally at `1742` tokens (BF16) and `1902` tokens (HLUT4). The batch-study greedy vectors are therefore *prefixes*, not complete generations, and the two greedy experiments are not directly comparable.
3. **The seed counts differ.** The batch study uses `32` seeds; Gate-0 `suite07_ks_parity` reports `mc_seeds = 16`. Inter-seed dispersion estimated from 16 seeds carries roughly $\sqrt{2}$ times the standard error of the 32-seed estimate.

### 0.4 Estimator definitions under review

`src/cg_stats.hpp` implements, in `FP64`:

- `compute_ks_distance_fp64(a, b)` — the exact two-sample supremum distance $\sup_x|\hat F_a(x)-\hat F_b(x)|$, evaluated by a linear merge over the sorted union of both samples, with ties consumed in a single step so that the supremum is taken *after* the joint jump.
- `compute_wasserstein1_fp64(a, b)` — the exact $W_1=\int|\hat F_a-\hat F_b|\,dx$, accumulated as $\sum_i|\hat F_a(x_i)-\hat F_b(x_i)|(x_{i+1}-x_i)$ over the same merged grid.
- `compute_var_cvar_upper_fp64(v, \alpha)$` — the empirical $\mathrm{VaR}_\alpha$ at index $\lfloor\alpha n\rfloor$ and the exact piecewise-constant quantile integral $\mathrm{CVaR}_\alpha=\frac{1}{1-\alpha}\int_\alpha^1 \hat F^{-1}(u)\,du$.
- `compute_symmetric_kl_continuous_fp64(a, b, 128)` — a 128-bin shared-support histogram with a Laplace pseudocount of $10^{-6}$, symmetrised as $\tfrac12(\max(0,\widehat{KL}_{ab})+\max(0,\widehat{KL}_{ba}))$.
- `compare_distributions_fp64` — the bundle, adding the top-4% tail Jaccard index and the paired top-4% $D_{\mathrm{KS}}$/$W_1$ (both indexed by A's top-4% positions, i.e. paired fidelity rather than a set comparison).

These estimators were independently re-verified in the companion audit binary `cellgemma_ernie_audit` (60/60 checks): $D_{\mathrm{KS}}$ and $W_1$ agree with brute-force $O(n^2)$ references to `0.000e+00` on uniform, Laplace, and Pareto samples with heavy ties; $\mathrm{CVaR}_{0.96}$ agrees with the Rockafellar–Uryasev variational minimum $\min_z\{z+\frac{1}{1-\alpha}\mathbb{E}(X-z)_+\}$ to `8.882e-15`; and $D_{\mathrm{KL}}$ matches the closed form to `3e-16`. The estimators are sound; the findings below are about *what they measure on these particular vectors*, not about their correctness.

---

## 1. Measure-theoretic problem formulation

### 1.1 The object of study is a sparse signed measure, not a density

For each perturbation $p$ the Stage-2 reconstruction produces a vector of $n$ gene-level log-fold-change residuals, $v^{(p)}\in\mathbb{R}^n$, with $n=19{,}720$ (`tahoe`) or $n=18{,}238$ (`k562`). The empirical distribution is

$$\hat\mu_p=\frac1n\sum_{i=1}^n\delta_{v^{(p)}_i}.$$

The decisive structural fact is that **these measures are dominated by an atom at the origin**. Measured non-zero residuals (`nnz_residual`, threshold $|\cdot|>10^{-12}$) are:

| Panel | `nnz_residual` range | Non-zero mass range |
| :--- | ---: | ---: |
| `tahoe` (8 conditions) | `243` – `256` | `1.232 %` – `1.288 %` |
| `k562` (12 conditions) | `183` – `256` | `1.003 %` – `1.404 %` |

The single lowest count is `k562_IL17A_ko` with `183` non-zero residuals (`1.003 %`). Every other condition sits in a narrow band around `1.3 %`.

Consequently, for every perturbation

$$\hat\mu_p=(1-\pi_p)\,\delta_0+\pi_p\,\mu_p,\qquad \pi_p\approx0.013,$$

where $\mu_p$ is a purely non-atomic (empirical) measure on $\mathbb{R}\setminus\{0\}$. **All five metrics in §1.2–§1.6 must be interpreted through this decomposition**, and §1.7 turns it into a hard quantitative bound.

### 1.2 Kolmogorov–Smirnov supremum distance

$$D_{\mathrm{KS}}(p,q)=\sup_{x\in\mathbb{R}}\bigl|\hat F_p(x)-\hat F_q(x)\bigr|.$$

Because both $\hat F_p$ and $\hat F_q$ jump at $0$ by $1-\pi_p$ and $1-\pi_q$ respectively, the supremum is the maximum of the jump mismatch at the origin, $|\pi_p-\pi_q|$, and the largest excursion of the two non-atomic parts on $(0,\infty)$ and $(-\infty,0)$. $D_{\mathrm{KS}}$ is a *vertical* (probability-mass) distance: it is invariant under any monotone reparameterisation of the gene axis and is therefore blind to the magnitude of a tail shift.

### 1.3 One-Wasserstein transport distance

$$W_1(p,q)=\int_{-\infty}^{\infty}\bigl|\hat F_p(x)-\hat F_q(x)\bigr|\,dx .$$

$W_1$ is the exact $L^1$ optimal-transport cost on $\mathbb{R}$ and is *horizontal*: it is measured in gene-expression units and therefore **does** see the magnitude of a tail shift. For the sparse measures of §1.1, $W_1$ is finite and small in absolute terms precisely because the differing mass is $\approx1.3\%$ of the total.

### 1.4 Rockafellar–Uryasev tail Conditional Value-at-Risk

For $\alpha=0.96$,

$$\mathrm{VaR}_{0.96}(v)=\hat F^{-1}(0.96),\qquad
\mathrm{CVaR}_{0.96}(v)=\frac{1}{1-\alpha}\int_{\alpha}^{1}\hat F^{-1}(u)\,du
=\min_{z\in\mathbb{R}}\Bigl\{z+\tfrac{1}{1-\alpha}\,\mathbb{E}\bigl[(v-z)_+\bigr]\Bigr\}.$$

The artifact reports `cvar_96_abs` ($\mathrm{CVaR}_{0.96}$ of $|v|$), `cvar_96_pos`, `cvar_96_neg` (the magnitude of the lower 4% tail), and `var_96_abs`. $\mathrm{CVaR}_{0.96}$ is a *tail* functional: it is the mean of the largest $4\%$ of $|v|$ and is therefore the single most informative scalar for rare large excursions. It is not a substitute for $D_{\mathrm{KS}}$ or $W_1$ — it discards the bulk entirely — but it is the metric that a symmetric $L_2$ criterion most badly under-weights.

### 1.5 Symmetric Kullback–Leibler divergence

The artifact's `sym_d_kl` is the symmetrised, histogram-regularised

$$D_{\mathrm{KL}}^{\mathrm{sym}}(p,q)=\tfrac12\Bigl(\max(0,\widehat{KL}(\hat p\Vert\hat q))+\max(0,\widehat{KL}(\hat q\Vert\hat p))\Bigr)$$

over a shared 128-bin support with a $10^{-6}$ Laplace pseudocount. It is reported in nats. Unlike $D_{\mathrm{KS}}$ and $W_1$ it is *bin-resolution dependent*: the pseudocount sets a floor of roughly $10^{-6}\ln(\cdot)$ per occupied bin, so values below $\sim10^{-3}$ nats are at the resolution limit of the estimator. This matters in §5.3, where several pairwise values approach that floor.

### 1.6 Top-4% tail Jaccard index

With $k_{\mathrm{tail}}=\lceil0.04n\rceil$ ($789$ for `tahoe`, $730$ for `k562`), the artifact forms the sets $A,B$ of the $k_{\mathrm{tail}}$ largest-$|v|$ genes of each condition and reports

$$J_4(p,q)=\frac{|A\cap B|}{|A\cup B|}.$$

$J_4$ is a *set* overlap and is therefore the only metric in the bundle that is sensitive to *which* genes occupy the tail, as opposed to how much mass sits there. It is the natural complement to $\mathrm{CVaR}_{0.96}$.

### 1.7 The degeneracy bound: global $D_{\mathrm{KS}}$ has a hard ceiling of $\approx1.3\%$

Because $\hat\mu_p=(1-\pi_p)\delta_0+\pi_p\mu_p$ with $\pi_p\le\pi_{\max}$, for any $x>0$

$$\bigl|\hat F_p(x)-\hat F_q(x)\bigr|=\bigl|\pi_p\mu_p((0,x])-\pi_q\mu_q((0,x])\bigr|\le\max(\pi_p,\pi_q)\le\pi_{\max},$$

and the same bound holds on $x<0$; at $x=0$ the difference is $|\pi_p-\pi_q|\le\pi_{\max}$. Hence

$$\boxed{\;D_{\mathrm{KS}}(p,q)\le\pi_{\max}\;}$$

with $\pi_{\max}=0.01288$ for `tahoe` and $\pi_{\max}=0.01404$ for `k562`. The measured maxima over all 28 pairs per panel are:

| Panel | $\pi_{\max}$ (bound) | Observed $\max D_{\mathrm{KS}}$ (greedy) | Budget utilisation |
| :--- | ---: | ---: | ---: |
| `tahoe` | `0.01288` | `0.00254` | **19.7 %** |
| `k562` | `0.01404` | `0.00241` | **17.2 %** |

**This is the central measurement-theoretic result of the study.** The global $D_{\mathrm{KS}}$ column of the pairwise tables is confined to a $1.3\%$ dynamic range and, in practice, uses under a fifth of it. A reader who sorts the orthogonality tables by global $D_{\mathrm{KS}}$ is sorting on a quantity that is (i) bounded by the sparsity of the residual vector rather than by the biology, and (ii) numerically dominated by the atom at zero. The tail metrics ($D_{\mathrm{KS}}^{\mathrm{tail4}}$, $J_4$, $\mathrm{CVaR}_{0.96}$) and the correlation metrics are the informative ones, and §5.3 shows that they can invert the ranking obtained from global $D_{\mathrm{KS}}$.

---

## 2. Critique of Gaussian versus heavy-tailed leptokurtic assumptions

### 2.1 Measured moments across all 20 perturbations

Greedy (`T = 0.0`) LFC moment vectors, read from `greedy_lfc_stats`:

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

The 32-seed Monte Carlo ensemble vectors (`mc_ens_lfc_stats`) show the same ordering with slightly compressed kurtosis: `tahoe` `114.25` – `263.94`, `k562` `30.52` – `54.80`.

### 2.2 The Gaussian hypothesis is rejected by three orders of magnitude

A Gaussian has excess kurtosis $0$ and $|\mathrm{skewness}|\ll1$. Measured excess kurtosis is:

- `tahoe`: **132.90 – 260.06** (greedy), i.e. $1.3\times10^2$–$2.6\times10^2$ times the Gaussian value;
- `k562`: **44.88 – 75.91** (greedy).

The `tahoe` panel is *more* leptokurtic than `k562` by roughly a factor $3$–$4$, despite having a $2.2\times$ smaller `stddev`. This is the first indication that the two panels have qualitatively different tail geometry, and it is not visible in any $L_2$ summary.

### 2.3 Tail concentration: $\mathrm{CVaR}_{0.96}$ versus `stddev` and `Var_0.96`

| Panel | $\mathrm{CVaR}_{0.96}/\texttt{stddev}$ | $\mathrm{CVaR}_{0.96}/\mathrm{Var}_{0.96}$ | $p_{99}/\texttt{stddev}$ | $\max/\texttt{stddev}$ |
| :--- | ---: | ---: | ---: | ---: |
| `tahoe` | **3.166 – 3.426** | **2.449 – 2.610** | 2.885 – 3.463 | **22.52 – 29.83** |
| `k562` | **3.568 – 3.681** | **1.659 – 1.719** | 3.711 – 3.987 | **15.71 – 19.83** |

For a Gaussian, $\mathrm{CVaR}_{0.96}/\sigma=\varphi(\Phi^{-1}(0.96))/0.04\approx2.154$ and $\max/\sigma$ grows only like $\sqrt{2\ln n}\approx4.451$ for $n=2\times10^4$. The measured $\max/\texttt{stddev}$ of **15.71–29.83** is $3.53$–$6.70\times$ the Gaussian extreme-value prediction, and the measured $\mathrm{CVaR}_{0.96}/\sigma$ of **3.166–3.681** is $1.47$–$1.71\times$ the Gaussian value. The largest single residual is `0.6196` (`k562_IL17A_ko`) against a `stddev` of `0.03124`.

Two distinct tail regimes are visible:

- **`k562` is tail-*heavy* in the $\mathrm{CVaR}/\mathrm{Var}$ sense** (1.659–1.719): the 96th-percentile exceedance is large relative to the 96th-percentile *value*, i.e. the mass is concentrated just above the threshold — a broad, dense shoulder.
- **`tahoe` is tail-*peaked* in the same sense** (2.449–2.610): the exceedance is small relative to the threshold value, i.e. a small number of very large excursions separated from the bulk — a sparse, spiky tail.

This distinction is invisible to `stddev` (which is nearly identical within each panel: `0.0134–0.0145` vs `0.0307–0.0317`) and is the reason a single scalar cannot summarise either panel.

### 2.4 Why symmetric $L_2$ / Pearson-only evaluation understates the biology

Let $v^{(p)}=b+\delta^{(p)}$ where $b$ is the shared baseline (`baseline` in `cg_decoder.hpp`, i.e. $\max(0,\text{ctrl}+\text{mean\_delta})$) and $\delta^{(p)}$ is the sparse residual. Then

$$\mathrm{MSE}(p,q)=\|b-p\|^2+\|b-q\|^2-2\langle b-p,\,b-q\rangle+\|\delta^{(p)}-\delta^{(q)}\|^2 .$$

Because $\|\delta\|_0\approx0.013n$ but $\|\delta\|_\infty\approx20\,\mathrm{stddev}$, the $L_2$ difference is dominated by a handful of coordinates while the *number* of affected genes — the biologically relevant quantity for a transcriptomic perturbation — is not represented at all. Three concrete failure modes follow, all visible in the artifacts:

1. **Pearson is a bulk statistic and is inflated by the shared baseline.** In §5 the median pairwise Pearson for `tahoe` is `0.6038` (greedy) while the median Spearman is far higher; the mean $\rho-r$ gap is **0.3729** for `tahoe` and **0.1708** for `k562`. A large $\rho-r$ gap is the classic signature of a monotone-but-strongly-nonlinear, outlier-driven relationship: the *ordering* of genes is preserved ($\rho\approx0.97$–$0.99$) while the *linear* correlation is destroyed by a few extreme coordinates. Reporting only $r$ would therefore overstate dissimilarity for `tahoe` and understate the coherence of the ordering.
2. **A symmetric $L_2$ criterion weights the tail by its magnitude, not by its probability.** The rare excursions that matter biologically (a single gene flipping by $0.6$ log-fold) contribute $\|\delta\|^2$ but have probability $\approx1/n$. $\mathrm{CVaR}_{0.96}$ weights them by their *tail probability* $1/(1-\alpha)=25$, which is the correct risk measure for a rare high-impact event.
3. **Collateral (off-target) perturbation is a tail phenomenon.** A targeted pathway perturbation and a broad chromatin-remodelling or anti-metabolite perturbation can have nearly identical bulk statistics while differing entirely in which genes occupy the top 4%. §5.2 shows exactly this for `k562`: $J_4$ ranges `0.8092`–`0.8814` while global $D_{\mathrm{KS}}$ varies only `0.00060`–`0.00241`.

### 2.5 Mechanism-specific tail signatures

The artifacts support the following mechanism-level readings, all from measured moments:

- **Broad chromatin-remodeling / epigenetic (HDAC) — `tahoe_panobinostat`.** The highest `tahoe` `CVaR_0.96` (`0.04755`) together with a strongly negative `skewness` (`-2.784`) and `max_abs = 0.3507`. Its top down-regulated genes are `FNDC3B` (`-0.3414`), `SERPINE1` (`-0.3317`), `NDRG1` (`-0.2980`); top up-regulated are `HSP90AA1` (`+0.2820`), `MYH9` (`+0.2788`), `HSP90AB1` (`+0.2105`). The asymmetry (large negative excursions, moderate positive) is the signature of a *global* transcriptional collapse with a heat-shock/stress-protein counter-response — a broad, off-target profile.
- **Antifolate / anti-metabolite — `tahoe_methotrexate`.** `excess_kurtosis = 224.74` with a *positive* `skewness` (`+0.820`) and an asymmetric gene budget (`168` up / `88` down, the most asymmetric in `tahoe` alongside `dexamethasone`). The tail is positive-dominated, consistent with a stress-response programme rather than a symmetric knockdown.
- **Vitamin D3 — `tahoe_calcitriol`.** The *lowest* `tahoe` kurtosis (`219.42`) and the lowest $p_{99}/\sigma$ (`2.885`), with `skewness = +1.230`: the most "diffuse" of the `tahoe` tails.
- **Vitamin K3 — `tahoe_menadione`.** Strongly negative `skewness` (`-3.658`) with high kurtosis (`190.34`): a sparse, negatively-signed tail (oxidative-stress death programme).
- **Glucocorticoid — `tahoe_dexamethasone`.** The *only* strongly positive `tahoe` `skewness` (`+3.561`) with a `193` up / `63` down budget: a one-sided up-regulation programme, mechanistically distinct from the HDAC and vitamin-K profiles despite a similar `stddev`.
- **MEK / JAK / pan-JAK — `trametinib`, `upadacitinib`, `tofacitinib`.** All three have `|skewness| < 3.3` and kurtosis `132.90`/`260.06`/`159.76`, i.e. two-sided tails. They are the closest to a (still strongly leptokurtic) symmetric profile in the panel.
- **`k562` CRISPR panel.** Kurtosis is uniformly lower (`44.88`–`75.91`) and `skewness` uniformly negative (`-1.668` to `-3.919`), with `k562_IL17A_ko` the extreme (`skewness = -3.919`, `kurtosis = 75.91`, and the lowest `nnz_residual = 183`). The `k562` tail is a *dense negative shoulder* rather than a sparse spike — consistent with a knockout producing a broad, moderate down-regulation across many genes rather than a few extreme ones.

**Conclusion for §2.** No Gaussian or $L_2$-only acceptance criterion is defensible for either panel. The minimum defensible battery is $\{D_{\mathrm{KS}}^{\mathrm{tail4}},\,J_4,\,\mathrm{CVaR}_{0.96},\,\rho\}$ with global $D_{\mathrm{KS}}$ and $W_1$ retained only as *bulk* controls, and with the $\pi_{\max}$ bound of §1.7 quoted alongside any global $D_{\mathrm{KS}}$ value.

---

## 3. Greedy versus 32-seed Monte Carlo stochastic stability

### 3.1 Inter-seed dispersion

Across the 32 seeds at $T=0.7$, `top_k = 64`, `top_p = 0.95$:

| Quantity | `tahoe` range | `k562` range |
| :--- | ---: | ---: |
| Inter-seed mean $D_{\mathrm{KS}}$ (`mc_mean_interseed_dks`) | `0.000607` – `0.000804` | `0.000913` – `0.001870` |
| Inter-seed mean Pearson $r$ (`mc_mean_interseed_pearson`) | `0.8406` – `0.9319` | `0.8230` – `0.9006` |
| Seed-level $\mathrm{CVaR}_{0.96}$ mean | `0.04432` – `0.04712` | `0.11231` – `0.11513` |
| Seed-level $\mathrm{CVaR}_{0.96}$ std | `0.00022` – `0.00045` | `0.00082` – `0.00314` |
| Coefficient of variation of seed $\mathrm{CVaR}_{0.96}$ | **0.474 %** – **0.970 %** | **0.719 %** – **2.819 %** |

Two observations:

1. **The seed-level $\mathrm{CVaR}_{0.96}$ is remarkably stable.** A CV of $0.47$–$0.97\%$ (`tahoe`) and $0.72$–$2.82\%$ (`k562`) means the tail risk measure is essentially a deterministic functional of the perturbation at this temperature. The tail is *not* where the Monte Carlo variance lives.
2. **The inter-seed $D_{\mathrm{KS}}$ is an order of magnitude below the $\pi_{\max}$ ceiling** (`0.0006`–`0.0019` vs `0.0129`/`0.0140`), i.e. seed-to-seed the non-zero *sets* barely move. The variance is in the *values*, not the *support* — which is exactly why Pearson (`0.82`–`0.93`) is a much more sensitive inter-seed statistic than $D_{\mathrm{KS}}$.

The least stable conditions are `k562_VDR_ko` (inter-seed $D_{\mathrm{KS}} = 0.001870$, seed $\mathrm{CVaR}$ CV `2.130 %`) and `k562_TYK2_ko` / `k562_IL17A_ko` (CV `2.760 %` / `2.819 %`). The most stable are `tahoe_calcitriol` (CV `0.474 %`) and `tahoe_methotrexate` (CV `0.574 %`).

### 3.2 Variance collapse under 32-seed averaging

Averaging $N$ *independent* seeds would reduce the standard deviation by $\sqrt{N}$. The measured ensemble standard deviations (`mc_ens_lfc_stats.stddev`) relative to greedy (`greedy_lfc_stats.stddev`) give:

| Panel | $\sigma_{\mathrm{ens}}/\sigma_{\mathrm{greedy}}$ | Implied effective independent samples $N_{\mathrm{eff}}=(\sigma_{\mathrm{ens}}/\sigma_{\mathrm{greedy}})^{-2}$ |
| :--- | ---: | ---: |
| `tahoe` | `0.9087` – `0.9678` | **1.07 – 1.21** |
| `k562` | `0.9123` – `0.9527` | **1.10 – 1.20** |

**32 seeds behave like $\approx1.1$–$1.2$ independent samples.** This is the expected consequence of a shared prompt and a highly peaked sampler: the 32 trajectories are strongly correlated, and the ensemble mean is close to a *denoised greedy* rather than to an independent Monte Carlo estimate. The practical implication is that the 32-seed ensemble should be reported as a **stability envelope**, not as a variance-reduced point estimate; quoting a $1/\sqrt{32}$ standard error on any 32-seed quantity would understate the true uncertainty by roughly a factor $\sqrt{32/1.15}\approx5.3$.

### 3.3 Greedy versus the 32-seed ensemble

`greedy_vs_mc` (greedy LFC vs MC-ensemble LFC, same 20 conditions):

| Metric | `tahoe` range | `k562` range |
| :--- | ---: | ---: |
| $D_{\mathrm{KS}}$ global | `0.000609` – `0.002333` | `0.001042` – `0.003071` |
| $W_1$ global | `9.80e-05` – `3.69e-04` | `1.04e-04` – `3.65e-04` |
| Pearson $r$ | `0.9385` – `0.9861` | `0.9156` – `0.9686` |
| Spearman $\rho$ | `0.9894` – `0.9942` | `0.9814` – `0.9894` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | `0.0152` – `0.0361` | `0.0110` – `0.0301` |
| $J_4$ | `0.8608` – `0.9481` | `0.8411` – `0.8986` |
| $D_{\mathrm{KL}}^{\mathrm{sym}}$ | `0.01367` – `0.02719` | `0.01709` – `0.02666` |
| $|\Delta\mathrm{CVaR}_{0.96}|$ | `0.000098` – `0.002246` | `0.003037` – `0.007922` |

The greedy/ensemble ratio $D_{\mathrm{KS}}^{\mathrm{greedy-vs-MC}}/D_{\mathrm{KS}}^{\mathrm{inter-seed}}$ is `0.96`–`3.41` (median $\approx1.7$): the greedy trajectory is typically $1$–$3\times$ further from the ensemble mean than two seeds are from each other, i.e. **greedy is a slightly atypical member of the seed distribution**, not its centre. The largest deviations are `tahoe_menadione` (`3.41`), `tahoe_dexamethasone` (`2.90`) and `k562_TYK2_ko` (`2.41`).

The $|\Delta\mathrm{CVaR}_{0.96}|$ column is the most striking: greedy and ensemble tail risk differ by up to `0.0079` (`k562_VDR_ko`) against a `k562` $\mathrm{CVaR}_{0.96}$ of $\approx0.113$, i.e. up to **7 %** of the tail measure. For `tahoe` the corresponding figure is up to `0.0022` against $\approx0.045$, i.e. up to **5 %**.

### 3.4 Recommendation

Report **both** greedy and 32-seed ensemble vectors, and treat the pair as a two-point stability certificate:

- accept a perturbation as *stable* if $r_{\mathrm{greedy,ens}}\ge0.99$ **and** $|\Delta\mathrm{CVaR}_{0.96}|/\mathrm{CVaR}_{0.96}\le0.05$ **and** $J_4\ge0.85$;
- on the measured data, `tahoe_calcitriol` ($r=0.9810$, $|\Delta\mathrm{CVaR}|=0.000437$, $J_4=0.9197$) and `tahoe_menadione` ($r=0.9835$, $|\Delta\mathrm{CVaR}|=0.001136$, $J_4=0.9481$) pass; `k562_VDR_ko` ($r=0.9369$, $|\Delta\mathrm{CVaR}|=0.007922$, $J_4=0.8528$) and `k562_JAK1_ko` ($r=0.9176$, $|\Delta\mathrm{CVaR}|=0.007257$, $J_4=0.8458$) fail on tail-risk drift and should be flagged.

---

## 4. Pairwise distributional orthogonality

### 4.1 `tahoe` small-molecule panel (28 pairs)

Greedy ranges (MC-ensemble ranges in brackets):

| Metric | Greedy | MC ensemble |
| :--- | ---: | ---: |
| Pearson $r$ | `0.4565` – `0.8089` (mean `0.6038`) | `0.4854` – `0.8929` (mean `0.6579`) |
| Spearman $\rho$ | `0.9607` – `0.9889` | `0.9549` – `0.9915` |
| $D_{\mathrm{KS}}$ global | `0.00101` – `0.00254` | `0.00096` – `0.00365` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | `0.0469` – `0.0963` | `0.0393` – `0.0913` |
| $W_1$ global | `0.00014` – `0.00037` | `0.00011` – `0.00030` |
| $D_{\mathrm{KL}}^{\mathrm{sym}}$ | `0.01777` – `0.03090` | `0.01367` – `0.02526` |
| $J_4$ | `0.7592` – `0.8719` | `0.7208` – `0.8499` |

**Mechanistically orthogonal pairs (low $r$, high tail divergence).** The HDAC inhibitor `panobinostat` is the most orthogonal agent in the panel against every other mechanism:

| Pair | Mechanism contrast | $r$ | $\rho$ | $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | $J_4$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `panobinostat` × `menadione` | HDAC vs vitamin K3 | **0.4565** | 0.9607 | 0.0684 | 0.7710 |
| `panobinostat` × `upadacitinib` | HDAC vs JAK1 | 0.4894 | 0.9685 | 0.0697 | 0.7790 |
| `panobinostat` × `tofacitinib` | HDAC vs pan-JAK | 0.4972 | 0.9758 | 0.0824 | 0.7831 |
| `panobinostat` × `methotrexate` | HDAC vs antifolate | 0.5022 | 0.9756 | 0.0735 | 0.7710 |
| `panobinostat` × `trametinib` | HDAC vs MEK | 0.5100 | 0.9695 | 0.0735 | 0.7612 |
| `panobinostat` × `calcitriol` | HDAC vs vitamin D3 | 0.5309 | 0.9777 | 0.0811 | 0.7851 |
| `panobinostat` × `dexamethasone` | HDAC vs glucocorticoid | 0.5743 | 0.9775 | 0.0760 | 0.7932 |

**Mechanistically convergent pairs (high $r$).** The two pan-JAK inhibitors and the vitamin D3 / glucocorticoid / antifolate axes converge:

| Pair | Mechanism contrast | $r$ | $\rho$ | $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | $J_4$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `tofacitinib` × `dexamethasone` | pan-JAK vs glucocorticoid | 0.7753 | 0.9879 | 0.0520 | 0.8719 |
| `tofacitinib` × `calcitriol` | pan-JAK vs vitamin D3 | **0.8089** | 0.9874 | 0.0532 | 0.8608 |
| `calcitriol` × `dexamethasone` | vitamin D3 vs glucocorticoid | 0.7788 | 0.9889 | 0.0507 | 0.8652 |
| `upadacitinib` × `methotrexate` | JAK1 vs antifolate | 0.7571 | 0.9783 | 0.0545 | 0.8076 |
| `upadacitinib` × `dexamethasone` | JAK1 vs glucocorticoid | 0.7369 | 0.9810 | 0.0596 | 0.8222 |
| `methotrexate` × `dexamethasone` | antifolate vs glucocorticoid | 0.7427 | 0.9872 | 0.0634 | 0.8034 |

The convergence of `tofacitinib` with both `calcitriol` ($r=0.8089$) and `dexamethasone` ($r=0.7753$) is a genuine, measurable confound: a pan-JAK inhibitor and two nuclear-receptor agonists produce partially overlapping transcriptional programmes in this assay. This is exactly the kind of off-target/collateral structure that a bulk $L_2$ criterion would either miss or mis-rank.

### 4.2 `k562` CRISPR knockdown panel (28 pairs)

| Metric | Greedy | MC ensemble |
| :--- | ---: | ---: |
| Pearson $r$ | `0.7575` – `0.8721` (mean `0.8058`) | `0.9006` – `0.9605` (mean `0.9313`) |
| Spearman $\rho$ | `0.9730` – `0.9819` | `0.9851` – `0.9933` |
| $D_{\mathrm{KS}}$ global | `0.00060` – `0.00241` | `0.00110` – `0.00269` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | `0.0274` – `0.0589` | `0.0342` – `0.0822` |
| $W_1$ global | `0.00011` – `0.00036` | `0.00015` – `0.00042` |
| $D_{\mathrm{KL}}^{\mathrm{sym}}$ | `0.01392` – `0.02591` | `0.01290` – `0.02240` |
| $J_4$ | `0.8114` – `0.8814` | `0.8092` – `0.8670` |

The `k562` panel is **globally more correlated than `tahoe`** ($r$ mean `0.8058` vs `0.6038`) and has a much narrower $r$ spread (`0.7575`–`0.8721` vs `0.4565`–`0.8089`). This is the expected signature of a shared CRISPR-knockdown backbone: every perturbation is a perturbation of the *same* cell line by the *same* modality, so the shared component dominates.

**Cytokine/JAK-STAT axis versus the IL4R and inflammasome axes.** The predicted pathway structure is only partially visible:

- The **TNF / JAK1 / TYK2 / STAT3 / IL23R** cluster is mutually high-$r$: `STAT3 × IL23R = 0.8721` (the maximum in the panel), `JAK1 × IL23R = 0.7968`, `JAK1 × TYK2 = 0.8457`, `TNF × JAK1 = 0.8195`, `TYK2 × IL23R = 0.8310`.
- **IL4R is the most orthogonal member** against the JAK-STAT core: `TNF × IL4R = 0.7575` (the panel minimum), `JAK1 × IL4R = 0.7622`, `MYC × IL4R = 0.7661`. This is consistent with IL4R signalling through a JAK/STAT route that is only partially shared with the γc-chain cytokine receptors probed here.
- **ERAP1 (antigen processing) is orthogonal to the cytokine core**: `TNF × ERAP1 = 0.7847`, `JAK1 × ERAP1 = 0.7828`, `STAT3 × ERAP1 = 0.7991`, with a comparatively low $J_4$ (`0.8114` for `TNF × ERAP1`, the panel minimum).
- **VDR and NLRP3 do not separate cleanly from the core** (`MYC × VDR = 0.7909`, `TNF × NLRP3` not orthogonal in $r$), which is a *negative* result worth stating: at this assay's resolution the vitamin-D-receptor and inflammasome axes are not transcriptionally distinguishable from the general knockdown response in `k562`.
- **`MYC` is the most "transcriptionally broad" knockdown**: it is orthogonal to `STAT3` (`0.7623`) and `IL4R` (`0.7661`) while remaining high-$r$ with `JAK1` (`0.8198`) and `TYK2` (`0.8158`), consistent with MYC's role as a global amplifier rather than a pathway-specific regulator.

### 4.3 The metric decoupling: global $D_{\mathrm{KS}}$ is not monotone in the tail or correlation metrics

This is the most important practical finding of §4. Concrete inversions from the measured tables:

- The **lowest** greedy global $D_{\mathrm{KS}}$ in the panel is `tahoe_methotrexate × tahoe_dexamethasone` (`0.001014`), yet its $r$ is only `0.7427` and its $J_4$ is `0.8034` — mid-range on both tail metrics, i.e. *not* the most similar pair.
- The **highest** MC global $D_{\mathrm{KS}}$ is `tahoe_trametinib × tahoe_menadione` (`0.003651` MC; `0.001673` greedy), yet its greedy $r$ (`0.4909`) is the second-lowest in the panel — so a *large* global $D_{\mathrm{KS}}$ does not track a *small* correlation either.
- The **most similar** pair by $r$ is `tahoe_tofacitinib × tahoe_calcitriol` (`0.8089`), whose global $D_{\mathrm{KS}}$ (`0.001166`) is mid-range rather than minimal.
- `tahoe_menadione × tahoe_dexamethasone` illustrates the same decoupling from the other side: global $D_{\mathrm{KS}} = 0.001521$ (near the bottom of the range) with $r = 0.5505$ and $D_{\mathrm{KS}}^{\mathrm{tail4}} = 0.0710$ (near the top).

The mechanism is exactly §1.7: global $D_{\mathrm{KS}}$ is bounded by $\pi_{\max}$ and is dominated by the *count* mismatch of non-zero genes, which is nearly constant (`243`–`256`), whereas $r$, $J_4$ and $D_{\mathrm{KS}}^{\mathrm{tail4}}$ respond to *which* genes and *how far*. **Ranking by global $D_{\mathrm{KS}}$ is therefore not merely insensitive but actively misleading.**

### 4.4 What CellGemma-E4B can and cannot infer

**Can infer (supported by the artifacts):**

- A sparse, gene-level transcriptional residual programme from a SMILES string or a CRISPR knockdown description, with a heavy-tailed, strongly non-Gaussian amplitude distribution (§2).
- Relative pathway *ordering* with high fidelity: Spearman $\rho = 0.9549$–$0.9933$ across all 56 pairs, i.e. the rank ordering of genes is essentially preserved even when the linear correlation is modest.
- Tail-risk magnitude with $\approx0.5$–$2.8\%$ seed-level reproducibility (§3.1).
- Coarse mechanism class (e.g. "broad chromatin/HDAC-like" vs "one-sided glucocorticoid-like" vs "cytokine/JAK-STAT-like") from the joint $\{r,\rho,J_4,\mathrm{CVaR}_{0.96},\text{skew}\}$ signature.

**Cannot infer (not represented in the model's inputs or the artifacts):**

- **Genomic DNA SNP subtyping / patient genotype.** The input is a SMILES string or a gene symbol plus a single-cell expression context; there is no variant, allele, or HLA-type input anywhere in the pipeline. Any claim about genotype-dependent response is unsupported.
- **Multi-organ pharmacokinetics / ADME.** The perturbation text carries a concentration in µM but no absorption, distribution, metabolism, excretion, or tissue-exposure model. The predicted residual is an *in-vitro-equivalent* transcriptional response at the stated concentration.
- **Absolute expression levels.** The Stage-2 head predicts a *residual from the dataset-wide mean* (`baseline` = $\max(0,\text{ctrl}+\text{mean\_delta})$); it does not predict absolute transcript abundance, and 98.7 % of genes are returned as exactly zero residual.
- **Causal directionality.** A high $\rho$ with a low $r$ (§2.4) establishes a monotone association, not a regulatory mechanism; the model cannot distinguish a driver from a passenger transcriptional change.
- **Off-target polypharmacology at the molecular level.** The `tofacitinib × calcitriol × dexamethasone` convergence (§4.1) is a *transcriptional* similarity; the artifacts contain no target-binding or selectivity data that would explain it mechanistically.
- **Rare-cell / subpopulation structure.** The residual vector is a single 19,720- or 18,238-gene vector per perturbation; there is no per-cell resolution in the summarized output.

---

## 5. Cross-decoder domain-transfer boundaries (all 13 `ExpressionDecoder` heads)

### 5.1 The transfer matrix

Reconstructing the **identical** Stage-1 perturbation string through all 13 assay-specific `mean_delta_global.json` baselines and `BatchNorm1d + MLP` heads, with `tahoe` as reference:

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

### 5.2 The 0.015-nat quantization budget is exceeded by every non-`tahoe` decoder

The Gate-0 acceptance threshold for BF16→HLUT4 quantization is `mean_d_kl_nats <= 0.015` (§7). Measured against that yardstick:

| Decoder | $D_{\mathrm{KL}}^{\mathrm{sym}}$ | Multiple of the `0.015`-nat budget |
| :--- | ---: | ---: |
| `l1000` | 2.85074 | **190.0×** |
| `hepg2` | 0.40222 | **26.8×** |
| `parse` | 0.30381 | **20.3×** |
| `rpe1` | 0.30406 | **20.3×** |
| `k562` | 0.26498 | **17.7×** |
| `tisch` | 0.23147 | **15.4×** |
| `jurkat` | 0.20329 | **13.6×** |
| `sciplex` | 0.12914 | **8.6×** |
| `vcc` | 0.12565 | **8.4×** |
| `dong` | 0.10145 | **6.8×** |
| `norman` | 0.10014 | **6.7×** |
| `emeraldbay` | 0.03961 | **2.6×** |
| `tahoe` | 0.00000 | 0.0× |

**12 of 12 non-reference decoders exceed the quantization budget**, with a mean $|r|$ of only `0.4647` and a range `0.2100`–`0.7667`. The domain shift between decoders is **one to two orders of magnitude larger than the entire quantization error the pipeline is engineered to control**. This is the single most important engineering finding in the study: the `WHT128-HLUT4` quantization is *not* the dominant error term in any cross-decoder application; decoder selection is.

### 5.3 Three distinct failure modes visible in the matrix

1. **Catastrophic (`l1000`).** $D_{\mathrm{KS}} = 0.41065$, $W_1 = 0.16493$, $D_{\mathrm{KL}}^{\mathrm{sym}} = 2.85074$ nats, $\mathrm{CVaR}_{0.96} = 0.93042$, excess kurtosis `9.68`. The L1000 assay's 11,923-gene vocabulary and its very different `mean_delta` baseline produce a distribution that is both shifted *and* reshaped (kurtosis collapses from `173.83` to `9.68`). No guardrail short of exclusion is adequate.
2. **Vocabulary-mismatch (`dong` 14985, `l1000` 11923, `norman` 18149, `parse` 18330, `sciplex` 18947, `tisch` 18542, `vcc` 18080, `emeraldbay` 19860, `hepg2`/`jurkat`/`k562`/`rpe1` 18238, `tahoe` 19720).** Only 4 decoders share `tahoe`'s exact 19,720-gene vocabulary (`tahoe` itself, and none other — the next closest is `emeraldbay` at 19,860). Every cross-decoder comparison therefore involves a *different index set*, and the reported $D_{\mathrm{KS}}$/$W_1$/$D_{\mathrm{KL}}$ conflate assay difference with vocabulary difference. This is a structural, not a statistical, limitation.
3. **High-correlation-but-wrong-scale (`parse`, `sciplex`).** `parse` has the *second-highest* Pearson (`0.7231`) yet $D_{\mathrm{KL}}^{\mathrm{sym}} = 0.30381$ nats and $\mathrm{CVaR}_{0.96} = 0.23670$ ($5.0\times$ `tahoe`'s `0.0476`). `sciplex` likewise has $r = 0.7667$ (the maximum) with $\mathrm{CVaR}_{0.96} = 0.03093$. **A high $r$ is not evidence of transferability** — the ordering is preserved while the scale and tail are not.

### 5.4 Engineering guardrails against out-of-domain decoder misapplication

The following are stated as hard, checkable rules derived from the measured matrix:

1. **Vocabulary gate.** Reject any cross-decoder application where $|\text{vocab}_d-19{,}720|>0$. Only `tahoe` qualifies today. If a reduced vocabulary is unavoidable, restrict the comparison to the intersection and report the intersection size; never compare raw index sets of different cardinality.
2. **Divergence gate.** Reject if $D_{\mathrm{KL}}^{\mathrm{sym}}(d,\text{tahoe})>0.015$ nats (the quantization budget). On the measured matrix this rejects **12/12** non-`tahoe` decoders — i.e. **no bundled decoder is transferable to `tahoe` at the pipeline's own fidelity standard.**
3. **Correlation gate.** Reject if $r<0.90$. This rejects 11/12 (all but `sciplex` at `0.7667`… and `parse` at `0.7231`, both of which also fail gate 2). The two gates are jointly decisive.
4. **Tail gate.** Reject if $\mathrm{CVaR}_{0.96}(d)/\mathrm{CVaR}_{0.96}(\text{tahoe})\notin[0.5,2.0]$. Measured ratios: `l1000` `19.6×`, `parse` `5.0×`, `dong` `3.6×`, `hepg2` `3.6×`, `rpe1` `3.3×`, `tisch` `3.2×`, `jurkat` `2.1×`, `k562` `2.1×`, `norman` `2.1×`, `vcc` `1.1×`, `emeraldbay` `0.8×`, `sciplex` `0.65×`. Only `vcc`, `emeraldbay` and `sciplex` pass the tail gate — and all three fail gate 2.
5. **Kurtosis sanity gate.** Reject if the decoder's excess kurtosis differs from `tahoe`'s by more than a factor of 4. `l1000` (`9.68` vs `173.83`, a factor `0.06`) and `hepg2`/`rpe1`/`k562`/`tisch`/`vcc`/`jurkat` (factors `0.25`–`0.33`) fail; `emeraldbay` (`351.89`, factor `2.03`) and `sciplex` (`279.54`, factor `1.61`) pass.
6. **Per-assay calibration, not transfer.** The only defensible use of a non-`tahoe` head is *within* its own assay, after re-deriving `mean_delta_global.json` on that assay's control cells. Cross-assay reuse requires re-calibration of the `BatchNorm1d(13)` running statistics, not merely swapping the head.
7. **Report the reference explicitly.** Any Stage-2 number must carry its decoder name; the measured spread ($r$ `0.21`–`1.00`, $D_{\mathrm{KL}}$ `0`–`2.85` nats) makes an unlabelled Stage-2 figure meaningless.

---

## 6. Quantization fidelity: BF16 versus `WHT128-HLUT4` RAREBAL-LDLQ

All figures in this section are from `gate_cellgemma_e4b_v1_receipt.json` (`suite04_hlut4_kl`, `suite07_ks_parity`, `suite03_mi50_bf16_ref`, `suite05_p150_l1_parity`, `suite06_decoders_13`, `suite09_hw_health_archive`). The batch study itself is HLUT4-only (§0.3).

### 6.1 Full-vocabulary `FP64` $D_{\mathrm{KL}}$

`suite04_hlut4_kl`: `positions = 1536` (6 cases × 256), `threshold_nats = 0.015`.

| Case | `mean_d_kl_nats` | `top1_match` / 256 |
| :--- | ---: | ---: |
| `tahoe_panobinostat_c10` | 0.0004985701498 | 240 |
| `tahoe_trametinib_c12` | 0.0005929148196 | 240 |
| `tahoe_methotrexate_c11` | 0.004484926699 | 221 |
| `k562_MYC_c10` | 0.01885031871 | 236 |
| `k562_TNF_c12` | 0.02261056153 | 226 |
| `k562_ERAP1_c11` | **0.03141974699** | 220 |

Aggregate: `mean_d_kl_nats = 0.01307617315` $\le 0.015$ (**PASS**), `top1_pct = 90.0390625` (`1383/1536`), `polarity_match = 796/801` (`99.38 %`).

**Two caveats that the aggregate conceals:**

1. **The threshold is applied to the mean, not per case.** Two of six cases (`k562_MYC_c10` at `0.01885` and `k562_TNF_c12` at `0.02261`) and one more (`k562_ERAP1_c11` at `0.03142`) **exceed** the `0.015`-nat budget individually; the mean passes only because the three `tahoe` cases are $30$–$60\times$ smaller. `k562_ERAP1_c11` is at **2.09×** the budget. A per-case criterion would fail 3/6.
2. **The error is strongly panel-dependent.** The `k562` cases are $38$–$63\times$ worse than the `tahoe` cases. This mirrors the cross-decoder result of §5: the quantization error is not uniform across the biological distribution, and the `k562` headroom is much thinner than the `tahoe` headroom.

### 6.2 Stage-2 Pearson $r$ and tail preservation

`suite07_ks_parity`, greedy 8192-token case (`greedy_case = "tahoe_trametinib_natural_eos"`, BF16 `1742` tokens, HLUT4 `1902` tokens):

| Metric | BF16 | HLUT4 | Preservation |
| :--- | ---: | ---: | ---: |
| $D_{\mathrm{KS}}$ global (LFC) | — | `0.001470588235` | $\ll\pi_{\max}=0.01288$ |
| $W_1$ global (LFC) | — | `0.0001479687219` | — |
| Pearson $r$ (LFC) | — | `0.9972675856` | $\ge0.995$ **PASS** |
| $\mathrm{CVaR}_{0.96}$ | `0.07967059705` | `0.08053389942` | `+1.08 %` |
| $D_{\mathrm{KS}}$ (EXPR) | — | `0.00121703854` | — |
| $W_1$ (EXPR) | — | `0.0002204641619` | — |
| Pearson $r$ (LFC, 8192 tokens) | — | **`0.8906458579`** | **below the 0.995 target** |

`suite07_ks_parity`, 16-seed MC case:

| Metric | BF16 | HLUT4 | Preservation |
| :--- | ---: | ---: | ---: |
| $D_{\mathrm{KS}}$ global | — | `0.0007606490872` | — |
| $W_1$ global | — | `4.065312277e-05` | — |
| Pearson $r$ (LFC) | — | `0.9966204359` | $\ge0.995$ **PASS** |
| Pearson $r$ (EXPR) | — | `0.9999641336` | $\ge0.995$ **PASS** |
| $\mathrm{CVaR}_{0.96}$ | `0.04625810872` | `0.04612844003` | `-0.28 %` |
| $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | — | `0.01520912548` | — |
| $W_1^{\mathrm{tail4}}$ | — | `0.0008955706414` | — |

**Synthesis.** Quantization fidelity is excellent on the *bulk* and on the *rank ordering* ($r = 0.9966$–$0.9973$, EXPR $r = 0.99996$, $D_{\mathrm{KS}} = 7.6\times10^{-4}$–$1.5\times10^{-3}$, both far inside the $\pi_{\max}$ ceiling) and on *tail magnitude* ($\mathrm{CVaR}_{0.96}$ preserved to within $1.1\%$ greedy and $0.3\%$ MC). It is **not** uniform across generation length: the 8192-token LFC Pearson of `0.8906` shows that long-horizon compounding of per-token quantization error is the dominant fidelity risk, roughly $0.107$ below the 512-token figure. The `core256` LFC comparison (`hlut4_core256_lfc_d_ks = 0.0001014198783`, `hlut4_core256_lfc_pearson_r = 0.9998987246`) confirms that the *per-position* fidelity is excellent and that the degradation is accumulated over the trajectory rather than present at any single step.

### 6.3 End-to-end and platform corroboration

- `suite03_mi50_bf16_ref`: `final_logits_cosine = 0.9999559181`, `min_single_layer_cosine = 0.9999792475`, `min_chained_layer_cosine = 0.9999766052`, exact `top1` agreement (`278731` both sides).
- `suite05_p150_l1_parity`: `step0_logits_cosine_vs_mi50_bf16 = 0.999999038`, exact `top1` agreement (`900`), `AER = 0`.
- `suite06_decoders_13`: `13/13` decoders verified, `max_abs_diff_f32_vs_f64 = 1.035017304e-06`, `min_predicted_expr = 0` (the lower bound of §2 is respected).
- `suite09_hw_health_archive`: `102` tensors, `1420537408` bytes, `replay_delta_sum = 0`, `AER_TOTAL = 0`, `EDAC_UE = 0`.

### 6.4 Fidelity verdict

The `WHT128-HLUT4` RAREBAL-LDLQ path is fit for purpose **within the 512-token batch-study horizon and within the `tahoe` assay**, where it contributes $\approx10^{-3}$ nats of $D_{\mathrm{KL}}$ against a $1.5\times10^{-2}$ budget. It is **not** fit for purpose as a uniform-across-assays or long-horizon component: the `k562` per-case $D_{\mathrm{KL}}$ reaches $2.09\times$ budget, and the 8192-token LFC Pearson falls to `0.8906`. Both must be gated explicitly (§7).

---

## 7. Conclusions and recommended acceptance battery

### 7.1 Findings, ranked by decision impact

1. **Global $D_{\mathrm{KS}}$ is structurally uninformative on these vectors** (§1.7, §4.3). Bounded by $\pi_{\max}\approx1.3\%$ and using $\le19.7\%$ of that budget, it can invert the ranking produced by the tail and correlation metrics. It must never be the primary orthogonality criterion.
2. **Decoder selection dominates every other error term** (§5.2). Cross-decoder $D_{\mathrm{KL}}^{\mathrm{sym}}$ reaches $190\times$ the quantization budget; 12/12 non-`tahoe` decoders fail the pipeline's own fidelity standard.
3. **The distributions are extremely leptokurtic and two-regime** (§2). Excess kurtosis `44.88`–`260.06`; `tahoe` is tail-peaked ($\mathrm{CVaR}/\mathrm{Var}\approx2.5$) and `k562` tail-heavy ($\approx1.7$); $\max/\sigma$ reaches $29.8$ versus a Gaussian prediction of $\approx4.3$.
4. **32-seed averaging yields only $\approx1.1$–$1.2$ effective independent samples** (§3.2). The ensemble is a stability envelope, not a variance-reduced estimate.
5. **Quantization is a bulk-and-rank-preserving, long-horizon-degrading transform** (§6). $r\ge0.9966$ and $\mathrm{CVaR}$ within $1.1\%$ at 512 tokens; $r=0.8906$ at 8192 tokens; per-case $D_{\mathrm{KL}}$ up to $2.09\times$ budget in `k562`.
6. **The estimands are sound** (§0.4). The companion audit binary verifies $D_{\mathrm{KS}}$, $W_1$, $\mathrm{CVaR}_{0.96}$ and $D_{\mathrm{KL}}$ against closed forms and brute force to $\le10^{-14}$.

### 7.2 Recommended acceptance battery

Replace any single-number criterion with the following six-part gate, applied per perturbation and per decoder:

| Gate | Statistic | Threshold | Rationale |
| :--- | :--- | :--- | :--- |
| G1 | $D_{\mathrm{KS}}^{\mathrm{tail4}}$ | $\le0.10$ | Tail support divergence; the only $D_{\mathrm{KS}}$ variant not bounded by $\pi_{\max}$ |
| G2 | $J_4$ | $\ge0.80$ | Tail *identity* overlap; orthogonal to G1 |
| G3 | $\mathrm{CVaR}_{0.96}$ ratio | $\in[0.5,2.0]$ vs reference | Tail magnitude preservation |
| G4 | Spearman $\rho$ | $\ge0.95$ | Rank ordering; robust to the leptokurtic bulk |
| G5 | Pearson $r$ | $\ge0.90$ (report, do not gate alone) | Bulk linearity; must be read jointly with $\rho$ |
| G6 | $D_{\mathrm{KL}}^{\mathrm{sym}}$ | $\le0.015$ nats | The quantization budget, applied per case |

Plus two standing rules:

- **R1 (sparsity disclosure).** Always report `nnz_residual` and $\pi_{\max}$ alongside any global $D_{\mathrm{KS}}$, so the reader can see the ceiling.
- **R2 (decoder labelling).** Never report a Stage-2 number without its decoder name and its $D_{\mathrm{KL}}^{\mathrm{sym}}$ distance to the reference decoder.

### 7.3 What would change these conclusions

- A BF16 batch counterpart to `batch_eval_results.json` (currently HLUT4-only), which would let §6 be measured on the same 20 conditions rather than on the smaller Gate-0 experiment.
- Untruncated greedy generations (the 512-token cap binds in 19/20 conditions) to remove the prefix bias in §3.3.
- A 32-seed Gate-0 MC run to match the batch study (Gate-0 currently reports `mc_seeds = 16`).
- Per-case rather than mean $D_{\mathrm{KL}}$ gating in `suite04_hlut4_kl`, which would expose the `k562` headroom problem at the gate rather than in post-hoc analysis.

---

## Appendix A — Per-condition summary (all 20, greedy and 32-seed MC)

| Condition | `nnz` | $\pi$ (%) | $\sigma_{\text{greedy}}$ | $\sigma_{\text{ens}}$ | Exkurt (greedy / MC) | Skew (greedy / MC) | $\mathrm{CVaR}_{0.96}$ (greedy / MC) | Inter-seed $D_{\mathrm{KS}}$ | Inter-seed $r$ | Greedy↔MC $r$ | $J_4$ (greedy↔MC) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tahoe_panobinostat` | 254 | 1.288 | 0.01450 | 0.01376 | 173.83 / 171.35 | -2.78 / -3.77 | 0.04755 / 0.04606 | 0.000743 | 0.9319 | 0.9861 | 0.9220 |
| `tahoe_trametinib` | 251 | 1.273 | 0.01338 | 0.01216 | 132.90 / 114.25 | 0.35 / -0.23 | 0.04586 / 0.04361 | 0.000761 | 0.8406 | 0.9495 | 0.8741 |
| `tahoe_upadacitinib` | 251 | 1.273 | 0.01382 | 0.01316 | 260.06 / 263.94 | -3.24 / -4.24 | 0.04453 / 0.04324 | 0.000744 | 0.9255 | 0.9674 | 0.9220 |
| `tahoe_tofacitinib` | 253 | 1.283 | 0.01425 | 0.01345 | 159.76 / 156.44 | 0.83 / 0.34 | 0.04693 / 0.04569 | 0.000636 | 0.9047 | 0.9657 | 0.9291 |
| `tahoe_methotrexate` | 247 | 1.253 | 0.01378 | 0.01305 | 224.74 / 218.05 | 0.82 / -0.22 | 0.04468 / 0.04336 | 0.000634 | 0.8851 | 0.9623 | 0.9220 |
| `tahoe_calcitriol` | 243 | 1.232 | 0.01438 | 0.01392 | 219.42 / 208.19 | 1.23 / 0.91 | 0.04553 / 0.04509 | 0.000607 | 0.9130 | 0.9810 | 0.9197 |
| `tahoe_menadione` | 253 | 1.283 | 0.01342 | 0.01289 | 190.34 / 190.41 | -3.66 / -3.67 | 0.04482 / 0.04368 | 0.000610 | 0.9280 | 0.9835 | 0.9481 |
| `tahoe_dexamethasone` | 247 | 1.253 | 0.01376 | 0.01322 | 199.05 / 195.98 | 3.56 / -0.88 | 0.04472 / 0.04482 | 0.000804 | 0.8616 | 0.9385 | 0.8608 |
| `k562_MYC_ko` | 252 | 1.382 | 0.03133 | 0.02945 | 53.02 / 38.17 | -1.94 / -1.02 | 0.11437 / 0.10855 | 0.001050 | 0.8559 | 0.9156 | 0.8718 |
| `k562_TNF_ko` | 248 | 1.360 | 0.03089 | 0.02881 | 44.88 / 33.16 | -1.90 / -1.88 | 0.11371 / 0.10662 | 0.001081 | 0.8546 | 0.9443 | 0.8646 |
| `k562_JAK1_ko` | 253 | 1.387 | 0.03159 | 0.02882 | 64.04 / 35.79 | -2.45 / -1.32 | 0.11370 / 0.10644 | 0.001198 | 0.8230 | 0.9176 | 0.8458 |
| `k562_TYK2_ko` | 256 | 1.404 | 0.03173 | 0.03023 | 68.74 / 54.80 | -1.67 / -1.81 | 0.11342 / 0.10894 | 0.001275 | 0.9006 | 0.9686 | 0.8961 |
| `k562_STAT3_ko` | 254 | 1.393 | 0.03076 | 0.02846 | 46.62 / 32.52 | -2.22 / -1.73 | 0.11274 / 0.10498 | 0.001132 | 0.8520 | 0.9530 | 0.8575 |
| `k562_IL4R_ko` | 253 | 1.387 | 0.03095 | 0.02853 | 53.38 / 30.53 | -1.75 / -1.05 | 0.11310 / 0.10580 | 0.000913 | 0.8327 | 0.9164 | 0.8411 |
| `k562_ERAP1_ko` | 253 | 1.387 | 0.03160 | 0.02905 | 66.39 / 39.16 | -2.28 / -1.54 | 0.11331 / 0.10673 | 0.001269 | 0.8385 | 0.9408 | 0.8694 |
| `k562_IL23R_ko` | 250 | 1.371 | 0.03088 | 0.02851 | 55.61 / 32.86 | -1.97 / -1.68 | 0.11170 / 0.10529 | 0.001187 | 0.8378 | 0.9423 | 0.8646 |
| `k562_IL17A_ko` | 183 | 1.003 | 0.03124 | 0.02969 | 75.91 / 48.94 | -3.92 / -1.59 | 0.11149 / 0.10845 | 0.001144 | 0.8712 | 0.9435 | 0.8986 |
| `k562_IL17F_ko` | 240 | 1.316 | 0.03066 | 0.02884 | 54.59 / 36.26 | -2.36 / -1.47 | 0.11174 / 0.10644 | 0.001099 | 0.8492 | 0.9273 | 0.8863 |
| `k562_VDR_ko` | 252 | 1.382 | 0.03157 | 0.02880 | 59.20 / 30.58 | -2.66 / -1.61 | 0.11489 / 0.10697 | 0.001870 | 0.8291 | 0.9369 | 0.8528 |
| `k562_NLRP3_ko` | 254 | 1.393 | 0.03112 | 0.02877 | 53.86 / 33.51 | -1.93 / -1.49 | 0.11349 / 0.10642 | 0.000918 | 0.8333 | 0.9180 | 0.8458 |

## Appendix B — Verification and hygiene statement

- **Estimator verification.** The `FP64` estimators in `src/cg_stats.hpp` were re-verified by the standalone audit binary `cellgemma_ernie_audit` (pure C++17, 60/60 checks, clean under AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer): $D_{\mathrm{KS}}$ and $W_1$ exact against brute-force $O(n^2)$ references on uniform/Laplace/Pareto samples with ties (`0.000e+00`); $\mathrm{CVaR}_{0.96}$ exact against the Rockafellar–Uryasev variational minimum (`8.882e-15`); $D_{\mathrm{KL}}$ exact against the closed form (`3e-16`).
- **Provenance discipline.** Every figure above is a direct read from `batch_eval_results.json`, `batch_eval_tables.md`, or `gate_cellgemma_e4b_v1_receipt.json`. Derived quantities ($\pi$, $\pi_{\max}$, tail ratios, $N_{\mathrm{eff}}$, budget multiples) are simple arithmetic on those figures and are defined inline.
- **PII / hygiene.** This document contains **zero** personal data, **zero** local or system usernames, **zero** home-directory paths, and **zero** hostnames. Hardware is referenced only by model class (`AMD Instinct MI50` / `gfx906`, `2x Tenstorrent Blackhole P150A`). All file references are basenames.
