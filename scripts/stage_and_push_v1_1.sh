#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deterministic Zero-PII v1.1.0-bf16-triad Staging, 10/10 Sanitizer Verification,
# Multi-Endpoint Publishing (Hugging Face + Bare-Metal GitHub + Cloud TPU GitHub),
# and HTTP/2 200 Verification (including 4-page PDF monograph across all 3 endpoints).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
TPU_ROOT="${TPU_ROOT:-/data/cellgemma-e4b-tpu-20261201}"
TAG="${RELEASE_TAG:-v1.1.0-bf16-triad}"

HF_STAGE="/dev/shm/cg_stage_hf_v1_1"
GH_STAGE="/dev/shm/cg_stage_gh_v1_1"
TPU_STAGE="/dev/shm/cg_stage_tpu_v1_1"

PDF_REL="docs/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf"
MD_REL="docs/kolmogorov_distributional_study.md"

DO_PUSH=0
for arg in "$@"; do
  if [[ "$arg" == "--push" ]]; then DO_PUSH=1; fi
done

echo "============================================================"
echo "[STAGE v1.1] Verifying mandatory source deliverables..."
echo "============================================================"
for req in \
  "$ROOT/$PDF_REL" \
  "$ROOT/$MD_REL" \
  "$ROOT/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.svg" \
  "$ROOT/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.pdf" \
  "$ROOT/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.svg" \
  "$ROOT/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.pdf" \
  "$ROOT/docs/figures/fig_svg_03_bf16_triad_silicon_topology.svg" \
  "$ROOT/docs/figures/fig_svg_03_bf16_triad_silicon_topology.pdf" \
  "$ROOT/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.svg" \
  "$ROOT/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.pdf" \
  "$ROOT/artifacts/gate_cellgemma_e4b_v1_1_receipt.json" \
  "$ROOT/artifacts/tpu_v6e_bf16_study_receipt.json" \
  "$ROOT/artifacts/bf16_triad_audit_receipt.json" \
  "$ROOT/artifacts/bf16_vs_hlut4_8192_drift.json" \
  "$ROOT/artifacts/unlimited_svg_plates_receipt.json" \
  "$ROOT/artifacts/cellgemma_e4b_telemetry.png" \
  "$ROOT/weights/cellgemma_e4b_wht128_hlut4.hlut4"; do
  if [[ ! -f "$req" ]]; then
    echo "[STAGE v1.1] ERROR: missing mandatory file: $req" >&2
    exit 1
  fi
done

rm -rf "$HF_STAGE" "$GH_STAGE" "$TPU_STAGE"
mkdir -p "$HF_STAGE/docs/figures" "$HF_STAGE/receipts" "$HF_STAGE/science_skills_grounding" "$HF_STAGE/decoders"
mkdir -p "$GH_STAGE/docs/figures" "$GH_STAGE/artifacts" "$GH_STAGE/science_skills_grounding"
mkdir -p "$TPU_STAGE/docs/figures" "$TPU_STAGE/receipts"

# ------------------------------------------------------------------
# 1. Stage Hugging Face (kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4)
# ------------------------------------------------------------------
echo "[STAGE v1.1] Staging HF tree -> $HF_STAGE"
cp "$ROOT/README_HF.md" "$HF_STAGE/README.md"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/CITATION.cff" "$HF_STAGE/"
cp "$ROOT/upstream/config.json" "$ROOT/upstream/generation_config.json" \
   "$ROOT/upstream/tokenizer.json" "$ROOT/upstream/tokenizer_config.json" \
   "$ROOT/upstream/controls_sample.json" "$ROOT/upstream/kg_sentences.json" "$HF_STAGE/"
cp -a "$ROOT/upstream/decoders/." "$HF_STAGE/decoders/"
cp "$ROOT/weights/cellgemma_e4b_wht128_hlut4.hlut4" "$HF_STAGE/cellgemma_e4b_wht128_hlut4.hlut4"
"$ROOT/bin/cellgemma_pack_spine" \
  --upstream "$ROOT/upstream" \
  --hlut4 "$ROOT/weights/cellgemma_e4b_wht128_hlut4.hlut4" \
  --out "$HF_STAGE/model_spine_bf16.safetensors"
cp "$ROOT/artifacts/cellgemma_e4b_telemetry.png" "$HF_STAGE/cellgemma_e4b_telemetry.png"
cp "$ROOT/$MD_REL" "$HF_STAGE/$MD_REL"
cp "$ROOT/$PDF_REL" "$HF_STAGE/$PDF_REL"
cp "$ROOT/docs/figures/"fig_svg_0*.svg "$ROOT/docs/figures/"fig_svg_0*.pdf "$HF_STAGE/docs/figures/"

# Sanitized science-skills grounding (strictly zero .py files, zero absolute local paths)
for f in structural_metrics.json gtex_alphagenome_grounding.json \
         chembl_pubchem_selectivity.json chembl_pubchem_selectivity.csv \
         clinical_trials_pubmed_records.json \
         fig_pymol_il17a_vs_il17f_dimer.pml fig_pymol_jak1_upadacitinib_pocket.pml fig_pymol_erap1_peptide_channel.pml; do
  if [[ -f "$ROOT/artifacts/science_skills/$f" ]]; then
    sed -e 's|/data/science-skills-gdm/|google-deepmind/science-skills/|g' \
        -e 's|/data/cellgemma-e4b-20261201/|./|g' \
        "$ROOT/artifacts/science_skills/$f" > "$HF_STAGE/science_skills_grounding/$f"
  fi
done
cp "$ROOT/artifacts/science_skills/"fig_pymol_*.png "$HF_STAGE/science_skills_grounding/"

for r in \
  gate_cellgemma_e4b_v1_receipt.json gate_cellgemma_e4b_v1_1_receipt.json \
  gate_cellgemma_e4b_v1_1_run1.json gate_cellgemma_e4b_v1_1_run2.json gate_cellgemma_e4b_v1_1_run3.json \
  batch_eval_results.json batch_eval_bf16_mi50.json batch_eval_bf16_p150a.json batch_eval_hlut4_8192_mi50.json \
  bf16_triad_audit_receipt.json bf16_vs_hlut4_8192_drift.json unlimited_svg_plates_receipt.json \
  pdca14_p150a_hifi2_audit.log pdca15_p150a_hifi4_pre_cb_fix_audit.log \
  tpu_v6e_bf16_study_receipt.json tpu_v6e_bf16_hf_pull.json \
  tpu_v6e-1_receipt.json tpu_v6e-1_receipt_hf_pull.json tpu_v5litepod-1_receipt.json tpu_v5e1_colab_pallas_receipt.json; do
  if [[ -f "$ROOT/artifacts/$r" ]]; then
    cp "$ROOT/artifacts/$r" "$HF_STAGE/receipts/$r"
  fi
done

(cd "$HF_STAGE" && find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt)

# ------------------------------------------------------------------
# 2. Stage Bare-Metal C++ GitHub (bespokeontology/cellgemma-e4b-mi50-p150a)
# ------------------------------------------------------------------
echo "[STAGE v1.1] Staging Bare-Metal GitHub tree -> $GH_STAGE"
cp "$ROOT/README.md" "$ROOT/LICENSE" "$ROOT/NOTICE" "$ROOT/CITATION.cff" "$ROOT/Makefile" "$GH_STAGE/"
if [[ -f "$ROOT/.gitignore" ]]; then cp "$ROOT/.gitignore" "$GH_STAGE/"; fi
for d in src mi50 p150 tools scripts; do
  cp -a "$ROOT/$d" "$GH_STAGE/$d"
done
# Guarantee strictly 0 .py or temporary artifacts in bare-metal C++ tree
find "$GH_STAGE" -type f \( -name '*.py' -o -name '*.pyc' -o -name '*.o' -o -name '*.s' \) -delete
cp "$ROOT/$MD_REL" "$GH_STAGE/$MD_REL"
cp "$ROOT/$PDF_REL" "$GH_STAGE/$PDF_REL"
cp "$ROOT/docs/figures/"fig_svg_0*.svg "$ROOT/docs/figures/"fig_svg_0*.pdf "$GH_STAGE/docs/figures/"
cp "$ROOT/artifacts/cellgemma_e4b_telemetry.png" "$GH_STAGE/artifacts/"
cp "$HF_STAGE/science_skills_grounding/"fig_pymol_*.png "$GH_STAGE/science_skills_grounding/"
cp "$HF_STAGE/science_skills_grounding/"fig_pymol_*.pml "$GH_STAGE/science_skills_grounding/"
cp "$HF_STAGE/receipts/"* "$GH_STAGE/artifacts/"
(cd "$GH_STAGE" && find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt)

# ------------------------------------------------------------------
# 3. Stage Cloud TPU GitHub (bespokeontology/cellgemma-e4b-tpu)
# ------------------------------------------------------------------
echo "[STAGE v1.1] Staging Cloud TPU GitHub tree -> $TPU_STAGE"
cp "$TPU_ROOT/README.md" "$TPU_ROOT/LICENSE" "$TPU_ROOT/NOTICE" "$TPU_ROOT/CITATION.cff" "$TPU_STAGE/"
if [[ -f "$TPU_ROOT/.gitignore" ]]; then cp "$TPU_ROOT/.gitignore" "$TPU_STAGE/"; fi
for d in tpu scripts notebooks; do
  if [[ -d "$TPU_ROOT/$d" ]]; then cp -a "$TPU_ROOT/$d" "$TPU_STAGE/$d"; fi
done
find "$TPU_STAGE" -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
cp "$ROOT/$MD_REL" "$TPU_STAGE/$MD_REL"
cp "$ROOT/$PDF_REL" "$TPU_STAGE/$PDF_REL"
cp "$ROOT/docs/figures/"fig_svg_0*.svg "$ROOT/docs/figures/"fig_svg_0*.pdf "$TPU_STAGE/docs/figures/"
for r in \
  tpu_v6e_bf16_study_receipt.json tpu_v6e_bf16_hf_pull.json \
  tpu_v6e-1_receipt.json tpu_v6e-1_receipt_hf_pull.json \
  tpu_v5litepod-1_receipt.json tpu_v5e1_colab_pallas_receipt.json \
  bf16_triad_audit_receipt.json bf16_vs_hlut4_8192_drift.json \
  pdca14_p150a_hifi2_audit.log pdca15_p150a_hifi4_pre_cb_fix_audit.log \
  gate_cellgemma_e4b_v1_1_receipt.json unlimited_svg_plates_receipt.json; do
  if [[ -f "$ROOT/artifacts/$r" ]]; then cp "$ROOT/artifacts/$r" "$TPU_STAGE/receipts/$r"; fi
done
(cd "$TPU_STAGE" && find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt)

# ------------------------------------------------------------------
# 4. Run Strict 10-Layer Zero-PII Gate on ALL THREE Staged Trees
# ------------------------------------------------------------------
echo "============================================================"
echo "[GATE] Running 10-Layer Zero-PII Verifier across ALL 3 trees"
echo "============================================================"
"$ROOT/bin/cellgemma_sanitize_verifier" "$HF_STAGE" --mode hf
"$ROOT/bin/cellgemma_sanitize_verifier" "$GH_STAGE" --mode github
"$ROOT/bin/cellgemma_sanitize_verifier" "$TPU_STAGE" --mode tpu
echo "[GATE] ALL THREE STAGED TREES PASSED 10/10 ZERO-PII GATE!"

if (( DO_PUSH == 0 )); then
  echo "[STAGE v1.1] Dry-run staging complete. Re-run with --push to publish all 3 endpoints."
  exit 0
fi

# ------------------------------------------------------------------
# 5. Publish Fresh Single-Commit Orphan GitHub Repos + Releases (WITH PDF!)
# ------------------------------------------------------------------
push_github_orphan() {
  local stage_dir="$1"
  local repo_slug="$2"
  local msg="$3"
  local rel_notes="$4"
  shift 4
  local assets=("$@")

  echo "============================================================"
  echo "[GITHUB] Pushing orphan main + tag $TAG -> $repo_slug"
  echo "============================================================"
  (
    cd "$stage_dir"
    rm -rf .git
    git init -b main
    git config user.name "bespokeontology"
    git config user.email "noreply@github.com"
    git add -A
    git commit -m "$msg"
    git tag -f "$TAG"
    git remote add origin "https://github.com/${repo_slug}.git"
    git push --force origin main
    git push --force origin "refs/tags/${TAG}"
  )
  if gh release view "$TAG" -R "$repo_slug" >/dev/null 2>&1; then
    gh release delete "$TAG" -R "$repo_slug" --yes >/dev/null 2>&1 || true
  fi
  gh release create "$TAG" "${assets[@]}" \
    -R "$repo_slug" \
    --title "$TAG" \
    --notes "$rel_notes"

  # Verify HTTP 200 on repo, raw PDF, and release PDF asset!
  for url in \
    "https://github.com/${repo_slug}" \
    "https://github.com/${repo_slug}/blob/main/${PDF_REL}" \
    "https://raw.githubusercontent.com/${repo_slug}/main/${PDF_REL}" \
    "https://github.com/${repo_slug}/releases/download/${TAG}/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf"; do
    code="$(curl -sSL -o /dev/null -w '%{http_code}' -I "$url")"
    echo "  HTTP $code -> $url"
    test "$code" = "200"
  done
}

push_github_orphan "$GH_STAGE" "bespokeontology/cellgemma-e4b-mi50-p150a" \
  "Release $TAG: 100% BF16 Triad (2x Blackhole P150A + 3x MI50), 4 SVG/PDF plates, science-skills grounding, 4-page PDF monograph" \
  "CellGemma-E4B $TAG: 100% lossless BF16 primary inference on 2x Tenstorrent Blackhole P150A & 3x AMD Instinct MI50, 3/3 clean-silicon Gate-0 verification, 4 pure-vector SVG/PDF report plates via :8054 baidu/Unlimited-SVG, google-deepmind/science-skills multi-database grounding, and compiled 4-page Zero-PII PDF monograph (Apache-2.0)." \
  "$GH_STAGE/$PDF_REL" \
  "$GH_STAGE/$MD_REL" \
  "$GH_STAGE/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.svg" \
  "$GH_STAGE/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.pdf" \
  "$GH_STAGE/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.svg" \
  "$GH_STAGE/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.pdf" \
  "$GH_STAGE/docs/figures/fig_svg_03_bf16_triad_silicon_topology.svg" \
  "$GH_STAGE/docs/figures/fig_svg_03_bf16_triad_silicon_topology.pdf" \
  "$GH_STAGE/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.svg" \
  "$GH_STAGE/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.pdf" \
  "$GH_STAGE/artifacts/gate_cellgemma_e4b_v1_1_receipt.json" \
  "$GH_STAGE/artifacts/bf16_triad_audit_receipt.json" \
  "$GH_STAGE/artifacts/bf16_vs_hlut4_8192_drift.json" \
  "$GH_STAGE/SHA256SUMS.txt"

push_github_orphan "$TPU_STAGE" "bespokeontology/cellgemma-e4b-tpu" \
  "Release $TAG: Cloud TPU Trillium v6e 100% BF16 All-HBM study, 4 SVG/PDF plates, 4-page PDF monograph" \
  "CellGemma-E4B $TAG: Cloud TPU Trillium (v6e-1) 100% lossless BF16 All-HBM study (23,761 tok/s M=512 prefill, 103.8 tok/s decode, 927.4 tok/s batched MC32, zero-cache /dev/shm streaming), 3-silicon BF16 triad parity receipts, 4 pure-vector SVG/PDF report plates, and compiled 4-page Zero-PII PDF monograph (Apache-2.0)." \
  "$TPU_STAGE/$PDF_REL" \
  "$TPU_STAGE/$MD_REL" \
  "$TPU_STAGE/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.svg" \
  "$TPU_STAGE/docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.pdf" \
  "$TPU_STAGE/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.svg" \
  "$TPU_STAGE/docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.pdf" \
  "$TPU_STAGE/docs/figures/fig_svg_03_bf16_triad_silicon_topology.svg" \
  "$TPU_STAGE/docs/figures/fig_svg_03_bf16_triad_silicon_topology.pdf" \
  "$TPU_STAGE/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.svg" \
  "$TPU_STAGE/docs/figures/fig_svg_04_13decoder_domain_shift_matrix.pdf" \
  "$TPU_STAGE/receipts/tpu_v6e_bf16_study_receipt.json" \
  "$TPU_STAGE/receipts/bf16_triad_audit_receipt.json" \
  "$TPU_STAGE/receipts/bf16_vs_hlut4_8192_drift.json" \
  "$TPU_STAGE/SHA256SUMS.txt"

# ------------------------------------------------------------------
# 6. Publish Hugging Face (Expects /dev/shm/.hf_tok_cellgemma or HF auth, shreds after!)
# ------------------------------------------------------------------
echo "============================================================"
echo "[HF] Uploading $TAG to kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4"
echo "============================================================"
if [[ ! -f /dev/shm/.hf_tok_cellgemma && -n "${HF_TOK_SRC:-}" && -f "${HF_TOK_SRC}" ]]; then
  cp "${HF_TOK_SRC}" /dev/shm/.hf_tok_cellgemma
  chmod 600 /dev/shm/.hf_tok_cellgemma
fi
HF_TAG="$TAG" bash "$ROOT/scripts/upload_hf_cellgemma.sh" "$HF_STAGE"

echo "============================================================"
echo "[RELEASE v1.1] ALL THREE ENDPOINTS + PDF HTTP/2 200 VERIFIED!"
echo "============================================================"
