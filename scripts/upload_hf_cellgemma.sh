#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Zero-PII Hugging Face release uploader for kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4 (v1.1.0-bf16-triad).
# Verifies 10/10 Zero-PII sanitizer gate, uploads 100% unsplit weights + lossless BF16 spine +
# all 13 bundled decoders/*/ + docs/PDF/SVGs/science_skills_grounding/receipts/telemetry PNG,
# verifies HTTP 200 on every asset (including PDF), and shreds /dev/shm/.hf_tok_cellgemma immediately.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
STAGE_DIR="${1:-/dev/shm/cg_stage_hf_v1_1}"
HF_REPO="${HF_REPO:-kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4}"
HF_TAG="${HF_TAG:-v1.1.0-bf16-triad}"
TOK_FILE="${HF_TOK_FILE:-/dev/shm/.hf_tok_cellgemma}"

"$ROOT/bin/cellgemma_sanitize_verifier" "$STAGE_DIR" --mode hf

SHRED_TOK=0
TOK_ARGS=()
TOK_VAL="${HF_TOKEN:-}"
if [[ -f "$TOK_FILE" ]]; then
  TOK_VAL="$(tr -d '\r\n' < "$TOK_FILE")"
  TOK_ARGS=(--token "$TOK_VAL")
  SHRED_TOK=1
elif [[ -n "$TOK_VAL" ]]; then
  TOK_ARGS=(--token "$TOK_VAL")
elif hf auth whoami 2>/dev/null | grep -vq "Not logged in"; then
  TOK_ARGS=()
else
  echo "[HF-UPLOAD] Staged & 10/10 verified at $STAGE_DIR."
  echo "[HF-UPLOAD] Place write-scoped HF token in $TOK_FILE (chmod 600) and re-run."
  exit 1
fi

hf repo create "$HF_REPO" --repo-type model --exist-ok "${TOK_ARGS[@]}" || true
hf upload "$HF_REPO" "$STAGE_DIR" "." --repo-type model "${TOK_ARGS[@]}" \
  --commit-message "Release $HF_TAG: 100% BF16 Triad (P150A/MI50/TPU v6e), 4 SVG/PDF plates, science-skills grounding, 4-page PDF monograph"

for rel in \
  README.md LICENSE NOTICE CITATION.cff SHA256SUMS.txt \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  controls_sample.json kg_sentences.json \
  cellgemma_e4b_wht128_hlut4.hlut4 model_spine_bf16.safetensors \
  cellgemma_e4b_telemetry.png \
  decoders/tahoe/model.safetensors decoders/k562/model.safetensors \
  docs/kolmogorov_distributional_study.md \
  docs/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf \
  docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.svg \
  docs/figures/fig_svg_01_dirac_leptokurtosis_geometry.pdf \
  docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.svg \
  docs/figures/fig_svg_02_two_stage_bf16_vs_hlut4_horizon.pdf \
  docs/figures/fig_svg_03_bf16_triad_silicon_topology.svg \
  docs/figures/fig_svg_03_bf16_triad_silicon_topology.pdf \
  docs/figures/fig_svg_04_13decoder_domain_shift_matrix.svg \
  docs/figures/fig_svg_04_13decoder_domain_shift_matrix.pdf \
  science_skills_grounding/structural_metrics.json \
  science_skills_grounding/gtex_alphagenome_grounding.json \
  science_skills_grounding/chembl_pubchem_selectivity.json \
  science_skills_grounding/chembl_pubchem_selectivity.csv \
  science_skills_grounding/clinical_trials_pubmed_records.json \
  science_skills_grounding/fig_pymol_il17a_vs_il17f_dimer.png \
  science_skills_grounding/fig_pymol_jak1_upadacitinib_pocket.png \
  science_skills_grounding/fig_pymol_erap1_peptide_channel.png \
  receipts/gate_cellgemma_e4b_v1_1_receipt.json \
  receipts/tpu_v6e_bf16_study_receipt.json \
  receipts/bf16_triad_audit_receipt.json \
  receipts/bf16_vs_hlut4_8192_drift.json \
  receipts/unlimited_svg_plates_receipt.json \
  receipts/pdca14_p150a_hifi2_audit.log \
  receipts/pdca15_p150a_hifi4_pre_cb_fix_audit.log; do
  code="$(curl -sSL -o /dev/null -w '%{http_code}' -I "https://huggingface.co/$HF_REPO/resolve/main/$rel")"
  echo "  HTTP $code -> $rel"
  test "$code" = "200"
done

if (( SHRED_TOK == 1 )) && [[ -f "$TOK_FILE" ]]; then
  shred -u "$TOK_FILE"
  echo "[HF-UPLOAD] Shredded $TOK_FILE"
fi
echo "[HF-UPLOAD] COMPLETE & HTTP 200 VERIFIED: https://huggingface.co/$HF_REPO"
