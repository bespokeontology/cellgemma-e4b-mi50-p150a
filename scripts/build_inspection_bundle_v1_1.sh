#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pure-shell Zero-PII Inspection Bundle Builder for CellGemma-E4B v1.1.0-bf16-triad.
# Assembles /data/cellgemma-e4b-20261201/artifacts/v1_1_inspection_bundle/ containing:
#   1. All raw science_skills/*.json, .csv, query scripts, and 300-DPI PyMOL PNGs + PMLs
#   2. All 4 :8054 baidu/Unlimited-SVG vector plates (.svg + .pdf) + SSIM receipt
#   3. Complete ERNIE 5.5 visible chain-of-reasoning trace + Zero-PII sanitized session zip
#   4. Compiled 4-page Zero-PII PDF monograph + Markdown monograph + JSON triad receipts
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="${1:-$ROOT/artifacts/v1_1_inspection_bundle}"
SESSION_ZST="${DSH_SESSION_ZST:-}"

rm -rf "$OUT"
mkdir -p "$OUT/science_skills" "$OUT/figures" "$OUT/receipts"

# 1. Raw science-skills database records, scripts, and 300-DPI PyMOL renders
for f in \
  structural_metrics.json gtex_alphagenome_grounding.json \
  chembl_pubchem_selectivity.json chembl_pubchem_selectivity.csv \
  clinical_trials_pubmed_records.json \
  fig_pymol_il17a_vs_il17f_dimer.png fig_pymol_il17a_vs_il17f_dimer.pml \
  fig_pymol_jak1_upadacitinib_pocket.png fig_pymol_jak1_upadacitinib_pocket.pml \
  fig_pymol_erap1_peptide_channel.png fig_pymol_erap1_peptide_channel.pml \
  run_subagent_a_structural_pymol.py run_subagent_b_genomics_gtex.py \
  run_subagent_c_chem_kinase.py run_subagent_d_clinical_pubmed.py; do
  if [[ -f "$ROOT/artifacts/science_skills/$f" ]]; then
    cp "$ROOT/artifacts/science_skills/$f" "$OUT/science_skills/$f"
  fi
done

# 2. All 4 :8054 Unlimited-SVG vector plates (.svg + .pdf)
cp "$ROOT/docs/figures/"fig_svg_0*.svg "$ROOT/docs/figures/"fig_svg_0*.pdf "$OUT/figures/"
cp "$ROOT/artifacts/unlimited_svg_plates_receipt.json" "$OUT/receipts/"

# 3. ERNIE 5.5 visible chain-of-reasoning trace + Zero-PII sanitized session zip
if [[ -n "$SESSION_ZST" && -f "$SESSION_ZST" ]]; then
  "$ROOT/bin/cellgemma_trace_export" \
    --in "$SESSION_ZST" \
    --out-md "$OUT/ernie_v1_1_reasoning_trace.md" \
    --out-jsonl "$OUT/session_sanitized.jsonl"
  (cd "$OUT" && zip -q -9 dsh-session-c3651c0f-v1_1-sanitized.zip session_sanitized.jsonl ernie_v1_1_reasoning_trace.md && rm -f session_sanitized.jsonl)
fi

# 4. Compiled 4-page PDF monograph, Markdown monograph, and all v1.1 receipts
cp "$ROOT/docs/cellgemma_e4b_kolmogorov_bf16_vs_hlut4_study.pdf" "$OUT/"
cp "$ROOT/docs/kolmogorov_distributional_study.md" "$OUT/"
for r in \
  gate_cellgemma_e4b_v1_1_receipt.json gate_cellgemma_e4b_v1_1_run1.json \
  gate_cellgemma_e4b_v1_1_run2.json gate_cellgemma_e4b_v1_1_run3.json \
  batch_eval_bf16_mi50.json batch_eval_bf16_p150a.json batch_eval_hlut4_8192_mi50.json \
  tpu_v6e_bf16_study_receipt.json tpu_v6e_bf16_hf_pull.json \
  bf16_triad_audit_receipt.json bf16_vs_hlut4_8192_drift.json \
  pdca14_p150a_hifi2_audit.log pdca15_p150a_hifi4_pre_cb_fix_audit.log; do
  if [[ -f "$ROOT/artifacts/$r" ]]; then cp "$ROOT/artifacts/$r" "$OUT/receipts/$r"; fi
done

(cd "$OUT" && find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt)
echo "[INSPECTION-BUNDLE] Complete -> $OUT ($(find "$OUT" -type f | wc -l) files)"
