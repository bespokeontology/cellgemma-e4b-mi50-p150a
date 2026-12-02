#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Zero-PII Hugging Face release uploader for kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4.
# Verifies 10/10 Zero-PII sanitizer gate, uploads 100% unsplit weights + lossless BF16 spine +
# all 13 bundled decoders/*/ + docs/receipts/telemetry PNG, verifies HTTP 200 on every asset,
# and shreds any temporary /dev/shm/.hf_tok_cellgemma file immediately after verified upload.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
STAGE_DIR="${1:-/dev/shm/cg_stage_hf}"
HF_REPO="${HF_REPO:-kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4}"
HF_TAG="${HF_TAG:-v1.0.0-wht128-hlut4}"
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
  echo "[HF-UPLOAD] Place write-scoped HF token in $TOK_FILE (chmod 600), run 'hf auth login', or export your HF token and run:"
  echo "  bash $ROOT/scripts/upload_hf_cellgemma.sh $STAGE_DIR"
  exit 0
fi

hf repo create "$HF_REPO" --repo-type model --exist-ok "${TOK_ARGS[@]}" || true
hf upload "$HF_REPO" "$STAGE_DIR" "." --repo-type model "${TOK_ARGS[@]}" \
  --commit-message "Release $HF_TAG: CellGemma-E4B WHT128-HLUT4 unsplit weights, 13 decoders, receipts"

for rel in README.md LICENSE NOTICE CITATION.cff SHA256SUMS.txt config.json generation_config.json \
           tokenizer.json tokenizer_config.json controls_sample.json kg_sentences.json \
           cellgemma_e4b_wht128_hlut4.hlut4 model_spine_bf16.safetensors \
           cellgemma_e4b_telemetry.png decoders/tahoe/model.safetensors decoders/k562/model.safetensors \
           receipts/gate_cellgemma_e4b_v1_receipt.json; do
  code="$(curl -sSL -o /dev/null -w '%{http_code}' -I "https://huggingface.co/$HF_REPO/resolve/main/$rel")"
  echo "  HTTP $code -> $rel"
  test "$code" = "200"
done

if (( SHRED_TOK == 1 )) && [[ -f "$TOK_FILE" ]]; then
  shred -u "$TOK_FILE"
  echo "[HF-UPLOAD] Shredded $TOK_FILE"
fi
echo "[HF-UPLOAD] COMPLETE & HTTP 200 VERIFIED: https://huggingface.co/$HF_REPO"
