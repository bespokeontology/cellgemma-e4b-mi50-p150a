#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Start CellGemma-E4B Pure-C++17 HTTP/1.1 Inference Service on 127.0.0.1:8056
# Primary v1.1 Default: --mode p150 (100% Lossless BF16 on 2x Blackhole P150A via /cellgemma_p150_ipc, 0 B AMD GPU VRAM, co-resident alongside :8052 & :8054).

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
CG_MODE="${CG_MODE:-p150}"

if [[ "$CG_MODE" == "p150" ]]; then
  exec "$ROOT/bin/cellgemma_fe" \
    --host "${CG_HOST:-127.0.0.1}" \
    --port "${CG_PORT:-8056}" \
    --mode p150 \
    --shm "${CG_SHM:-/cellgemma_p150_ipc}" \
    --upstream "${CG_UPSTREAM:-$ROOT/upstream}" \
    --receipt "${CG_RECEIPT:-$ROOT/artifacts/gate_cellgemma_e4b_v1_1_receipt.json}" \
    "$@"
else
  export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-3}"
  exec "$ROOT/bin/cellgemma_fe" \
    --host "${CG_HOST:-127.0.0.1}" \
    --port "${CG_PORT:-8056}" \
    --mode "$CG_MODE" \
    --device "${CG_DEVICE:-0}" \
    --upstream "${CG_UPSTREAM:-$ROOT/upstream}" \
    --hlut4 "${CG_HLUT4:-$ROOT/weights/cellgemma_e4b_wht128_hlut4.hlut4}" \
    --receipt "${CG_RECEIPT:-$ROOT/artifacts/gate_cellgemma_e4b_v1_1_receipt.json}" \
    "$@"
fi
