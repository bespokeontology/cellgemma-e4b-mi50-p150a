#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Start 2x Blackhole P150A (1x2 TP2 FABRIC_1D Tensix L1 SRAM) CellGemma-E4B SHM Worker (0 B AMD GPU VRAM)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

TT_TOOL="${TT_TOOLCHAIN_ROOT:-/opt/tenstorrent/toolchains}"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"
export LD_LIBRARY_PATH="$TT_TOOL/llvm-20/lib:$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu:$TT_TOOL/ttnn-0.80.0rc6/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
export TT_METAL_RUNTIME_ROOT="$TT_TOOL/ttnn-0.80.0rc6"
export TT_METAL_HOME="$TT_TOOL/ttnn-0.80.0rc6"
export ARCH_NAME="blackhole"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"

exec "$ROOT/bin/p150_cellgemma_worker" \
  --upstream "${CG_UPSTREAM:-$ROOT/upstream}" \
  --shm "${CG_SHM:-/cellgemma_p150_ipc}" \
  --hifi4 \
  "$@"
