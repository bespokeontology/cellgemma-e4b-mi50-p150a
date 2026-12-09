// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Zero-Copy 40-Core (8x5) Local L1 GeGLU-Tanh Reader (NCRISC)
// Signals that the 8 local 16x32 BF16 tiles [4 gate, 4 up] in sharded cb_0 are ready for TRISC.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    cb_reserve_back(0, 8);
    cb_push_back(0, 8);
}
