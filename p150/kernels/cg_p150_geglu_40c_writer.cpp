// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Zero-Copy 40-Core (8x5) Local L1 GeGLU-Tanh Writer (BRISC)
// Copies 4 core-local 16x32 BF16 tiles (1024 B each) into the top halves of 4 core-local 32x32 tiles in act_40_l1_ (0 remote NoC hops!).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    cb_wait_front(16, 4);
    const uint32_t src = get_read_ptr(16);
    for (uint32_t t = 0u; t < 4u; ++t) {
        noc_async_write(src + t * 1024u, get_noc_addr(act_addr + t * 2048u), 1024u);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 4);
}
