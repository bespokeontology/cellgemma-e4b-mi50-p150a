// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Prefill Fused GeGLU-Tanh Writer (BRISC, DRAM 32x32 tiles)

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_start  = get_arg_val<uint32_t>(1);
    const uint32_t g_count  = get_arg_val<uint32_t>(2);

    constexpr auto act_args = TensorAccessorArgs<0>();
    const auto act_acc = TensorAccessor(act_args, act_addr, 2048u);

    for (uint32_t i = 0u; i < g_count; ++i) {
        const uint32_t gid = g_start + i;
        const uint32_t base = gid * 4u;
        cb_wait_front(16, 4);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t t = 0u; t < 4u; ++t) {
            noc_async_write_page(base + t, act_acc, src + t * 2048u);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 4);
    }
    noc_async_write_barrier();
}
