// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Prefill Fused GeGLU-Tanh Reader (NCRISC, DRAM 32x32 tiles)
// Streams interleaved [4 gate, 4 up] groups from gg_u [1,1,M_pad,10240] to TRISC.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t gu_addr    = get_arg_val<uint32_t>(0);
    const uint32_t g_start    = get_arg_val<uint32_t>(1);
    const uint32_t g_count    = get_arg_val<uint32_t>(2);

    constexpr auto gu_args = TensorAccessorArgs<0>();
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, 2048u);

    for (uint32_t i = 0u; i < g_count; ++i) {
        const uint32_t gid = g_start + i;
        const uint32_t base = gid * 8u;
        cb_reserve_back(0, 8);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t t = 0u; t < 8u; ++t) {
            noc_async_read_page(base + t, gu_acc, dst + t * 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(0, 8);
    }
}
