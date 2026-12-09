// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Prefill Fused GeGLU-Tanh Compute (TRISC, 32x32 tiles)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t g_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in  = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    copy_init(cb_in);

    for (uint32_t i = 0u; i < g_count; ++i) {
        cb_wait_front(cb_in, 8);
        for (uint32_t t = 0u; t < 4u; t += 2u) {
            copy_init(cb_in);
            tile_regs_acquire();
            copy_tile(cb_in, t,           0u);
            copy_tile(cb_in, t + 1u,      1u);
            copy_tile(cb_in, 4u + t,      2u);
            copy_tile(cb_in, 4u + t + 1u, 3u);
            gelu_tanh_tile_init();
            gelu_tanh_tile(0u);
            gelu_tanh_tile(1u);
            mul_binary_tile_init();
            mul_binary_tile(0u, 2u, 0u);
            mul_binary_tile(1u, 3u, 1u);
            tile_regs_commit();

            cb_reserve_back(cb_out, 2);
            tile_regs_wait();
            pack_tile(0u, cb_out);
            pack_tile(1u, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);
        }
        cb_pop_front(cb_in, 8);
    }
}
