// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Fused 8-Core (8x1) 16x32 L1 RMSNorm + Add + Scalar + PreNorm Reader (NCRISC)
// Reads pre-packed 16x32 tiled L1 norm weights (1 page/core = 1,024 B!) and packs 10 row-0 vectors into rows 0..9.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

FORCE_INLINE void zero_rows_10_15_bf16(uint32_t l1_addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    for (uint32_t i = 80u; i < 128u; ++i) p[i] = 0u;
    for (uint32_t i = 208u; i < 256u; ++i) p[i] = 0u;
}

template <typename Acc>
FORCE_INLINE void read_10_tiles_to_rows(const Acc& acc, uint32_t t0, uint32_t dst_l1) {
    for (uint32_t r = 0u; r < 10u; ++r) {
        const uint64_t a = acc.get_noc_addr(t0 + r, 0u);
        noc_async_read(a,        dst_l1 + r * 32u,        32u);
        noc_async_read(a + 512u, dst_l1 + 512u + r * 32u, 32u);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t res_addr  = get_arg_val<uint32_t>(1);
    const uint32_t norms_addr = get_arg_val<uint32_t>(2);
    const uint32_t w1_nid    = get_arg_val<uint32_t>(3);
    const uint32_t w2_nid    = get_arg_val<uint32_t>(4);
    const uint32_t core_c    = get_arg_val<uint32_t>(5);  // 0..7
    const uint32_t flags     = get_arg_val<uint32_t>(6);  // bit0: do_add_res, bit1: do_norm2

    const bool do_add_res = (flags & 1u) != 0u;
    const bool do_norm2   = (flags & 2u) != 0u;
    const uint32_t t0     = core_c * 10u;

    constexpr auto x_args   = TensorAccessorArgs<0>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset(), x_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args = TensorAccessorArgs<res_args.next_compile_time_args_offset(), res_args.next_common_runtime_args_offset()>();

    const auto x_acc   = TensorAccessor(x_args,   x_addr,     2048u);
    const auto res_acc = TensorAccessor(res_args, res_addr,   2048u);
    const auto nrm_acc = TensorAccessor(nrm_args, norms_addr, 1024u);

    // 1. Push cb_scaler (c_4, 16x32: row 0 of faces 0 & 1 = 1.0f for REDUCE_SCALAR!)
    cb_reserve_back(4, 1);
    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0u; i < 8u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
    }
    cb_push_back(4, 1);

    // 2. Read x (c_0) and single-page pre-packed 16x32 norm weights w1 (c_2), w2 (c_3) from unified all_norms_l1_!
    cb_reserve_back(0, 1);
    cb_reserve_back(2, 1);
    const uint32_t x_l1 = get_write_ptr(0);
    zero_rows_10_15_bf16(x_l1);
    read_10_tiles_to_rows(x_acc, t0, x_l1);
    noc_async_read_page(w1_nid * 8u + core_c, nrm_acc, get_write_ptr(2));

    if (do_add_res) {
        cb_reserve_back(1, 1);
        const uint32_t res_l1 = get_write_ptr(1);
        if (do_norm2) zero_rows_10_15_bf16(res_l1);
        read_10_tiles_to_rows(res_acc, t0, res_l1);
    }
    if (do_norm2) {
        cb_reserve_back(3, 1);
        noc_async_read_page(w2_nid * 8u + core_c, nrm_acc, get_write_ptr(3));
    }

    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(2, 1);
    if (do_add_res) cb_push_back(1, 1);
    if (do_norm2)   cb_push_back(3, 1);
}
