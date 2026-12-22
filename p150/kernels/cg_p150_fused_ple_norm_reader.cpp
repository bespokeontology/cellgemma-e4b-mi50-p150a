// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Super-Kernel #2: Fused PostFFN-RMSNorm + PLE Gate/Mul/Proj + PostPLE-RMSNorm + LayerScalar + Next-InNorm Reader (NCRISC, 8 DRAM-opt cores)
// Single-page pre-packed 16x32 L1 norm weights + full 80-tile contiguous DRAM bursts overlapped with Stage A/B!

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
    const uint32_t ds_addr      = get_arg_val<uint32_t>(0);
    const uint32_t h1_addr      = get_arg_val<uint32_t>(1);
    const uint32_t norms_addr   = get_arg_val<uint32_t>(2);  // unified all_norms_l1_ (1,688 x 1,024 B!)
    const uint32_t ple_all_addr = get_arg_val<uint32_t>(3);
    const uint32_t wg_addr      = get_arg_val<uint32_t>(4);  // w_ple_gate_dram (DRAM WS)
    const uint32_t wp_addr      = get_arg_val<uint32_t>(5);  // w_ple_proj_dram (DRAM WS)
    const uint32_t core_c       = get_arg_val<uint32_t>(6);  // 0..7
    const uint32_t layer_idx    = get_arg_val<uint32_t>(7);  // 0..41
    const uint32_t w1_nid       = get_arg_val<uint32_t>(10);
    const uint32_t w2_nid       = get_arg_val<uint32_t>(11);
    const uint32_t w3_nid       = get_arg_val<uint32_t>(12);

    const uint32_t t0 = core_c * 10u;

    constexpr auto ds_args  = TensorAccessorArgs<0>();
    constexpr auto h1_args  = TensorAccessorArgs<ds_args.next_compile_time_args_offset(), ds_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args = TensorAccessorArgs<h1_args.next_compile_time_args_offset(), h1_args.next_common_runtime_args_offset()>();
    constexpr auto ple_args = TensorAccessorArgs<nrm_args.next_compile_time_args_offset(), nrm_args.next_common_runtime_args_offset()>();
    constexpr auto wg_args  = TensorAccessorArgs<ple_args.next_compile_time_args_offset(), ple_args.next_common_runtime_args_offset()>();
    constexpr auto wp_args  = TensorAccessorArgs<wg_args.next_compile_time_args_offset(), wg_args.next_common_runtime_args_offset()>();

    const auto ds_acc  = TensorAccessor(ds_args,  ds_addr,      2048u);
    const auto h1_acc  = TensorAccessor(h1_args,  h1_addr,      2048u);
    const auto nrm_acc = TensorAccessor(nrm_args, norms_addr,   1024u);
    const auto ple_acc = TensorAccessor(ple_args, ple_all_addr, 2048u);
    const auto wg_acc  = TensorAccessor(wg_args,  wg_addr,      2048u);
    const auto wp_acc  = TensorAccessor(wp_args,  wp_addr,      2048u);

    // 1. Push cb_scaler (c_5, 16x32: row 0 of faces 0 & 1 = 1.0f for REDUCE_SCALAR)
    cb_reserve_back(5, 1);
    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(5));
    for (uint32_t i = 0u; i < 8u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
    }
    cb_push_back(5, 1);

    // 2. Read ds (c_0), h1 (c_1), pre-packed 1-page w1/w2/w3 (c_2..4), and ple_l (c_6) in one parallel burst!
    cb_reserve_back(0, 1);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    cb_reserve_back(3, 1);
    cb_reserve_back(4, 1);
    cb_reserve_back(6, 1);

    const uint32_t ds_l1  = get_write_ptr(0);
    const uint32_t h1_l1  = get_write_ptr(1);
    const uint32_t ple_l1 = get_write_ptr(6);

    zero_rows_10_15_bf16(ds_l1);
    zero_rows_10_15_bf16(h1_l1);

    read_10_tiles_to_rows(ds_acc, t0, ds_l1);
    read_10_tiles_to_rows(h1_acc, t0, h1_l1);
    noc_async_read_page(w1_nid * 8u + core_c, nrm_acc, get_write_ptr(2));
    noc_async_read_page(w2_nid * 8u + core_c, nrm_acc, get_write_ptr(3));
    noc_async_read_page(w3_nid * 8u + core_c, nrm_acc, get_write_ptr(4));

    {
        const uint32_t tr_ple  = (layer_idx < 21u) ? 0u : 8u;
        const uint32_t row_ple = (layer_idx < 21u) ? layer_idx : (layer_idx - 21u);
        const uint32_t r_face  = (row_ple >= 16u) ? 1024u : 0u;
        const uint32_t rr_off  = (row_ple & 15u) * 32u;
        const uint64_t ple_noc = ple_acc.get_noc_addr(tr_ple + core_c, 0u);
        noc_async_read(ple_noc + r_face + rr_off,        ple_l1,        32u);
        noc_async_read(ple_noc + r_face + 512u + rr_off, ple_l1 + 512u, 32u);
    }

    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(1, 1);
    cb_push_back(2, 1);
    cb_push_back(3, 1);
    cb_push_back(4, 1);
    cb_push_back(6, 1);

    // 3. Prefetch ALL 80 tiles (160 KB) of w_ple_gate in 10 x 16KB contiguous bursts WHILE Stage A RMSNorm runs!
    cb_reserve_back(9, 80);
    const uint32_t wg_l1 = get_write_ptr(9);
    for (uint32_t k0 = 0u; k0 < 80u; k0 += 8u) {
        noc_async_read(wg_acc.get_noc_addr(k0 * 8u + core_c, 0u), wg_l1 + k0 * 2048u, 8u * 2048u);
    }

    cb_wait_front(11, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint64_t* h2_u64 = reinterpret_cast<const volatile tt_l1_ptr uint64_t*>(get_read_ptr(11));

    noc_async_read_barrier();
    cb_push_back(9, 80);

    // 4. Kick off ALL 80 tiles (160 KB) of w_ple_proj in 8 x 20KB contiguous bursts BEFORE packing cb_a_gate!
    cb_reserve_back(10, 80);
    const uint32_t wp_l1 = get_write_ptr(10);
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint64_t src_noc = wp_acc.get_noc_addr(k * 80u + core_c * 10u, 0u);
        noc_async_read(src_noc, wp_l1 + k * 10u * 2048u, 10u * 2048u);
    }

    for (uint32_t k0 = 0u; k0 < 80u; k0 += 8u) {
        cb_reserve_back(12, 8);
        const uint32_t a_base = get_write_ptr(12);
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t k = k0 + j;
            const volatile tt_l1_ptr uint64_t* src = h2_u64 + k * 8u;
            volatile tt_l1_ptr uint64_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(a_base + j * 1024u);
            volatile tt_l1_ptr uint64_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(a_base + j * 1024u + 512u);
            d0[0] = src[0]; d0[1] = src[1]; d0[2] = src[2]; d0[3] = src[3];
            d1[0] = src[4]; d1[1] = src[5]; d1[2] = src[6]; d1[3] = src[7];
        }
        cb_push_back(12, 8);
    }
    cb_pop_front(11, 1);

    noc_async_read_barrier();
    cb_push_back(10, 80);
}
