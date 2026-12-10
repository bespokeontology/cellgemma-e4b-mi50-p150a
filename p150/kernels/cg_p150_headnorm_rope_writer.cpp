// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Pure-Hardware HeadNorm + RoPE Writer (BRISC, 0 floats!)
// Scatters TRISC-produced BF16 Face-0 halves (cb_out0, cb_out1) into q_attn_l1 or kv_s_l1 / kv_f_dram.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t q_out_addr   = get_arg_val<uint32_t>(1);
    const uint32_t kv_dst_addr  = get_arg_val<uint32_t>(2);
    const uint32_t head_role    = get_arg_val<uint32_t>(3);  // 0..3=Q, 4=K, 5=V
    const uint32_t is_full      = get_arg_val<uint32_t>(4);  // 0=sliding(256), 1=global(512)

    constexpr uint32_t kStepInBytes = 21568u;
    const uint32_t half_t = is_full ? 8u : 4u;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto qout_args = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto kv_args   = TensorAccessorArgs<qout_args.next_compile_time_args_offset(), qout_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto qout_acc = TensorAccessor(qout_args, q_out_addr,   2048u);
    const auto kv_acc   = TensorAccessor(kv_args,   kv_dst_addr,  2048u);

    cb_reserve_back(8, 1);
    const uint32_t scr_l1 = get_write_ptr(8);
    const uint32_t rmw_l1 = scr_l1 + 64u;

    noc_async_read(step_acc.get_noc_addr(0u, 0u), scr_l1, 64u);
    noc_async_read_barrier();
    const volatile uint32_t* ctrl_u32 = reinterpret_cast<const volatile uint32_t*>(scr_l1);
    const uint32_t cur_pos   = ctrl_u32[1];
    const uint32_t update_kv = ctrl_u32[2];
    if (head_role >= 4u && update_kv == 0u) return;

    cb_wait_front(21, 1);
    cb_wait_front(22, 1);
    const uint32_t out0_l1 = get_read_ptr(21);
    const uint32_t out1_l1 = get_read_ptr(22);

    if (head_role < 4u) {
        const uint32_t rr_bytes = head_role * 32u;
        for (uint32_t t = 0u; t < half_t; ++t) {
            const uint64_t d0 = qout_acc.get_noc_addr(t, 0u);
            noc_async_write(out0_l1 + t * 64u,       d0 + rr_bytes,        32u);
            noc_async_write(out0_l1 + t * 64u + 32u, d0 + 512u + rr_bytes, 32u);

            const uint64_t d1 = qout_acc.get_noc_addr(half_t + t, 0u);
            noc_async_write(out1_l1 + t * 64u,       d1 + rr_bytes,        32u);
            noc_async_write(out1_l1 + t * 64u + 32u, d1 + 512u + rr_bytes, 32u);
        }
        noc_async_write_barrier();
    } else if (!is_full) {
        const uint32_t slot   = cur_pos & 511u;
        const uint32_t tr     = slot >> 5;
        const uint32_t rr     = slot & 31u;
        const uint32_t r_face = (rr >= 16u) ? 1024u : 0u;
        const uint32_t rr_off = (rr & 15u) * 32u;
        const uint32_t off0   = r_face + rr_off;
        const uint32_t off1   = r_face + 512u + rr_off;
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint64_t d0 = kv_acc.get_noc_addr(tr * 8u + t, 0u);
            noc_async_write(out0_l1 + t * 64u,       d0 + off0, 32u);
            noc_async_write(out0_l1 + t * 64u + 32u, d0 + off1, 32u);

            const uint64_t d1 = kv_acc.get_noc_addr(tr * 8u + 4u + t, 0u);
            noc_async_write(out1_l1 + t * 64u,       d1 + off0, 32u);
            noc_async_write(out1_l1 + t * 64u + 32u, d1 + off1, 32u);
        }
        noc_async_write_barrier();
    } else {
        const uint32_t tr     = cur_pos >> 5;
        const uint32_t rr     = cur_pos & 31u;
        const uint32_t r_face = (rr >= 16u) ? 512u : 0u;
        const uint32_t rr_u16 = (rr & 15u) * 16u;
        uint16_t* rmw_u16     = reinterpret_cast<uint16_t*>(rmw_l1);
        const uint16_t* b0    = reinterpret_cast<const uint16_t*>(out0_l1);
        const uint16_t* b1    = reinterpret_cast<const uint16_t*>(out1_l1);
        for (uint32_t t = 0u; t < 16u; ++t) {
            const uint32_t tid = tr * 16u + t;
            noc_async_read_tile(tid, kv_acc, rmw_l1);
            noc_async_read_barrier();
            const uint16_t* src = (t < 8u) ? (b0 + t * 32u) : (b1 + (t - 8u) * 32u);
            for (uint32_t c = 0u; c < 16u; ++c) {
                rmw_u16[r_face + rr_u16 + c]        = src[c];
                rmw_u16[r_face + 256u + rr_u16 + c] = src[16u + c];
            }
            noc_async_write_tile(tid, kv_acc, rmw_l1);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    }

    cb_pop_front(21, 1);
    cb_pop_front(22, 1);
}
