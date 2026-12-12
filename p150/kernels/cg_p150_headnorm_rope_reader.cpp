// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Pure-Hardware HeadNorm + RoPE Reader (NCRISC, 0 floats!)
// Packs head_role's x[0..half-1] and x[half..hd-1] into Face 0 of cb_x0/cb_x1 (BF16),
// gamma halves into cb_g0/cb_g1 (FP32), and RoPE cos/sin into cb_cos/cb_sin (FP32).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t qkv_addr     = get_arg_val<uint32_t>(1);
    const uint32_t hnorm_addr   = get_arg_val<uint32_t>(2);  // FP32 [N, 512] RM
    const uint32_t rope_addr    = get_arg_val<uint32_t>(3);  // FP32 [16384, 256/128] RM
    const uint32_t head_role    = get_arg_val<uint32_t>(4);  // 0..3=Q, 4=K, 5=V
    const uint32_t is_full      = get_arg_val<uint32_t>(5);  // 0=sliding(256), 1=global(512)
    const uint32_t norm_row     = get_arg_val<uint32_t>(6);

    constexpr uint32_t kStepInBytes = 21568u;
    const uint32_t hd       = is_full ? 512u : 256u;
    const uint32_t dht      = hd >> 5;       // 8 or 16
    const uint32_t half     = hd >> 1;       // 128 or 256
    const uint32_t half_t   = dht >> 1;      // 4 or 8
    const uint32_t rope_ang = is_full ? 64u : 128u;
    const uint32_t rope_row_bytes = is_full ? 512u : 1024u;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto qkv_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset(), qkv_args.next_common_runtime_args_offset()>();
    constexpr auto rope_args = TensorAccessorArgs<nrm_args.next_compile_time_args_offset(), nrm_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto qkv_acc  = TensorAccessor(qkv_args,  qkv_addr,     2048u);  // 32x32 BF16 tiles!
    const auto nrm_acc  = TensorAccessor(nrm_args,  hnorm_addr,   2048u);
    const auto rope_acc = TensorAccessor(rope_args, rope_addr,    rope_row_bytes);

    // cb_meta (c_7): [0] = active (0 or 1), [1] = cur_pos
    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(step_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    const volatile uint32_t* ctrl_u32 = reinterpret_cast<const volatile uint32_t*>(meta_l1);
    const uint32_t cur_pos   = ctrl_u32[1];
    const uint32_t update_kv = ctrl_u32[2];
    const uint32_t active    = (head_role >= 4u && update_kv == 0u) ? 0u : 1u;

    reinterpret_cast<volatile uint32_t*>(meta_l1)[0] = active;
    reinterpret_cast<volatile uint32_t*>(meta_l1)[1] = cur_pos;
    cb_push_back(7, 1);
    if (active == 0u) return;

    // Reserve CBs: c_0=x0(BF16), c_1=x1(BF16), c_2=g0(FP32), c_3=g1(FP32), c_4=cos(FP32), c_5=sin(FP32), c_6=scaler(BF16)
    cb_reserve_back(0, 1);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 1);
    cb_reserve_back(3, 1);
    cb_reserve_back(4, 1);
    cb_reserve_back(5, 1);
    cb_reserve_back(6, 1);

    const uint32_t x0_l1  = get_write_ptr(0);
    const uint32_t x1_l1  = get_write_ptr(1);
    const uint32_t g0_l1  = get_write_ptr(2);
    const uint32_t g1_l1  = get_write_ptr(3);
    const uint32_t cos_l1 = get_write_ptr(4);
    const uint32_t sin_l1 = get_write_ptr(5);
    const uint32_t sc_l1  = get_write_ptr(6);

    // Zero x0/x1 outside Face 0 [0..half-1] so REDUCE_SCALAR sums ONLY the valid hd elements!
    uint64_t* zx0 = reinterpret_cast<uint64_t*>(x0_l1);
    uint64_t* zx1 = reinterpret_cast<uint64_t*>(x1_l1);
    for (uint32_t i = half / 4u; i < 256u; ++i) { zx0[i] = 0ULL; zx1[i] = 0ULL; }

    // Fill cb_scaler (c_6) row 0 of each face with 1.0f (32 stores instead of 512!)
    uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(sc_l1);
    for (uint32_t i = 0u; i < 8u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
        sc_u32[256u + i] = 0x3F803F80u;
        sc_u32[384u + i] = 0x3F803F80u;
    }

    // Read row 0 of head_role's dht tiles directly into contiguous Face 0 of x0_l1 & x1_l1!
    const uint32_t tile_start = head_role * dht;
    for (uint32_t t = 0u; t < half_t; ++t) {
        const uint64_t n0 = qkv_acc.get_noc_addr(tile_start + t, 0u);
        noc_async_read(n0,        x0_l1 + t * 64u,       32u);
        noc_async_read(n0 + 512u, x0_l1 + t * 64u + 32u, 32u);

        const uint64_t n1 = qkv_acc.get_noc_addr(tile_start + half_t + t, 0u);
        noc_async_read(n1,        x1_l1 + t * 64u,       32u);
        noc_async_read(n1 + 512u, x1_l1 + t * 64u + 32u, 32u);
    }

    if (head_role < 5u) {
        const uint64_t gn = nrm_acc.get_noc_addr(norm_row, 0u);
        noc_async_read(gn,               g0_l1, half * 4u);
        noc_async_read(gn + half * 4u,   g1_l1, half * 4u);

        const uint64_t rn = rope_acc.get_noc_addr(cur_pos, 0u);
        noc_async_read(rn,                    cos_l1, rope_ang * 4u);
        noc_async_read(rn + rope_ang * 4u,    sin_l1, rope_ang * 4u);

        uint32_t* cu = reinterpret_cast<uint32_t*>(cos_l1);
        uint32_t* su = reinterpret_cast<uint32_t*>(sin_l1);
        for (uint32_t j = rope_ang; j < half; ++j) {
            cu[j] = 0x3F800000u;
            su[j] = 0x00000000u;
        }
    } else {
        uint32_t* g0u = reinterpret_cast<uint32_t*>(g0_l1);
        uint32_t* g1u = reinterpret_cast<uint32_t*>(g1_l1);
        uint32_t* cu  = reinterpret_cast<uint32_t*>(cos_l1);
        uint32_t* su  = reinterpret_cast<uint32_t*>(sin_l1);
        for (uint32_t j = 0u; j < half; ++j) {
            g0u[j] = 0x3F800000u;
            g1u[j] = 0x3F800000u;
            cu[j]  = 0x3F800000u;
            su[j]  = 0x00000000u;
        }
    }

    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(1, 1);
    cb_push_back(2, 1);
    cb_push_back(3, 1);
    cb_push_back(4, 1);
    cb_push_back(5, 1);
    cb_push_back(6, 1);
}
