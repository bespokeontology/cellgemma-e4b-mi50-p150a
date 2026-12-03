// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B 4-Core Parallel Split-KV Pure-Hardware Flash-GQA Reader (NCRISC, 0 floats!)
// Splits active KV tile-rows across 4 Tensix cores (4x parallel L1/DRAM NoC bandwidth + 4x FPU!).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t q_addr       = get_arg_val<uint32_t>(1);
    const uint32_t k_addr       = get_arg_val<uint32_t>(2);
    const uint32_t v_addr       = get_arg_val<uint32_t>(3);
    const uint32_t is_full      = get_arg_val<uint32_t>(4);  // 0 (sliding L1 D=256) or 1 (global DRAM D=512)
    const uint32_t core_id      = get_arg_val<uint32_t>(5);  // 0..(n_cores-1)
    const uint32_t n_cores      = get_arg_val<uint32_t>(6);  // 2 (sliding) or 4 (global)

    constexpr uint32_t kStepInBytes = 21568u;
    const uint32_t dht     = is_full ? 16u : 8u;
    const uint32_t s_chunk = is_full ? 2u  : 4u;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto q_args    = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto k_args    = TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto v_args    = TensorAccessorArgs<k_args.next_compile_time_args_offset(), k_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto q_acc    = TensorAccessor(q_args,    q_addr,       2048u);
    const auto k_acc    = TensorAccessor(k_args,    k_addr,       2048u);
    const auto v_acc    = TensorAccessor(v_args,    v_addr,       2048u);

    // 1. Read cur_pos and partition [0, active_tr) across 4 cores
    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(step_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    const uint32_t cur_pos = reinterpret_cast<const volatile uint32_t*>(meta_l1)[1];

    const uint32_t active_tr   = (!is_full && cur_pos >= 511u) ? 16u : ((cur_pos >> 5) + 1u);
    const uint32_t has_partial = (!is_full && cur_pos >= 511u) ? 0u  : (((cur_pos & 31u) != 31u) ? 1u : 0u);
    const uint32_t valid_last  = (cur_pos & 31u) + 1u;  // 1..32

    const uint32_t tr_per_core = (active_tr + n_cores - 1u) / n_cores;
    const uint32_t tr_beg      = core_id * tr_per_core;
    const uint32_t tr_end      = (tr_beg + tr_per_core < active_tr) ? (tr_beg + tr_per_core) : active_tr;
    const uint32_t my_tr       = (tr_beg < active_tr) ? (tr_end - tr_beg) : 0u;
    const uint32_t n_active    = (active_tr + tr_per_core - 1u) / tr_per_core;
    const uint32_t my_partial  = (has_partial != 0u && my_tr > 0u && tr_end == active_tr) ? 1u : 0u;

    reinterpret_cast<volatile uint32_t*>(meta_l1)[0] = my_tr;
    reinterpret_cast<volatile uint32_t*>(meta_l1)[1] = my_partial;
    reinterpret_cast<volatile uint32_t*>(meta_l1)[2] = n_active;
    reinterpret_cast<volatile uint32_t*>(meta_l1)[3] = core_id;
    cb_push_back(7, 1);

    // Also notify BRISC writer via cb_meta_w (c_11) so BRISC knows (my_tr, n_active, core_id) without extra NOC read!
    cb_reserve_back(11, 1);
    volatile uint32_t* mw = reinterpret_cast<volatile uint32_t*>(get_write_ptr(11));
    mw[0] = my_tr;
    mw[1] = n_active;
    mw[2] = core_id;
    cb_push_back(11, 1);

    if (my_tr == 0u) return;

    // 2. Push cb_scaler (c_4, rows 0..3 of faces 0 & 1 = 1.0f for 4 Q heads!) and optional cb_mask
    cb_reserve_back(4, 1);
    uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0u; i < 32u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
    }
    cb_push_back(4, 1);

    if (my_partial != 0u) {
        cb_reserve_back(3, 1);
        uint32_t* m_u32 = reinterpret_cast<uint32_t*>(get_write_ptr(3));
        constexpr uint32_t kNegInfBits = 0xCE6E6B28u;  // -1.0e9f
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                m_u32[r * 16u + c]        = (c < valid_last) ? 0u : kNegInfBits;
                m_u32[256u + r * 16u + c] = ((16u + c) < valid_last) ? 0u : kNegInfBits;
            }
        }
        for (uint32_t i = 512u; i < 1024u; ++i) m_u32[i] = 0u;
        cb_push_back(3, 1);
    }

    // 3. Load Q [1, 1, 32, D] once into cb_q (c_0)
    cb_reserve_back(0, dht);
    const uint32_t q_l1 = get_write_ptr(0);
    for (uint32_t t = 0u; t < dht; ++t) {
        noc_async_read_page(t, q_acc, q_l1 + t * 2048u);
    }
    noc_async_read_barrier();
    cb_push_back(0, dht);

    // 4. Stream K and V for this core's slice [tr_beg, tr_end)
    for (uint32_t off = 0u; off < my_tr; off += s_chunk) {
        const uint32_t t_cnt   = (off + s_chunk <= my_tr) ? s_chunk : (my_tr - off);
        const uint32_t n_tiles = t_cnt * dht;

        cb_reserve_back(1, n_tiles);
        const uint32_t k_l1 = get_write_ptr(1);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = (tr_beg + off + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, k_acc, k_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, n_tiles);

        cb_reserve_back(2, n_tiles);
        const uint32_t v_l1 = get_write_ptr(2);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = (tr_beg + off + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, v_acc, v_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(2, n_tiles);
    }
}
