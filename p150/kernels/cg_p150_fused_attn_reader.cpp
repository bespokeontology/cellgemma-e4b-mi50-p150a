// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Fused HeadNorm + RoPE + KV Update + 1x-KV Split-KV Flash-GQA Reader (NCRISC)
// Non-updating cores (100% on shared layers, 75% on non-shared layers) prefetch K & V immediately overlapped with Phase 1!

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t qkv_addr     = get_arg_val<uint32_t>(1);
    const uint32_t hnorm_addr   = get_arg_val<uint32_t>(2);
    const uint32_t rope_addr    = get_arg_val<uint32_t>(3);
    const uint32_t k_cache_addr = get_arg_val<uint32_t>(4);
    const uint32_t v_cache_addr = get_arg_val<uint32_t>(5);
    const uint32_t head_role    = get_arg_val<uint32_t>(6);  // 0..3=Q, 4=K, 5=V
    const uint32_t is_full      = get_arg_val<uint32_t>(7);  // 0=sliding(256), 1=global(512)
    const uint32_t is_shared    = get_arg_val<uint32_t>(8);
    const uint32_t norm_row     = get_arg_val<uint32_t>(9);

    constexpr uint32_t kStepInBytes = 21568u;
    const uint32_t hd         = is_full ? 512u : 256u;
    const uint32_t dht        = hd >> 5;
    const uint32_t half       = hd >> 1;
    const uint32_t half_t     = dht >> 1;
    const uint32_t s_chunk    = is_full ? 2u : 4u;
    const uint32_t attn_cores = 4u;
    const uint32_t rope_ang   = is_full ? 64u : 128u;
    const uint32_t rope_row_bytes = is_full ? 512u : 1024u;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto qkv_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset(), qkv_args.next_common_runtime_args_offset()>();
    constexpr auto rope_args = TensorAccessorArgs<nrm_args.next_compile_time_args_offset(), nrm_args.next_common_runtime_args_offset()>();
    constexpr auto kc_args   = TensorAccessorArgs<rope_args.next_compile_time_args_offset(), rope_args.next_common_runtime_args_offset()>();
    constexpr auto vc_args   = TensorAccessorArgs<kc_args.next_compile_time_args_offset(), kc_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto qkv_acc  = TensorAccessor(qkv_args,  qkv_addr,     1024u);
    const auto nrm_acc  = TensorAccessor(nrm_args,  hnorm_addr,   2048u);
    const auto rope_acc = TensorAccessor(rope_args, rope_addr,    rope_row_bytes);
    const auto kc_acc   = TensorAccessor(kc_args,   k_cache_addr, 2048u);
    const auto vc_acc   = TensorAccessor(vc_args,   v_cache_addr, 2048u);

    // 1. Read ctrl (cur_pos, update_kv) & partition [0, active_tr) across attn_cores
    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(step_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* ctrl_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1);
    const uint32_t cur_pos   = ctrl_u32[1];
    const uint32_t update_kv = ctrl_u32[2];
    const uint32_t active    = (head_role >= 4u && update_kv == 0u) ? 0u : 1u;

    const uint32_t active_tr   = (!is_full && cur_pos >= 511u) ? 16u : ((cur_pos >> 5) + 1u);
    const uint32_t has_partial = (!is_full && cur_pos >= 511u) ? 0u  : (((cur_pos & 31u) != 31u) ? 1u : 0u);
    const uint32_t valid_last  = (cur_pos & 31u) + 1u;
    const uint32_t tr_per_core = (active_tr + attn_cores - 1u) / attn_cores;
    const uint32_t upd_tr      = is_full ? (cur_pos >> 5) : ((cur_pos & 511u) >> 5);
    const uint32_t upd_core    = (tr_per_core > 0u) ? (upd_tr / tr_per_core) : 0u;

    uint32_t my_tr = 0u, my_partial = 0u, n_active = 1u, tr_beg = 0u;
    if (head_role < attn_cores) {
        tr_beg      = head_role * tr_per_core;
        const uint32_t tr_end = (tr_beg + tr_per_core < active_tr) ? (tr_beg + tr_per_core) : active_tr;
        my_tr       = (tr_beg < active_tr) ? (tr_end - tr_beg) : 0u;
        n_active    = (active_tr + tr_per_core - 1u) / tr_per_core;
        my_partial  = (has_partial != 0u && my_tr > 0u && tr_end == active_tr) ? 1u : 0u;
    }
    const uint32_t need_kv_wait = (is_shared == 0u && update_kv != 0u && my_tr > 0u &&
                                   tr_beg <= upd_tr && upd_tr < (tr_beg + my_tr)) ? 1u : 0u;

    volatile tt_l1_ptr uint32_t* meta_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    meta_w[0] = active;
    meta_w[1] = my_tr;
    meta_w[2] = my_partial;
    meta_w[3] = n_active;
    meta_w[4] = head_role;
    cb_push_back(7, 1);

    // Notify BRISC via cb_meta_w (c_22)
    cb_reserve_back(22, 1);
    volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(22));
    mw[0] = cur_pos;
    mw[1] = update_kv;
    mw[2] = my_tr;
    mw[3] = n_active;
    mw[4] = need_kv_wait;
    mw[5] = upd_core;
    cb_push_back(22, 1);

    if (active == 0u) return;

    // 2. Phase 1: Load HeadNorm + RoPE inputs (c_0=x0, c_1=x1, c_2=g[2], c_4=cs[2], c_6=scaler)
    cb_reserve_back(0, 1);
    cb_reserve_back(1, 1);
    cb_reserve_back(2, 2);
    cb_reserve_back(4, 2);
    cb_reserve_back(6, 1);

    const uint32_t x0_l1  = get_write_ptr(0);
    const uint32_t x1_l1  = get_write_ptr(1);
    const uint32_t g0_l1  = get_write_ptr(2);
    const uint32_t g1_l1  = g0_l1 + 2048u;
    const uint32_t cos_l1 = get_write_ptr(4);
    const uint32_t sin_l1 = cos_l1 + 2048u;
    const uint32_t sc_l1  = get_write_ptr(6);

    volatile tt_l1_ptr uint32_t* zx0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x0_l1);
    volatile tt_l1_ptr uint32_t* zx1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x1_l1);
    for (uint32_t i = half / 2u; i < 256u; ++i) { zx0[i] = 0u; zx1[i] = 0u; }

    // cb_scaler (16x32 = 512 BF16 = 256 u32): MUST use volatile tt_l1_ptr (uncached L1 store on Blackhole!)
    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1);
    for (uint32_t i = 0u; i < 256u; ++i) {
        sc_u32[i] = 0x3F803F80u;
    }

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
        noc_async_read(gn,             g0_l1, half * 4u);
        noc_async_read(gn + half * 4u, g1_l1, half * 4u);

        const uint64_t rn = rope_acc.get_noc_addr(cur_pos, 0u);
        noc_async_read(rn,                 cos_l1, rope_ang * 4u);
        noc_async_read(rn + rope_ang * 4u, sin_l1, rope_ang * 4u);

        volatile tt_l1_ptr uint32_t* cu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1);
        volatile tt_l1_ptr uint32_t* su = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1);
        for (uint32_t j = rope_ang; j < half; ++j) {
            cu[j] = 0x3F800000u;
            su[j] = 0x00000000u;
        }
    } else {
        volatile tt_l1_ptr uint32_t* g0u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g0_l1);
        volatile tt_l1_ptr uint32_t* g1u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g1_l1);
        volatile tt_l1_ptr uint32_t* cu  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1);
        volatile tt_l1_ptr uint32_t* su  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1);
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
    cb_push_back(2, 2);
    cb_push_back(4, 2);
    cb_push_back(6, 1);

    if (my_tr == 0u) return;

    // 3. Phase 2: Prepare 4-row causal mask (uncached volatile tt_l1_ptr so TRISC sees updated mask every step!)
    if (my_partial != 0u) {
        cb_reserve_back(12, 1);
        volatile tt_l1_ptr uint32_t* m_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12));
        constexpr uint32_t kNegInfBits = 0xCE6E6B28u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                m_u32[r * 16u + c]        = (c < valid_last) ? 0u : kNegInfBits;
                m_u32[256u + r * 16u + c] = ((16u + c) < valid_last) ? 0u : kNegInfBits;
            }
        }
        cb_push_back(12, 1);
    }

    // 4. Stream THIS core's split-KV slice [tr_beg, tr_beg + my_tr) — ONLY stall on cb_9 for the single chunk containing upd_tr!
    bool kv_waited = false;
    for (uint32_t off = 0u; off < my_tr; off += s_chunk) {
        const uint32_t t_cnt   = (off + s_chunk <= my_tr) ? s_chunk : (my_tr - off);
        const uint32_t n_tiles = t_cnt * dht;
        const uint32_t chunk_beg = tr_beg + off;
        const uint32_t chunk_end = chunk_beg + t_cnt;

        if (need_kv_wait != 0u && !kv_waited && chunk_beg <= upd_tr && upd_tr < chunk_end) {
            cb_wait_front(9, 1);
            cb_pop_front(9, 1);
            kv_waited = true;
        }

        cb_reserve_back(10, n_tiles);
        const uint32_t k_l1 = get_write_ptr(10);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = (chunk_beg + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, kc_acc, k_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(10, n_tiles);

        cb_reserve_back(11, n_tiles);
        const uint32_t v_l1 = get_write_ptr(11);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = (chunk_beg + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, vc_acc, v_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(11, n_tiles);
    }
}
