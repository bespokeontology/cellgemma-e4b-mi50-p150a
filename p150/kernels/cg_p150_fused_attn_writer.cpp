// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Fused HeadNorm + RoPE + KV Update + 1x-KV Split-KV Flash-GQA Writer (BRISC, 0 floats!)
// Multicast Q gather (4x fewer NoC writes) + direct 32B KV write on both sliding & global + single-core sem_kv_ready!

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t kv_dst_addr  = get_arg_val<uint32_t>(0);
    const uint32_t ao_addr      = get_arg_val<uint32_t>(1);
    const uint32_t head_role    = get_arg_val<uint32_t>(2);  // 0..3=Q, 4=K, 5=V
    const uint32_t is_full      = get_arg_val<uint32_t>(3);
    const uint32_t is_shared    = get_arg_val<uint32_t>(4);
    const uint32_t q0_x         = get_arg_val<uint32_t>(5);
    const uint32_t q0_y         = get_arg_val<uint32_t>(6);
    const uint32_t q1_x         = get_arg_val<uint32_t>(7);
    const uint32_t q1_y         = get_arg_val<uint32_t>(8);
    const uint32_t q2_x         = get_arg_val<uint32_t>(9);
    const uint32_t q2_y         = get_arg_val<uint32_t>(10);
    const uint32_t q3_x         = get_arg_val<uint32_t>(11);
    const uint32_t q3_y         = get_arg_val<uint32_t>(12);
    const uint32_t q_mc_x0      = get_arg_val<uint32_t>(13);
    const uint32_t q_mc_y0      = get_arg_val<uint32_t>(14);
    const uint32_t q_mc_x1      = get_arg_val<uint32_t>(15);
    const uint32_t q_mc_y1      = get_arg_val<uint32_t>(16);

    const uint32_t dht        = is_full ? 16u : 8u;
    const uint32_t half_t     = dht >> 1;
    const uint32_t attn_cores = 4u;
    const uint32_t n_peers    = 3u;

    const uint32_t dst_x[4] = {q0_x, q1_x, q2_x, q3_x};
    const uint32_t dst_y[4] = {q0_y, q1_y, q2_y, q3_y};

    constexpr auto kv_args = TensorAccessorArgs<0>();
    constexpr auto ao_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset(), kv_args.next_common_runtime_args_offset()>();
    const auto kv_acc = TensorAccessor(kv_args, kv_dst_addr, 2048u);
    const auto ao_acc = TensorAccessor(ao_args, ao_addr,     2048u);

    // Reserve fixed identical-address CBs across all cores BEFORE peer writes!
    cb_reserve_back(8,  dht);
    cb_reserve_back(3,  n_peers);
    cb_reserve_back(5,  n_peers);
    cb_reserve_back(19, n_peers * dht);

    const uint32_t q_base_l1   = get_write_ptr(8);
    const uint32_t peer_m_base = get_write_ptr(3);
    const uint32_t peer_l_base = get_write_ptr(5);
    const uint32_t peer_o_base = get_write_ptr(19);

    // Read (cur_pos, update_kv, my_tr, n_active, need_kv_wait, upd_core) from NCRISC via cb_meta_w (c_22)
    cb_wait_front(22, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(22));
    const uint32_t cur_pos      = mw[0];
    const uint32_t update_kv    = mw[1];
    const uint32_t my_tr        = mw[2];
    const uint32_t n_active     = mw[3];
    const uint32_t need_kv_wait = mw[4];
    const uint32_t upd_core     = mw[5];
    cb_pop_front(22, 1);

    const uint32_t sem_q_ready  = get_semaphore(0u);
    const uint32_t sem_kv_ready = get_semaphore(1u);
    const uint32_t sem_merge    = get_semaphore(2u);

    if (head_role >= 4u && update_kv == 0u) return;

    cb_wait_front(21, 2);
    const uint32_t out0_l1 = get_read_ptr(21);
    const uint32_t out1_l1 = out0_l1 + 1024u;

    if (head_role >= 4u) {
        const uint32_t slot   = is_full ? cur_pos : (cur_pos & 511u);
        const uint32_t tr     = slot >> 5;
        const uint32_t rr     = slot & 31u;
        const uint32_t r_face = (rr >= 16u) ? 1024u : 0u;
        const uint32_t rr_off = (rr & 15u) * 32u;
        const uint32_t off0   = r_face + rr_off;
        const uint32_t off1   = r_face + 512u + rr_off;
        const uint32_t tr_row = tr * dht;
        if (is_full == 0u) {
            // Sliding L1 SRAM (16B alignment): direct 32-byte writes, 0 RMW!
            for (uint32_t t = 0u; t < half_t; ++t) {
                const uint64_t d0 = kv_acc.get_noc_addr(tr_row + t, 0u);
                noc_async_write(out0_l1 + t * 64u,       d0 + off0, 32u);
                noc_async_write(out0_l1 + t * 64u + 32u, d0 + off1, 32u);

                const uint64_t d1 = kv_acc.get_noc_addr(tr_row + half_t + t, 0u);
                noc_async_write(out1_l1 + t * 64u,       d1 + off0, 32u);
                noc_async_write(out1_l1 + t * 64u + 32u, d1 + off1, 32u);
            }
            noc_async_write_barrier();
        } else {
            // Global GDDR6 DRAM (64B DRAM alignment): aligned 2048B page RMW via idle peer_o_base + self-L1 NOC patch (0 D-cache hazard!)
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(tr_row + t, kv_acc, peer_o_base + t * 2048u);
            }
            noc_async_read_barrier();
            for (uint32_t t = 0u; t < half_t; ++t) {
                const uint32_t dst0 = peer_o_base + t * 2048u;
                noc_async_write(out0_l1 + t * 64u,       get_noc_addr(dst0 + off0), 32u);
                noc_async_write(out0_l1 + t * 64u + 32u, get_noc_addr(dst0 + off1), 32u);

                const uint32_t dst1 = peer_o_base + (half_t + t) * 2048u;
                noc_async_write(out1_l1 + t * 64u,       get_noc_addr(dst1 + off0), 32u);
                noc_async_write(out1_l1 + t * 64u + 32u, get_noc_addr(dst1 + off1), 32u);
            }
            noc_async_write_barrier();
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_write_page(tr_row + t, kv_acc, peer_o_base + t * 2048u);
            }
            noc_async_write_barrier();
        }
        cb_pop_front(21, 2);

        // Wake ONLY the single attn core whose [tr_beg, tr_end) owns upd_tr!
        if (upd_core < attn_cores) {
            noc_semaphore_inc(get_noc_addr(dst_x[upd_core], dst_y[upd_core], sem_kv_ready), 1u);
            noc_async_write_barrier();
        }
        return;
    }

    // Q cores (0..3): write row `head_role` straight into 16x32 cb_q on all 4 attn_cores (parallel unicast avoids NOC_0 mcast contention!)
    const uint32_t rr_bytes = head_role * 32u;
    for (uint32_t a = 0u; a < attn_cores; ++a) {
        for (uint32_t t = 0u; t < half_t; ++t) {
            const uint64_t d0 = get_noc_addr(dst_x[a], dst_y[a], q_base_l1 + t * 1024u);
            noc_async_write(out0_l1 + t * 64u,       d0 + rr_bytes,        32u);
            noc_async_write(out0_l1 + t * 64u + 32u, d0 + 512u + rr_bytes, 32u);

            const uint64_t d1 = get_noc_addr(dst_x[a], dst_y[a], q_base_l1 + (half_t + t) * 1024u);
            noc_async_write(out1_l1 + t * 64u,       d1 + rr_bytes,        32u);
            noc_async_write(out1_l1 + t * 64u + 32u, d1 + 512u + rr_bytes, 32u);
        }
    }
    noc_async_writes_flushed();
    for (uint32_t a = 0u; a < attn_cores; ++a) {
        noc_semaphore_inc(get_noc_addr(dst_x[a], dst_y[a], sem_q_ready), 1u);
    }
    noc_async_write_barrier();
    cb_pop_front(21, 2);

    if (head_role >= attn_cores) return;

    // Wait for all 4 Q heads to arrive in local cb_q -> push cb_q to TRISC!
    {
        volatile tt_l1_ptr uint32_t* sq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_q_ready);
        noc_semaphore_wait(sq, 4u);
        noc_semaphore_set(sq, 0u);
    }
    if (need_kv_wait != 0u) {
        volatile tt_l1_ptr uint32_t* skv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_kv_ready);
        noc_semaphore_wait(skv, 2u);
        noc_semaphore_set(skv, 0u);
        cb_reserve_back(9, 1);
        cb_push_back(9, 1);
    }
    if (my_tr == 0u) return;
    cb_push_back(8, dht);

    // Phase 2: Peer cores ship final (m, l, O) to core 0 once TRISC pushes dedicated cb_peer_m_out (c_13) after all chunks complete!
    if (head_role != 0u) {
        const uint32_t slot = head_role - 1u;
        cb_wait_front(13, 1);
        noc_async_write(get_read_ptr(13), get_noc_addr(q0_x, q0_y, peer_m_base + slot * 2048u), 2048u);
        noc_async_write(get_read_ptr(28), get_noc_addr(q0_x, q0_y, peer_l_base + slot * 2048u), 2048u);
        noc_async_write(get_read_ptr(30), get_noc_addr(q0_x, q0_y, peer_o_base + slot * dht * 2048u), dht * 2048u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(q0_x, q0_y, sem_merge), 1u);
        noc_async_write_barrier();
        cb_pop_front(13, 1);
        return;
    }

    if (n_active > 1u) {
        volatile tt_l1_ptr uint32_t* sm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_merge);
        noc_semaphore_wait(sm, n_active - 1u);
        noc_semaphore_set(sm, 0u);
        cb_push_back(3,  n_active - 1u);
        cb_push_back(5,  n_active - 1u);
        cb_push_back(19, (n_active - 1u) * dht);
    }

    cb_wait_front(31, dht);
    const uint32_t o_l1 = get_read_ptr(31);
    for (uint32_t qh = 0u; qh < 4u; ++qh) {
        const uint32_t row_off = qh * 32u;
        for (uint32_t t = 0u; t < dht; ++t) {
            const uint32_t src_t = o_l1 + t * 1024u;
            const uint64_t dst_n = ao_acc.get_noc_addr(qh * dht + t, 0u);
            noc_async_write(src_t + row_off,        dst_n,        32u);
            noc_async_write(src_t + 512u + row_off, dst_n + 512u, 32u);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(31, dht);
}
