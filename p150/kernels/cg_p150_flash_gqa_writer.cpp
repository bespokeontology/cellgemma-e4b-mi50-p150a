// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B 4-Core Parallel Split-KV Pure-Hardware Flash-GQA Writer (BRISC, 0 floats!)
// Ships peer (m, l, O) tiles to core 0, merges on core 0, and scatters 4 Q heads to 16x32 L1 WIDTH_SHARDED ao.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t ao_addr = get_arg_val<uint32_t>(0);
    const uint32_t is_full = get_arg_val<uint32_t>(1);
    const uint32_t c0_x    = get_arg_val<uint32_t>(2);
    const uint32_t c0_y    = get_arg_val<uint32_t>(3);
    const uint32_t n_peers = get_arg_val<uint32_t>(4);  // n_cores - 1 (1 for sliding, 3 for full)

    const uint32_t dht = is_full ? 16u : 8u;

    constexpr auto ao_args = TensorAccessorArgs<0>();
    const auto ao_acc = TensorAccessor(ao_args, ao_addr, 2048u);  // 32x32 BF16 tiles!

    // Read (my_tr, n_active, core_id) pushed by NCRISC into cb_meta_w (c_11)
    cb_wait_front(11, 1);
    const volatile uint32_t* mw = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(11));
    const uint32_t my_tr    = mw[0];
    const uint32_t n_active = mw[1];
    const uint32_t core_id  = mw[2];
    cb_pop_front(11, 1);

    if (my_tr == 0u) return;

    const uint32_t sem_addr = get_semaphore(0u);
    // Reserve peer CBs at fixed identical L1 addresses on all cores BEFORE peer writes!
    cb_reserve_back(8,  n_peers);
    cb_reserve_back(9,  n_peers);
    cb_reserve_back(10, n_peers * dht);
    const uint32_t peer_m_base = get_write_ptr(8);
    const uint32_t peer_l_base = get_write_ptr(9);
    const uint32_t peer_o_base = get_write_ptr(10);

    if (core_id != 0u) {
        const uint32_t slot = core_id - 1u;
        cb_wait_front(18, 1);    // m
        cb_wait_front(23, 1);    // l
        cb_wait_front(25, dht);  // O
        noc_async_write(get_read_ptr(18), get_noc_addr(c0_x, c0_y, peer_m_base + slot * 4096u), 4096u);
        noc_async_write(get_read_ptr(23), get_noc_addr(c0_x, c0_y, peer_l_base + slot * 4096u), 4096u);
        noc_async_write(get_read_ptr(25), get_noc_addr(c0_x, c0_y, peer_o_base + slot * dht * 4096u), dht * 4096u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_addr), 1u);
        noc_async_write_barrier();
        cb_pop_front(18, 1);
        cb_pop_front(23, 1);
        cb_pop_front(25, dht);
        return;
    }

    // Core 0: wait for all (n_active - 1) peers to land their (m, l, O), then push to TRISC merge!
    if (n_active > 1u) {
        volatile tt_l1_ptr uint32_t* sptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sptr, n_active - 1u);
        noc_semaphore_set(sptr, 0u);
        cb_push_back(8,  n_active - 1u);
        cb_push_back(9,  n_active - 1u);
        cb_push_back(10, (n_active - 1u) * dht);
    }

    // Wait for final BF16 O_final [dht tiles, rows 0..3 = Q heads 0..3] and scatter to 16x32 ao!
    cb_wait_front(26, dht);
    const uint32_t o_l1 = get_read_ptr(26);
    for (uint32_t qh = 0u; qh < 4u; ++qh) {
        const uint32_t row_off = qh * 32u;
        for (uint32_t t = 0u; t < dht; ++t) {
            const uint32_t src_t = o_l1 + t * 2048u;
            const uint64_t dst_n = ao_acc.get_noc_addr(qh * dht + t, 0u);
            noc_async_write(src_t + row_off,        dst_n,        32u);
            noc_async_write(src_t + 512u + row_off, dst_n + 512u, 32u);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(26, dht);
}
