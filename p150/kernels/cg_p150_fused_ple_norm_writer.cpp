// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Super-Kernel #2: Fused PostFFN-RMSNorm + PLE Gate/Mul/Proj + PostPLE-RMSNorm + LayerScalar + Next-InNorm Writer (BRISC, 8 DRAM-opt cores, 0 floats!)
// 100% hardware TRISC rsqrt_tile (zero BRISC D-cache float writes!).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

template <typename Acc>
FORCE_INLINE void write_rows_to_10_tiles(uint32_t src_l1, const Acc& acc, uint32_t t0) {
    for (uint32_t r = 0u; r < 10u; ++r) {
        const uint64_t a = acc.get_noc_addr(t0 + r, 0u);
        noc_async_write(src_l1 + r * 32u,        a,        32u);
        noc_async_write(src_l1 + 512u + r * 32u, a + 512u, 32u);
    }
}

FORCE_INLINE void zero_rows_10_15_bf16(uint32_t l1_addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    for (uint32_t i = 80u; i < 128u; ++i) p[i] = 0u;
    for (uint32_t i = 208u; i < 256u; ++i) p[i] = 0u;
}

}  // namespace

void kernel_main() {
    const uint32_t h_out_addr  = get_arg_val<uint32_t>(0);
    const uint32_t xn_out_addr = get_arg_val<uint32_t>(1);
    const uint32_t core_c      = get_arg_val<uint32_t>(2);  // 0..7 (bank-matched!)
    const uint32_t emit_h_next = get_arg_val<uint32_t>(3);  // 1 for l < 41, 0 for l == 41
    const uint32_t xn_page_b   = get_arg_val<uint32_t>(4);
    uint32_t px[8], py[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        px[i] = get_arg_val<uint32_t>(5u + i * 2u);
        py[i] = get_arg_val<uint32_t>(6u + i * 2u);
    }
    const uint32_t c0_x = px[0];
    const uint32_t c0_y = py[0];

    const uint32_t t0 = core_c * 10u;

    constexpr auto h_args  = TensorAccessorArgs<0>();
    constexpr auto xn_args = TensorAccessorArgs<h_args.next_compile_time_args_offset(), h_args.next_common_runtime_args_offset()>();

    const auto h_acc  = TensorAccessor(h_args,  h_out_addr,  2048u);
    const auto xn_acc = TensorAccessor(xn_args, xn_out_addr, xn_page_b);

    cb_reserve_back(15, 1);
    const uint32_t scratch_l1 = get_write_ptr(15);
    const uint32_t pm_buf_l1  = scratch_l1 + 384u;

    cb_reserve_back(11, 1);
    const uint32_t h2_full_l1 = get_write_ptr(11);

    cb_reserve_back(14, 1);
    const uint32_t pp_l1 = get_write_ptr(14);
    zero_rows_10_15_bf16(pp_l1);

    if (core_c == 0u) {
        cb_reserve_back(8, 1);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(8));
        for (uint32_t i = 0u; i < 512u; ++i) z[i] = 0u;
    }

    auto run_allreduce_inv = [&](uint32_t ss_off, uint32_t sem_gather_id, uint32_t sem_wake_id, bool reserve_c8) {
        cb_reserve_back(7, 1);
        const uint32_t inv_in_l1 = get_write_ptr(7);

        const uint32_t gather_sem_addr = get_semaphore(sem_gather_id);
        const uint32_t wake_sem_addr   = get_semaphore(sem_wake_id);

        cb_wait_front(17, 1);
        const uint32_t ss_l1 = get_read_ptr(17);
        noc_async_write(ss_l1, get_noc_addr(c0_x, c0_y, scratch_l1 + ss_off + core_c * 16u), 16u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, gather_sem_addr), 1u);
        cb_pop_front(17, 1);

        if (core_c == 0u) {
            volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem_addr);
            noc_semaphore_wait(gsem, 8u);
            noc_semaphore_set(gsem, 0u);
            invalidate_l1_cache();

            if (reserve_c8) cb_reserve_back(8, 1);
            const uint32_t red_l1 = get_write_ptr(8);
            const volatile tt_l1_ptr uint32_t* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_l1 + ss_off);
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(red_l1);
            for (uint32_t c = 0u; c < 8u; ++c) dst[c] = src[c * 4u];
            cb_push_back(8, 1);

            cb_wait_front(18, 1);
            const uint32_t inv_out_l1 = get_read_ptr(18);
            for (uint32_t p = 0u; p < 8u; ++p) {
                noc_async_write(inv_out_l1, get_noc_addr(px[p], py[p], inv_in_l1), 16u);
            }
            noc_async_writes_flushed();
            for (uint32_t p = 1u; p < 8u; ++p) {
                noc_semaphore_inc(get_noc_addr(px[p], py[p], wake_sem_addr), 1u);
            }
            noc_async_write_barrier();
            cb_pop_front(18, 1);
        } else {
            volatile tt_l1_ptr uint32_t* wsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wake_sem_addr);
            noc_semaphore_wait(wsem, 1u);
            noc_semaphore_set(wsem, 0u);
        }
        cb_push_back(7, 1);
    };

    run_allreduce_inv(0u, 0u, 1u, false);

    {
        const uint32_t sem_g = get_semaphore(2u);
        const uint32_t sem_w = get_semaphore(3u);

        cb_wait_front(21, 1);
        const uint32_t h2_l1 = get_read_ptr(21);
        for (uint32_t r = 0u; r < 10u; ++r) {
            const uint32_t dst_off = (t0 + r) * 64u;
            noc_async_write(h2_l1 + r * 32u,        get_noc_addr(c0_x, c0_y, h2_full_l1 + dst_off),       32u);
            noc_async_write(h2_l1 + 512u + r * 32u, get_noc_addr(c0_x, c0_y, h2_full_l1 + dst_off + 32u), 32u);
        }
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_g), 1u);
        cb_pop_front(21, 1);

        if (core_c == 0u) {
            volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_g);
            noc_semaphore_wait(gsem, 8u);
            noc_semaphore_set(gsem, 0u);
            for (uint32_t p = 1u; p < 8u; ++p) {
                noc_async_write(h2_full_l1, get_noc_addr(px[p], py[p], h2_full_l1), 5120u);
            }
            noc_async_writes_flushed();
            for (uint32_t p = 1u; p < 8u; ++p) {
                noc_semaphore_inc(get_noc_addr(px[p], py[p], sem_w), 1u);
            }
            noc_async_write_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* wsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w);
            noc_semaphore_wait(wsem, 1u);
            noc_semaphore_set(wsem, 0u);
        }
        cb_push_back(11, 1);
    }

    {
        const uint32_t sem_g = get_semaphore(4u);
        const uint32_t sem_w = get_semaphore(5u);

        cb_wait_front(22, 1);
        const uint32_t pm_loc_l1 = get_read_ptr(22);
        noc_async_write(pm_loc_l1,        get_noc_addr(c0_x, c0_y, pm_buf_l1 + core_c * 64u),       32u);
        noc_async_write(pm_loc_l1 + 512u, get_noc_addr(c0_x, c0_y, pm_buf_l1 + core_c * 64u + 32u), 32u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_g), 1u);
        cb_pop_front(22, 1);

        if (core_c == 0u) {
            volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_g);
            noc_semaphore_wait(gsem, 8u);
            noc_semaphore_set(gsem, 0u);
            for (uint32_t p = 1u; p < 8u; ++p) {
                noc_async_write(pm_buf_l1, get_noc_addr(px[p], py[p], pm_buf_l1), 512u);
            }
            noc_async_writes_flushed();
            for (uint32_t p = 1u; p < 8u; ++p) {
                noc_semaphore_inc(get_noc_addr(px[p], py[p], sem_w), 1u);
            }
            noc_async_write_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* wsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_w);
            noc_semaphore_wait(wsem, 1u);
            noc_semaphore_set(wsem, 0u);
        }
        invalidate_l1_cache();

        cb_reserve_back(13, 8);
        const uint32_t pm_in_base = get_write_ptr(13);
        const volatile tt_l1_ptr uint64_t* pm_u64 = reinterpret_cast<const volatile tt_l1_ptr uint64_t*>(pm_buf_l1);
        for (uint32_t k = 0u; k < 8u; ++k) {
            const volatile tt_l1_ptr uint64_t* src = pm_u64 + k * 8u;
            volatile tt_l1_ptr uint64_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(pm_in_base + k * 1024u);
            volatile tt_l1_ptr uint64_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(pm_in_base + k * 1024u + 512u);
            d0[0] = src[0]; d0[1] = src[1]; d0[2] = src[2]; d0[3] = src[3];
            d1[0] = src[4]; d1[1] = src[5]; d1[2] = src[6]; d1[3] = src[7];
        }
        cb_push_back(13, 8);
    }

    {
        cb_wait_front(23, 10);
        invalidate_l1_cache();
        const uint32_t pp_raw_base = get_read_ptr(23);
        for (uint32_t r = 0u; r < 10u; ++r) {
            const volatile tt_l1_ptr uint64_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint64_t*>(pp_raw_base + r * 1024u);
            const volatile tt_l1_ptr uint64_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint64_t*>(pp_raw_base + r * 1024u + 512u);
            volatile tt_l1_ptr uint64_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(pp_l1 + r * 32u);
            volatile tt_l1_ptr uint64_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(pp_l1 + 512u + r * 32u);
            d0[0] = s0[0]; d0[1] = s0[1]; d0[2] = s0[2]; d0[3] = s0[3];
            d1[0] = s1[0]; d1[1] = s1[1]; d1[2] = s1[2]; d1[3] = s1[3];
        }
        cb_pop_front(23, 10);
        cb_push_back(14, 1);
    }

    run_allreduce_inv(128u, 6u, 7u, true);

    if (emit_h_next != 0u) {
        cb_wait_front(24, 1);
        write_rows_to_10_tiles(get_read_ptr(24), h_acc, t0);
        noc_async_writes_flushed();
        cb_pop_front(24, 1);
    }

    run_allreduce_inv(256u, 0u, 1u, true);

    cb_wait_front(25, 1);
    write_rows_to_10_tiles(get_read_ptr(25), xn_acc, t0);
    noc_async_writes_flushed();
    cb_pop_front(25, 1);

    noc_async_write_barrier();
}
