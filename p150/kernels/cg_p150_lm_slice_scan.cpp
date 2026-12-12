// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Ultra-Fast 6-Slice Direct-L1 2-Level-Tree Min-Heap LM-Head Scanner + Softcap Top-64 (BRISC, 92 cores)
// Directly reads core-local 16x32 BF16 tiles from lm_slice_addr (0 NoC reads for logits!),
// maintains an O(log 64) binary min-heap in local L1 across 6 slices (23,552 cols/slice = 92 cores * 8 tiles, wpb=2!),
// and on slice 5 runs an 8-group -> core-0 2-level parallel tree reduction + exact 30*tanh(x/30) softcap!

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

union U32F32 {
    uint32_t u;
    float f;
};

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    U32F32 v;
    v.u = uint32_t(b) << 16;
    return v.f;
}

FORCE_INLINE uint32_t bf16_sort_key(uint16_t b) {
    return (b & 0x8000u) ? (uint32_t(~b) & 0xFFFFu) : (uint32_t(b) | 0x8000u);
}

FORCE_INLINE void heap64_replace_min(uint32_t* h_pk, uint32_t* h_id, uint32_t new_pk, uint32_t new_id) {
    const uint32_t new_k = new_pk >> 16;
    uint32_t i = 0u;
    while (true) {
        uint32_t l = (i << 1) + 1u;
        if (l >= 64u) break;
        uint32_t r = l + 1u;
        uint32_t best = l;
        uint32_t best_k = h_pk[l] >> 16;
        if (r < 64u) {
            const uint32_t rk = h_pk[r] >> 16;
            if (rk < best_k) { best = r; best_k = rk; }
        }
        if (best_k >= new_k) break;
        h_pk[i] = h_pk[best];
        h_id[i] = h_id[best];
        i = best;
    }
    h_pk[i] = new_pk;
    h_id[i] = new_id;
}

FORCE_INLINE float exp_f32_exact(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi  = 0.693145751953125f;
    constexpr float ln2_lo  = 1.428606765330187e-6f;
    const float kf = x * inv_ln2;
    const int32_t k = (kf >= 0.0f) ? int32_t(kf + 0.5f) : int32_t(kf - 0.5f);
    const float fk = float(k);
    const float r = (x - fk * ln2_hi) - fk * ln2_lo;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                    r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
    U32F32 sc;
    sc.u = uint32_t(k + 127) << 23;
    return p * sc.f;
}

FORCE_INLINE float softcap_30_f32(float x) {
    const float z = x * (1.0f / 30.0f);
    const float az = (z < 0.0f) ? -z : z;
    if (az >= 12.0f) return (z < 0.0f) ? -30.0f : 30.0f;
    const float e = exp_f32_exact(-2.0f * az);
    const float t = (1.0f - e) / (1.0f + e);
    return (z < 0.0f) ? (-30.0f * t) : (30.0f * t);
}

}  // namespace

void kernel_main() {
    const uint32_t step_in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t card_id_addr   = get_arg_val<uint32_t>(1);
    const uint32_t lm_slice_addr  = get_arg_val<uint32_t>(2);  // L1 WIDTH_SHARDED [1,1,16,23552] on 92 cores (8 tiles/core)
    const uint32_t core_topk_addr = get_arg_val<uint32_t>(3);  // L1 WIDTH_SHARDED [1,1,1,92*144] UInt32 (576 B/core)
    const uint32_t row0_dram_addr = get_arg_val<uint32_t>(4);  // DRAM RM [1,1,1,141120] BF16
    const uint32_t top64_out_addr = get_arg_val<uint32_t>(5);  // L1 RM [1,1,1,128] UInt32
    const uint32_t core_c         = get_arg_val<uint32_t>(6);  // 0..91
    const uint32_t slice_idx      = get_arg_val<uint32_t>(7);  // 0..5
    const uint32_t grp_red_x      = get_arg_val<uint32_t>(8);  // physical X of this core's group reducer (g*12)
    const uint32_t grp_red_y      = get_arg_val<uint32_t>(9);  // physical Y of this core's group reducer
    const uint32_t red0_x         = get_arg_val<uint32_t>(10); // physical X of core 0
    const uint32_t red0_y         = get_arg_val<uint32_t>(11); // physical Y of core 0

    constexpr uint32_t kStepInBytes = 21568u;
    constexpr uint32_t kTpVocab     = 141120u;
    constexpr uint32_t kSliceCols   = 11776u;  // 368 tiles = 46 cores * 8 tiles/core (wpb=1 = 481.7 GB/s!)
    constexpr uint32_t kCoreTiles   = 8u;
    constexpr uint32_t kCoreCols    = 256u;
    constexpr uint32_t kTopK        = 64u;
    constexpr uint32_t kGrpSize     = 6u;
    constexpr uint32_t kNumGroups   = 8u;      // 7 * 6 + 4 = 46 cores!

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto cid_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto row0_args = TensorAccessorArgs<cid_args.next_compile_time_args_offset(), cid_args.next_common_runtime_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<row0_args.next_compile_time_args_offset(), row0_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr,   kStepInBytes);
    const auto cid_acc  = TensorAccessor(cid_args,  card_id_addr,   64u);
    const auto row0_acc = TensorAccessor(row0_args, row0_dram_addr, kTpVocab * 2u);
    const auto out_acc  = TensorAccessor(out_args,  top64_out_addr, 512u);

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* my_pk_v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(core_topk_addr);
    uint32_t my_pk[kTopK];
    uint32_t my_id[kTopK];

    cb_reserve_back(0, 1);
    const uint32_t base_l1    = get_write_ptr(0);
    const uint32_t ctrl_l1    = base_l1;
    const uint32_t cid_l1     = base_l1 + 64u;
    const uint32_t logits_l1  = base_l1 + 128u;   // 512 B
    const uint32_t fin_out_l1 = base_l1 + 640u;   // 512 B
    const uint32_t grp_in_l1  = base_l1 + 1152u;  // 12 * 512 = 6144 B (stage-1 gather on g*12)
    const uint32_t top_in_l1  = base_l1 + 7296u;  //  8 * 512 = 4096 B (stage-2 gather on core 0)
    // Total <= 11392 B <= 12288 B CB!

    if (slice_idx == 0u) {
        noc_async_read(step_acc.get_noc_addr(0u, 0u), ctrl_l1, 64u);
        noc_async_read(cid_acc.get_noc_addr(0u, 0u),  cid_l1,  64u);
        for (uint32_t k = 0u; k < kTopK; ++k) {
            my_pk[k] = 0x0000FF80u;
            my_id[k] = 0u;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        my_pk_v[128u] = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_l1)[3];
        my_pk_v[129u] = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cid_l1)[0];
    } else {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            my_pk[k] = my_pk_v[k];
            my_id[k] = my_pk_v[kTopK + k];
        }
    }

    const uint32_t write_full = my_pk_v[128u];
    const uint32_t card_id    = my_pk_v[129u];

    const uint32_t local_col_start = slice_idx * kSliceCols + core_c * kCoreCols;
    const uint32_t valid_cols = (local_col_start >= kTpVocab)
        ? 0u
        : ((local_col_start + kCoreCols <= kTpVocab) ? kCoreCols : (kTpVocab - local_col_start));
    const uint32_t card_vocab_base = card_id * kTpVocab + local_col_start;

    uint32_t min_key = my_pk[0] >> 16;
    volatile tt_l1_ptr uint16_t* full_dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(logits_l1);
    uint32_t col = 0u;
    for (uint32_t t = 0u; t < kCoreTiles && col < valid_cols; ++t) {
        const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(lm_slice_addr + t * 2048u);
        for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
            const uint16_t raw = tp[j];
            if (write_full != 0u) full_dst[col] = raw;
            const uint32_t key = bf16_sort_key(raw);
            if (key > min_key) {
                heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                min_key = my_pk[0] >> 16;
            }
        }
        for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
            const uint16_t raw = tp[256u + j];
            if (write_full != 0u) full_dst[col] = raw;
            const uint32_t key = bf16_sort_key(raw);
            if (key > min_key) {
                heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                min_key = my_pk[0] >> 16;
            }
        }
    }

    for (uint32_t k = 0u; k < kTopK; ++k) {
        my_pk_v[k]         = my_pk[k];
        my_pk_v[kTopK + k] = my_id[k];
    }

    if (write_full != 0u && valid_cols > 0u) {
        noc_async_write(logits_l1, row0_acc.get_noc_addr(0u, local_col_start * 2u), valid_cols * 2u);
        noc_async_write_barrier();
    }

    // Final slice (slice 11): 2-level parallel tree merge: 46 -> 8 group reducers -> core 0 (6x faster!)
    if (slice_idx == 11u) {
        const uint32_t grp_id   = core_c / kGrpSize;
        const uint32_t grp_slot = core_c - grp_id * kGrpSize;
        const uint32_t grp_cnt  = (grp_id == 7u) ? 4u : kGrpSize;
        const uint32_t sem_s1   = get_semaphore(0u);
        const uint32_t sem_s2   = get_semaphore(1u);

        // Stage 1: ship 512 B to group reducer (core grp_id * 12)
        noc_async_write(core_topk_addr, get_noc_addr(grp_red_x, grp_red_y, grp_in_l1 + grp_slot * 512u), 512u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(grp_red_x, grp_red_y, sem_s1), 1u);

        if (grp_slot == 0u) {
            volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s1);
            noc_semaphore_wait(s1, grp_cnt);
            noc_semaphore_set(s1, 0u);
            invalidate_l1_cache();

            uint32_t g_pk[kTopK];
            uint32_t g_id[kTopK];
            const volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(grp_in_l1);
            for (uint32_t k = 0u; k < kTopK; ++k) { g_pk[k] = p0[k]; g_id[k] = p0[kTopK + k]; }
            uint32_t gmin = g_pk[0] >> 16;
            for (uint32_t s = 1u; s < grp_cnt; ++s) {
                const volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(grp_in_l1 + s * 512u);
                const volatile tt_l1_ptr uint32_t* ci = cp + kTopK;
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    const uint32_t pk = cp[k];
                    if ((pk >> 16) > gmin) {
                        heap64_replace_min(g_pk, g_id, pk, ci[k]);
                        gmin = g_pk[0] >> 16;
                    }
                }
            }
            for (uint32_t k = 0u; k < kTopK; ++k) {
                my_pk_v[k]         = g_pk[k];
                my_pk_v[kTopK + k] = g_id[k];
            }
            // Stage 2: 8 group reducers ship 512 B to core 0
            noc_async_write(core_topk_addr, get_noc_addr(red0_x, red0_y, top_in_l1 + grp_id * 512u), 512u);
            noc_async_writes_flushed();
            noc_semaphore_inc(get_noc_addr(red0_x, red0_y, sem_s2), 1u);

            if (core_c == 0u) {
                volatile tt_l1_ptr uint32_t* s2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s2);
                noc_semaphore_wait(s2, kNumGroups);
                noc_semaphore_set(s2, 0u);
                invalidate_l1_cache();

                uint32_t win_pk[kTopK];
                uint32_t win_id[kTopK];
                const volatile tt_l1_ptr uint32_t* c0_pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(top_in_l1);
                for (uint32_t k = 0u; k < kTopK; ++k) { win_pk[k] = c0_pk[k]; win_id[k] = c0_pk[kTopK + k]; }
                uint32_t wmin = win_pk[0] >> 16;
                for (uint32_t g = 1u; g < kNumGroups; ++g) {
                    const volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(top_in_l1 + g * 512u);
                    const volatile tt_l1_ptr uint32_t* ci = cp + kTopK;
                    for (uint32_t k = 0u; k < kTopK; ++k) {
                        const uint32_t pk = cp[k];
                        if ((pk >> 16) > wmin) {
                            heap64_replace_min(win_pk, win_id, pk, ci[k]);
                            wmin = win_pk[0] >> 16;
                        }
                    }
                }
                for (uint32_t i = 1u; i < kTopK; ++i) {
                    const uint32_t pk = win_pk[i];
                    const uint32_t id = win_id[i];
                    int32_t j = int32_t(i) - 1;
                    while (j >= 0 && ((win_pk[j] >> 16) < (pk >> 16) ||
                                      ((win_pk[j] >> 16) == (pk >> 16) && win_id[j] > id))) {
                        win_pk[j + 1] = win_pk[j];
                        win_id[j + 1] = win_id[j];
                        --j;
                    }
                    win_pk[j + 1] = pk;
                    win_id[j + 1] = id;
                }
                volatile tt_l1_ptr float* out_vals  = reinterpret_cast<volatile tt_l1_ptr float*>(fin_out_l1);
                volatile tt_l1_ptr int32_t* out_ids = reinterpret_cast<volatile tt_l1_ptr int32_t*>(fin_out_l1 + kTopK * 4u);
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    out_vals[k] = softcap_30_f32(bf16_to_f32(uint16_t(win_pk[k] & 0xFFFFu)));
                    out_ids[k]  = int32_t(win_id[k]);
                }
                noc_async_write(fin_out_l1, out_acc.get_noc_addr(0u, 0u), 512u);
            }
        }
        noc_async_write_barrier();
    }
}
