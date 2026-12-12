// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B On-Device Multi-Token Prefill HeadNorm + RoPE + KV Update Kernel
// Runs across up to 96 cores: each core handles strided (tile_row tm, head_role 0..5) tasks completely
// disjointly, writing Q_sdpa [1, 4, M_pad, hd], K_sdpa [1, 1, M_pad, hd], V_sdpa [1, 1, M_pad, hd]
// AND simultaneously populating kv_s_k_l1/kv_s_v_l1 (sliding L1 ring) or kv_f_k_dram/kv_f_v_dram (global)!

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

FORCE_INLINE uint16_t f32_to_bf16_rne(float f) {
    U32F32 v;
    v.f = f;
    const uint32_t u = v.u;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

FORCE_INLINE float rsqrt_f32_exact(float x) {
    U32F32 v;
    v.f = x;
    v.u = 0x5F375A86u - (v.u >> 1);
    float y = v.f;
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

}  // namespace

void kernel_main() {
    const uint32_t qkv_addr    = get_arg_val<uint32_t>(0);  // DRAM [1, 1, M_pad, qkv_tp] TILE
    const uint32_t qnorm_addr  = get_arg_val<uint32_t>(1);  // FP32 [42, 512] RM
    const uint32_t knorm_addr  = get_arg_val<uint32_t>(2);  // FP32 [24, 512] RM
    const uint32_t rope_addr   = get_arg_val<uint32_t>(3);  // FP32 [16384, 256/128] RM
    const uint32_t q_sdpa_addr = get_arg_val<uint32_t>(4);  // DRAM [1, 4, M_pad, hd] TILE
    const uint32_t k_sdpa_addr = get_arg_val<uint32_t>(5);  // DRAM [1, 1, M_pad, hd] TILE
    const uint32_t v_sdpa_addr = get_arg_val<uint32_t>(6);  // DRAM [1, 1, M_pad, hd] TILE
    const uint32_t kv_k_addr   = get_arg_val<uint32_t>(7);  // L1 sliding or DRAM global K cache
    const uint32_t kv_v_addr   = get_arg_val<uint32_t>(8);  // L1 sliding or DRAM global V cache
    const uint32_t core_id     = get_arg_val<uint32_t>(9);  // 0..num_cores-1
    const uint32_t num_cores   = get_arg_val<uint32_t>(10);
    const uint32_t m_tokens    = get_arg_val<uint32_t>(11); // logical M (<= 1024)
    const uint32_t m_tiles     = get_arg_val<uint32_t>(12); // M_pad / 32
    const uint32_t pos_start   = get_arg_val<uint32_t>(13); // starting sequence pos (usually 0)
    const uint32_t is_full     = get_arg_val<uint32_t>(14); // 0 or 1
    const uint32_t is_shared   = get_arg_val<uint32_t>(15); // 0 or 1
    const uint32_t q_norm_row  = get_arg_val<uint32_t>(16); // layer_idx
    const uint32_t k_norm_row  = get_arg_val<uint32_t>(17); // stored_slot

    constexpr float kEps = 1e-6f;
    const uint32_t hd       = is_full ? 512u : 256u;
    const uint32_t dht      = hd >> 5;   // 8 or 16
    const uint32_t half     = hd >> 1;   // 128 or 256
    const uint32_t rope_ang = is_full ? 64u : 128u;
    const uint32_t rope_row_bytes = is_full ? 512u : 1024u;
    const uint32_t n_roles  = is_shared ? 4u : 6u;
    const uint32_t qkv_wt   = n_roles * dht;

    constexpr auto qkv_args = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset(), qkv_args.next_common_runtime_args_offset()>();
    constexpr auto kn_args  = TensorAccessorArgs<qn_args.next_compile_time_args_offset(), qn_args.next_common_runtime_args_offset()>();
    constexpr auto rp_args  = TensorAccessorArgs<kn_args.next_compile_time_args_offset(), kn_args.next_common_runtime_args_offset()>();
    constexpr auto qs_args  = TensorAccessorArgs<rp_args.next_compile_time_args_offset(), rp_args.next_common_runtime_args_offset()>();
    constexpr auto ks_args  = TensorAccessorArgs<qs_args.next_compile_time_args_offset(), qs_args.next_common_runtime_args_offset()>();
    constexpr auto vs_args  = TensorAccessorArgs<ks_args.next_compile_time_args_offset(), ks_args.next_common_runtime_args_offset()>();
    constexpr auto kvk_args = TensorAccessorArgs<vs_args.next_compile_time_args_offset(), vs_args.next_common_runtime_args_offset()>();
    constexpr auto kvv_args = TensorAccessorArgs<kvk_args.next_compile_time_args_offset(), kvk_args.next_common_runtime_args_offset()>();

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr,    2048u);
    const auto qn_acc  = TensorAccessor(qn_args,  qnorm_addr,  2048u);
    const auto kn_acc  = TensorAccessor(kn_args,  knorm_addr,  2048u);
    const auto rp_acc  = TensorAccessor(rp_args,  rope_addr,   rope_row_bytes);
    const auto qs_acc  = TensorAccessor(qs_args,  q_sdpa_addr, 2048u);
    const auto ks_acc  = TensorAccessor(ks_args,  k_sdpa_addr, 2048u);
    const auto vs_acc  = TensorAccessor(vs_args,  v_sdpa_addr, 2048u);
    const auto kvk_acc = TensorAccessor(kvk_args, kv_k_addr,   2048u);
    const auto kvv_acc = TensorAccessor(kvv_args, kv_v_addr,   2048u);

    cb_reserve_back(0, 1);
    const uint32_t base_l1 = get_write_ptr(0);
    // Scratch layout (total 40960 B):
    //   [0..2047]:     qn_f32[512]
    //   [2048..4095]:  kn_f32[512]
    //   [4096..5119]:  rope_f32[256]
    //   [5120..7167]:  tmp_f32[512]
    //   [7168..39935]: tiles_buf[16 * 2048 B] (32768 B: holds 1 entire 32-token head strip!)
    const uint32_t qn_l1    = base_l1;
    const uint32_t kn_l1    = base_l1 + 2048u;
    const uint32_t rp_l1    = base_l1 + 4096u;
    float* tmp_f32          = reinterpret_cast<float*>(base_l1 + 5120u);
    const uint32_t tiles_l1 = base_l1 + 7168u;

    noc_async_read(qn_acc.get_noc_addr(q_norm_row, 0u), qn_l1, hd * 4u);
    if (!is_shared) {
        noc_async_read(kn_acc.get_noc_addr(k_norm_row, 0u), kn_l1, hd * 4u);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr float* qnw = reinterpret_cast<const volatile tt_l1_ptr float*>(qn_l1);
    const volatile tt_l1_ptr float* knw = reinterpret_cast<const volatile tt_l1_ptr float*>(kn_l1);
    const volatile tt_l1_ptr float* rcos = reinterpret_cast<const volatile tt_l1_ptr float*>(rp_l1);
    const volatile tt_l1_ptr float* rsin = rcos + rope_ang;
    const float inv_hd = is_full ? (1.0f / 512.0f) : (1.0f / 256.0f);

    const uint32_t total_tasks = m_tiles * n_roles;
    for (uint32_t task = core_id; task < total_tasks; task += num_cores) {
        const uint32_t tm   = task / n_roles;
        const uint32_t role = task - tm * n_roles;  // 0..3=Q, 4=K, 5=V

        // Read all dht tiles for (tm, role) from qkv_dram
        const uint32_t src_base = tm * qkv_wt + role * dht;
        for (uint32_t t = 0u; t < dht; ++t) {
            noc_async_read_tile(src_base + t, qkv_acc, tiles_l1 + t * 2048u);
        }
        noc_async_read_barrier();

        const volatile tt_l1_ptr float* nw = (role < 4u) ? qnw : ((role == 4u) ? knw : nullptr);

        // Process each of the 32 rows inside this tile-row in place!
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t m_idx = tm * 32u + r;
            const uint32_t r_face = (r >= 16u) ? 512u : 0u;
            const uint32_t rr_u16 = (r & 15u) * 16u;

            if (m_idx >= m_tokens) {
                // Zero padded tail rows cleanly
                for (uint32_t t = 0u; t < dht; ++t) {
                    volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        tp[r_face + rr_u16 + c]        = 0u;
                        tp[r_face + 256u + rr_u16 + c] = 0u;
                    }
                }
                continue;
            }

            const uint32_t pos = pos_start + m_idx;
            if (role < 5u) {
                noc_async_read(rp_acc.get_noc_addr(pos, 0u), rp_l1, rope_row_bytes);
            }

            // Unpack row r across all dht tiles into tmp_f32[0..hd-1]
            float ss = 0.0f;
            for (uint32_t t = 0u; t < dht; ++t) {
                const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                const uint32_t col0 = t * 32u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const float v0 = bf16_to_f32(tp[r_face + rr_u16 + c]);
                    const float v1 = bf16_to_f32(tp[r_face + 256u + rr_u16 + c]);
                    tmp_f32[col0 + c]       = v0;
                    tmp_f32[col0 + 16u + c] = v1;
                    ss += v0 * v0 + v1 * v1;
                }
            }
            if (role < 5u) noc_async_read_barrier();

            const float inv = rsqrt_f32_exact(ss * inv_hd + kEps);
            if (role < 5u) {
                for (uint32_t d = 0u; d < hd; ++d) {
                    tmp_f32[d] = bf16_to_f32(f32_to_bf16_rne(tmp_f32[d] * inv * nw[d]));
                }
                for (uint32_t j = 0u; j < rope_ang; ++j) {
                    const float x0 = tmp_f32[j];
                    const float x1 = tmp_f32[j + half];
                    const float cs = rcos[j];
                    const float sn = rsin[j];
                    tmp_f32[j]        = x0 * cs - x1 * sn;
                    tmp_f32[j + half] = x1 * cs + x0 * sn;
                }
            } else {
                for (uint32_t d = 0u; d < hd; ++d) {
                    tmp_f32[d] = tmp_f32[d] * inv;
                }
            }

            // Pack row r back into tiles_l1 (uncached volatile tt_l1_ptr!)
            for (uint32_t t = 0u; t < dht; ++t) {
                volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                const uint32_t col0 = t * 32u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    tp[r_face + rr_u16 + c]        = f32_to_bf16_rne(tmp_f32[col0 + c]);
                    tp[r_face + 256u + rr_u16 + c] = f32_to_bf16_rne(tmp_f32[col0 + 16u + c]);
                }
            }
        }

        // Write processed dht tiles to SDPA input tensor AND (if K/V) directly to KV cache!
        const uint32_t valid_tiles = (m_tokens + 31u) >> 5;
        if (role < 4u) {
            const uint32_t q_dst_base = (role * m_tiles + tm) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_write_tile(q_dst_base + t, qs_acc, tiles_l1 + t * 2048u);
            }
        } else {
            const uint32_t kv_dst_base = tm * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                if (role == 4u) noc_async_write_tile(kv_dst_base + t, ks_acc, tiles_l1 + t * 2048u);
                else            noc_async_write_tile(kv_dst_base + t, vs_acc, tiles_l1 + t * 2048u);
            }
            const bool write_cache = is_full
                ? (tm < valid_tiles)
                : (tm < valid_tiles && (valid_tiles <= 16u || tm + 16u >= valid_tiles));
            if (write_cache) {
                const uint32_t rem = m_tokens & 31u;
                // When sliding prompt > 512 and m_tokens % 32 != 0, merge rows [rem..31] from (tm - 16)
                // into the boundary ring tile so zero-padded tail rows never clobber live [m_tokens-512..]!
                if (!is_full && m_tokens > 512u && tm + 1u == valid_tiles && rem != 0u) {
                    noc_async_write_barrier();  // ensure SDPA write of zero-padded tiles_l1 completed
                    const uint32_t tm_prev = tm - 16u;
                    const uint32_t prev_src_base = tm_prev * qkv_wt + role * dht;
                    // For sliding layers dht==8, so tiles_l1 (16 * 2048 B) holds two full 8-tile strips!
                    const uint32_t prev_tiles_l1 = tiles_l1 + 8u * 2048u;
                    for (uint32_t t = 0u; t < dht; ++t) {
                        noc_async_read_tile(prev_src_base + t, qkv_acc, prev_tiles_l1 + t * 2048u);
                    }
                    noc_async_read_barrier();
                    for (uint32_t r = rem; r < 32u; ++r) {
                        const uint32_t r_face = (r >= 16u) ? 512u : 0u;
                        const uint32_t rr_u16 = (r & 15u) * 16u;
                        const uint32_t pos_prev = pos_start + tm_prev * 32u + r;
                        if (role == 4u) {
                            noc_async_read(rp_acc.get_noc_addr(pos_prev, 0u), rp_l1, rope_row_bytes);
                        }
                        float ss = 0.0f;
                        for (uint32_t t = 0u; t < dht; ++t) {
                            const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(prev_tiles_l1 + t * 2048u);
                            const uint32_t col0 = t * 32u;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                const float v0 = bf16_to_f32(tp[r_face + rr_u16 + c]);
                                const float v1 = bf16_to_f32(tp[r_face + 256u + rr_u16 + c]);
                                tmp_f32[col0 + c]       = v0;
                                tmp_f32[col0 + 16u + c] = v1;
                                ss += v0 * v0 + v1 * v1;
                            }
                        }
                        if (role == 4u) noc_async_read_barrier();
                        const float inv = rsqrt_f32_exact(ss * inv_hd + kEps);
                        if (role == 4u) {
                            for (uint32_t d = 0u; d < hd; ++d) {
                                tmp_f32[d] = bf16_to_f32(f32_to_bf16_rne(tmp_f32[d] * inv * nw[d]));
                            }
                            for (uint32_t j = 0u; j < rope_ang; ++j) {
                                const float x0 = tmp_f32[j];
                                const float x1 = tmp_f32[j + half];
                                const float cs = rcos[j];
                                const float sn = rsin[j];
                                tmp_f32[j]        = x0 * cs - x1 * sn;
                                tmp_f32[j + half] = x1 * cs + x0 * sn;
                            }
                        } else {
                            for (uint32_t d = 0u; d < hd; ++d) {
                                tmp_f32[d] = tmp_f32[d] * inv;
                            }
                        }
                        for (uint32_t t = 0u; t < dht; ++t) {
                            volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                            const uint32_t col0 = t * 32u;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                tp[r_face + rr_u16 + c]        = f32_to_bf16_rne(tmp_f32[col0 + c]);
                                tp[r_face + 256u + rr_u16 + c] = f32_to_bf16_rne(tmp_f32[col0 + 16u + c]);
                            }
                        }
                    }
                }
                const uint32_t cache_tr = is_full ? ((pos_start >> 5) + tm) : (((pos_start >> 5) + tm) & 15u);
                const uint32_t cache_base = cache_tr * dht;
                for (uint32_t t = 0u; t < dht; ++t) {
                    if (role == 4u) noc_async_write_tile(cache_base + t, kvk_acc, tiles_l1 + t * 2048u);
                    else            noc_async_write_tile(cache_base + t, kvv_acc, tiles_l1 + t * 2048u);
                }
            }
        }
        noc_async_write_barrier();
    }
}
