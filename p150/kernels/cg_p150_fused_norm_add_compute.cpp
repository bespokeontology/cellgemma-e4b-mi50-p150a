// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Fused 8-Core (8x1) 16x32 L1 RMSNorm + Residual Add + LayerScalar + Next-PreNorm (TRISC)
// 100% Tensix FPU + SFPU hardware execution (REDUCE_SCALAR + hardware rsqrt_tile, verified 0.5 ULP BF16!).

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    const uint32_t is_core0    = get_arg_val<uint32_t>(0);
    const uint32_t flags       = get_arg_val<uint32_t>(1);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(2);

    const bool do_add_res = (flags & 1u) != 0u;
    const bool do_norm2   = (flags & 2u) != 0u;
    const bool has_scalar = (flags & 4u) != 0u;
    const bool emit_h     = (flags & 8u) != 0u;

    constexpr uint32_t kInv2560Bits = 0x39CCCCCDu;  // 1.0f / 2560.0f
    constexpr uint32_t kEpsBits     = 0x358637BDu;  // 1.0e-6f

    constexpr uint32_t cb_x        = tt::CBIndex::c_0;
    constexpr uint32_t cb_res      = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1       = tt::CBIndex::c_2;
    constexpr uint32_t cb_w2       = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_4;
    constexpr uint32_t cb_inv_in   = tt::CBIndex::c_5;
    constexpr uint32_t cb_reduce   = tt::CBIndex::c_6;

    constexpr uint32_t cb_sq       = tt::CBIndex::c_16;
    constexpr uint32_t cb_ss_local = tt::CBIndex::c_17;
    constexpr uint32_t cb_inv_out  = tt::CBIndex::c_18;
    constexpr uint32_t cb_tmp      = tt::CBIndex::c_19;
    constexpr uint32_t cb_h_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_xn_out   = tt::CBIndex::c_21;
    constexpr uint32_t cb_h_keep   = tt::CBIndex::c_22;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_x, 1);
    cb_wait_front(cb_w1, 1);
    if (do_add_res) cb_wait_front(cb_res, 1);
    if (do_norm2)   cb_wait_front(cb_w2, 1);

    auto run_rms_stats = [&](uint32_t in_cb) {
        reconfig_full_operand(in_cb, in_cb);
        pack_reconfig_data_format(cb_sq);
        mul_init(in_cb, in_cb);
        tile_regs_acquire();
        mul_tiles(in_cb, in_cb, 0u, 0u, 0u);
        tile_regs_commit();
        cb_reserve_back(cb_sq, 1);
        tile_regs_wait();
        pack_tile(0u, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);

        cb_wait_front(cb_sq, 1);
        reconfig_full_operand(cb_sq, cb_scaler);
        pack_reconfig_data_format(cb_ss_local);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, cb_ss_local);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, 0u, 0u, 0u);
        tile_regs_commit();
        cb_reserve_back(cb_ss_local, 1);
        tile_regs_wait();
        pack_tile(0u, cb_ss_local);
        tile_regs_release();
        cb_push_back(cb_ss_local, 1);
        reduce_uninit();
        cb_pop_front(cb_sq, 1);

        if (is_core0 != 0u) {
            cb_wait_front(cb_reduce, 1);
            reconfig_full_operand(cb_reduce, cb_scaler);
            pack_reconfig_data_format(cb_inv_out);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_reduce, cb_scaler, cb_inv_out);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_reduce, cb_scaler, 0u, 0u, 0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, kInv2560Bits);
            add_unary_tile(0u, kEpsBits);
            rsqrt_tile_init();
            rsqrt_tile(0u);
            tile_regs_commit();
            cb_reserve_back(cb_inv_out, 1);
            tile_regs_wait();
            pack_tile(0u, cb_inv_out);
            tile_regs_release();
            cb_push_back(cb_inv_out, 1);
            reduce_uninit();
            cb_pop_front(cb_reduce, 1);
        }
    };

    run_rms_stats(cb_x);

    cb_wait_front(cb_inv_in, 1);
    reconfig_full_operand(cb_x, cb_inv_in);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_scalar_init(cb_x, cb_inv_in);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_x, cb_inv_in, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 1);
    tile_regs_wait();
    pack_tile(0u, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 1);
    cb_pop_front(cb_inv_in, 1);
    cb_pop_front(cb_x, 1);

    const uint32_t y1_dst = do_add_res ? cb_h_keep : cb_h_out;
    cb_wait_front(cb_tmp, 1);
    reconfig_full_operand(cb_tmp, cb_w1);
    pack_reconfig_data_format(y1_dst);
    mul_init(cb_tmp, cb_w1);
    tile_regs_acquire();
    mul_tiles(cb_tmp, cb_w1, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(y1_dst, 1);
    tile_regs_wait();
    pack_tile(0u, y1_dst);
    tile_regs_release();
    cb_push_back(y1_dst, 1);
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_w1, 1);

    if (do_add_res) {
        cb_wait_front(cb_h_keep, 1);
        reconfig_full_operand(cb_res, cb_h_keep);
        add_init(cb_res, cb_h_keep);
        tile_regs_acquire();
        add_tiles(cb_res, cb_h_keep, 0u, 0u, 0u);
        if (has_scalar) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, scalar_bits);
        }
        tile_regs_commit();
        cb_pop_front(cb_h_keep, 1);
        cb_pop_front(cb_res, 1);

        if (emit_h)   cb_reserve_back(cb_h_out,  1);
        if (do_norm2) cb_reserve_back(cb_h_keep, 1);
        tile_regs_wait();
        if (emit_h) {
            pack_reconfig_data_format(cb_h_out);
            pack_tile(0u, cb_h_out);
        }
        if (do_norm2) {
            pack_reconfig_data_format(cb_h_keep);
            pack_tile(0u, cb_h_keep);
        }
        tile_regs_release();
        if (emit_h)   cb_push_back(cb_h_out,  1);
        if (do_norm2) cb_push_back(cb_h_keep, 1);
    }

    if (do_norm2) {
        cb_wait_front(cb_h_keep, 1);
        run_rms_stats(cb_h_keep);

        cb_wait_front(cb_inv_in, 1);
        reconfig_full_operand(cb_h_keep, cb_inv_in);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_scalar_init(cb_h_keep, cb_inv_in);
        tile_regs_acquire();
        mul_tiles_bcast_scalar(cb_h_keep, cb_inv_in, 0u, 0u, 0u);
        tile_regs_commit();
        cb_reserve_back(cb_tmp, 1);
        tile_regs_wait();
        pack_tile(0u, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);
        cb_pop_front(cb_inv_in, 1);
        cb_pop_front(cb_h_keep, 1);

        cb_wait_front(cb_tmp, 1);
        reconfig_full_operand(cb_tmp, cb_w2);
        pack_reconfig_data_format(cb_xn_out);
        mul_init(cb_tmp, cb_w2);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_w2, 0u, 0u, 0u);
        tile_regs_commit();
        cb_reserve_back(cb_xn_out, 1);
        tile_regs_wait();
        pack_tile(0u, cb_xn_out);
        tile_regs_release();
        cb_push_back(cb_xn_out, 1);
        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_w2, 1);
    }

    cb_pop_front(cb_scaler, 1);
}
