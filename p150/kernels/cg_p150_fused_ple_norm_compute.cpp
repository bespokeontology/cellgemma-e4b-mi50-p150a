// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A CellGemma-E4B Super-Kernel #2: Fused PostFFN-RMSNorm + PLE Gate/Mul/Proj + PostPLE-RMSNorm + LayerScalar + Next-InNorm Compute (TRISC, 8 DRAM-opt cores)
// 100% hardware FPU/SFPU rsqrt_tile + 80-tile cb_w_gate + VectorMode::R gelu_tanh!

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t is_core0    = get_arg_val<uint32_t>(0);
    const uint32_t emit_h_next = get_arg_val<uint32_t>(1);  // 1 for l < 41, 0 for l == 41
    const uint32_t scalar_bits = get_arg_val<uint32_t>(2);

    constexpr uint32_t kInv2560Bits = 0x39CCCCCDu;  // 1.0f / 2560.0f
    constexpr uint32_t kEpsBits     = 0x358637BDu;  // 1.0e-6f

    constexpr uint32_t cb_ds       = tt::CBIndex::c_0;
    constexpr uint32_t cb_h1       = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1       = tt::CBIndex::c_2;
    constexpr uint32_t cb_w2       = tt::CBIndex::c_3;
    constexpr uint32_t cb_w3       = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_5;
    constexpr uint32_t cb_ple_l    = tt::CBIndex::c_6;
    constexpr uint32_t cb_inv_in   = tt::CBIndex::c_7;
    constexpr uint32_t cb_reduce   = tt::CBIndex::c_8;
    constexpr uint32_t cb_w_gate   = tt::CBIndex::c_9;
    constexpr uint32_t cb_w_proj   = tt::CBIndex::c_10;
    constexpr uint32_t cb_a_gate   = tt::CBIndex::c_12;
    constexpr uint32_t cb_pm_in    = tt::CBIndex::c_13;
    constexpr uint32_t cb_pp       = tt::CBIndex::c_14;

    constexpr uint32_t cb_sq       = tt::CBIndex::c_16;
    constexpr uint32_t cb_ss_local = tt::CBIndex::c_17;
    constexpr uint32_t cb_inv_out  = tt::CBIndex::c_18;
    constexpr uint32_t cb_tmp      = tt::CBIndex::c_19;
    constexpr uint32_t cb_h2       = tt::CBIndex::c_20;
    constexpr uint32_t cb_h2_brisc = tt::CBIndex::c_21;
    constexpr uint32_t cb_pm_local = tt::CBIndex::c_22;
    constexpr uint32_t cb_pp_raw   = tt::CBIndex::c_23;
    constexpr uint32_t cb_h_out    = tt::CBIndex::c_24;
    constexpr uint32_t cb_xn_out   = tt::CBIndex::c_25;
    constexpr uint32_t cb_h_keep   = tt::CBIndex::c_26;

    compute_kernel_hw_startup(cb_ds, cb_ds, cb_sq);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_ds, 1);
    cb_wait_front(cb_h1, 1);
    cb_wait_front(cb_w1, 1);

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

    // =================== STAGE A: PostFFN-RMSNorm(ds, w1) + h1 -> cb_h2 + cb_h2_brisc ===================
    run_rms_stats(cb_ds);

    cb_wait_front(cb_inv_in, 1);
    reconfig_full_operand(cb_ds, cb_inv_in);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_scalar_init(cb_ds, cb_inv_in);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_ds, cb_inv_in, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 1);
    tile_regs_wait();
    pack_tile(0u, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 1);
    cb_pop_front(cb_inv_in, 1);
    cb_pop_front(cb_ds, 1);

    cb_wait_front(cb_tmp, 1);
    reconfig_full_operand(cb_tmp, cb_w1);
    pack_reconfig_data_format(cb_h_keep);
    mul_init(cb_tmp, cb_w1);
    tile_regs_acquire();
    mul_tiles(cb_tmp, cb_w1, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_h_keep, 1);
    tile_regs_wait();
    pack_tile(0u, cb_h_keep);
    tile_regs_release();
    cb_push_back(cb_h_keep, 1);
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_w1, 1);

    cb_wait_front(cb_h_keep, 1);
    reconfig_full_operand(cb_h1, cb_h_keep);
    pack_reconfig_data_format(cb_h2);
    add_init(cb_h1, cb_h_keep);
    tile_regs_acquire();
    add_tiles(cb_h1, cb_h_keep, 0u, 0u, 0u);
    tile_regs_commit();
    cb_pop_front(cb_h_keep, 1);
    cb_pop_front(cb_h1, 1);
    cb_reserve_back(cb_h2, 1);
    cb_reserve_back(cb_h2_brisc, 1);
    tile_regs_wait();
    pack_tile(0u, cb_h2);
    pack_tile(0u, cb_h2_brisc);
    tile_regs_release();
    cb_push_back(cb_h2, 1);
    cb_push_back(cb_h2_brisc, 1);

    // =================== STAGE B: pg = gelu_tanh(h2 @ w_ple_gate) * ple_l -> cb_pm_local ===================
    cb_wait_front(cb_ple_l, 1);
    cb_wait_front(cb_w_gate, 80);
    reconfig_full_operand<SrcOrder::Reverse>(cb_a_gate, cb_w_gate);
    pack_reconfig_data_format(cb_h_keep);
    matmul_init(cb_a_gate, cb_w_gate, 0u);

    tile_regs_acquire();
    for (uint32_t blk = 0u; blk < 10u; ++blk) {
        cb_wait_front(cb_a_gate, 8);
        const uint32_t wb = blk * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            matmul_tiles(cb_a_gate, cb_w_gate, j, wb + j, 0u);
        }
        cb_pop_front(cb_a_gate, 8);
    }
    cb_pop_front(cb_w_gate, 80);
    gelu_tanh_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_gelu_tanh, (true), 0u, VectorMode::R));
    tile_regs_commit();

    cb_reserve_back(cb_h_keep, 1);
    tile_regs_wait();
    pack_tile(0u, cb_h_keep);
    tile_regs_release();
    cb_push_back(cb_h_keep, 1);

    cb_wait_front(cb_h_keep, 1);
    reconfig_full_operand(cb_h_keep, cb_ple_l);
    pack_reconfig_data_format(cb_pm_local);
    mul_init(cb_h_keep, cb_ple_l);
    tile_regs_acquire();
    mul_tiles(cb_h_keep, cb_ple_l, 0u, 0u, 0u);
    tile_regs_commit();

    cb_reserve_back(cb_pm_local, 1);
    tile_regs_wait();
    pack_tile(0u, cb_pm_local);
    tile_regs_release();
    cb_push_back(cb_pm_local, 1);
    cb_pop_front(cb_h_keep, 1);
    cb_pop_front(cb_ple_l, 1);

    // =================== STAGE C: pp[0..9] = pm @ w_ple_proj -> cb_pp_raw ===================
    cb_wait_front(cb_pm_in, 8);
    cb_wait_front(cb_w_proj, 80);
    reconfig_full_operand<SrcOrder::Reverse>(cb_pm_in, cb_w_proj);
    pack_reconfig_data_format(cb_pp_raw);
    matmul_init(cb_pm_in, cb_w_proj, 0u);

    tile_regs_acquire();
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 4u; ++n) {
            matmul_tiles(cb_pm_in, cb_w_proj, k, k * 10u + n, n);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_pp_raw, 4);
    tile_regs_wait();
    for (uint32_t n = 0u; n < 4u; ++n) pack_tile(n, cb_pp_raw);
    tile_regs_release();
    cb_push_back(cb_pp_raw, 4);

    tile_regs_acquire();
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 4u; ++n) {
            matmul_tiles(cb_pm_in, cb_w_proj, k, k * 10u + 4u + n, n);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_pp_raw, 4);
    tile_regs_wait();
    for (uint32_t n = 0u; n < 4u; ++n) pack_tile(n, cb_pp_raw);
    tile_regs_release();
    cb_push_back(cb_pp_raw, 4);

    tile_regs_acquire();
    for (uint32_t k = 0u; k < 8u; ++k) {
        for (uint32_t n = 0u; n < 2u; ++n) {
            matmul_tiles(cb_pm_in, cb_w_proj, k, k * 10u + 8u + n, n);
        }
    }
    tile_regs_commit();
    cb_reserve_back(cb_pp_raw, 2);
    tile_regs_wait();
    pack_tile(0u, cb_pp_raw);
    pack_tile(1u, cb_pp_raw);
    tile_regs_release();
    cb_push_back(cb_pp_raw, 2);

    cb_pop_front(cb_pm_in, 8);
    cb_pop_front(cb_w_proj, 80);

    // =================== STAGE D: PostPLE-RMSNorm(pp, w2) + h2 * scalar -> Next-InNorm / FinalNorm ===================
    cb_wait_front(cb_pp, 1);
    cb_wait_front(cb_w2, 1);
    cb_wait_front(cb_w3, 1);
    cb_wait_front(cb_h2, 1);

    run_rms_stats(cb_pp);

    cb_wait_front(cb_inv_in, 1);
    reconfig_full_operand(cb_pp, cb_inv_in);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_scalar_init(cb_pp, cb_inv_in);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_pp, cb_inv_in, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 1);
    tile_regs_wait();
    pack_tile(0u, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 1);
    cb_pop_front(cb_inv_in, 1);
    cb_pop_front(cb_pp, 1);

    cb_wait_front(cb_tmp, 1);
    reconfig_full_operand(cb_tmp, cb_w2);
    pack_reconfig_data_format(cb_h_keep);
    mul_init(cb_tmp, cb_w2);
    tile_regs_acquire();
    mul_tiles(cb_tmp, cb_w2, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_h_keep, 1);
    tile_regs_wait();
    pack_tile(0u, cb_h_keep);
    tile_regs_release();
    cb_push_back(cb_h_keep, 1);
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_w2, 1);

    cb_wait_front(cb_h_keep, 1);
    reconfig_full_operand(cb_h2, cb_h_keep);
    add_init(cb_h2, cb_h_keep);
    tile_regs_acquire();
    add_tiles(cb_h2, cb_h_keep, 0u, 0u, 0u);
    binop_with_scalar_tile_init();
    mul_unary_tile(0u, scalar_bits);
    tile_regs_commit();
    cb_pop_front(cb_h_keep, 1);
    cb_pop_front(cb_h2, 1);

    if (emit_h_next != 0u) cb_reserve_back(cb_h_out, 1);
    cb_reserve_back(cb_h_keep, 1);
    tile_regs_wait();
    if (emit_h_next != 0u) {
        pack_reconfig_data_format(cb_h_out);
        pack_tile(0u, cb_h_out);
    }
    pack_reconfig_data_format(cb_h_keep);
    pack_tile(0u, cb_h_keep);
    tile_regs_release();
    if (emit_h_next != 0u) cb_push_back(cb_h_out, 1);
    cb_push_back(cb_h_keep, 1);

    // Final / Next-Layer Pre-Attn RMSNorm(h_next, w3) -> cb_xn_out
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
    reconfig_full_operand(cb_tmp, cb_w3);
    pack_reconfig_data_format(cb_xn_out);
    mul_init(cb_tmp, cb_w3);
    tile_regs_acquire();
    mul_tiles(cb_tmp, cb_w3, 0u, 0u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_xn_out, 1);
    tile_regs_wait();
    pack_tile(0u, cb_xn_out);
    tile_regs_release();
    cb_push_back(cb_xn_out, 1);
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_w3, 1);

    cb_pop_front(cb_scaler, 1);
}
