// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernel launchers for google/cellgemma-e4b.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace cellgemma {
namespace mi50 {

void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps, hipStream_t stream);

// FP32 residual stream -> RMSNorm -> BF16 (eliminates residual-stream BF16 cancellation loss!)
void launch_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                int rows, int dim, float eps, hipStream_t stream);

void launch_f32_to_bf16(const float* x, uint16_t* out, int64_t n, hipStream_t stream);

// Fused FP32 residual = (residual + RMSNorm(x_bf16, w_bf16)) * out_scale (0 intermediate BF16 round!)
void launch_rmsnorm_add_scale_f32(const uint16_t* x, const uint16_t* w, float* residual_f32,
                                  int rows, int dim, float eps, float out_scale, hipStream_t stream);

// Fused per-head RMSNorm + optional precomputed-table RoPE (0 hardware trig!)
// x: [M, num_heads, head_dim]; w: [head_dim] or nullptr (with_scale=false for v_norm)
// cos_tbl/sin_tbl: [max_pos, rope_angles] (nullptr for v_norm; rope_angles=128 for D=256, 64 for D=512)
void launch_head_rmsnorm_rope_bf16(uint16_t* x, const uint16_t* w,
                                   const float* cos_tbl, const float* sin_tbl,
                                   int M, int num_heads, int head_dim, int rope_angles,
                                   int pos_start, float eps, hipStream_t stream);

// Scatter K,V [M, kv_stride] into linear cache [pos_start + m] or ring cache [(pos_start + m) & ring_mask]
void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride, int ring_mask, hipStream_t stream);

// Copy last n_copy positions [total_len - n_copy .. total_len - 1] from linear buffer into 512-slot ring
void launch_kv_linear_to_ring_bf16(const uint16_t* k_lin, const uint16_t* v_lin,
                                   uint16_t* k_ring, uint16_t* v_ring,
                                   int lin_pos_start, int lin_len, int kv_stride, int ring_mask,
                                   hipStream_t stream);

// Sliding-window GQA Prefill (head_dim=256, 8 Q heads, 2 KV heads, scaling=1.0, window=512)
// If ring_mask > 0, k_cache/v_cache are indexed by (kp & ring_mask); else linear [kp].
void launch_gqa_prefill_d256_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                  uint16_t* out, int M, int pos_start, int kv_len,
                                  int window_size, int ring_mask, hipStream_t stream);

// Global causal GQA Prefill (head_dim=512, 8 Q heads, 2 KV heads, scaling=1.0)
void launch_gqa_prefill_d512_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                  uint16_t* out, int M, int pos_start, int kv_len, hipStream_t stream);

// Sliding-window GQA Decode (head_dim=256, ring_mask=511, M=1..8)
void launch_gqa_decode_d256_ring_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                      uint16_t* out, int M, int pos_start, int kv_len,
                                      int window_size, int ring_mask, hipStream_t stream);

// Global Split-K GQA Decode (head_dim=512, 8 Q heads, 2 KV heads, scaling=1.0, M=1..8)
void launch_gqa_decode_d512_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                        float* partial_o, float* partial_ml,
                                        int M, int pos_start, int kv_len, int num_splits, hipStream_t stream);

void launch_gqa_splitk_reduce_d512_bf16(const float* partial_o, const float* partial_ml,
                                        uint16_t* out, int M, int num_splits, hipStream_t stream);

// Elementwise ops
void launch_geglu_tanh_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                            int64_t n, hipStream_t stream);
void launch_add_bf16(uint16_t* y, const uint16_t* a, int64_t n, hipStream_t stream);
void launch_scale_bf16(uint16_t* y, float scale, int64_t n, hipStream_t stream);

// Combine & transpose PLE: ple_proj_normed[M, L, D] + ple_tok[M, L, D] * 16.0f -> * (1/sqrt(2)) -> ple_out[L, M, D]
void launch_ple_combine_transpose_bf16(const uint16_t* ple_proj_normed, const uint16_t* ple_tok,
                                       uint16_t* ple_out_lmd, int M, int L, int D,
                                       float tok_scale, float comb_scale, hipStream_t stream);

// Fast BF16 GEMV for M=1..8
void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream);

// Tied LM head GEMV for M=1..8 with fused FP32 final_logit_softcap (30.0f * tanh(x / 30.0f))
void launch_bf16_lmhead_softcap_f32(const uint16_t* x, const uint16_t* w, float* logits_f32,
                                    int M, int vocab, int K, float softcap, hipStream_t stream);

void launch_softcap_f32(float* logits_f32, int64_t n, float softcap, hipStream_t stream);
void launch_bf16_to_f32_softcap(const uint16_t* in_bf16, float* out_f32, int64_t n, float softcap,
                                hipStream_t stream);
void launch_argmax_f32(const float* logits_f32, int32_t* out_ids, int M, int vocab, hipStream_t stream);

// WHT128-HLUT4 v2 Native gfx906 v_dot2_f32_f16 Kernels (Rademacher-signed WHT128, per-matrix 16-entry codebook,
// contiguous 64B-aligned nibbles + scales_f16 for group_size=128 [4.125 bpw] or 64 [4.25 bpw])
void launch_wht128_bf16_to_f16_scaled(const uint16_t* x_bf16, uint16_t* x_rot_f16, float* x_blk_scale,
                                      int M, int K, hipStream_t stream);

void launch_wht128_bf16_to_bf16(const uint16_t* x_bf16, uint16_t* x_rot_bf16,
                                int M, int K, hipStream_t stream);

void launch_wht128_bf16_to_f32(const uint16_t* x_bf16, float* x_rot_f32,
                               int M, int K, hipStream_t stream);

void launch_hlut4_unpack_bf16(const uint8_t* w_nibbles, const uint16_t* w_scales_f16,
                              const float* d_codebook16, uint16_t* w_rot_bf16,
                              int N, int K, int group_size, hipStream_t stream);

void launch_hlut4_gemv_fdot2(const uint16_t* x_rot_f16, const float* x_blk_scale,
                             const uint8_t* w_nibbles, const uint16_t* w_scales_f16,
                             const float* d_codebook16, uint16_t* y_bf16,
                             int M, int N, int K, int group_size,
                             float alpha, int accumulate, hipStream_t stream);

} // namespace mi50
} // namespace cellgemma
