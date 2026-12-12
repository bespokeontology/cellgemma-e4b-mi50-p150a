// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernels for google/cellgemma-e4b.
// Audited invariants: ScratchSize == 0, 0 spills, 0 hardware trig (v_sin/v_cos), 0 slc, native v_dot2_f32_f16.
#include "cg_kernels.hpp"

#include <hip/hip_fp16.h>
#include <cstdint>

namespace cellgemma {
namespace mi50 {

// ---- Bit-exact BF16 <-> FP32 & zero-trig math helpers ----
__device__ __forceinline__ float bf16_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float wave64_sum(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float wave64_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 32));
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 8));
    v = fmaxf(v, __shfl_xor(v, 4));
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}

// Zero-scratch, zero-trig FP32 tanh (max error < 3e-7 vs libm tanhf)
__device__ __forceinline__ float exact_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    const float e = __expf(-2.0f * ax);
    const float r = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? r : -r;
}

// Exact gelu_pytorch_tanh
__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * fmaf(0.044715f * x * x, x, x);
    return 0.5f * x * (1.0f + exact_tanh_f32(inner));
}

// Per-matrix 16-entry calibrated HLUT4 codebooks are passed dynamically via device pointer d_codebook16.

// ============================================================================
// 1. Gemma4RMSNorm (with_scale=true, weight direct multiplication — NOT 1+w!)
// ============================================================================
__global__ void k_rmsnorm_bf16(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ out,
                               int dim, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;

    const uint16_t* xr = x + size_t(row) * size_t(dim);
    uint16_t* yr = out + size_t(row) * size_t(dim);

    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = bf16_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    ss = wave64_sum(ss);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(dim) + eps);

    for (int d = tid; d < dim; d += 256) {
        const float v = bf16_f32(xr[d]) * inv_rms;
        yr[d] = f32_bf16_rne(w ? (v * bf16_f32(w[d])) : v);
    }
}

void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3(rows), dim3(256), 0, stream, x, w, out, dim, eps);
}

__global__ void k_rmsnorm_f32_to_bf16(const float* __restrict__ x,
                                      const uint16_t* __restrict__ w,
                                      uint16_t* __restrict__ out,
                                      int dim, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;

    const float* xr = x + size_t(row) * size_t(dim);
    uint16_t* yr = out + size_t(row) * size_t(dim);

    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = wave64_sum(ss);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(dim) + eps);

    for (int d = tid; d < dim; d += 256) {
        const float v = xr[d] * inv_rms;
        yr[d] = f32_bf16_rne(w ? (v * bf16_f32(w[d])) : v);
    }
}

void launch_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                int rows, int dim, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_f32_to_bf16, dim3(rows), dim3(256), 0, stream, x, w, out, dim, eps);
}

__global__ void k_f32_to_bf16(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_bf16_rne(x[i]);
}

void launch_f32_to_bf16(const float* x, uint16_t* out, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_f32_to_bf16, dim3(int((n + 255) / 256)), dim3(256), 0, stream, x, out, n);
}

__global__ void k_rmsnorm_add_scale_f32(const uint16_t* __restrict__ x,
                                        const uint16_t* __restrict__ w,
                                        float* __restrict__ residual_f32,
                                        int dim, float eps, float out_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lid = tid & 63;

    const uint16_t* xr = x + size_t(row) * size_t(dim);
    float* rr = residual_f32 + size_t(row) * size_t(dim);

    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float v = bf16_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    ss = wave64_sum(ss);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(dim) + eps);

    for (int d = tid; d < dim; d += 256) {
        const float n = bf16_f32(xr[d]) * inv_rms * bf16_f32(w[d]);
        rr[d] = (rr[d] + n) * out_scale;
    }
}

void launch_rmsnorm_add_scale_f32(const uint16_t* x, const uint16_t* w, float* residual_f32,
                                  int rows, int dim, float eps, float out_scale, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_add_scale_f32, dim3(rows), dim3(256), 0, stream, x, w, residual_f32, dim, eps, out_scale);
}

// ============================================================================
// 2. Fused Per-Head RMSNorm (with_scale=true/false) + Default / Proportional RoPE
//    1 block (256 threads) per (token m, head h). Zero hardware trig!
// ============================================================================
__global__ void k_head_rmsnorm_rope_bf16(uint16_t* __restrict__ x,
                                         const uint16_t* __restrict__ w,
                                         const float* __restrict__ cos_tbl,
                                         const float* __restrict__ sin_tbl,
                                         int num_heads, int head_dim, int rope_angles,
                                         int pos_start, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 6;
    const int lid = tid & 63;

    uint16_t* hp = x + (size_t(m) * size_t(num_heads) + size_t(h)) * size_t(head_dim);
    __shared__ float s_x[512]; // max head_dim = 512 (2 KiB LDS)

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        const float v = bf16_f32(hp[d]);
        s_x[d] = v;
        ss = fmaf(v, v, ss);
    }
    ss = wave64_sum(ss);
    __shared__ float s_buf[4];
    if (lid == 0) s_buf[wid] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf((s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3]) / float(head_dim) + eps);

    // Apply RMSNorm (and quantize to BF16 -> FP32 like Gemma4RMSNorm.forward().type_as(x))
    for (int d = tid; d < head_dim; d += 256) {
        float v = s_x[d] * inv_rms;
        if (w) v *= bf16_f32(w[d]);
        s_x[d] = bf16_f32(f32_bf16_rne(v));
    }
    __syncthreads();

    if (cos_tbl && rope_angles > 0) {
        const int half = head_dim >> 1; // 128 for D=256, 256 for D=512
        const int pos = pos_start + m;
        const float* cs = cos_tbl + size_t(pos) * size_t(rope_angles);
        const float* sn = sin_tbl + size_t(pos) * size_t(rope_angles);
        for (int j = tid; j < half; j += 256) {
            const float x0 = s_x[j];
            const float x1 = s_x[j + half];
            if (j < rope_angles) {
                const float c = cs[j];
                const float s = sn[j];
                hp[j]        = f32_bf16_rne(fmaf(x0, c, -x1 * s));
                hp[j + half] = f32_bf16_rne(fmaf(x1, c,  x0 * s));
            } else {
                hp[j]        = f32_bf16_rne(x0);
                hp[j + half] = f32_bf16_rne(x1);
            }
        }
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            hp[d] = f32_bf16_rne(s_x[d]);
        }
    }
}

void launch_head_rmsnorm_rope_bf16(uint16_t* x, const uint16_t* w,
                                   const float* cos_tbl, const float* sin_tbl,
                                   int M, int num_heads, int head_dim, int rope_angles,
                                   int pos_start, float eps, hipStream_t stream) {
    if (M <= 0 || num_heads <= 0) return;
    hipLaunchKernelGGL(k_head_rmsnorm_rope_bf16, dim3(num_heads, M), dim3(256), 0, stream,
                       x, w, cos_tbl, sin_tbl, num_heads, head_dim, rope_angles, pos_start, eps);
}

// ============================================================================
// 3. KV Cache Scatter (Linear & 512-Slot Ring)
// ============================================================================
__global__ void k_kv_scatter_bf16(const uint16_t* __restrict__ k_in,
                                  const uint16_t* __restrict__ v_in,
                                  uint16_t* __restrict__ k_cache,
                                  uint16_t* __restrict__ v_cache,
                                  int pos_start, int kv_stride, int ring_mask) {
    const int m = blockIdx.x;
    const int pos = pos_start + m;
    const int slot = (ring_mask > 0) ? (pos & ring_mask) : pos;
    const uint16_t* ks = k_in + size_t(m) * size_t(kv_stride);
    const uint16_t* vs = v_in + size_t(m) * size_t(kv_stride);
    uint16_t* kd = k_cache + size_t(slot) * size_t(kv_stride);
    uint16_t* vd = v_cache + size_t(slot) * size_t(kv_stride);
    for (int d = threadIdx.x; d < kv_stride; d += 256) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride, int ring_mask, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_kv_scatter_bf16, dim3(M), dim3(256), 0, stream,
                       k_in, v_in, k_cache, v_cache, pos_start, kv_stride, ring_mask);
}

__global__ void k_kv_linear_to_ring_bf16(const uint16_t* __restrict__ k_lin,
                                         const uint16_t* __restrict__ v_lin,
                                         uint16_t* __restrict__ k_ring,
                                         uint16_t* __restrict__ v_ring,
                                         int lin_pos_start, int first_off, int kv_stride, int ring_mask) {
    const int i = blockIdx.x;
    const int src_idx = first_off + i;
    const int pos = lin_pos_start + src_idx;
    const int slot = pos & ring_mask;
    const uint16_t* ks = k_lin + size_t(src_idx) * size_t(kv_stride);
    const uint16_t* vs = v_lin + size_t(src_idx) * size_t(kv_stride);
    uint16_t* kd = k_ring + size_t(slot) * size_t(kv_stride);
    uint16_t* vd = v_ring + size_t(slot) * size_t(kv_stride);
    for (int d = threadIdx.x; d < kv_stride; d += 256) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

void launch_kv_linear_to_ring_bf16(const uint16_t* k_lin, const uint16_t* v_lin,
                                   uint16_t* k_ring, uint16_t* v_ring,
                                   int lin_pos_start, int lin_len, int kv_stride, int ring_mask,
                                   hipStream_t stream) {
    if (lin_len <= 0) return;
    const int ring_sz = ring_mask + 1;
    const int n_copy = (lin_len < ring_sz) ? lin_len : ring_sz;
    const int first_off = lin_len - n_copy;
    hipLaunchKernelGGL(k_kv_linear_to_ring_bf16, dim3(n_copy), dim3(256), 0, stream,
                       k_lin, v_lin, k_ring, v_ring, lin_pos_start, first_off, kv_stride, ring_mask);
}

// ============================================================================
// 4. Dedicated Zero-Scratch Flash-GQA Prefill & Decode (D=256 Sliding & D=512 Global)
//    Gemma 4 E4B: 8 Q heads, 2 KV heads (4:1 GQA), attention scaling = 1.0f!
// ============================================================================

// D=256 Sliding Flash-GQA Prefill: 4 wavefronts (4 queries) x 64 lanes (4 elems/lane = 256)
__global__ void k_gqa_prefill_d256_bf16(const uint16_t* __restrict__ q,
                                        const uint16_t* __restrict__ k_cache,
                                        const uint16_t* __restrict__ v_cache,
                                        uint16_t* __restrict__ out,
                                        int M, int pos_start, int kv_len,
                                        int window_size, int ring_mask) {
    const int qh  = int(blockIdx.y);       // 0..7
    const int kvh = qh >> 2;               // 0..1 (4:1 GQA)
    const int wid = int(threadIdx.x) >> 6; // 0..3
    const int d   = int(threadIdx.x) & 63; // 0..63
    const int bx  = int(blockIdx.x);
    const int mi  = bx * 4 + wid;
    const bool valid_q = (mi < M);
    const int q_pos = pos_start + mi;
    const int min_k = valid_q ? max(0, q_pos - window_size + 1) : 0;
    const int max_k = valid_q ? min(kv_len - 1, q_pos) : -1;

    const size_t q_off = (size_t(mi) * 8u + size_t(qh)) * 256u;
    const float q0 = valid_q ? bf16_f32(q[q_off + size_t(d)])       : 0.0f;
    const float q1 = valid_q ? bf16_f32(q[q_off + size_t(d + 64)])  : 0.0f;
    const float q2 = valid_q ? bf16_f32(q[q_off + size_t(d + 128)]) : 0.0f;
    const float q3 = valid_q ? bf16_f32(q[q_off + size_t(d + 192)]) : 0.0f;

    __shared__ uint16_t s_k[16][256]; // 8 KiB
    __shared__ uint16_t s_v[16][256]; // 8 KiB

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const int blk_min_k = max(0, (pos_start + bx * 4) - window_size + 1);
    const int blk_max_k = min(kv_len - 1, pos_start + bx * 4 + 3);

    for (int k0 = blk_min_k; k0 <= blk_max_k; k0 += 16) {
        const int tile_n = min(16, blk_max_k - k0 + 1);
        for (int t = wid; t < tile_n; t += 4) {
            const int kp = k0 + t;
            const int slot = (ring_mask > 0) ? (kp & ring_mask) : kp;
            const size_t kv_off = (size_t(slot) * 2u + size_t(kvh)) * 256u;
            s_k[t][d]       = k_cache[kv_off + size_t(d)];
            s_k[t][d + 64]  = k_cache[kv_off + size_t(d + 64)];
            s_k[t][d + 128] = k_cache[kv_off + size_t(d + 128)];
            s_k[t][d + 192] = k_cache[kv_off + size_t(d + 192)];
            s_v[t][d]       = v_cache[kv_off + size_t(d)];
            s_v[t][d + 64]  = v_cache[kv_off + size_t(d + 64)];
            s_v[t][d + 128] = v_cache[kv_off + size_t(d + 128)];
            s_v[t][d + 192] = v_cache[kv_off + size_t(d + 192)];
        }
        __syncthreads();

        if (valid_q) {
            for (int t = 0; t < tile_n; ++t) {
                const int kp = k0 + t;
                if (kp < min_k) continue;
                if (kp > max_k) break;
                float dot = q0 * bf16_f32(s_k[t][d]);
                dot = fmaf(q1, bf16_f32(s_k[t][d + 64]),  dot);
                dot = fmaf(q2, bf16_f32(s_k[t][d + 128]), dot);
                dot = fmaf(q3, bf16_f32(s_k[t][d + 192]), dot);
                const float score = wave64_sum(dot); // scaling == 1.0f!
                const float m_new = fmaxf(m_val, score);
                const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                const float p     = __expf(fmaxf(-80.0f, score - m_new));
                l_val = fmaf(l_val, alpha, p);
                a0 = fmaf(a0, alpha, p * bf16_f32(s_v[t][d]));
                a1 = fmaf(a1, alpha, p * bf16_f32(s_v[t][d + 64]));
                a2 = fmaf(a2, alpha, p * bf16_f32(s_v[t][d + 128]));
                a3 = fmaf(a3, alpha, p * bf16_f32(s_v[t][d + 192]));
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[q_off + size_t(d)]       = f32_bf16_rne(a0 * inv_l);
        out[q_off + size_t(d + 64)]  = f32_bf16_rne(a1 * inv_l);
        out[q_off + size_t(d + 128)] = f32_bf16_rne(a2 * inv_l);
        out[q_off + size_t(d + 192)] = f32_bf16_rne(a3 * inv_l);
    }
}

void launch_gqa_prefill_d256_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                  uint16_t* out, int M, int pos_start, int kv_len,
                                  int window_size, int ring_mask, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_gqa_prefill_d256_bf16, dim3((M + 3) / 4, 8), dim3(256), 0, stream,
                       q, k_cache, v_cache, out, M, pos_start, kv_len, window_size, ring_mask);
}

// D=512 Global Flash-GQA Prefill: 4 wavefronts (4 queries) x 64 lanes (8 elems/lane = 512, 0 spills!)
__global__ void k_gqa_prefill_d512_bf16(const uint16_t* __restrict__ q,
                                        const uint16_t* __restrict__ k_cache,
                                        const uint16_t* __restrict__ v_cache,
                                        uint16_t* __restrict__ out,
                                        int M, int pos_start, int kv_len) {
    const int qh  = int(blockIdx.y);       // 0..7
    const int kvh = qh >> 2;               // 0..1
    const int wid = int(threadIdx.x) >> 6; // 0..3
    const int d   = int(threadIdx.x) & 63; // 0..63
    const int bx  = int(blockIdx.x);
    const int mi  = bx * 4 + wid;
    const bool valid_q = (mi < M);
    const int q_pos = pos_start + mi;
    const int max_k = valid_q ? min(kv_len - 1, q_pos) : -1;

    const size_t q_off = (size_t(mi) * 8u + size_t(qh)) * 512u;
    const float q0 = valid_q ? bf16_f32(q[q_off + size_t(d)])       : 0.0f;
    const float q1 = valid_q ? bf16_f32(q[q_off + size_t(d + 64)])  : 0.0f;
    const float q2 = valid_q ? bf16_f32(q[q_off + size_t(d + 128)]) : 0.0f;
    const float q3 = valid_q ? bf16_f32(q[q_off + size_t(d + 192)]) : 0.0f;
    const float q4 = valid_q ? bf16_f32(q[q_off + size_t(d + 256)]) : 0.0f;
    const float q5 = valid_q ? bf16_f32(q[q_off + size_t(d + 320)]) : 0.0f;
    const float q6 = valid_q ? bf16_f32(q[q_off + size_t(d + 384)]) : 0.0f;
    const float q7 = valid_q ? bf16_f32(q[q_off + size_t(d + 448)]) : 0.0f;

    __shared__ uint16_t s_k[8][512]; // 8 KiB
    __shared__ uint16_t s_v[8][512]; // 8 KiB

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int blk_max_k = min(kv_len - 1, pos_start + bx * 4 + 3);
    for (int k0 = 0; k0 <= blk_max_k; k0 += 8) {
        const int tile_n = min(8, blk_max_k - k0 + 1);
        for (int t = wid; t < tile_n; t += 4) {
            const size_t kv_off = (size_t(k0 + t) * 2u + size_t(kvh)) * 512u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_k[t][d + r * 64] = k_cache[kv_off + size_t(d + r * 64)];
                s_v[t][d + r * 64] = v_cache[kv_off + size_t(d + r * 64)];
            }
        }
        __syncthreads();

        if (valid_q) {
            for (int t = 0; t < tile_n; ++t) {
                if (k0 + t > max_k) break;
                float dot = q0 * bf16_f32(s_k[t][d]);
                dot = fmaf(q1, bf16_f32(s_k[t][d + 64]),  dot);
                dot = fmaf(q2, bf16_f32(s_k[t][d + 128]), dot);
                dot = fmaf(q3, bf16_f32(s_k[t][d + 192]), dot);
                dot = fmaf(q4, bf16_f32(s_k[t][d + 256]), dot);
                dot = fmaf(q5, bf16_f32(s_k[t][d + 320]), dot);
                dot = fmaf(q6, bf16_f32(s_k[t][d + 384]), dot);
                dot = fmaf(q7, bf16_f32(s_k[t][d + 448]), dot);
                const float score = wave64_sum(dot);
                const float m_new = fmaxf(m_val, score);
                const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
                const float p     = __expf(fmaxf(-80.0f, score - m_new));
                l_val = fmaf(l_val, alpha, p);
                a0 = fmaf(a0, alpha, p * bf16_f32(s_v[t][d]));
                a1 = fmaf(a1, alpha, p * bf16_f32(s_v[t][d + 64]));
                a2 = fmaf(a2, alpha, p * bf16_f32(s_v[t][d + 128]));
                a3 = fmaf(a3, alpha, p * bf16_f32(s_v[t][d + 192]));
                a4 = fmaf(a4, alpha, p * bf16_f32(s_v[t][d + 256]));
                a5 = fmaf(a5, alpha, p * bf16_f32(s_v[t][d + 320]));
                a6 = fmaf(a6, alpha, p * bf16_f32(s_v[t][d + 384]));
                a7 = fmaf(a7, alpha, p * bf16_f32(s_v[t][d + 448]));
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        out[q_off + size_t(d)]       = f32_bf16_rne(a0 * inv_l);
        out[q_off + size_t(d + 64)]  = f32_bf16_rne(a1 * inv_l);
        out[q_off + size_t(d + 128)] = f32_bf16_rne(a2 * inv_l);
        out[q_off + size_t(d + 192)] = f32_bf16_rne(a3 * inv_l);
        out[q_off + size_t(d + 256)] = f32_bf16_rne(a4 * inv_l);
        out[q_off + size_t(d + 320)] = f32_bf16_rne(a5 * inv_l);
        out[q_off + size_t(d + 384)] = f32_bf16_rne(a6 * inv_l);
        out[q_off + size_t(d + 448)] = f32_bf16_rne(a7 * inv_l);
    }
}

void launch_gqa_prefill_d512_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                  uint16_t* out, int M, int pos_start, int kv_len, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_gqa_prefill_d512_bf16, dim3((M + 3) / 4, 8), dim3(256), 0, stream,
                       q, k_cache, v_cache, out, M, pos_start, kv_len);
}

// D=256 Sliding Ring Decode: 1 block per (kvh=0..1, m=0..M-1) with 4 wavefronts = all 4 GQA query heads!
// Shares every K/V ring load across 4 query heads simultaneously!
__global__ void k_gqa_decode_d256_ring_bf16(const uint16_t* __restrict__ q,
                                            const uint16_t* __restrict__ k_ring,
                                            const uint16_t* __restrict__ v_ring,
                                            uint16_t* __restrict__ out,
                                            int pos_start, int kv_len, int window_size, int ring_mask) {
    const int kvh = blockIdx.x;       // 0..1
    const int m   = blockIdx.y;       // 0..M-1
    const int wid = threadIdx.x >> 6; // 0..3 -> local Q head in group!
    const int d   = threadIdx.x & 63; // 0..63
    const int qh  = kvh * 4 + wid;

    const int q_pos = pos_start + m;
    const int min_k = max(0, q_pos - window_size + 1);
    const int max_k = min(kv_len - 1, q_pos);

    const size_t q_off = (size_t(m) * 8u + size_t(qh)) * 256u;
    const float q0 = bf16_f32(q[q_off + size_t(d)]);
    const float q1 = bf16_f32(q[q_off + size_t(d + 64)]);
    const float q2 = bf16_f32(q[q_off + size_t(d + 128)]);
    const float q3 = bf16_f32(q[q_off + size_t(d + 192)]);

    __shared__ uint16_t s_k[16][256];
    __shared__ uint16_t s_v[16][256];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int k0 = min_k; k0 <= max_k; k0 += 16) {
        const int tile_n = min(16, max_k - k0 + 1);
        for (int t = wid; t < tile_n; t += 4) {
            const int slot = (k0 + t) & ring_mask;
            const size_t kv_off = (size_t(slot) * 2u + size_t(kvh)) * 256u;
            s_k[t][d]       = k_ring[kv_off + size_t(d)];
            s_k[t][d + 64]  = k_ring[kv_off + size_t(d + 64)];
            s_k[t][d + 128] = k_ring[kv_off + size_t(d + 128)];
            s_k[t][d + 192] = k_ring[kv_off + size_t(d + 192)];
            s_v[t][d]       = v_ring[kv_off + size_t(d)];
            s_v[t][d + 64]  = v_ring[kv_off + size_t(d + 64)];
            s_v[t][d + 128] = v_ring[kv_off + size_t(d + 128)];
            s_v[t][d + 192] = v_ring[kv_off + size_t(d + 192)];
        }
        __syncthreads();

        for (int t = 0; t < tile_n; ++t) {
            float dot = q0 * bf16_f32(s_k[t][d]);
            dot = fmaf(q1, bf16_f32(s_k[t][d + 64]),  dot);
            dot = fmaf(q2, bf16_f32(s_k[t][d + 128]), dot);
            dot = fmaf(q3, bf16_f32(s_k[t][d + 192]), dot);
            const float score = wave64_sum(dot);
            const float m_new = fmaxf(m_val, score);
            const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
            const float p     = __expf(fmaxf(-80.0f, score - m_new));
            l_val = fmaf(l_val, alpha, p);
            a0 = fmaf(a0, alpha, p * bf16_f32(s_v[t][d]));
            a1 = fmaf(a1, alpha, p * bf16_f32(s_v[t][d + 64]));
            a2 = fmaf(a2, alpha, p * bf16_f32(s_v[t][d + 128]));
            a3 = fmaf(a3, alpha, p * bf16_f32(s_v[t][d + 192]));
            m_val = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    out[q_off + size_t(d)]       = f32_bf16_rne(a0 * inv_l);
    out[q_off + size_t(d + 64)]  = f32_bf16_rne(a1 * inv_l);
    out[q_off + size_t(d + 128)] = f32_bf16_rne(a2 * inv_l);
    out[q_off + size_t(d + 192)] = f32_bf16_rne(a3 * inv_l);
}

void launch_gqa_decode_d256_ring_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                      uint16_t* out, int M, int pos_start, int kv_len,
                                      int window_size, int ring_mask, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_gqa_decode_d256_ring_bf16, dim3(2, M), dim3(256), 0, stream,
                       q, k_ring, v_ring, out, pos_start, kv_len, window_size, ring_mask);
}

// D=512 Global Split-K Decode: grid=(num_splits, 2 kvh, M), block=256 (4 wavefronts = 4 Q heads sharing K/V!)
__global__ void k_gqa_decode_d512_splitk_bf16(const uint16_t* __restrict__ q,
                                              const uint16_t* __restrict__ k_cache,
                                              const uint16_t* __restrict__ v_cache,
                                              float* __restrict__ partial_o,
                                              float* __restrict__ partial_ml,
                                              int pos_start, int kv_len, int num_splits) {
    const int sp  = blockIdx.x;
    const int kvh = blockIdx.y;       // 0..1
    const int m   = blockIdx.z;       // 0..M-1
    const int wid = threadIdx.x >> 6; // 0..3
    const int d   = threadIdx.x & 63; // 0..63
    const int qh  = kvh * 4 + wid;

    const int max_k = min(kv_len, pos_start + m + 1);
    const int chunk = (max_k + num_splits - 1) / num_splits;
    const int k_beg = sp * chunk;
    const int k_end = min(max_k, k_beg + chunk);

    const size_t q_off = (size_t(m) * 8u + size_t(qh)) * 512u;
    const float q0 = bf16_f32(q[q_off + size_t(d)]);
    const float q1 = bf16_f32(q[q_off + size_t(d + 64)]);
    const float q2 = bf16_f32(q[q_off + size_t(d + 128)]);
    const float q3 = bf16_f32(q[q_off + size_t(d + 192)]);
    const float q4 = bf16_f32(q[q_off + size_t(d + 256)]);
    const float q5 = bf16_f32(q[q_off + size_t(d + 320)]);
    const float q6 = bf16_f32(q[q_off + size_t(d + 384)]);
    const float q7 = bf16_f32(q[q_off + size_t(d + 448)]);

    __shared__ uint16_t s_k[8][512];
    __shared__ uint16_t s_v[8][512];

    float m_val = -1e30f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
        const int tile_n = min(8, k_end - k0);
        for (int t = wid; t < tile_n; t += 4) {
            const size_t kv_off = (size_t(k0 + t) * 2u + size_t(kvh)) * 512u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_k[t][d + r * 64] = k_cache[kv_off + size_t(d + r * 64)];
                s_v[t][d + r * 64] = v_cache[kv_off + size_t(d + r * 64)];
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_n; ++t) {
            float dot = q0 * bf16_f32(s_k[t][d]);
            dot = fmaf(q1, bf16_f32(s_k[t][d + 64]),  dot);
            dot = fmaf(q2, bf16_f32(s_k[t][d + 128]), dot);
            dot = fmaf(q3, bf16_f32(s_k[t][d + 192]), dot);
            dot = fmaf(q4, bf16_f32(s_k[t][d + 256]), dot);
            dot = fmaf(q5, bf16_f32(s_k[t][d + 320]), dot);
            dot = fmaf(q6, bf16_f32(s_k[t][d + 384]), dot);
            dot = fmaf(q7, bf16_f32(s_k[t][d + 448]), dot);
            const float score = wave64_sum(dot);
            const float m_new = fmaxf(m_val, score);
            const float alpha = __expf(fmaxf(-80.0f, m_val - m_new));
            const float p     = __expf(fmaxf(-80.0f, score - m_new));
            l_val = fmaf(l_val, alpha, p);
            a0 = fmaf(a0, alpha, p * bf16_f32(s_v[t][d]));
            a1 = fmaf(a1, alpha, p * bf16_f32(s_v[t][d + 64]));
            a2 = fmaf(a2, alpha, p * bf16_f32(s_v[t][d + 128]));
            a3 = fmaf(a3, alpha, p * bf16_f32(s_v[t][d + 192]));
            a4 = fmaf(a4, alpha, p * bf16_f32(s_v[t][d + 256]));
            a5 = fmaf(a5, alpha, p * bf16_f32(s_v[t][d + 320]));
            a6 = fmaf(a6, alpha, p * bf16_f32(s_v[t][d + 384]));
            a7 = fmaf(a7, alpha, p * bf16_f32(s_v[t][d + 448]));
            m_val = m_new;
        }
        __syncthreads();
    }

    const size_t p_idx = (size_t(m) * 8u + size_t(qh)) * size_t(num_splits) + size_t(sp);
    partial_o[p_idx * 512u + size_t(d)]       = a0;
    partial_o[p_idx * 512u + size_t(d + 64)]  = a1;
    partial_o[p_idx * 512u + size_t(d + 128)] = a2;
    partial_o[p_idx * 512u + size_t(d + 192)] = a3;
    partial_o[p_idx * 512u + size_t(d + 256)] = a4;
    partial_o[p_idx * 512u + size_t(d + 320)] = a5;
    partial_o[p_idx * 512u + size_t(d + 384)] = a6;
    partial_o[p_idx * 512u + size_t(d + 448)] = a7;
    if (d == 0) {
        partial_ml[p_idx * 2u + 0u] = m_val;
        partial_ml[p_idx * 2u + 1u] = l_val;
    }
}

void launch_gqa_decode_d512_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                        float* partial_o, float* partial_ml,
                                        int M, int pos_start, int kv_len, int num_splits, hipStream_t stream) {
    if (M <= 0 || num_splits <= 0) return;
    hipLaunchKernelGGL(k_gqa_decode_d512_splitk_bf16, dim3(num_splits, 2, M), dim3(256), 0, stream,
                       q, k_cache, v_cache, partial_o, partial_ml, pos_start, kv_len, num_splits);
}

__global__ void k_gqa_splitk_reduce_d512_bf16(const float* __restrict__ partial_o,
                                              const float* __restrict__ partial_ml,
                                              uint16_t* __restrict__ out,
                                              int num_splits) {
    const int qh = blockIdx.x; // 0..7
    const int m  = blockIdx.y; // 0..M-1
    const int d  = threadIdx.x; // 0..63
    const size_t base_sp = (size_t(m) * 8u + size_t(qh)) * size_t(num_splits);

    float g_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_ml[(base_sp + size_t(sp)) * 2u + 1u];
        if (ls > 0.0f) g_max = fmaxf(g_max, partial_ml[(base_sp + size_t(sp)) * 2u + 0u]);
    }
    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = partial_ml[(base_sp + size_t(sp)) * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = partial_ml[(base_sp + size_t(sp)) * 2u + 0u];
            const float w = __expf(fmaxf(-80.0f, ms - g_max));
            l_tot = fmaf(ls, w, l_tot);
            const float* po = partial_o + (base_sp + size_t(sp)) * 512u;
            o0 = fmaf(po[d],       w, o0);
            o1 = fmaf(po[d + 64],  w, o1);
            o2 = fmaf(po[d + 128], w, o2);
            o3 = fmaf(po[d + 192], w, o3);
            o4 = fmaf(po[d + 256], w, o4);
            o5 = fmaf(po[d + 320], w, o5);
            o6 = fmaf(po[d + 384], w, o6);
            o7 = fmaf(po[d + 448], w, o7);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint16_t* dst = out + (size_t(m) * 8u + size_t(qh)) * 512u;
    dst[d]       = f32_bf16_rne(o0 * inv_l);
    dst[d + 64]  = f32_bf16_rne(o1 * inv_l);
    dst[d + 128] = f32_bf16_rne(o2 * inv_l);
    dst[d + 192] = f32_bf16_rne(o3 * inv_l);
    dst[d + 256] = f32_bf16_rne(o4 * inv_l);
    dst[d + 320] = f32_bf16_rne(o5 * inv_l);
    dst[d + 384] = f32_bf16_rne(o6 * inv_l);
    dst[d + 448] = f32_bf16_rne(o7 * inv_l);
}

void launch_gqa_splitk_reduce_d512_bf16(const float* partial_o, const float* partial_ml,
                                        uint16_t* out, int M, int num_splits, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(k_gqa_splitk_reduce_d512_bf16, dim3(8, M), dim3(64), 0, stream,
                       partial_o, partial_ml, out, num_splits);
}

// ============================================================================
// 5. Elementwise Kernels (GEGLU-Tanh, Add, Scale, PLE Combine, Softcap, Argmax)
// ============================================================================
__global__ void k_geglu_tanh_bf16(const uint16_t* __restrict__ gate,
                                  const uint16_t* __restrict__ up,
                                  uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = bf16_f32(gate[i]);
        const float u = bf16_f32(up[i]);
        out[i] = f32_bf16_rne(gelu_tanh_f32(g) * u);
    }
}

void launch_geglu_tanh_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                            int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_geglu_tanh_bf16, dim3(int((n + 255) / 256)), dim3(256), 0, stream, gate, up, out, n);
}

__global__ void k_add_bf16(uint16_t* __restrict__ y, const uint16_t* __restrict__ a, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32_bf16_rne(bf16_f32(y[i]) + bf16_f32(a[i]));
}

void launch_add_bf16(uint16_t* y, const uint16_t* a, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_add_bf16, dim3(int((n + 255) / 256)), dim3(256), 0, stream, y, a, n);
}

__global__ void k_scale_bf16(uint16_t* __restrict__ y, float scale, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f32_bf16_rne(bf16_f32(y[i]) * scale);
}

void launch_scale_bf16(uint16_t* y, float scale, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_scale_bf16, dim3(int((n + 255) / 256)), dim3(256), 0, stream, y, scale, n);
}

__global__ void k_ple_combine_transpose_bf16(const uint16_t* __restrict__ ple_proj,
                                             const uint16_t* __restrict__ ple_tok,
                                             uint16_t* __restrict__ ple_out_lmd,
                                             int M, int L, int D,
                                             float tok_scale, float comb_scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = int64_t(M) * int64_t(L) * int64_t(D);
    if (i < tot) {
        const int d = int(i % D);
        const int64_t ml = i / D;
        const int l = int(ml % L);
        const int m = int(ml / L);
        const float p = bf16_f32(ple_proj[i]);
        const float t = bf16_f32(ple_tok[i]) * tok_scale;
        ple_out_lmd[(size_t(l) * size_t(M) + size_t(m)) * size_t(D) + size_t(d)] =
            f32_bf16_rne((p + t) * comb_scale);
    }
}

void launch_ple_combine_transpose_bf16(const uint16_t* ple_proj_normed, const uint16_t* ple_tok,
                                       uint16_t* ple_out_lmd, int M, int L, int D,
                                       float tok_scale, float comb_scale, hipStream_t stream) {
    const int64_t tot = int64_t(M) * int64_t(L) * int64_t(D);
    if (tot <= 0) return;
    hipLaunchKernelGGL(k_ple_combine_transpose_bf16, dim3(int((tot + 255) / 256)), dim3(256), 0, stream,
                       ple_proj_normed, ple_tok, ple_out_lmd, M, L, D, tok_scale, comb_scale);
}

// ============================================================================
// 6. Fast Coalesced BF16 GEMV (M=1..8) & Tied LM Head + Logit Softcap
// ============================================================================
__global__ void k_bf16_gemv_m1(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ y,
                               int N, int K, float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const uint4 xx = xv[i];
        acc = fmaf(bf16_f32(uint16_t(ww.x & 0xFFFFu)), bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.x >> 16)),     bf16_f32(uint16_t(xx.x >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y & 0xFFFFu)), bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y >> 16)),     bf16_f32(uint16_t(xx.y >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z & 0xFFFFu)), bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z >> 16)),     bf16_f32(uint16_t(xx.z >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w & 0xFFFFu)), bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w >> 16)),     bf16_f32(uint16_t(xx.w >> 16)),     acc);
    }
    acc = wave64_sum(acc);
    if (lid == 0) {
        const float v = acc * alpha;
        y[row] = accumulate ? f32_bf16_rne(bf16_f32(y[row]) + v) : f32_bf16_rne(v);
    }
}

__global__ void k_bf16_gemv_m8(const uint16_t* __restrict__ x,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ y,
                               int M, int N, int K, float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const float w0 = bf16_f32(uint16_t(ww.x & 0xFFFFu));
        const float w1 = bf16_f32(uint16_t(ww.x >> 16));
        const float w2 = bf16_f32(uint16_t(ww.y & 0xFFFFu));
        const float w3 = bf16_f32(uint16_t(ww.y >> 16));
        const float w4 = bf16_f32(uint16_t(ww.z & 0xFFFFu));
        const float w5 = bf16_f32(uint16_t(ww.z >> 16));
        const float w6 = bf16_f32(uint16_t(ww.w & 0xFFFFu));
        const float w7 = bf16_f32(uint16_t(ww.w >> 16));

        auto dot_row = [&](int m, float& acc) {
            if (m < M) {
                const uint4 xx = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(K))[i];
                acc = fmaf(w0, bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
                acc = fmaf(w1, bf16_f32(uint16_t(xx.x >> 16)),     acc);
                acc = fmaf(w2, bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
                acc = fmaf(w3, bf16_f32(uint16_t(xx.y >> 16)),     acc);
                acc = fmaf(w4, bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
                acc = fmaf(w5, bf16_f32(uint16_t(xx.z >> 16)),     acc);
                acc = fmaf(w6, bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
                acc = fmaf(w7, bf16_f32(uint16_t(xx.w >> 16)),     acc);
            }
        };
        dot_row(0, a0); dot_row(1, a1); dot_row(2, a2); dot_row(3, a3);
        dot_row(4, a4); dot_row(5, a5); dot_row(6, a6); dot_row(7, a7);
    }

    auto store_row = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) {
                const size_t idx = size_t(m) * size_t(N) + size_t(row);
                const float v = acc * alpha;
                y[idx] = accumulate ? f32_bf16_rne(bf16_f32(y[idx]) + v) : f32_bf16_rne(v);
            }
        }
    };
    store_row(0, a0); store_row(1, a1); store_row(2, a2); store_row(3, a3);
    store_row(4, a4); store_row(5, a5); store_row(6, a6); store_row(7, a7);
}

void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (M == 1) {
        hipLaunchKernelGGL(k_bf16_gemv_m1, dim3((N + 3) / 4), dim3(256), 0, stream, x, w, y, N, K, alpha, accumulate);
    } else {
        hipLaunchKernelGGL(k_bf16_gemv_m8, dim3((N + 3) / 4), dim3(256), 0, stream, x, w, y, M, N, K, alpha, accumulate);
    }
}

__global__ void k_bf16_lmhead_softcap_m1(const uint16_t* __restrict__ x,
                                         const uint16_t* __restrict__ w,
                                         float* __restrict__ logits_f32,
                                         int vocab, int K, float softcap) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= vocab) return;

    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const uint4 xx = xv[i];
        acc = fmaf(bf16_f32(uint16_t(ww.x & 0xFFFFu)), bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.x >> 16)),     bf16_f32(uint16_t(xx.x >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y & 0xFFFFu)), bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.y >> 16)),     bf16_f32(uint16_t(xx.y >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z & 0xFFFFu)), bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.z >> 16)),     bf16_f32(uint16_t(xx.z >> 16)),     acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w & 0xFFFFu)), bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
        acc = fmaf(bf16_f32(uint16_t(ww.w >> 16)),     bf16_f32(uint16_t(xx.w >> 16)),     acc);
    }
    acc = wave64_sum(acc);
    if (lid == 0) {
        logits_f32[row] = (softcap > 0.0f) ? (softcap * exact_tanh_f32(acc / softcap)) : acc;
    }
}

__global__ void k_bf16_lmhead_softcap_m8(const uint16_t* __restrict__ x,
                                         const uint16_t* __restrict__ w,
                                         float* __restrict__ logits_f32,
                                         int M, int vocab, int K, float softcap) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;
    if (row >= vocab) return;

    const int k8 = K >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int i = lid; i < k8; i += 64) {
        const uint4 ww = wv[i];
        const float w0 = bf16_f32(uint16_t(ww.x & 0xFFFFu));
        const float w1 = bf16_f32(uint16_t(ww.x >> 16));
        const float w2 = bf16_f32(uint16_t(ww.y & 0xFFFFu));
        const float w3 = bf16_f32(uint16_t(ww.y >> 16));
        const float w4 = bf16_f32(uint16_t(ww.z & 0xFFFFu));
        const float w5 = bf16_f32(uint16_t(ww.z >> 16));
        const float w6 = bf16_f32(uint16_t(ww.w & 0xFFFFu));
        const float w7 = bf16_f32(uint16_t(ww.w >> 16));
        auto dot_row = [&](int m, float& acc) {
            if (m < M) {
                const uint4 xx = reinterpret_cast<const uint4*>(x + size_t(m) * size_t(K))[i];
                acc = fmaf(w0, bf16_f32(uint16_t(xx.x & 0xFFFFu)), acc);
                acc = fmaf(w1, bf16_f32(uint16_t(xx.x >> 16)),     acc);
                acc = fmaf(w2, bf16_f32(uint16_t(xx.y & 0xFFFFu)), acc);
                acc = fmaf(w3, bf16_f32(uint16_t(xx.y >> 16)),     acc);
                acc = fmaf(w4, bf16_f32(uint16_t(xx.z & 0xFFFFu)), acc);
                acc = fmaf(w5, bf16_f32(uint16_t(xx.z >> 16)),     acc);
                acc = fmaf(w6, bf16_f32(uint16_t(xx.w & 0xFFFFu)), acc);
                acc = fmaf(w7, bf16_f32(uint16_t(xx.w >> 16)),     acc);
            }
        };
        dot_row(0, a0); dot_row(1, a1); dot_row(2, a2); dot_row(3, a3);
        dot_row(4, a4); dot_row(5, a5); dot_row(6, a6); dot_row(7, a7);
    }

    auto store_row = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) {
                const float v = (softcap > 0.0f) ? (softcap * exact_tanh_f32(acc / softcap)) : acc;
                logits_f32[size_t(m) * size_t(vocab) + size_t(row)] = v;
            }
        }
    };
    store_row(0, a0); store_row(1, a1); store_row(2, a2); store_row(3, a3);
    store_row(4, a4); store_row(5, a5); store_row(6, a6); store_row(7, a7);
}

void launch_bf16_lmhead_softcap_f32(const uint16_t* x, const uint16_t* w, float* logits_f32,
                                    int M, int vocab, int K, float softcap, hipStream_t stream) {
    if (M <= 0 || vocab <= 0) return;
    if (M == 1) {
        hipLaunchKernelGGL(k_bf16_lmhead_softcap_m1, dim3((vocab + 3) / 4), dim3(256), 0, stream,
                           x, w, logits_f32, vocab, K, softcap);
    } else {
        hipLaunchKernelGGL(k_bf16_lmhead_softcap_m8, dim3((vocab + 3) / 4), dim3(256), 0, stream,
                           x, w, logits_f32, M, vocab, K, softcap);
    }
}

__global__ void k_softcap_f32(float* __restrict__ logits, int64_t n, float softcap) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = softcap * exact_tanh_f32(logits[i] / softcap);
}

void launch_softcap_f32(float* logits_f32, int64_t n, float softcap, hipStream_t stream) {
    if (n <= 0 || softcap <= 0.0f) return;
    hipLaunchKernelGGL(k_softcap_f32, dim3(int((n + 255) / 256)), dim3(256), 0, stream, logits_f32, n, softcap);
}

__global__ void k_bf16_to_f32_softcap(const uint16_t* __restrict__ in_bf16,
                                      float* __restrict__ out_f32, int64_t n, float softcap) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bf16_f32(in_bf16[i]);
        out_f32[i] = (softcap > 0.0f) ? (softcap * exact_tanh_f32(v / softcap)) : v;
    }
}

void launch_bf16_to_f32_softcap(const uint16_t* in_bf16, float* out_f32, int64_t n, float softcap,
                                hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(k_bf16_to_f32_softcap, dim3(int((n + 255) / 256)), dim3(256), 0, stream,
                       in_bf16, out_f32, n, softcap);
}

__global__ void k_argmax_f32(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(m) * size_t(vocab);

    float best_v = -1e38f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_v[tid + stride] > s_v[tid] || (s_v[tid + stride] == s_v[tid] && s_i[tid + stride] < s_i[tid])) {
                s_v[tid] = s_v[tid + stride];
                s_i[tid] = s_i[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = s_i[0];
}

void launch_argmax_f32(const float* logits_f32, int32_t* out_ids, int M, int vocab, hipStream_t stream) {
    if (M <= 0 || vocab <= 0) return;
    hipLaunchKernelGGL(k_argmax_f32, dim3(M), dim3(256), 0, stream, logits_f32, out_ids, vocab);
}

// ============================================================================
// 7. WHT128-HLUT4 v2 Native gfx906 v_dot2_f32_f16 Kernels
//    Deterministic Rademacher-signed WHT128 (H_128 * D_s), per-matrix 16-entry
//    calibrated codebook, contiguous 64B-aligned uint32 coalesced nibbles + FP16 scales.
// ============================================================================

__device__ __forceinline__ uint64_t dev_wht_sign_word(int cb, int hi) {
    uint64_t z = 0xC3116E44A0000001ULL + uint64_t(cb * 2 + hi) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per-block dynamic-range-safe Rademacher-signed WHT128 -> FP16 + FP32 block scale
__global__ void k_wht128_bf16_to_f16_scaled(const uint16_t* __restrict__ x_bf16,
                                            uint16_t* __restrict__ x_rot_f16,
                                            float* __restrict__ x_blk_scale,
                                            int K) {
    const int m  = blockIdx.y;
    const int cb = blockIdx.x;
    const int t  = threadIdx.x; // 0..63
    const int nblk_c = K >> 7;
    __shared__ float s[128];

    const uint64_t sw0 = dev_wht_sign_word(cb, 0);
    const uint64_t sw1 = dev_wht_sign_word(cb, 1);
    const uint16_t* src = x_bf16 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    float a0 = bf16_f32(src[t]);
    float a1 = bf16_f32(src[t + 64]);
    if ((sw0 >> t) & 1ULL) a0 = -a0;
    if ((sw1 >> t) & 1ULL) a1 = -a1;
    s[t]      = a0;
    s[t + 64] = a1;
    __syncthreads();

    for (int len = 1; len < 128; len <<= 1) {
        const int blk = t / len;
        const int j   = t - blk * len;
        const int i0  = blk * (len << 1) + j;
        const int i1  = i0 + len;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float v0 = s[t] * kInvSqrt128;
    const float v1 = s[t + 64] * kInvSqrt128;
    const float amax = wave64_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float blk_sc = (amax > 1e-12f) ? (amax * (1.0f / 2048.0f)) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (2048.0f / amax) : 0.0f;

    __half* dst = reinterpret_cast<__half*>(x_rot_f16 + size_t(m) * size_t(K) + size_t(cb) * 128u);
    dst[t]      = __float2half_rn(v0 * inv_sc);
    dst[t + 64] = __float2half_rn(v1 * inv_sc);
    if (t == 0) x_blk_scale[size_t(m) * size_t(nblk_c) + size_t(cb)] = blk_sc;
}

void launch_wht128_bf16_to_f16_scaled(const uint16_t* x_bf16, uint16_t* x_rot_f16, float* x_blk_scale,
                                      int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_f16_scaled, dim3(K / 128, M), dim3(64), 0, stream,
                       x_bf16, x_rot_f16, x_blk_scale, K);
}

// Rademacher-signed WHT128 -> BF16 (for fast rocBLAS prefill against unpacked rotated HLUT4 weights!)
__global__ void k_wht128_bf16_to_bf16(const uint16_t* __restrict__ x_bf16,
                                      uint16_t* __restrict__ x_rot_bf16, int K) {
    const int m  = blockIdx.y;
    const int cb = blockIdx.x;
    const int t  = threadIdx.x;
    __shared__ float s[128];

    const uint64_t sw0 = dev_wht_sign_word(cb, 0);
    const uint64_t sw1 = dev_wht_sign_word(cb, 1);
    const uint16_t* src = x_bf16 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    float a0 = bf16_f32(src[t]);
    float a1 = bf16_f32(src[t + 64]);
    if ((sw0 >> t) & 1ULL) a0 = -a0;
    if ((sw1 >> t) & 1ULL) a1 = -a1;
    s[t]      = a0;
    s[t + 64] = a1;
    __syncthreads();

    for (int len = 1; len < 128; len <<= 1) {
        const int blk = t / len;
        const int j   = t - blk * len;
        const int i0  = blk * (len << 1) + j;
        const int i1  = i0 + len;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    uint16_t* dst = x_rot_bf16 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    dst[t]      = f32_bf16_rne(s[t] * kInvSqrt128);
    dst[t + 64] = f32_bf16_rne(s[t + 64] * kInvSqrt128);
}

void launch_wht128_bf16_to_bf16(const uint16_t* x_bf16, uint16_t* x_rot_bf16,
                                int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_bf16, dim3(K / 128, M), dim3(64), 0, stream, x_bf16, x_rot_bf16, K);
}

// Rademacher-signed WHT128 -> FP32 (for exact GPU Hessian accumulation H_rot = X_rot^T X_rot!)
__global__ void k_wht128_bf16_to_f32(const uint16_t* __restrict__ x_bf16,
                                     float* __restrict__ x_rot_f32, int K) {
    const int m  = blockIdx.y;
    const int cb = blockIdx.x;
    const int t  = threadIdx.x;
    __shared__ float s[128];

    const uint64_t sw0 = dev_wht_sign_word(cb, 0);
    const uint64_t sw1 = dev_wht_sign_word(cb, 1);
    const uint16_t* src = x_bf16 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    float a0 = bf16_f32(src[t]);
    float a1 = bf16_f32(src[t + 64]);
    if ((sw0 >> t) & 1ULL) a0 = -a0;
    if ((sw1 >> t) & 1ULL) a1 = -a1;
    s[t]      = a0;
    s[t + 64] = a1;
    __syncthreads();

    for (int len = 1; len < 128; len <<= 1) {
        const int blk = t / len;
        const int j   = t - blk * len;
        const int i0  = blk * (len << 1) + j;
        const int i1  = i0 + len;
        const float a = s[i0];
        const float b = s[i1];
        __syncthreads();
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float* dst = x_rot_f32 + size_t(m) * size_t(K) + size_t(cb) * 128u;
    dst[t]      = s[t] * kInvSqrt128;
    dst[t + 64] = s[t + 64] * kInvSqrt128;
}

void launch_wht128_bf16_to_f32(const uint16_t* x_bf16, float* x_rot_f32,
                               int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(k_wht128_bf16_to_f32, dim3(K / 128, M), dim3(64), 0, stream, x_bf16, x_rot_f32, K);
}

// Fast coalesced unpack of CGH4V002 nibbles + scales + per-matrix codebook -> BF16 staging buffer for rocBLAS prefill
__global__ void k_hlut4_unpack_bf16(const uint8_t* __restrict__ w_nibbles,
                                    const uint16_t* __restrict__ w_scales_f16,
                                    const float* __restrict__ d_codebook16,
                                    uint16_t* __restrict__ w_rot_bf16,
                                    int N, int K, int group_shift) {
    __shared__ float s_cb[16];
    if (threadIdx.x < 16) s_cb[threadIdx.x] = d_codebook16[threadIdx.x];
    __syncthreads();

    const int64_t tot_bytes = int64_t(N) * int64_t(K >> 1);
    const int64_t bi = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bi >= tot_bytes) return;

    const int k_half = K >> 1;
    const int row = int(bi / k_half);
    const int col2 = int(bi - int64_t(row) * k_half);
    const int col = col2 << 1;
    const int n_gb = K >> group_shift;
    const int gb = col >> group_shift;

    const uint8_t nb = w_nibbles[bi];
    const uint16_t sc_bits = w_scales_f16[size_t(row) * size_t(n_gb) + size_t(gb)];
    const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

    uint16_t* dst = w_rot_bf16 + size_t(bi) * 2u;
    dst[0] = f32_bf16_rne(s_cb[nb & 0x0Fu] * sc);
    dst[1] = f32_bf16_rne(s_cb[nb >> 4]    * sc);
}

void launch_hlut4_unpack_bf16(const uint8_t* w_nibbles, const uint16_t* w_scales_f16,
                              const float* d_codebook16, uint16_t* w_rot_bf16,
                              int N, int K, int group_size, hipStream_t stream) {
    const int64_t tot_bytes = int64_t(N) * int64_t(K >> 1);
    if (tot_bytes <= 0) return;
    const int gshift = (group_size == 64) ? 6 : 7;
    hipLaunchKernelGGL(k_hlut4_unpack_bf16, dim3(int((tot_bytes + 255) / 256)), dim3(256), 0, stream,
                       w_nibbles, w_scales_f16, d_codebook16, w_rot_bf16, N, K, gshift);
}

// Coalesced uint32 nibble + uint4 FP16 activation + 4x v_dot2_f32_f16 WHT128-HLUT4 v2 GEMV (M=1)
__global__ void k_hlut4_gemv_fdot2_m1(const uint16_t* __restrict__ x_rot_f16,
                                      const float* __restrict__ x_blk_scale,
                                      const uint8_t* __restrict__ w_nibbles,
                                      const uint16_t* __restrict__ w_scales_f16,
                                      const float* __restrict__ d_codebook16,
                                      uint16_t* __restrict__ y_bf16,
                                      int N, int K, int grp_word_shift,
                                      float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;

    __shared__ __half s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = __float2half_rn(d_codebook16[threadIdx.x]);
    __syncthreads();
    if (row >= N) return;

    const int k8 = K >> 3;
    const int n_gb = k8 >> grp_word_shift;
    const uint32_t* wv = reinterpret_cast<const uint32_t*>(w_nibbles + size_t(row) * size_t(K >> 1));
    const uint16_t* sv = w_scales_f16 + size_t(row) * size_t(n_gb);
    const uint4* xv = reinterpret_cast<const uint4*>(x_rot_f16);
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

    float acc = 0.0f;
    for (int wi = lid; wi < k8; wi += 64) {
        const uint32_t nw = wv[wi];
        const uint4 xx = xv[wi];
        const uint16_t sc_bits = sv[wi >> grp_word_shift];
        const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits)) * x_blk_scale[wi >> 4];

        const f16x2_t w01 = { static_cast<_Float16>(s_lut[ nw        & 15u]), static_cast<_Float16>(s_lut[(nw >>  4) & 15u]) };
        const f16x2_t w23 = { static_cast<_Float16>(s_lut[(nw >>  8) & 15u]), static_cast<_Float16>(s_lut[(nw >> 12) & 15u]) };
        const f16x2_t w45 = { static_cast<_Float16>(s_lut[(nw >> 16) & 15u]), static_cast<_Float16>(s_lut[(nw >> 20) & 15u]) };
        const f16x2_t w67 = { static_cast<_Float16>(s_lut[(nw >> 24) & 15u]), static_cast<_Float16>(s_lut[(nw >> 28) & 15u]) };

        const f16x2_t x01 = *reinterpret_cast<const f16x2_t*>(&xx.x);
        const f16x2_t x23 = *reinterpret_cast<const f16x2_t*>(&xx.y);
        const f16x2_t x45 = *reinterpret_cast<const f16x2_t*>(&xx.z);
        const f16x2_t x67 = *reinterpret_cast<const f16x2_t*>(&xx.w);

        float d = __builtin_amdgcn_fdot2(w01, x01, 0.0f, false);
        d = __builtin_amdgcn_fdot2(w23, x23, d, false);
        d = __builtin_amdgcn_fdot2(w45, x45, d, false);
        d = __builtin_amdgcn_fdot2(w67, x67, d, false);
        acc = fmaf(d, sc, acc);
    }

    acc = wave64_sum(acc);
    if (lid == 0) {
        const float v = acc * alpha;
        y_bf16[row] = accumulate ? f32_bf16_rne(bf16_f32(y_bf16[row]) + v) : f32_bf16_rne(v);
    }
}

__global__ void k_hlut4_gemv_fdot2_m8(const uint16_t* __restrict__ x_rot_f16,
                                      const float* __restrict__ x_blk_scale,
                                      const uint8_t* __restrict__ w_nibbles,
                                      const uint16_t* __restrict__ w_scales_f16,
                                      const float* __restrict__ d_codebook16,
                                      uint16_t* __restrict__ y_bf16,
                                      int M, int N, int K, int grp_word_shift,
                                      float alpha, int accumulate) {
    const int wid = threadIdx.x >> 6;
    const int lid = threadIdx.x & 63;
    const int row = blockIdx.x * 4 + wid;

    __shared__ __half s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = __float2half_rn(d_codebook16[threadIdx.x]);
    __syncthreads();
    if (row >= N) return;

    const int k8 = K >> 3;
    const int nblk_c = K >> 7;
    const int n_gb = k8 >> grp_word_shift;
    const uint32_t* wv = reinterpret_cast<const uint32_t*>(w_nibbles + size_t(row) * size_t(K >> 1));
    const uint16_t* sv = w_scales_f16 + size_t(row) * size_t(n_gb);
    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int wi = lid; wi < k8; wi += 64) {
        const uint32_t nw = wv[wi];
        const uint16_t sc_bits = sv[wi >> grp_word_shift];
        const float w_sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

        const f16x2_t w01 = { static_cast<_Float16>(s_lut[ nw        & 15u]), static_cast<_Float16>(s_lut[(nw >>  4) & 15u]) };
        const f16x2_t w23 = { static_cast<_Float16>(s_lut[(nw >>  8) & 15u]), static_cast<_Float16>(s_lut[(nw >> 12) & 15u]) };
        const f16x2_t w45 = { static_cast<_Float16>(s_lut[(nw >> 16) & 15u]), static_cast<_Float16>(s_lut[(nw >> 20) & 15u]) };
        const f16x2_t w67 = { static_cast<_Float16>(s_lut[(nw >> 24) & 15u]), static_cast<_Float16>(s_lut[(nw >> 28) & 15u]) };

        const int cb = wi >> 4;
        auto step_m = [&](int m, float& acc) {
            if (m < M) {
                const uint4 xx = reinterpret_cast<const uint4*>(x_rot_f16 + size_t(m) * size_t(K))[wi];
                const f16x2_t x01 = *reinterpret_cast<const f16x2_t*>(&xx.x);
                const f16x2_t x23 = *reinterpret_cast<const f16x2_t*>(&xx.y);
                const f16x2_t x45 = *reinterpret_cast<const f16x2_t*>(&xx.z);
                const f16x2_t x67 = *reinterpret_cast<const f16x2_t*>(&xx.w);
                float d = __builtin_amdgcn_fdot2(w01, x01, 0.0f, false);
                d = __builtin_amdgcn_fdot2(w23, x23, d, false);
                d = __builtin_amdgcn_fdot2(w45, x45, d, false);
                d = __builtin_amdgcn_fdot2(w67, x67, d, false);
                const float sc = w_sc * x_blk_scale[size_t(m) * size_t(nblk_c) + size_t(cb)];
                acc = fmaf(d, sc, acc);
            }
        };
        step_m(0, a0); step_m(1, a1); step_m(2, a2); step_m(3, a3);
        step_m(4, a4); step_m(5, a5); step_m(6, a6); step_m(7, a7);
    }

    auto store_m = [&](int m, float acc) {
        if (m < M) {
            acc = wave64_sum(acc);
            if (lid == 0) {
                const size_t idx = size_t(m) * size_t(N) + size_t(row);
                const float v = acc * alpha;
                y_bf16[idx] = accumulate ? f32_bf16_rne(bf16_f32(y_bf16[idx]) + v) : f32_bf16_rne(v);
            }
        }
    };
    store_m(0, a0); store_m(1, a1); store_m(2, a2); store_m(3, a3);
    store_m(4, a4); store_m(5, a5); store_m(6, a6); store_m(7, a7);
}

void launch_hlut4_gemv_fdot2(const uint16_t* x_rot_f16, const float* x_blk_scale,
                             const uint8_t* w_nibbles, const uint16_t* w_scales_f16,
                             const float* d_codebook16, uint16_t* y_bf16,
                             int M, int N, int K, int group_size,
                             float alpha, int accumulate, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const int gws = (group_size == 64) ? 3 : 4; // 64/8=8 (shift 3), 128/8=16 (shift 4)
    if (M == 1) {
        hipLaunchKernelGGL(k_hlut4_gemv_fdot2_m1, dim3((N + 3) / 4), dim3(256), 0, stream,
                           x_rot_f16, x_blk_scale, w_nibbles, w_scales_f16, d_codebook16,
                           y_bf16, N, K, gws, alpha, accumulate);
    } else {
        hipLaunchKernelGGL(k_hlut4_gemv_fdot2_m8, dim3((N + 3) / 4), dim3(256), 0, stream,
                           x_rot_f16, x_blk_scale, w_nibbles, w_scales_f16, d_codebook16,
                           y_bf16, M, N, K, gws, alpha, accumulate);
    }
}

} // namespace mi50
} // namespace cellgemma
