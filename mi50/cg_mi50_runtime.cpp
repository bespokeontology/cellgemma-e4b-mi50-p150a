// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 AMD Instinct MI50 (gfx906) Runtime Implementation for google/cellgemma-e4b.
#include "cg_mi50_runtime.hpp"
#include "cg_kernels.hpp"
#include "../src/cg_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace cellgemma {
namespace mi50 {

namespace {

inline void hip_check(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + what + ": " + hipGetErrorString(e));
    }
}

inline void blas_check(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) {
        throw std::runtime_error(std::string("rocBLAS error in ") + what + ": status=" + std::to_string(int(s)));
    }
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

void* Mi50Runtime::alloc_dev(size_t bytes) {
    void* p = nullptr;
    hip_check(hipMalloc(&p, bytes), "hipMalloc");
    vram_bytes_ += bytes;
    return p;
}

void* Mi50Runtime::alloc_weight(size_t bytes) {
    if (!co_resident_) return alloc_dev(bytes);
    void* p = nullptr;
    hip_check(hipHostMalloc(&p, bytes, hipHostMallocMapped), "hipHostMallocMapped");
    host_mapped_ptrs_.insert(p);
    host_mapped_bytes_ += bytes;
    return p;
}

uint16_t* Mi50Runtime::upload_bf16(const std::string& name) {
    const auto& tv = shards_.at(name);
    if (tv.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + name + ", got " + tv.dtype);
    uint16_t* d = static_cast<uint16_t*>(alloc_weight(tv.nbytes));
    if (co_resident_) {
        std::memcpy(d, tv.data, tv.nbytes);
    } else {
        hip_check(hipMemcpy(d, tv.data, tv.nbytes, hipMemcpyHostToDevice), name.c_str());
    }
    return d;
}

Hlut4DevMat Mi50Runtime::upload_hlut4(const std::string& name) {
    const auto& e = hlut4_.at(name);
    Hlut4DevMat m;
    m.group_size = e.group_size;
    m.nibbles    = static_cast<uint8_t*>(alloc_weight(e.nib_bytes));
    m.scales_f16 = static_cast<uint16_t*>(alloc_weight(e.sc_bytes));
    m.codebook16 = static_cast<float*>(alloc_weight(16u * sizeof(float)));
    if (co_resident_) {
        std::memcpy(m.nibbles,    e.nibbles,         e.nib_bytes);
        std::memcpy(m.scales_f16, e.scales_f16,      e.sc_bytes);
        std::memcpy(m.codebook16, e.codebook.data(), 16u * sizeof(float));
    } else {
        hip_check(hipMemcpy(m.nibbles,    e.nibbles,         e.nib_bytes,         hipMemcpyHostToDevice), name.c_str());
        hip_check(hipMemcpy(m.scales_f16, e.scales_f16,      e.sc_bytes,          hipMemcpyHostToDevice), name.c_str());
        hip_check(hipMemcpy(m.codebook16, e.codebook.data(), 16u * sizeof(float), hipMemcpyHostToDevice), name.c_str());
    }
    return m;
}

Mi50Runtime::Mi50Runtime(const Mi50RuntimeConfig& cfg) : cfg_(cfg) {
    ModelConfig::verify_config_json(cfg_.upstream_dir + "/config.json");
    shards_.open_dir(cfg_.upstream_dir);
    if (cfg_.mode == RuntimeMode::Hlut4) {
        hlut4_.open(cfg_.hlut4_path);
    }

    hip_check(hipSetDevice(cfg_.device_id), "hipSetDevice");
    if (cfg_.allow_co_resident) {
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
            const size_t min_hbm = (cfg_.mode == RuntimeMode::Hlut4)
                                       ? (size_t(7500) * 1024u * 1024u)
                                       : (size_t(11000) * 1024u * 1024u);
            if (free_b < min_hbm) {
                co_resident_ = true;
                cfg_.max_context = std::min(cfg_.max_context, 6144);
                cfg_.max_prefill_chunk = std::min(cfg_.max_prefill_chunk, 5120);
                std::printf("[MI50-CG] GPU[%d] co-resident mode active (free_vram=%.2f GiB < %.2f GiB): "
                            "zero-copy PCIe host-pinned weights + compact HBM2 KV/decode arena (max_ctx=%d, max_chunk=%d)\n",
                            cfg_.device_id, double(free_b) / 1073741824.0, double(min_hbm) / 1073741824.0,
                            cfg_.max_context, cfg_.max_prefill_chunk);
                std::fflush(stdout);
            }
        }
    }
    hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
    blas_check(rocblas_create_handle(&blas_), "rocblas_create_handle");
    blas_check(rocblas_set_stream(blas_, stream_), "rocblas_set_stream");

    h_embed_tokens_ = shards_.at("model.embed_tokens.weight").as_bf16();
    h_embed_ple_    = shards_.at("model.embed_tokens_per_layer.weight").as_bf16();

    // Global BF16 weights
    d_embed_tokens_   = upload_bf16("model.embed_tokens.weight");
    d_ple_model_proj_ = upload_bf16("model.per_layer_model_projection.weight");
    d_ple_proj_norm_  = upload_bf16("model.per_layer_projection_norm.weight");
    d_final_norm_     = upload_bf16("model.norm.weight");

    // Precompute exact FP32 RoPE tables on host -> upload once (0 hardware trig in kernels!)
    {
        const int max_p = cfg_.max_context;
        std::vector<float> cs_s(size_t(max_p) * 128u), sn_s(size_t(max_p) * 128u);
        for (int p = 0; p < max_p; ++p) {
            for (int i = 0; i < 128; ++i) {
                const double inv_f = 1.0 / std::pow(double(ModelConfig::kRopeThetaSliding), double(2 * i) / 256.0);
                const double a = double(p) * inv_f;
                cs_s[size_t(p) * 128u + size_t(i)] = float(std::cos(a));
                sn_s[size_t(p) * 128u + size_t(i)] = float(std::sin(a));
            }
        }
        d_rope_cos_s_ = static_cast<float*>(alloc_dev(cs_s.size() * sizeof(float)));
        d_rope_sin_s_ = static_cast<float*>(alloc_dev(sn_s.size() * sizeof(float)));
        hip_check(hipMemcpy(d_rope_cos_s_, cs_s.data(), cs_s.size() * sizeof(float), hipMemcpyHostToDevice), "rope_s");
        hip_check(hipMemcpy(d_rope_sin_s_, sn_s.data(), sn_s.size() * sizeof(float), hipMemcpyHostToDevice), "rope_s");

        // Exact Gemma-4 Proportional RoPE for full_attention (head_dim=512, partial_rotary_factor=0.25 -> 64 angles, denom=512)
        std::vector<float> cs_f(size_t(max_p) * 64u), sn_f(size_t(max_p) * 64u);
        for (int p = 0; p < max_p; ++p) {
            for (int i = 0; i < 64; ++i) {
                const double inv_f = 1.0 / std::pow(double(ModelConfig::kRopeThetaFull), double(2 * i) / 512.0);
                const double a = double(p) * inv_f;
                cs_f[size_t(p) * 64u + size_t(i)] = float(std::cos(a));
                sn_f[size_t(p) * 64u + size_t(i)] = float(std::sin(a));
            }
        }
        d_rope_cos_f_ = static_cast<float*>(alloc_dev(cs_f.size() * sizeof(float)));
        d_rope_sin_f_ = static_cast<float*>(alloc_dev(sn_f.size() * sizeof(float)));
        hip_check(hipMemcpy(d_rope_cos_f_, cs_f.data(), cs_f.size() * sizeof(float), hipMemcpyHostToDevice), "rope_f");
        hip_check(hipMemcpy(d_rope_sin_f_, sn_f.data(), sn_f.size() * sizeof(float), hipMemcpyHostToDevice), "rope_f");
    }

    // Upload 42 layers
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const std::string p = "model.layers." + std::to_string(l);
        auto& L = layers_[size_t(l)];
        L.input_norm     = upload_bf16(p + ".input_layernorm.weight");
        L.post_attn_norm = upload_bf16(p + ".post_attention_layernorm.weight");
        L.pre_ffn_norm   = upload_bf16(p + ".pre_feedforward_layernorm.weight");
        L.post_ffn_norm  = upload_bf16(p + ".post_feedforward_layernorm.weight");
        L.post_ple_norm  = upload_bf16(p + ".post_per_layer_input_norm.weight");
        L.q_norm         = upload_bf16(p + ".self_attn.q_norm.weight");
        L.ple_gate       = upload_bf16(p + ".per_layer_input_gate.weight");
        L.ple_proj       = upload_bf16(p + ".per_layer_projection.weight");

        const auto& sc_tv = shards_.at(p + ".layer_scalar");
        L.layer_scalar = (sc_tv.dtype == "BF16") ? bf16_to_f32(sc_tv.as_bf16()[0]) : sc_tv.as_f32()[0];

        const bool has_kv = !ModelConfig::is_kv_shared(l);
        if (has_kv) L.k_norm = upload_bf16(p + ".self_attn.k_norm.weight");

        if (cfg_.mode == RuntimeMode::Bf16) {
            L.q_bf16    = upload_bf16(p + ".self_attn.q_proj.weight");
            L.o_bf16    = upload_bf16(p + ".self_attn.o_proj.weight");
            L.gate_bf16 = upload_bf16(p + ".mlp.gate_proj.weight");
            L.up_bf16   = upload_bf16(p + ".mlp.up_proj.weight");
            L.down_bf16 = upload_bf16(p + ".mlp.down_proj.weight");
            if (has_kv) {
                L.k_bf16 = upload_bf16(p + ".self_attn.k_proj.weight");
                L.v_bf16 = upload_bf16(p + ".self_attn.v_proj.weight");
            }
        } else {
            // Load CGH4V002 WHT128-HLUT4 where present in archive; fall back seamlessly to lossless BF16 otherwise!
            auto load_maybe_h4 = [&](const std::string& nm, uint16_t*& bf_ptr, Hlut4DevMat& h4_mat) {
                if (hlut4_.has(nm)) h4_mat = upload_hlut4(nm);
                else                bf_ptr = upload_bf16(nm);
            };
            load_maybe_h4(p + ".self_attn.q_proj.weight", L.q_bf16, L.q_h4);
            load_maybe_h4(p + ".self_attn.o_proj.weight", L.o_bf16, L.o_h4);
            load_maybe_h4(p + ".mlp.gate_proj.weight",    L.gate_bf16, L.gate_h4);
            load_maybe_h4(p + ".mlp.up_proj.weight",      L.up_bf16,   L.up_h4);
            load_maybe_h4(p + ".mlp.down_proj.weight",    L.down_bf16, L.down_h4);
            if (has_kv) {
                load_maybe_h4(p + ".self_attn.k_proj.weight", L.k_bf16, L.k_h4);
                load_maybe_h4(p + ".self_attn.v_proj.weight", L.v_bf16, L.v_h4);
            }
        }
    }

    // 20 stored sliding 512-rings (20.0 MiB total!) + 4 stored global max_context caches (256 MiB at 16K!)
    const size_t ring_bytes = size_t(ModelConfig::kSlidingWindow) * 2u * ModelConfig::kHeadDimSliding * 2u;
    for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
        d_k_ring_[size_t(s)] = static_cast<uint16_t*>(alloc_dev(ring_bytes));
        d_v_ring_[size_t(s)] = static_cast<uint16_t*>(alloc_dev(ring_bytes));
    }
    const size_t full_bytes = size_t(cfg_.max_context) * 2u * ModelConfig::kHeadDimFull * 2u;
    for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
        d_k_full_[size_t(f)] = static_cast<uint16_t*>(alloc_dev(full_bytes));
        d_v_full_[size_t(f)] = static_cast<uint16_t*>(alloc_dev(full_bytes));
    }
    const size_t lin_bytes = size_t(cfg_.max_context) * 2u * ModelConfig::kHeadDimSliding * 2u;
    d_k_lin_tmp_ = static_cast<uint16_t*>(alloc_dev(lin_bytes));
    d_v_lin_tmp_ = static_cast<uint16_t*>(alloc_dev(lin_bytes));
    d_k_lin_l22_ = static_cast<uint16_t*>(alloc_weight(lin_bytes));
    d_v_lin_l22_ = static_cast<uint16_t*>(alloc_weight(lin_bytes));

    // Reusable activation scratch (FP32 residual stream d_h_)
    const size_t MC = size_t(cfg_.max_prefill_chunk);
    d_h_         = static_cast<float*>(alloc_dev(MC * ModelConfig::kHiddenSize * sizeof(float)));
    d_norm_      = static_cast<uint16_t*>(alloc_dev(MC * ModelConfig::kHiddenSize * 2u));
    d_ple_tok_   = static_cast<uint16_t*>(alloc_weight(MC * size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim) * 2u));
    d_ple_proj_  = static_cast<uint16_t*>(alloc_weight(MC * size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim) * 2u));
    d_ple_lmd_   = static_cast<uint16_t*>(alloc_weight(MC * size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim) * 2u));
    d_q_         = static_cast<uint16_t*>(alloc_dev(MC * 4096u * 2u));
    d_k_         = static_cast<uint16_t*>(alloc_weight(MC * 1024u * 2u));
    d_v_         = static_cast<uint16_t*>(alloc_weight(MC * 1024u * 2u));
    d_attn_out_  = static_cast<uint16_t*>(alloc_weight(MC * 4096u * 2u));
    d_proj_out_  = static_cast<uint16_t*>(alloc_dev(MC * ModelConfig::kHiddenSize * 2u));
    d_mlp_gate_  = static_cast<uint16_t*>(alloc_weight(MC * ModelConfig::kInterSize * 2u));
    d_mlp_up_    = static_cast<uint16_t*>(alloc_weight(MC * ModelConfig::kInterSize * 2u));
    d_ple_g_     = static_cast<uint16_t*>(alloc_weight(MC * ModelConfig::kPleDim * 2u));
    d_splitk_o_  = static_cast<float*>(alloc_dev(8u * 8u * 32u * 512u * sizeof(float)));
    d_splitk_ml_ = static_cast<float*>(alloc_dev(8u * 8u * 32u * 2u * sizeof(float)));
    d_logits_    = static_cast<float*>(alloc_weight(32u * size_t(ModelConfig::kVocabSize) * sizeof(float)));
    d_logits_bf_ = static_cast<uint16_t*>(alloc_weight(32u * size_t(ModelConfig::kVocabSize) * 2u));

    const size_t unpack_elems = std::max(size_t(ModelConfig::kInterSize), size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim)) * size_t(ModelConfig::kHiddenSize);
    if (cfg_.mode == RuntimeMode::Hlut4) {
        d_x_rot_f16_   = static_cast<uint16_t*>(alloc_dev(8u * ModelConfig::kInterSize * 2u));
        d_x_blk_scale_ = static_cast<float*>(alloc_dev(8u * (ModelConfig::kInterSize / 128u) * sizeof(float)));
        d_x_rot_bf16_  = static_cast<uint16_t*>(alloc_weight(MC * ModelConfig::kInterSize * 2u));
        d_w_unpack_    = static_cast<uint16_t*>(alloc_dev(unpack_elems * 2u));
    } else if (co_resident_) {
        d_w_unpack_    = static_cast<uint16_t*>(alloc_dev(unpack_elems * 2u));
    }
    if (co_resident_) {
        d_x_stage_ = static_cast<uint16_t*>(alloc_dev(512u * ModelConfig::kInterSize * 2u));
    }

    hip_check(hipHostMalloc(&h_pin_h0_, MC * ModelConfig::kHiddenSize * sizeof(float)), "hipHostMalloc h0");
    hip_check(hipHostMalloc(&h_pin_ple_, MC * size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim) * 2u), "hipHostMalloc ple");
    hip_check(hipStreamSynchronize(stream_), "init sync");

    std::printf("[MI50-CG] GPU[%d] READY mode=%s max_ctx=%d vram=%.3f GiB%s (42L: 20 sliding rings + 4 global KV)\n",
                cfg_.device_id, cfg_.mode == RuntimeMode::Bf16 ? "mi50-bf16" : "mi50-hlut4",
                cfg_.max_context, double(vram_bytes_) / 1073741824.0,
                co_resident_ ? (" + host_mapped=" + std::to_string(double(host_mapped_bytes_) / 1073741824.0).substr(0, 5) + " GiB").c_str() : "");
    std::fflush(stdout);
}

Mi50Runtime::~Mi50Runtime() {
    (void)hipSetDevice(cfg_.device_id);
    if (stream_) (void)hipStreamSynchronize(stream_);
    auto freep = [&](auto*& p) {
        if (!p) return;
        if (host_mapped_ptrs_.erase(static_cast<void*>(p)) > 0) (void)hipHostFree(p);
        else (void)hipFree(p);
        p = nullptr;
    };
    freep(d_embed_tokens_); freep(d_ple_model_proj_); freep(d_ple_proj_norm_); freep(d_final_norm_);
    freep(d_rope_cos_s_); freep(d_rope_sin_s_); freep(d_rope_cos_f_); freep(d_rope_sin_f_);
    for (auto& L : layers_) {
        freep(L.input_norm); freep(L.post_attn_norm); freep(L.pre_ffn_norm); freep(L.post_ffn_norm);
        freep(L.post_ple_norm); freep(L.q_norm); freep(L.k_norm); freep(L.ple_gate); freep(L.ple_proj);
        freep(L.q_bf16); freep(L.k_bf16); freep(L.v_bf16); freep(L.o_bf16);
        freep(L.gate_bf16); freep(L.up_bf16); freep(L.down_bf16);
        auto free_h4 = [&](Hlut4DevMat& m) {
            freep(m.nibbles); freep(m.scales_f16); freep(m.codebook16);
        };
        free_h4(L.q_h4); free_h4(L.k_h4); free_h4(L.v_h4); free_h4(L.o_h4);
        free_h4(L.gate_h4); free_h4(L.up_h4); free_h4(L.down_h4);
    }
    for (auto& p : d_k_ring_) freep(p);
    for (auto& p : d_v_ring_) freep(p);
    for (auto& p : d_k_full_) freep(p);
    for (auto& p : d_v_full_) freep(p);
    freep(d_k_lin_tmp_); freep(d_v_lin_tmp_); freep(d_k_lin_l22_); freep(d_v_lin_l22_);
    freep(d_h_); freep(d_norm_); freep(d_ple_tok_); freep(d_ple_proj_); freep(d_ple_lmd_);
    freep(d_q_); freep(d_k_); freep(d_v_); freep(d_attn_out_); freep(d_proj_out_);
    freep(d_mlp_gate_); freep(d_mlp_up_); freep(d_ple_g_);
    freep(d_splitk_o_); freep(d_splitk_ml_); freep(d_logits_); freep(d_logits_bf_);
    freep(d_x_rot_f16_); freep(d_x_blk_scale_); freep(d_x_rot_bf16_); freep(d_w_unpack_); freep(d_x_stage_);
    if (h_pin_h0_)  (void)hipHostFree(h_pin_h0_);
    if (h_pin_ple_) (void)hipHostFree(h_pin_ple_);
    if (blas_)   (void)rocblas_destroy_handle(blas_);
    if (stream_) (void)hipStreamDestroy(stream_);
}

void Mi50Runtime::linear_bf16(const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_y,
                              int M, int N, int K, float alpha, float beta) {
    if (M <= 8 && (beta == 0.0f || beta == 1.0f)) {
        launch_bf16_gemv_m(d_x, d_w, d_y, M, N, K, alpha, (beta != 0.0f) ? 1 : 0, stream_);
        return;
    }
    const uint16_t* w_use = d_w;
    const size_t max_stage_elems = std::max(size_t(ModelConfig::kInterSize), size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim)) * size_t(ModelConfig::kHiddenSize);
    if (co_resident_ && d_w_unpack_ && d_w != d_w_unpack_ &&
        host_mapped_ptrs_.count(const_cast<void*>(static_cast<const void*>(d_w))) > 0 &&
        size_t(N) * size_t(K) <= max_stage_elems) {
        hip_check(hipMemcpyAsync(d_w_unpack_, d_w, size_t(N) * size_t(K) * 2u,
                                 hipMemcpyHostToDevice, stream_), "stage w H2D");
        w_use = d_w_unpack_;
    }
    if (co_resident_ && d_x_stage_ &&
        host_mapped_ptrs_.count(const_cast<void*>(static_cast<const void*>(d_x))) > 0 &&
        K <= ModelConfig::kInterSize) {
        for (int r0 = 0; r0 < M; r0 += 512) {
            const int cm = std::min(512, M - r0);
            hip_check(hipMemcpyAsync(d_x_stage_, d_x + size_t(r0) * size_t(K),
                                     size_t(cm) * size_t(K) * 2u, hipMemcpyHostToDevice, stream_), "stage x H2D");
            blas_check(rocblas_gemm_ex(
                blas_, rocblas_operation_transpose, rocblas_operation_none,
                N, cm, K,
                &alpha,
                w_use, rocblas_datatype_bf16_r, K,
                d_x_stage_, rocblas_datatype_bf16_r, K,
                &beta,
                d_y + size_t(r0) * size_t(N), rocblas_datatype_bf16_r, N,
                d_y + size_t(r0) * size_t(N), rocblas_datatype_bf16_r, N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex staged");
        }
        return;
    }
    blas_check(rocblas_gemm_ex(
        blas_, rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        w_use, rocblas_datatype_bf16_r, K,
        d_x, rocblas_datatype_bf16_r, K,
        &beta,
        d_y, rocblas_datatype_bf16_r, N,
        d_y, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
        "rocblas_gemm_ex");
}

void Mi50Runtime::linear_proj(const uint16_t* d_x, const uint16_t* d_w_bf16, const Hlut4DevMat& w_h4,
                              uint16_t* d_y, int M, int N, int K, bool x_already_rot) {
    if (!w_h4.valid()) {
        linear_bf16(d_x, d_w_bf16, d_y, M, N, K, 1.0f, 0.0f);
        return;
    }
    if (M <= 8) {
        if (!x_already_rot) {
            launch_wht128_bf16_to_f16_scaled(d_x, d_x_rot_f16_, d_x_blk_scale_, M, K, stream_);
        }
        launch_hlut4_gemv_fdot2(d_x_rot_f16_, d_x_blk_scale_,
                                w_h4.nibbles, w_h4.scales_f16, w_h4.codebook16,
                                d_y, M, N, K, w_h4.group_size, 1.0f, 0, stream_);
        return;
    }
    // Prefill M > 8: rotate X once in BF16 (orthogonal Rademacher WHT128), unpack W_hlut4, run rocBLAS!
    if (!x_already_rot) {
        launch_wht128_bf16_to_bf16(d_x, d_x_rot_bf16_, M, K, stream_);
    }
    launch_hlut4_unpack_bf16(w_h4.nibbles, w_h4.scales_f16, w_h4.codebook16, d_w_unpack_, N, K, w_h4.group_size, stream_);
    const float alpha = 1.0f, beta = 0.0f;
    blas_check(rocblas_gemm_ex(
        blas_, rocblas_operation_transpose, rocblas_operation_none,
        N, M, K,
        &alpha,
        d_w_unpack_, rocblas_datatype_bf16_r, K,
        d_x_rot_bf16_, rocblas_datatype_bf16_r, K,
        &beta,
        d_y, rocblas_datatype_bf16_r, N,
        d_y, rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
        "rocblas_gemm_ex hlut4");
}

void Mi50Runtime::prepare_chunk_inputs(const int32_t* tok_ids, int M) {
    constexpr int D = ModelConfig::kHiddenSize;
    constexpr int PLE_TOT = ModelConfig::kNumLayers * ModelConfig::kPleDim; // 10752

    // O(1) gather embed_tokens * bf16(sqrt(2560)) = 50.5f AND embed_tokens_per_layer from mmap!
    for (int m = 0; m < M; ++m) {
        const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_ids[m]));
        const uint16_t* esrc = h_embed_tokens_ + size_t(tid) * size_t(D);
        float* edst = h_pin_h0_ + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) {
            edst[d] = bf16_to_f32(esrc[d]) * ModelConfig::kEmbedScaleBf16;
        }
        std::memcpy(h_pin_ple_ + size_t(m) * size_t(PLE_TOT),
                    h_embed_ple_ + size_t(tid) * size_t(PLE_TOT),
                    size_t(PLE_TOT) * 2u);
    }

    hip_check(hipMemcpyAsync(d_h_, h_pin_h0_, size_t(M) * size_t(D) * sizeof(float), hipMemcpyHostToDevice, stream_), "h0 H2D");
    hip_check(hipMemcpyAsync(d_ple_tok_, h_pin_ple_, size_t(M) * size_t(PLE_TOT) * 2u, hipMemcpyHostToDevice, stream_), "ple H2D");

    // Context-aware PLE projection: per_layer_model_projection(h0) * (1/sqrt(2560)) -> RMSNorm(256)
    launch_f32_to_bf16(d_h_, d_norm_, int64_t(M) * int64_t(D), stream_);
    linear_bf16(d_norm_, d_ple_model_proj_, d_ple_proj_, M, PLE_TOT, D, ModelConfig::kPleProjScale, 0.0f);
    launch_rmsnorm_bf16(d_ple_proj_, d_ple_proj_norm_, d_ple_proj_, M * ModelConfig::kNumLayers,
                        ModelConfig::kPleDim, ModelConfig::kRmsNormEps, stream_);
    // Combine with token-identity PLE (* 16.0f) scaled by 1/sqrt(2) and transpose to [42, M, 256]
    launch_ple_combine_transpose_bf16(d_ple_proj_, d_ple_tok_, d_ple_lmd_,
                                      M, ModelConfig::kNumLayers, ModelConfig::kPleDim,
                                      ModelConfig::kPleEmbedScale, ModelConfig::kPleCombineScale, stream_);
}

static void accum_full_rot_hessian_gpu(rocblas_handle blas, hipStream_t stream,
                                       const uint16_t* d_buf, int M, int target_start, double target_boost,
                                       int K, float* d_x_rot_f32, float* d_h_f32, float* h_scratch,
                                       std::vector<double>& H_acc) {
    if (M <= 0) return;
    if (H_acc.size() != size_t(K) * size_t(K)) H_acc.assign(size_t(K) * size_t(K), 0.0);

    // 1. Rotate ALL M rows once in FP32 on GPU
    launch_wht128_bf16_to_f32(d_buf, d_x_rot_f32, M, K, stream);

    // 2. Full-sequence H = X_rot^T * X_rot (weight = 1.0)
    const float one = 1.0f, zero = 0.0f;
    blas_check(rocblas_sgemm(
        blas, rocblas_operation_none, rocblas_operation_transpose,
        K, K, M,
        &one, d_x_rot_f32, K, d_x_rot_f32, K,
        &zero, d_h_f32, K),
        "rocblas_sgemm hessian full");

    // 3. Optional extra weight on biological Target: + generated DEG tokens in the EXACT SAME GPU GEMM!
    if (target_start >= 0 && target_start < M && target_boost > 0.0) {
        const int n_t = M - target_start;
        const float boost_f = float(target_boost);
        const float* d_xt = d_x_rot_f32 + size_t(target_start) * size_t(K);
        blas_check(rocblas_sgemm(
            blas, rocblas_operation_none, rocblas_operation_transpose,
            K, K, n_t,
            &boost_f, d_xt, K, d_xt, K,
            &one, d_h_f32, K),
            "rocblas_sgemm hessian target_boost");
    }

    const size_t n = size_t(K) * size_t(K);
    hip_check(hipMemcpyAsync(h_scratch, d_h_f32, n * sizeof(float), hipMemcpyDeviceToHost, stream), "hess D2H");
    hip_check(hipStreamSynchronize(stream), "hess sync");
    #pragma omp parallel for schedule(static) if(n >= 1000000u)
    for (size_t i = 0; i < n; ++i) H_acc[i] += double(h_scratch[i]);
}

void Mi50Runtime::forward_layer(int l, int M, int pos_start, int kv_len_after,
                                bool use_linear_sliding_prefill, bool keep_l22_linear,
                                int ple_stride_m, int ple_m_offset,
                                LayerFullRotHessian* hess_out,
                                int hess_target_start,
                                double hess_target_boost,
                                float* d_hess_x,
                                float* d_hess_tmp,
                                float* h_hess_scratch) {
    const auto& L = layers_[size_t(l)];
    constexpr int D = ModelConfig::kHiddenSize;
    const bool is_full   = ModelConfig::is_full_layer(l);
    const bool is_shared = ModelConfig::is_kv_shared(l);
    const int hd         = ModelConfig::head_dim(l);
    const int q_dim      = ModelConfig::kNumQHeads * hd;  // 2048 or 4096
    const int kv_dim     = ModelConfig::kNumKvHeads * hd; // 512 or 1024
    const int rope_ang   = is_full ? 64 : 128;
    const float* rcos    = is_full ? d_rope_cos_f_ : d_rope_cos_s_;
    const float* rsin    = is_full ? d_rope_sin_f_ : d_rope_sin_s_;

    // 1. Pre-Attention RMSNorm (from FP32 residual stream -> BF16)
    launch_rmsnorm_f32_to_bf16(d_h_, L.input_norm, d_norm_, M, D, ModelConfig::kRmsNormEps, stream_);
    if (hess_out) accum_full_rot_hessian_gpu(blas_, stream_, d_norm_, M, hess_target_start, hess_target_boost, D, d_hess_x, d_hess_tmp, h_hess_scratch, hess_out->H_attn_in);

    // 2. Q (and K, V if l < 24)
    linear_proj(d_norm_, L.q_bf16, L.q_h4, d_q_, M, q_dim, D, false);
    launch_head_rmsnorm_rope_bf16(d_q_, L.q_norm, rcos, rsin, M, ModelConfig::kNumQHeads, hd, rope_ang,
                                  pos_start, ModelConfig::kRmsNormEps, stream_);

    uint16_t* k_src = nullptr;
    uint16_t* v_src = nullptr;
    int sliding_ring_mask = ModelConfig::kSlidingWindow - 1; // 511

    if (!is_shared) {
        const bool reuse_rot = (L.q_h4.valid() && L.k_h4.valid());
        linear_proj(d_norm_, L.k_bf16, L.k_h4, d_k_, M, kv_dim, D, reuse_rot);
        linear_proj(d_norm_, L.v_bf16, L.v_h4, d_v_, M, kv_dim, D, reuse_rot);

        // Exact Gemma-4 k_norm + RoPE, and parameter-free v_norm (with_scale=false, no RoPE!)
        launch_head_rmsnorm_rope_bf16(d_k_, L.k_norm, rcos, rsin, M, ModelConfig::kNumKvHeads, hd, rope_ang,
                                      pos_start, ModelConfig::kRmsNormEps, stream_);
        launch_head_rmsnorm_rope_bf16(d_v_, nullptr, nullptr, nullptr, M, ModelConfig::kNumKvHeads, hd, 0,
                                      pos_start, ModelConfig::kRmsNormEps, stream_);

        if (is_full) {
            const int fslot = ModelConfig::stored_full_slot(l);
            k_src = d_k_full_[size_t(fslot)];
            v_src = d_v_full_[size_t(fslot)];
            launch_kv_scatter_bf16(d_k_, d_v_, k_src, v_src, M, pos_start, kv_dim, 0, stream_);
        } else {
            const int sslot = ModelConfig::stored_sliding_slot(l);
            if (use_linear_sliding_prefill) {
                k_src = (keep_l22_linear && l == ModelConfig::kSharedSlidingSrc) ? d_k_lin_l22_ : d_k_lin_tmp_;
                v_src = (keep_l22_linear && l == ModelConfig::kSharedSlidingSrc) ? d_v_lin_l22_ : d_v_lin_tmp_;
                launch_kv_scatter_bf16(d_k_, d_v_, k_src, v_src, M, pos_start, kv_dim, 0, stream_);
                // Always keep the 512-slot ring updated with the latest positions for subsequent decode/hybrid!
                launch_kv_linear_to_ring_bf16(d_k_, d_v_, d_k_ring_[size_t(sslot)], d_v_ring_[size_t(sslot)],
                                              pos_start, M, kv_dim, sliding_ring_mask, stream_);
                sliding_ring_mask = 0; // Attention below reads linear buffer
            } else {
                k_src = d_k_ring_[size_t(sslot)];
                v_src = d_v_ring_[size_t(sslot)];
                launch_kv_scatter_bf16(d_k_, d_v_, k_src, v_src, M, pos_start, kv_dim, sliding_ring_mask, stream_);
            }
        }
    } else {
        // Shared KV layer (24..41): reuse last concrete layer of exact same attention class (L22 sliding / L23 full)
        if (is_full) {
            const int fslot = ModelConfig::stored_full_slot(l); // 3 (layer 23)
            k_src = d_k_full_[size_t(fslot)];
            v_src = d_v_full_[size_t(fslot)];
        } else {
            if (use_linear_sliding_prefill && keep_l22_linear) {
                k_src = d_k_lin_l22_;
                v_src = d_v_lin_l22_;
                sliding_ring_mask = 0;
            } else {
                const int sslot = ModelConfig::stored_sliding_slot(l); // 19 (layer 22)
                k_src = d_k_ring_[size_t(sslot)];
                v_src = d_v_ring_[size_t(sslot)];
            }
        }
    }

    // 3. Dedicated Zero-Scratch Flash-GQA (D=256 Sliding / D=512 Global, scaling=1.0)
    if (is_full) {
        if (M <= 8) {
            const int num_splits = std::max(1, std::min(32, (kv_len_after + 63) / 64));
            launch_gqa_decode_d512_splitk_bf16(d_q_, k_src, v_src, d_splitk_o_, d_splitk_ml_,
                                               M, pos_start, kv_len_after, num_splits, stream_);
            launch_gqa_splitk_reduce_d512_bf16(d_splitk_o_, d_splitk_ml_, d_attn_out_, M, num_splits, stream_);
        } else {
            launch_gqa_prefill_d512_bf16(d_q_, k_src, v_src, d_attn_out_, M, pos_start, kv_len_after, stream_);
        }
    } else {
        if (M <= 8 && sliding_ring_mask > 0) {
            launch_gqa_decode_d256_ring_bf16(d_q_, k_src, v_src, d_attn_out_, M, pos_start, kv_len_after,
                                             ModelConfig::kSlidingWindow, sliding_ring_mask, stream_);
        } else {
            launch_gqa_prefill_d256_bf16(d_q_, k_src, v_src, d_attn_out_, M, pos_start, kv_len_after,
                                         ModelConfig::kSlidingWindow, sliding_ring_mask, stream_);
        }
    }

    // 4. O projection + fused Post-Attention RMSNorm + FP32 Residual
    if (hess_out) accum_full_rot_hessian_gpu(blas_, stream_, d_attn_out_, M, hess_target_start, hess_target_boost, q_dim, d_hess_x, d_hess_tmp, h_hess_scratch, hess_out->H_o_in);
    linear_proj(d_attn_out_, L.o_bf16, L.o_h4, d_proj_out_, M, D, q_dim, false);
    launch_rmsnorm_add_scale_f32(d_proj_out_, L.post_attn_norm, d_h_, M, D, ModelConfig::kRmsNormEps, 1.0f, stream_);

    // 5. MLP Sub-block (Pre-FFN RMSNorm -> GEGLU-Tanh -> Down -> fused Post-FFN RMSNorm + FP32 Residual)
    launch_rmsnorm_f32_to_bf16(d_h_, L.pre_ffn_norm, d_norm_, M, D, ModelConfig::kRmsNormEps, stream_);
    if (hess_out) accum_full_rot_hessian_gpu(blas_, stream_, d_norm_, M, hess_target_start, hess_target_boost, D, d_hess_x, d_hess_tmp, h_hess_scratch, hess_out->H_mlp_in);
    linear_proj(d_norm_, L.gate_bf16, L.gate_h4, d_mlp_gate_, M, ModelConfig::kInterSize, D, false);
    linear_proj(d_norm_, L.up_bf16,   L.up_h4,   d_mlp_up_,   M, ModelConfig::kInterSize, D, L.gate_h4.valid() && L.up_h4.valid());
    launch_geglu_tanh_bf16(d_mlp_gate_, d_mlp_up_, d_mlp_gate_, int64_t(M) * int64_t(ModelConfig::kInterSize), stream_);
    if (hess_out) {
        accum_full_rot_hessian_gpu(blas_, stream_, d_mlp_gate_, M, hess_target_start, hess_target_boost, ModelConfig::kInterSize, d_hess_x, d_hess_tmp, h_hess_scratch, hess_out->H_down_in);
        const double w_toks = double(M) + ((hess_target_start >= 0 && hess_target_start < M && hess_target_boost > 0.0)
                                               ? (double(M - hess_target_start) * hess_target_boost)
                                               : 0.0);
        hess_out->count += int64_t(std::llround(w_toks));
    }
    linear_proj(d_mlp_gate_, L.down_bf16, L.down_h4, d_proj_out_, M, D, ModelConfig::kInterSize, false);
    launch_rmsnorm_add_scale_f32(d_proj_out_, L.post_ffn_norm, d_h_, M, D, ModelConfig::kRmsNormEps, 1.0f, stream_);

    // 6. Per-Layer Input (PLE) Residual Sub-block + fused Layer Scalar (always exact BF16!)
    launch_f32_to_bf16(d_h_, d_norm_, int64_t(M) * int64_t(D), stream_);
    linear_bf16(d_norm_, L.ple_gate, d_ple_g_, M, ModelConfig::kPleDim, D, 1.0f, 0.0f);
    const uint16_t* ple_l = d_ple_lmd_ + (size_t(l) * size_t(ple_stride_m) + size_t(ple_m_offset)) * ModelConfig::kPleDim;
    launch_geglu_tanh_bf16(d_ple_g_, ple_l, d_ple_g_, int64_t(M) * ModelConfig::kPleDim, stream_);
    linear_bf16(d_ple_g_, L.ple_proj, d_proj_out_, M, D, ModelConfig::kPleDim, 1.0f, 0.0f);
    launch_rmsnorm_add_scale_f32(d_proj_out_, L.post_ple_norm, d_h_, M, D, ModelConfig::kRmsNormEps, L.layer_scalar, stream_);
}

void Mi50Runtime::compute_logits_rows(const float* d_h_rows, int M, float* h_logits_out) {
    constexpr int D = ModelConfig::kHiddenSize;
    constexpr int V = ModelConfig::kVocabSize;
    for (int r0 = 0; r0 < M; r0 += 32) {
        const int cm = std::min(32, M - r0);
        const float* hr = d_h_rows + size_t(r0) * size_t(D);
        launch_rmsnorm_f32_to_bf16(hr, d_final_norm_, d_norm_, cm, D, ModelConfig::kRmsNormEps, stream_);
        if (cm <= 8) {
            launch_bf16_lmhead_softcap_f32(d_norm_, d_embed_tokens_, d_logits_, cm, V, D,
                                           ModelConfig::kFinalLogitSoftcap, stream_);
        } else {
            const float alpha = 1.0f, beta = 0.0f;
            blas_check(rocblas_gemm_ex(
                blas_, rocblas_operation_transpose, rocblas_operation_none,
                V, cm, D,
                &alpha,
                d_embed_tokens_, rocblas_datatype_bf16_r, D,
                d_norm_, rocblas_datatype_bf16_r, D,
                &beta,
                d_logits_bf_, rocblas_datatype_bf16_r, V,
                d_logits_bf_, rocblas_datatype_bf16_r, V,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "lm_head rocblas");
            launch_bf16_to_f32_softcap(d_logits_bf_, d_logits_, int64_t(cm) * int64_t(V),
                                       ModelConfig::kFinalLogitSoftcap, stream_);
        }
        hip_check(hipMemcpyAsync(h_logits_out + size_t(r0) * size_t(V), d_logits_,
                                 size_t(cm) * size_t(V) * sizeof(float), hipMemcpyDeviceToHost, stream_),
                  "logits D2H");
        hip_check(hipStreamSynchronize(stream_), "logits sync");
    }
}

double Mi50Runtime::prefill(const std::vector<int32_t>& tokens, std::vector<float>& last_logits_out) {
    hip_check(hipSetDevice(cfg_.device_id), "prefill hipSetDevice");
    if (tokens.empty()) throw std::runtime_error("Mi50Runtime::prefill: empty tokens");
    if (int(tokens.size()) > cfg_.max_context) {
        throw std::runtime_error("Mi50Runtime::prefill: prompt exceeds max_context");
    }
    const auto t0 = std::chrono::steady_clock::now();
    reset_kv();
    const int total = int(tokens.size());
    const int max_ch = cfg_.max_prefill_chunk;

    // Fast prefill: run chunks through layers 0..23; only run the VERY LAST token through KV-shared layers 24..41!
    for (int pos = 0; pos < total; pos += max_ch) {
        const int cm = std::min(max_ch, total - pos);
        const bool is_last_chunk = (pos + cm == total);
        prepare_chunk_inputs(tokens.data() + pos, cm);

        // Layers 0..23 process all cm tokens (note: for chunked sliding > max_ch, we preserve ring/linear correctly!)
        for (int l = 0; l < ModelConfig::kFirstKvSharedLayer; ++l) {
            const bool use_lin = (pos == 0 && cm > 1);
            forward_layer(l, cm, pos, pos + cm, use_lin, false, cm, 0, nullptr);
        }

        if (is_last_chunk) {
            // Slice hidden state to ONLY the last token (index cm - 1) before entering KV-shared layers 24..41!
            if (cm > 1) {
                hip_check(hipMemcpyAsync(d_h_, d_h_ + size_t(cm - 1) * ModelConfig::kHiddenSize,
                                         ModelConfig::kHiddenSize * sizeof(float), hipMemcpyDeviceToDevice, stream_),
                          "slice last tok");
            }
            for (int l = ModelConfig::kFirstKvSharedLayer; l < ModelConfig::kNumLayers; ++l) {
                forward_layer(l, 1, total - 1, total, false, false, cm, cm - 1, nullptr);
            }
        }
    }

    cur_seq_len_ = total;
    last_logits_out.resize(ModelConfig::kVocabSize);
    compute_logits_rows(d_h_, 1, last_logits_out.data());
    return elapsed_ms(t0);
}

double Mi50Runtime::prefill_all_positions(const std::vector<int32_t>& tokens,
                                          const std::function<void(int, const float*)>& on_pos_logits) {
    hip_check(hipSetDevice(cfg_.device_id), "prefill_all hipSetDevice");
    if (tokens.empty()) throw std::runtime_error("prefill_all_positions: empty tokens");
    if (int(tokens.size()) > cfg_.max_prefill_chunk) {
        throw std::runtime_error("prefill_all_positions: tokens exceed max_prefill_chunk");
    }
    const auto t0 = std::chrono::steady_clock::now();
    reset_kv();
    const int M = int(tokens.size());
    prepare_chunk_inputs(tokens.data(), M);

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        forward_layer(l, M, 0, M, /*use_lin=*/true, /*keep_l22_linear=*/true, M, 0, nullptr);
    }
    cur_seq_len_ = M;

    std::vector<float> buf(32u * size_t(ModelConfig::kVocabSize));
    for (int r0 = 0; r0 < M; r0 += 32) {
        const int cm = std::min(32, M - r0);
        compute_logits_rows(d_h_ + size_t(r0) * ModelConfig::kHiddenSize, cm, buf.data());
        for (int i = 0; i < cm; ++i) {
            on_pos_logits(r0 + i, buf.data() + size_t(i) * size_t(ModelConfig::kVocabSize));
        }
    }
    return elapsed_ms(t0);
}

double Mi50Runtime::decode_step(int32_t token_id, std::vector<float>& logits_out) {
    hip_check(hipSetDevice(cfg_.device_id), "decode_step hipSetDevice");
    if (cur_seq_len_ >= cfg_.max_context) {
        throw std::runtime_error("Mi50Runtime::decode_step: max_context reached");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int pos = cur_seq_len_;
    prepare_chunk_inputs(&token_id, 1);
    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        forward_layer(l, 1, pos, pos + 1, false, false, 1, 0, nullptr);
    }
    cur_seq_len_ = pos + 1;
    logits_out.resize(ModelConfig::kVocabSize);
    compute_logits_rows(d_h_, 1, logits_out.data());
    return elapsed_ms(t0);
}

Mi50Runtime::GenerateResult Mi50Runtime::generate(const std::vector<int32_t>& prompt_ids,
                                                  const SamplingParams& sp) {
    GenerateResult res;
    res.prompt_tokens = int(prompt_ids.size());
    std::vector<float> logits;
    res.prefill_ms = prefill(prompt_ids, logits);
    res.prefill_tok_s = (res.prefill_ms > 0.0) ? (1000.0 * double(res.prompt_tokens) / res.prefill_ms) : 0.0;

    Xoroshiro128PP rng(sp.seed);
    const auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < sp.max_new_tokens; ++step) {
        if (cur_seq_len_ >= cfg_.max_context) break;
        const int32_t next_id = sample_logits(logits.data(), ModelConfig::kVocabSize, sp, rng);
        if (next_id == ModelConfig::kEosTokenId || next_id == ModelConfig::kEotTokenId) break;
        res.generated_ids.push_back(next_id);
        if (step + 1 >= sp.max_new_tokens || cur_seq_len_ >= cfg_.max_context) break;
        decode_step(next_id, logits);
    }
    res.decode_ms = elapsed_ms(td0);
    res.decode_tok_s = (res.decode_ms > 0.0 && !res.generated_ids.empty())
                           ? (1000.0 * double(res.generated_ids.size()) / res.decode_ms)
                           : 0.0;
    return res;
}

std::vector<Mi50Runtime::GenerateResult>
Mi50Runtime::generate_multi_seed(const std::vector<int32_t>& prompt_ids,
                                 const std::vector<SamplingParams>& schedule) {
    hip_check(hipSetDevice(cfg_.device_id), "multi_seed hipSetDevice");
    std::vector<GenerateResult> out;
    out.reserve(schedule.size());
    if (schedule.empty()) return out;

    std::vector<float> first_logits;
    const double prefill_ms = prefill(prompt_ids, first_logits);
    const int prompt_len = cur_seq_len_;
    const double prefill_tps = (prefill_ms > 0.0) ? (1000.0 * double(prompt_len) / prefill_ms) : 0.0;

    // Backup the 20 sliding 512-rings on device (20 MiB total -> ~25 us D2D!).
    // The 4 global KV caches are append-only (decode writes only to pos >= prompt_len), so 0 bytes need backup!
    const size_t ring_bytes = size_t(ModelConfig::kSlidingWindow) * 2u * ModelConfig::kHeadDimSliding * 2u;
    uint16_t* d_bak_k = nullptr;
    uint16_t* d_bak_v = nullptr;
    if (schedule.size() > 1u) {
        hip_check(hipMalloc(&d_bak_k, size_t(ModelConfig::kNumStoredSliding) * ring_bytes), "mc bak_k");
        hip_check(hipMalloc(&d_bak_v, size_t(ModelConfig::kNumStoredSliding) * ring_bytes), "mc bak_v");
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            hip_check(hipMemcpyAsync(d_bak_k + size_t(s) * (ring_bytes / 2u), d_k_ring_[size_t(s)],
                                     ring_bytes, hipMemcpyDeviceToDevice, stream_), "mc save k");
            hip_check(hipMemcpyAsync(d_bak_v + size_t(s) * (ring_bytes / 2u), d_v_ring_[size_t(s)],
                                     ring_bytes, hipMemcpyDeviceToDevice, stream_), "mc save v");
        }
        hip_check(hipStreamSynchronize(stream_), "mc save sync");
    }

    std::vector<float> logits(ModelConfig::kVocabSize);
    for (size_t si = 0; si < schedule.size(); ++si) {
        if (si > 0u) {
            for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
                hip_check(hipMemcpyAsync(d_k_ring_[size_t(s)], d_bak_k + size_t(s) * (ring_bytes / 2u),
                                         ring_bytes, hipMemcpyDeviceToDevice, stream_), "mc rest k");
                hip_check(hipMemcpyAsync(d_v_ring_[size_t(s)], d_bak_v + size_t(s) * (ring_bytes / 2u),
                                         ring_bytes, hipMemcpyDeviceToDevice, stream_), "mc rest v");
            }
            cur_seq_len_ = prompt_len;
        }
        logits = first_logits;
        const auto& sp = schedule[si];
        GenerateResult res;
        res.prompt_tokens = prompt_len;
        res.prefill_ms = (si == 0u) ? prefill_ms : 0.0;
        res.prefill_tok_s = prefill_tps;

        Xoroshiro128PP rng(sp.seed);
        const auto td0 = std::chrono::steady_clock::now();
        for (int step = 0; step < sp.max_new_tokens; ++step) {
            if (cur_seq_len_ >= cfg_.max_context) break;
            const int32_t next_id = sample_logits(logits.data(), ModelConfig::kVocabSize, sp, rng);
            if (next_id == ModelConfig::kEosTokenId || next_id == ModelConfig::kEotTokenId) break;
            res.generated_ids.push_back(next_id);
            if (step + 1 >= sp.max_new_tokens || cur_seq_len_ >= cfg_.max_context) break;
            decode_step(next_id, logits);
        }
        res.decode_ms = elapsed_ms(td0);
        res.decode_tok_s = (res.decode_ms > 0.0 && !res.generated_ids.empty())
                               ? (1000.0 * double(res.generated_ids.size()) / res.decode_ms)
                               : 0.0;
        out.push_back(std::move(res));
    }

    if (d_bak_k) (void)hipFree(d_bak_k);
    if (d_bak_v) (void)hipFree(d_bak_v);
    return out;
}

HybridKvSnapshot Mi50Runtime::export_kv_for_hybrid(const std::vector<int32_t>& prompt_ids) {
    hip_check(hipSetDevice(cfg_.device_id), "export_kv hipSetDevice");
    HybridKvSnapshot snap;
    snap.prefill_ms = prefill(prompt_ids, snap.first_logits);
    snap.seq_len = cur_seq_len_;

    const auto td0 = std::chrono::steady_clock::now();
    const size_t ring_elems = size_t(ModelConfig::kSlidingWindow) * 2u * ModelConfig::kHeadDimSliding;
    for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
        snap.k_sliding_ring[size_t(s)].resize(ring_elems);
        snap.v_sliding_ring[size_t(s)].resize(ring_elems);
        hip_check(hipMemcpyAsync(snap.k_sliding_ring[size_t(s)].data(), d_k_ring_[size_t(s)],
                                 ring_elems * 2u, hipMemcpyDeviceToHost, stream_), "export sK");
        hip_check(hipMemcpyAsync(snap.v_sliding_ring[size_t(s)].data(), d_v_ring_[size_t(s)],
                                 ring_elems * 2u, hipMemcpyDeviceToHost, stream_), "export sV");
    }
    const size_t full_elems = size_t(snap.seq_len) * 2u * ModelConfig::kHeadDimFull;
    for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
        snap.k_full[size_t(f)].resize(full_elems);
        snap.v_full[size_t(f)].resize(full_elems);
        hip_check(hipMemcpyAsync(snap.k_full[size_t(f)].data(), d_k_full_[size_t(f)],
                                 full_elems * 2u, hipMemcpyDeviceToHost, stream_), "export fK");
        hip_check(hipMemcpyAsync(snap.v_full[size_t(f)].data(), d_v_full_[size_t(f)],
                                 full_elems * 2u, hipMemcpyDeviceToHost, stream_), "export fV");
    }
    hip_check(hipStreamSynchronize(stream_), "export sync");
    snap.dma_export_ms = elapsed_ms(td0);
    return snap;
}

std::array<LayerFullRotHessian, ModelConfig::kNumLayers>
Mi50Runtime::collect_full_rot_hessians(const std::vector<std::vector<int32_t>>& prompts,
                                       const std::vector<int>& target_starts,
                                       double target_boost) {
    hip_check(hipSetDevice(cfg_.device_id), "collect_hess hipSetDevice");
    std::array<LayerFullRotHessian, ModelConfig::kNumLayers> stats{};
    int max_m = 1;
    for (const auto& toks : prompts) {
        max_m = std::max(max_m, std::min(int(toks.size()), cfg_.max_prefill_chunk));
    }
    float* d_hess_x = nullptr;
    float* d_hess_tmp = nullptr;
    float* h_hess_scratch = nullptr;
    hip_check(hipMalloc(&d_hess_x, size_t(max_m) * size_t(ModelConfig::kInterSize) * sizeof(float)), "hess_x");
    hip_check(hipMalloc(&d_hess_tmp, size_t(ModelConfig::kInterSize) * size_t(ModelConfig::kInterSize) * sizeof(float)), "hess_tmp");
    hip_check(hipHostMalloc(&h_hess_scratch, size_t(ModelConfig::kInterSize) * size_t(ModelConfig::kInterSize) * sizeof(float)), "hess_host_pin");

    for (size_t p = 0; p < prompts.size(); ++p) {
        const auto& toks = prompts[p];
        const int M = std::min(int(toks.size()), cfg_.max_prefill_chunk);
        const int t_start = (p < target_starts.size()) ? target_starts[p] : -1;
        reset_kv();
        prepare_chunk_inputs(toks.data(), M);
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            forward_layer(l, M, 0, M, true, true, M, 0, &stats[size_t(l)], t_start, target_boost, d_hess_x, d_hess_tmp, h_hess_scratch);
        }
        std::printf("  [hess pass %zu/%zu] M=%d target_start=%d done\n", p + 1, prompts.size(), M, t_start);
        std::fflush(stdout);
    }

    (void)hipHostFree(h_hess_scratch);
    (void)hipFree(d_hess_x);
    (void)hipFree(d_hess_tmp);

    // Normalize accumulated H = (1/N) * sum X^T X
    for (auto& st : stats) {
        if (st.count > 0) {
            const double inv_n = 1.0 / double(st.count);
            for (double& v : st.H_attn_in) v *= inv_n;
            for (double& v : st.H_o_in)    v *= inv_n;
            for (double& v : st.H_mlp_in)  v *= inv_n;
            for (double& v : st.H_down_in) v *= inv_n;
        }
    }
    return stats;
}

// Independent pure-CPU FP32/FP64 reference for Gate-0 Suite 03 (verifies PLE, dual RoPE, v_norm,
// 18-layer back-loaded KV sharing, layer_scalar, and final_logit_softcap=30.0!)
Mi50Runtime::ParitySummary Mi50Runtime::verify_against_cpu_fp32_ref(const std::vector<int32_t>& tokens) {
    hip_check(hipSetDevice(cfg_.device_id), "verify_ref hipSetDevice");
    ParitySummary out;
    const int M = int(tokens.size());
    constexpr int D = ModelConfig::kHiddenSize;
    constexpr int PLE_D = ModelConfig::kPleDim;
    constexpr int INTER = ModelConfig::kInterSize;

    // 1. Run GPU layer-by-layer, capturing hidden states before L0 and after every layer + final logits
    reset_kv();
    prepare_chunk_inputs(tokens.data(), M);
    std::vector<std::vector<float>> gpu_h_in(ModelConfig::kNumLayers, std::vector<float>(size_t(M) * D));
    std::vector<std::vector<float>> gpu_h(ModelConfig::kNumLayers, std::vector<float>(size_t(M) * D));
    hip_check(hipMemcpyAsync(gpu_h_in[0].data(), d_h_, gpu_h_in[0].size() * sizeof(float), hipMemcpyDeviceToHost, stream_), "h0 D2H");
    hip_check(hipStreamSynchronize(stream_), "h0 sync");

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        if (l > 0) gpu_h_in[size_t(l)] = gpu_h[size_t(l - 1)];
        forward_layer(l, M, 0, M, true, true, M, 0, nullptr);
        hip_check(hipMemcpyAsync(gpu_h[size_t(l)].data(), d_h_, gpu_h[size_t(l)].size() * sizeof(float), hipMemcpyDeviceToHost, stream_), "ref D2H");
        hip_check(hipStreamSynchronize(stream_), "ref sync");
    }
    // Capture GPU shared KV states (L22 sliding & L23 full) for exact single-layer verification of L24..41
    std::vector<uint16_t> gpu_k22_u16(size_t(M) * 512u), gpu_v22_u16(size_t(M) * 512u);
    std::vector<uint16_t> gpu_k23_u16(size_t(M) * 1024u), gpu_v23_u16(size_t(M) * 1024u);
    hip_check(hipMemcpy(gpu_k22_u16.data(), d_k_lin_l22_, gpu_k22_u16.size() * 2u, hipMemcpyDeviceToHost), "k22");
    hip_check(hipMemcpy(gpu_v22_u16.data(), d_v_lin_l22_, gpu_v22_u16.size() * 2u, hipMemcpyDeviceToHost), "v22");
    hip_check(hipMemcpy(gpu_k23_u16.data(), d_k_full_[3], gpu_k23_u16.size() * 2u, hipMemcpyDeviceToHost), "k23");
    hip_check(hipMemcpy(gpu_v23_u16.data(), d_v_full_[3], gpu_v23_u16.size() * 2u, hipMemcpyDeviceToHost), "v23");
    std::vector<float> gpu_k22(gpu_k22_u16.size()), gpu_v22(gpu_v22_u16.size());
    std::vector<float> gpu_k23(gpu_k23_u16.size()), gpu_v23(gpu_v23_u16.size());
    for (size_t i = 0; i < gpu_k22.size(); ++i) { gpu_k22[i] = bf16_to_f32(gpu_k22_u16[i]); gpu_v22[i] = bf16_to_f32(gpu_v22_u16[i]); }
    for (size_t i = 0; i < gpu_k23.size(); ++i) { gpu_k23[i] = bf16_to_f32(gpu_k23_u16[i]); gpu_v23[i] = bf16_to_f32(gpu_v23_u16[i]); }

    std::vector<float> gpu_logits(ModelConfig::kVocabSize);
    compute_logits_rows(d_h_ + size_t(M - 1) * D, 1, gpu_logits.data());

    // 2. Pure CPU FP32/FP64 reference directly from mmap'd Safetensors
    auto rms_cpu = [&](const std::vector<float>& x, int rows, int dim, const uint16_t* w) {
        std::vector<float> y(size_t(rows) * size_t(dim));
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int d = 0; d < dim; ++d) {
                const double v = double(x[size_t(r) * dim + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(dim) + double(ModelConfig::kRmsNormEps));
            for (int d = 0; d < dim; ++d) {
                const double v = double(x[size_t(r) * dim + d]) * inv;
                y[size_t(r) * dim + d] = float(w ? (v * double(bf16_to_f32(w[d]))) : v);
            }
        }
        return y;
    };
    auto lin_cpu = [&](const std::vector<float>& x, int rows, const std::string& wn, int N, int K) {
        const uint16_t* w = shards_.at(wn).as_bf16();
        std::vector<float> y(size_t(rows) * size_t(N));
        #pragma omp parallel for collapse(2) schedule(static)
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < N; ++n) {
                double a = 0.0;
                const float* xr = x.data() + size_t(r) * K;
                const uint16_t* wr = w + size_t(n) * K;
                for (int k = 0; k < K; ++k) a += double(xr[k]) * double(bf16_to_f32(wr[k]));
                y[size_t(r) * N + n] = float(a);
            }
        }
        return y;
    };

    std::vector<float> h(size_t(M) * D);
    std::vector<float> ple_tok(size_t(M) * size_t(ModelConfig::kNumLayers * PLE_D));
    for (int m = 0; m < M; ++m) {
        const int32_t tid = tokens[size_t(m)];
        for (int d = 0; d < D; ++d) {
            h[size_t(m) * D + d] = bf16_to_f32(h_embed_tokens_[size_t(tid) * D + d]) * ModelConfig::kEmbedScaleBf16;
        }
        for (int j = 0; j < ModelConfig::kNumLayers * PLE_D; ++j) {
            ple_tok[size_t(m) * size_t(ModelConfig::kNumLayers * PLE_D) + j] =
                bf16_to_f32(h_embed_ple_[size_t(tid) * size_t(ModelConfig::kNumLayers * PLE_D) + j]) * ModelConfig::kPleEmbedScale;
        }
    }
    auto ple_proj = lin_cpu(h, M, "model.per_layer_model_projection.weight", ModelConfig::kNumLayers * PLE_D, D);
    for (float& v : ple_proj) v *= ModelConfig::kPleProjScale;
    ple_proj = rms_cpu(ple_proj, M * ModelConfig::kNumLayers, PLE_D, shards_.at("model.per_layer_projection_norm.weight").as_bf16());
    std::vector<float> ple_all(ple_proj.size());
    for (size_t i = 0; i < ple_all.size(); ++i) ple_all[i] = (ple_proj[i] + ple_tok[i]) * ModelConfig::kPleCombineScale;

    std::vector<float> shared_k_s, shared_v_s, shared_k_f, shared_v_f;

    auto run_cpu_layer = [&](int l, std::vector<float> h_cur,
                             const std::vector<float>* ext_ks, const std::vector<float>* ext_vs,
                             std::vector<float>* save_k, std::vector<float>* save_v) {
        const std::string p = "model.layers." + std::to_string(l);
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        const int hd = ModelConfig::head_dim(l);
        const int rope_ang = is_full ? 64 : 128;
        const double theta = is_full ? double(ModelConfig::kRopeThetaFull) : double(ModelConfig::kRopeThetaSliding);

        auto apply_rope_cpu = [&](std::vector<float>& t, int nh) {
            const int half = hd / 2;
            for (int m = 0; m < M; ++m) {
                for (int h_i = 0; h_i < nh; ++h_i) {
                    float* hp = t.data() + (size_t(m) * nh + h_i) * hd;
                    for (int j = 0; j < rope_ang; ++j) {
                        const double inv_f = 1.0 / std::pow(theta, double(2 * j) / double(hd));
                        const double ang = double(m) * inv_f;
                        const double c = std::cos(ang), s = std::sin(ang);
                        const double x0 = hp[j], x1 = hp[j + half];
                        hp[j]        = float(x0 * c - x1 * s);
                        hp[j + half] = float(x1 * c + x0 * s);
                    }
                }
            }
        };

        auto xn = rms_cpu(h_cur, M, D, shards_.at(p + ".input_layernorm.weight").as_bf16());
        auto q = lin_cpu(xn, M, p + ".self_attn.q_proj.weight", 8 * hd, D);
        q = rms_cpu(q, M * 8, hd, shards_.at(p + ".self_attn.q_norm.weight").as_bf16());
        apply_rope_cpu(q, 8);

        std::vector<float> k_loc, v_loc;
        const std::vector<float>* kp_vec = nullptr;
        const std::vector<float>* vp_vec = nullptr;
        if (!is_shared) {
            k_loc = lin_cpu(xn, M, p + ".self_attn.k_proj.weight", 2 * hd, D);
            v_loc = lin_cpu(xn, M, p + ".self_attn.v_proj.weight", 2 * hd, D);
            k_loc = rms_cpu(k_loc, M * 2, hd, shards_.at(p + ".self_attn.k_norm.weight").as_bf16());
            apply_rope_cpu(k_loc, 2);
            v_loc = rms_cpu(v_loc, M * 2, hd, nullptr);
            if (save_k) *save_k = k_loc;
            if (save_v) *save_v = v_loc;
            kp_vec = &k_loc; vp_vec = &v_loc;
        } else {
            kp_vec = ext_ks;
            vp_vec = ext_vs;
        }

        std::vector<float> ao(size_t(M) * 8u * size_t(hd), 0.0f);
        for (int m = 0; m < M; ++m) {
            const int min_k = is_full ? 0 : std::max(0, m - ModelConfig::kSlidingWindow + 1);
            for (int qh = 0; qh < 8; ++qh) {
                const int kvh = qh / 4;
                const float* qp = q.data() + (size_t(m) * 8u + qh) * hd;
                std::vector<double> sc(size_t(m - min_k + 1));
                double mx = -1e300;
                for (int kp = min_k; kp <= m; ++kp) {
                    const float* kptr = kp_vec->data() + (size_t(kp) * 2u + kvh) * hd;
                    double dp = 0.0;
                    for (int d = 0; d < hd; ++d) dp += double(qp[d]) * double(kptr[d]);
                    sc[size_t(kp - min_k)] = dp;
                    if (dp > mx) mx = dp;
                }
                double sm = 0.0;
                for (double& v : sc) { v = std::exp(v - mx); sm += v; }
                float* dst = ao.data() + (size_t(m) * 8u + qh) * hd;
                for (int kp = min_k; kp <= m; ++kp) {
                    const double wt = sc[size_t(kp - min_k)] / sm;
                    const float* vptr = vp_vec->data() + (size_t(kp) * 2u + kvh) * hd;
                    for (int d = 0; d < hd; ++d) dst[d] += float(wt * double(vptr[d]));
                }
            }
        }
        auto op = lin_cpu(ao, M, p + ".self_attn.o_proj.weight", D, 8 * hd);
        op = rms_cpu(op, M, D, shards_.at(p + ".post_attention_layernorm.weight").as_bf16());
        for (size_t i = 0; i < h_cur.size(); ++i) h_cur[i] += op[i];

        auto xn2 = rms_cpu(h_cur, M, D, shards_.at(p + ".pre_feedforward_layernorm.weight").as_bf16());
        auto g = lin_cpu(xn2, M, p + ".mlp.gate_proj.weight", INTER, D);
        auto u = lin_cpu(xn2, M, p + ".mlp.up_proj.weight", INTER, D);
        for (size_t i = 0; i < g.size(); ++i) g[i] = gelu_pytorch_tanh(g[i]) * u[i];
        auto mp = lin_cpu(g, M, p + ".mlp.down_proj.weight", D, INTER);
        mp = rms_cpu(mp, M, D, shards_.at(p + ".post_feedforward_layernorm.weight").as_bf16());
        for (size_t i = 0; i < h_cur.size(); ++i) h_cur[i] += mp[i];

        auto pg = lin_cpu(h_cur, M, p + ".per_layer_input_gate.weight", PLE_D, D);
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < PLE_D; ++d) {
                const size_t idx = size_t(m) * PLE_D + d;
                const size_t pidx = (size_t(m) * ModelConfig::kNumLayers + size_t(l)) * PLE_D + d;
                pg[idx] = gelu_pytorch_tanh(pg[idx]) * ple_all[pidx];
            }
        }
        auto pp = lin_cpu(pg, M, p + ".per_layer_projection.weight", D, PLE_D);
        pp = rms_cpu(pp, M, D, shards_.at(p + ".post_per_layer_input_norm.weight").as_bf16());
        for (size_t i = 0; i < h_cur.size(); ++i) h_cur[i] = (h_cur[i] + pp[i]) * layers_[size_t(l)].layer_scalar;
        return h_cur;
    };

    for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        // Single-layer exact parity (identical BF16 input h_in & shared KV -> CPU FP32 vs GPU BF16)
        auto single_ref = run_cpu_layer(
            l, gpu_h_in[size_t(l)],
            is_full ? &gpu_k23 : &gpu_k22,
            is_full ? &gpu_v23 : &gpu_v22,
            nullptr, nullptr);
        const double cos_single = compute_cosine_f64(single_ref.data(), gpu_h[size_t(l)].data(), M * D);
        double max_d = 0.0;
        for (int i = 0; i < M * D; ++i) max_d = std::max(max_d, double(std::fabs(single_ref[size_t(i)] - gpu_h[size_t(l)][size_t(i)])));
        out.layers.push_back({l, is_full, is_shared, cos_single, max_d});
        if (cos_single < out.min_single_layer_cosine) out.min_single_layer_cosine = cos_single;

        // Also track chained 42-layer FP32 reference
        std::vector<float>* sk = (l == ModelConfig::kSharedSlidingSrc) ? &shared_k_s :
                                 (l == ModelConfig::kSharedFullSrc)    ? &shared_k_f : nullptr;
        std::vector<float>* sv = (l == ModelConfig::kSharedSlidingSrc) ? &shared_v_s :
                                 (l == ModelConfig::kSharedFullSrc)    ? &shared_v_f : nullptr;
        h = run_cpu_layer(l, std::move(h),
                          is_full ? &shared_k_f : &shared_k_s,
                          is_full ? &shared_v_f : &shared_v_s,
                          sk, sv);
        const double cos_ch = compute_cosine_f64(h.data(), gpu_h[size_t(l)].data(), M * D);
        if (cos_ch < out.min_chained_layer_cosine) out.min_chained_layer_cosine = cos_ch;
    }

    // Final norm + tied lm_head + softcap 30.0 on last token
    std::vector<float> h_last(h.begin() + (M - 1) * D, h.end());
    h_last = rms_cpu(h_last, 1, D, shards_.at("model.norm.weight").as_bf16());
    std::vector<float> cpu_logits(ModelConfig::kVocabSize);
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < ModelConfig::kVocabSize; ++v) {
        double a = 0.0;
        const uint16_t* wr = h_embed_tokens_ + size_t(v) * D;
        for (int d = 0; d < D; ++d) a += double(h_last[size_t(d)]) * double(bf16_to_f32(wr[d]));
        cpu_logits[size_t(v)] = apply_logit_softcap(float(a), ModelConfig::kFinalLogitSoftcap);
    }

    out.final_logits_cosine = compute_cosine_f64(cpu_logits.data(), gpu_logits.data(), ModelConfig::kVocabSize);
    out.final_logits_max_abs = 0.0;
    float gb = -1e38f, cb = -1e38f;
    for (int v = 0; v < ModelConfig::kVocabSize; ++v) {
        out.final_logits_max_abs = std::max(out.final_logits_max_abs, double(std::fabs(cpu_logits[size_t(v)] - gpu_logits[size_t(v)])));
        if (gpu_logits[size_t(v)] > gb) { gb = gpu_logits[size_t(v)]; out.gpu_top1 = v; }
        if (cpu_logits[size_t(v)] > cb) { cb = cpu_logits[size_t(v)]; out.cpu_top1 = v; }
    }
    return out;
}

} // namespace mi50
} // namespace cellgemma
