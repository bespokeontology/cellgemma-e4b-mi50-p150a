// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 AMD Instinct MI50 (gfx906) Runtime for google/cellgemma-e4b
// Supports --mode mi50-bf16 (100% uncompressed BF16 master) and --mode mi50-hlut4 (4.125 bpw WHT128-HLUT4),
// plus 24-layer KV export for --mode hybrid (MI50 prefill -> 2x Blackhole P150A L1 SRAM decode)
// and independent FP32 CPU reference verification (Gate-0 Suite 03).
#pragma once

#include "../src/cg_config.hpp"
#include "../src/cg_hlut4.hpp"
#include "../src/cg_safetensors.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

namespace cellgemma {
namespace mi50 {

enum class RuntimeMode {
    Bf16,
    Hlut4
};

struct Mi50RuntimeConfig {
    std::string upstream_dir = "./upstream";
    std::string hlut4_path   = "./weights/cellgemma_e4b_wht128_hlut4.hlut4";
    RuntimeMode mode         = RuntimeMode::Bf16;
    int device_id            = 0;     // ROCm device index (GPU[0]=c7:00.0 32GB, GPU[3]=05:00.0 16GB)
    int max_context          = 16384; // Global KV allocation ceiling
    int max_prefill_chunk    = 6144;  // Single-pass prefill for 4K-6K biological prompts
    bool allow_co_resident   = false; // Auto-enable zero-copy PCIe host-pinned weights if free VRAM < 7.5 GiB
};

// Portable 24-layer KV snapshot for --mode hybrid PCIe DMA handoff to 2x Blackhole P150A
struct HybridKvSnapshot {
    int seq_len = 0;
    // 20 stored sliding layers: [512, 2, 256] BF16 ring per layer (slot = pos & 511)
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredSliding> k_sliding_ring;
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredSliding> v_sliding_ring;
    // 4 stored full layers: [seq_len, 2, 512] BF16 per layer
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredFull> k_full;
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredFull> v_full;
    // Last token logits [vocab] from prefill step 0
    std::vector<float> first_logits;
    double prefill_ms = 0.0;
    double dma_export_ms = 0.0;
    size_t total_kv_bytes() const noexcept {
        size_t tot = 0;
        for (const auto& v : k_sliding_ring) tot += v.size() * 2u;
        for (const auto& v : v_sliding_ring) tot += v.size() * 2u;
        for (const auto& v : k_full) tot += v.size() * 2u;
        for (const auto& v : v_full) tot += v.size() * 2u;
        return tot;
    }
};

// Per-layer full rotated activation Hessians H_rot = X_rot^T X_rot / M for exact FP64 RAREBAL-LDLQ
struct LayerFullRotHessian {
    std::vector<double> H_attn_in; // [2560 * 2560]
    std::vector<double> H_o_in;    // [q_dim * q_dim] (2048^2 or 4096^2)
    std::vector<double> H_mlp_in;  // [2560 * 2560]
    std::vector<double> H_down_in; // [10240 * 10240]
    int64_t count = 0;
};

struct Hlut4DevMat {
    uint8_t*  nibbles    = nullptr; // [rows * (cols / 2)]
    uint16_t* scales_f16 = nullptr; // [rows * (cols / group_size)]
    float*    codebook16 = nullptr; // [16]
    int       group_size = 128;
    bool valid() const noexcept { return nibbles != nullptr; }
};

struct LayerParityReport {
    int layer_idx = 0;
    bool is_full = false;
    bool is_kv_shared = false;
    double cosine = 0.0;
    double max_abs_diff = 0.0;
};

class Mi50Runtime {
public:
    explicit Mi50Runtime(const Mi50RuntimeConfig& cfg);
    ~Mi50Runtime();
    Mi50Runtime(const Mi50Runtime&) = delete;
    Mi50Runtime& operator=(const Mi50Runtime&) = delete;

    void reset_kv() noexcept { cur_seq_len_ = 0; }
    int  seq_len() const noexcept { return cur_seq_len_; }
    RuntimeMode mode() const noexcept { return cfg_.mode; }
    int device_id() const noexcept { return cfg_.device_id; }
    size_t vram_allocated_bytes() const noexcept { return vram_bytes_; }
    const SafeTensorsShards& shards() const noexcept { return shards_; }

    // Prefill prompt tokens and output softcapped FP32 logits for the LAST token [vocab_size].
    // Returns prefill elapsed ms.
    double prefill(const std::vector<int32_t>& tokens, std::vector<float>& last_logits_out);

    // Prefill prompt tokens and invoke callback(pos, logits_f32[vocab]) for EVERY position 0..M-1!
    // Used by Gate-0 Suite 04 for exact full-vocab FP64 D_KL across >= 1,024 biological positions.
    double prefill_all_positions(const std::vector<int32_t>& tokens,
                                 const std::function<void(int, const float*)>& on_pos_logits);

    // Decode M=1..8 tokens sequentially from cur_seq_len_, writing FP32 softcapped logits [M * vocab_size].
    double decode_step(int32_t token_id, std::vector<float>& logits_out);

    // Full autoregressive generation up to sp.max_new_tokens, stopping on eos_token_id or <turn|>.
    struct GenerateResult {
        std::vector<int32_t> generated_ids;
        double prefill_ms = 0.0;
        double decode_ms  = 0.0;
        double prefill_tok_s = 0.0;
        double decode_tok_s  = 0.0;
        int prompt_tokens = 0;
    };
    GenerateResult generate(const std::vector<int32_t>& prompt_ids, const SamplingParams& sp);

    // Prefill prompt_ids ONCE, snapshot the 20 sliding KV rings (20 MiB D2D = 25 us!), and decode
    // every SamplingParams in schedule reusing the exact same prefill KV cache!
    std::vector<GenerateResult> generate_multi_seed(const std::vector<int32_t>& prompt_ids,
                                                    const std::vector<SamplingParams>& schedule);

    // Export 24-layer KV cache to host for --mode hybrid handoff to 2x Blackhole P150A
    HybridKvSnapshot export_kv_for_hybrid(const std::vector<int32_t>& prompt_ids);

    // Collect full rotated activation Hessians H_rot = X_rot^T X_rot across calibration prompts (for RAREBAL-LDLQ).
    // Each sequence runs ONCE through all 42 layers; optional target_starts[p] applies extra weight (target_boost)
    // to the biological Target: + generated DEG manifold with zero redundant forward passes!
    std::array<LayerFullRotHessian, ModelConfig::kNumLayers>
    collect_full_rot_hessians(const std::vector<std::vector<int32_t>>& prompts,
                              const std::vector<int>& target_starts = {},
                              double target_boost = 4.0);

    // Gate-0 Suite 03: Verify MI50 BF16 layer-by-layer + final logits against independent FP32 CPU reference
    struct ParitySummary {
        std::vector<LayerParityReport> layers;
        double final_logits_cosine = 0.0;
        double final_logits_max_abs = 0.0;
        int32_t gpu_top1 = -1;
        int32_t cpu_top1 = -1;
        double min_single_layer_cosine = 1.0;
        double min_chained_layer_cosine = 1.0;
    };
    ParitySummary verify_against_cpu_fp32_ref(const std::vector<int32_t>& tokens);

private:
    struct LayerWeightsDev {
        // Norms & scalar (always BF16)
        uint16_t* input_norm = nullptr;
        uint16_t* post_attn_norm = nullptr;
        uint16_t* pre_ffn_norm = nullptr;
        uint16_t* post_ffn_norm = nullptr;
        uint16_t* post_ple_norm = nullptr;
        uint16_t* q_norm = nullptr;
        uint16_t* k_norm = nullptr; // nullptr for l >= 24
        float layer_scalar = 1.0f;

        // PLE projections (always BF16: [256, 2560] and [2560, 256])
        uint16_t* ple_gate = nullptr;
        uint16_t* ple_proj = nullptr;

        // BF16 linear weights (non-null in Bf16 mode)
        uint16_t* q_bf16 = nullptr;
        uint16_t* k_bf16 = nullptr;
        uint16_t* v_bf16 = nullptr;
        uint16_t* o_bf16 = nullptr;
        uint16_t* gate_bf16 = nullptr;
        uint16_t* up_bf16 = nullptr;
        uint16_t* down_bf16 = nullptr;

        // WHT128-HLUT4 v2 linear weights (populated if present in .hlut4 archive)
        Hlut4DevMat q_h4;
        Hlut4DevMat k_h4;
        Hlut4DevMat v_h4;
        Hlut4DevMat o_h4;
        Hlut4DevMat gate_h4;
        Hlut4DevMat up_h4;
        Hlut4DevMat down_h4;
    };

    Mi50RuntimeConfig cfg_;
    SafeTensorsShards shards_;
    Hlut4ArchiveFileV2 hlut4_;

    hipStream_t stream_ = nullptr;
    rocblas_handle blas_ = nullptr;
    size_t vram_bytes_ = 0;
    size_t host_mapped_bytes_ = 0;
    bool co_resident_ = false;
    std::unordered_set<void*> host_mapped_ptrs_;
    int cur_seq_len_ = 0;

    // Global device weights (always lossless BF16)
    uint16_t* d_embed_tokens_ = nullptr;       // [282240, 2560] (also tied lm_head!)
    uint16_t* d_ple_model_proj_ = nullptr;     // [10752, 2560]
    uint16_t* d_ple_proj_norm_ = nullptr;      // [256]
    uint16_t* d_final_norm_ = nullptr;         // [2560]
    std::array<LayerWeightsDev, ModelConfig::kNumLayers> layers_{};

    // Host mmap pointers for O(1) embedding & PLE row gather
    const uint16_t* h_embed_tokens_ = nullptr;
    const uint16_t* h_embed_ple_    = nullptr;

    // Precomputed RoPE tables in device memory (0 hardware trig!)
    float* d_rope_cos_s_ = nullptr; // [max_ctx, 128]
    float* d_rope_sin_s_ = nullptr;
    float* d_rope_cos_f_ = nullptr; // [max_ctx, 64]
    float* d_rope_sin_f_ = nullptr;

    // 24 stored KV caches: 20 sliding 512-rings + 4 global max_context
    std::array<uint16_t*, ModelConfig::kNumStoredSliding> d_k_ring_{};
    std::array<uint16_t*, ModelConfig::kNumStoredSliding> d_v_ring_{};
    std::array<uint16_t*, ModelConfig::kNumStoredFull>    d_k_full_{};
    std::array<uint16_t*, ModelConfig::kNumStoredFull>    d_v_full_{};

    // Temporary linear sliding KV buffers for long prefill (>512) & all-position L22 reuse
    uint16_t* d_k_lin_tmp_ = nullptr; // [max_context, 2, 256]
    uint16_t* d_v_lin_tmp_ = nullptr;
    uint16_t* d_k_lin_l22_ = nullptr; // [max_context, 2, 256]
    uint16_t* d_v_lin_l22_ = nullptr;

    // Reusable activation scratch buffers (FP32 residual stream d_h_ + BF16 matmul tiles)
    float*    d_h_         = nullptr; // [max_chunk, 2560] FP32 residual stream!
    uint16_t* d_norm_      = nullptr; // [max_chunk, 2560]
    uint16_t* d_ple_tok_   = nullptr; // [max_chunk, 10752]
    uint16_t* d_ple_proj_  = nullptr; // [max_chunk, 10752]
    uint16_t* d_ple_lmd_   = nullptr; // [42, max_chunk, 256]
    uint16_t* d_q_         = nullptr; // [max_chunk, 4096]
    uint16_t* d_k_         = nullptr; // [max_chunk, 1024]
    uint16_t* d_v_         = nullptr; // [max_chunk, 1024]
    uint16_t* d_attn_out_  = nullptr; // [max_chunk, 4096]
    uint16_t* d_proj_out_  = nullptr; // [max_chunk, 2560]
    uint16_t* d_mlp_gate_  = nullptr; // [max_chunk, 10240]
    uint16_t* d_mlp_up_    = nullptr; // [max_chunk, 10240]
    uint16_t* d_ple_g_     = nullptr; // [max_chunk, 256]
    float*    d_splitk_o_  = nullptr; // [8, 8, 32, 512]
    float*    d_splitk_ml_ = nullptr; // [8, 8, 32, 2]
    float*    d_logits_    = nullptr; // [32, 282240]
    uint16_t* d_logits_bf_ = nullptr; // [32, 282240]

    // HLUT4 reusable staging buffers (allocated only in Hlut4 mode)
    uint16_t* d_x_rot_f16_   = nullptr; // [8, 10240]
    float*    d_x_blk_scale_ = nullptr; // [8, 80]
    uint16_t* d_x_rot_bf16_  = nullptr; // [max_chunk, 10240]
    uint16_t* d_w_unpack_    = nullptr; // [10240, 2560] (50 MiB reused across all prefill projections!)
    uint16_t* d_x_stage_     = nullptr; // [512, 10240] (10 MiB HBM2 staging tile for co-resident rocBLAS)

    // Pinned host staging buffers for fast O(1) embed/PLE upload
    float*    h_pin_h0_  = nullptr;
    uint16_t* h_pin_ple_ = nullptr;

    void* alloc_dev(size_t bytes);
    void* alloc_weight(size_t bytes);
    uint16_t*   upload_bf16(const std::string& tensor_name);
    Hlut4DevMat upload_hlut4(const std::string& tensor_name);

    void linear_bf16(const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_y,
                     int M, int N, int K, float alpha = 1.0f, float beta = 0.0f);
    void linear_proj(const uint16_t* d_x, const uint16_t* d_w_bf16, const Hlut4DevMat& w_h4,
                     uint16_t* d_y, int M, int N, int K, bool x_already_rot = false);

    void prepare_chunk_inputs(const int32_t* tok_ids, int M);
    void forward_layer(int l, int M, int pos_start, int kv_len_after,
                       bool use_linear_sliding_prefill, bool keep_l22_linear,
                       int ple_stride_m, int ple_m_offset,
                       LayerFullRotHessian* hess_out = nullptr,
                       int hess_target_start = -1,
                       double hess_target_boost = 0.0,
                       float* d_hess_x = nullptr,
                       float* d_hess_tmp = nullptr,
                       float* h_hess_scratch = nullptr);
    void compute_logits_rows(const float* d_h_rows, int M, float* h_logits_out);
};

} // namespace mi50
} // namespace cellgemma
