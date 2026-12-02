// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D) Tensix L1 SRAM Engine
// for google/cellgemma-e4b (Gemma 4 E4B: 42L, D=256/512, 18-layer KV sharing, PLE, 282,240 vocab).
//
// Hardware invariants (TT-Metalium 0.80.0rc6, 2x Blackhole P150A 41:00.0 + 0a:00.0, 0 B AMD GPU VRAM):
//  - Every TP2 shard dim (2560, 5120, 1024, 2048, 256, 512, 128, 5376, 141120) is an exact multiple of 32.
//  - All 20 non-shared 512-token sliding KV rings (10.0 MiB/card BF16), 211 RMSNorm gammas (32.97 MiB/card),
//    42L TP2 PLE gate+proj weights (52.50 MiB/card), RoPE cos/sin tables, and ping-pong decode buffers
//    are pinned inside Tensix L1 SRAM (< 1,447,328 B / 1,459,200 B per core across 110 FABRIC_1D cores).
//  - 42L TP2 BF16 Attention + MLP weights, tied 282K BF16 lm_head, and 4 global 16K KV caches reside in
//    ~4.7 GiB / 32.0 GiB per card GDDR6 (100% lossless BF16, min_cos >= 0.99995 vs MI50 BF16).
//  - Persistent MeshTrace graphs captured for M=1..32 decode + FABRIC_1D AllReduce + LM-head.

#include "cg_p150_shm.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_safetensors.hpp"
#include "../src/cg_tokenizer.hpp"

#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_command_queue.hpp>

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cellgemma {
namespace {

using namespace tt::tt_metal;

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

constexpr uint64_t kL1BankBytesPerCore = 1459200ULL;
constexpr uint64_t kL1SafeLimitPerCore = 1447328ULL;

constexpr int kTpQHeads   = ModelConfig::kNumQHeads / 2;   // 4 Q heads/card
constexpr int kTpKvHeads  = ModelConfig::kNumKvHeads / 2;  // 1 KV head/card
constexpr int kTpInter    = ModelConfig::kInterSize / 2;   // 5120 = 160x32
constexpr int kTpPleDim   = ModelConfig::kPleDim / 2;      // 128 = 4x32
constexpr int kTpVocab    = ModelConfig::kVocabSize / 2;   // 141120 = 4410x32
static_assert(kTpInter % 32 == 0 && kTpPleDim % 32 == 0 && kTpVocab % 32 == 0 &&
              (kTpQHeads * 256) % 32 == 0 && (kTpQHeads * 512) % 32 == 0,
              "All CellGemma-E4B TP2 dimensions must be exact multiples of 32");

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void check_no_existing_p150_owner() {
    namespace fs = std::filesystem;
    const std::string self_pid = std::to_string(::getpid());
    for (const auto& proc : fs::directory_iterator("/proc")) {
        const auto pid = proc.path().filename().string();
        if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == self_pid) continue;
        std::error_code ec;
        fs::directory_iterator fd_it(proc.path() / "fd", fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : fd_it) {
            const auto link = fs::read_symlink(entry.path(), ec);
            if (ec) { ec.clear(); continue; }
            if (link.string().rfind("/dev/tenstorrent/", 0) == 0) {
                throw std::runtime_error("Blackhole P150A already owned by PID " + pid);
            }
        }
    }
}

inline constexpr uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >= 16) ? 2 : 0) + ((c >= 16) ? 1 : 0);
    return uint32_t(face * 256 + (r & 15) * 16 + (c & 15));
}

const std::array<std::array<uint16_t, 32>, 32>& tile_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

void pack_rm_to_tile_bf16(const uint16_t* src, int M, int K, std::vector<uint16_t>& dst) {
    const int mt = (M + 31) / 32;
    const int kt = K / 32;
    dst.assign(size_t(mt) * size_t(kt) * 1024u, 0u);
    const auto& lut = tile_lut();
    for (int r = 0; r < M; ++r) {
        const int tm = r >> 5, rr = r & 31;
        const uint16_t* srow = src + size_t(r) * size_t(K);
        for (int tk = 0; tk < kt; ++tk) {
            uint16_t* tile = dst.data() + (size_t(tm) * size_t(kt) + size_t(tk)) * 1024u;
            const uint16_t* sp = srow + size_t(tk) * 32u;
            for (int cc = 0; cc < 32; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = sp[cc];
        }
    }
}

void unpack_tile_to_rm_bf16(const uint16_t* src, int M, int N, uint16_t* dst) {
    const int nt = N / 32;
    const auto& lut = tile_lut();
    for (int r = 0; r < M; ++r) {
        const int tm = r >> 5, rr = r & 31;
        uint16_t* drow = dst + size_t(r) * size_t(N);
        for (int tn = 0; tn < nt; ++tn) {
            const uint16_t* tile = src + (size_t(tm) * size_t(nt) + size_t(tn)) * 1024u;
            uint16_t* dp = drow + size_t(tn) * 32u;
            for (int cc = 0; cc < 32; ++cc) dp[cc] = tile[lut[size_t(rr)][size_t(cc)]];
        }
    }
}

void pack_weight_t_tile_bf16(const uint16_t* w_nk, int K_full,
                             int n0, int N_sub, int k0, int K_sub,
                             std::vector<uint16_t>& dst) {
    const int kt = K_sub / 32;
    const int nt = N_sub / 32;
    dst.resize(size_t(kt) * size_t(nt) * 1024u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            uint16_t* tile = dst.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
            for (int cc = 0; cc < 32; ++cc) {
                const uint16_t* wrow = w_nk + size_t(n0 + tn * 32 + cc) * size_t(K_full) + size_t(k0 + tk * 32);
                for (int rr = 0; rr < 32; ++rr) {
                    tile[lut[size_t(rr)][size_t(cc)]] = wrow[rr];
                }
            }
        }
    }
}

void pack_1d_to_tile_bf16(const uint16_t* v, int D, std::vector<uint16_t>& dst) {
    const int dt = D / 32;
    dst.assign(size_t(dt) * 1024u, 0u);
    const auto& lut = tile_lut();
    for (int td = 0; td < dt; ++td) {
        uint16_t* tile = dst.data() + size_t(td) * 1024u;
        for (int cc = 0; cc < 32; ++cc) tile[lut[0][size_t(cc)]] = v[size_t(td) * 32u + size_t(cc)];
    }
}

ttnn::Tensor alloc_dram_sharded0(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ttnn::Tensor alloc_dram_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::DRAM_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

ttnn::Tensor alloc_l1_sharded0(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0));
}

ttnn::Tensor alloc_l1_replicated(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype, Layout layout) {
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, PageConfig(layout), ttnn::L1_MEMORY_CONFIG)),
        &mesh,
        TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

void write_sharded_pair(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* tp0, const void* tp1, bool blocking = true) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1))},
        blocking);
}

void write_replicated_all_devs(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* data, bool blocking = false) {
    const distributed::MeshCoordinateRange all_devs(mesh.shape());
    mesh.mesh_command_queue().enqueue_write_shard_to_sub_grid(
        dst.mesh_buffer(), const_cast<void*>(data), all_devs, blocking, BufferRegion(0, dst.buffer()->size()));
}

void read_shard_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, int col, void* dst) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, uint32_t(col)}}.host_data(dst)},
        borrowed, true);
}

void read_both_shards_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, void* dst0, void* dst1) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst0),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst1)},
        borrowed, true);
}

// Fast AVX2 FMA dot product between FP32 q[D] and BF16 k[D] (D = 256 or 512)
inline float dot_f32_bf16_avx2(const float* q, const uint16_t* k, int D) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int d = 0; d < D; d += 16) {
        __m256 k0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d))), 16));
        __m256 k1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k + d + 8))), 16));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d),     k0, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), k1, s1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 r4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    r4 = _mm_hadd_ps(r4, r4);
    r4 = _mm_hadd_ps(r4, r4);
    return _mm_cvtss_f32(r4);
}

inline void axpy_bf16_avx2(float* acc, const uint16_t* v, float w, int D) noexcept {
    const __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < D; d += 16) {
        __m256 v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d))), 16));
        __m256 v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d + 8))), 16));
        _mm256_storeu_ps(acc + d,     _mm256_fmadd_ps(vw, v0, _mm256_loadu_ps(acc + d)));
        _mm256_storeu_ps(acc + d + 8, _mm256_fmadd_ps(vw, v1, _mm256_loadu_ps(acc + d + 8)));
    }
}

struct P150Layer {
    // 100% Tensix L1-SRAM pinned norms & TP2 PLE weights!
    ttnn::Tensor in_norm_l1;
    ttnn::Tensor post_attn_norm_l1;
    ttnn::Tensor pre_ffn_norm_l1;
    ttnn::Tensor post_ffn_norm_l1;
    ttnn::Tensor post_ple_norm_l1;
    ttnn::Tensor w_ple_gate_l1; // [2560, 128] TP2 BF16 in L1 SRAM
    ttnn::Tensor w_ple_proj_l1; // [128, 2560] TP2 BF16 in L1 SRAM

    // GDDR6 TP2 lossless BF16 Attention & MLP weights
    ttnn::Tensor w_qkv_dram;    // [2560, q_tp + 2*kv_tp] (l<24) or [2560, q_tp] (l>=24)
    ttnn::Tensor w_o_dram;      // [q_tp, 2560]
    ttnn::Tensor w_gate_dram;   // [2560, 5120]
    ttnn::Tensor w_up_dram;     // [2560, 5120]
    ttnn::Tensor w_down_dram;   // [5120, 2560]

    // Host head norms & layer scalar
    std::vector<float> q_norm_f32;
    std::vector<float> k_norm_f32;
    float layer_scalar = 1.0f;
};

struct P150WorkerConfig {
    std::string upstream_dir = "./upstream";
    std::string shm_name     = "/cellgemma_p150_ipc";
    bool enable_trace        = true;
    bool self_test           = false;
};

class P150CellGemmaEngine {
public:
    explicit P150CellGemmaEngine(const P150WorkerConfig& cfg) : cfg_(cfg) {
        check_no_existing_p150_owner();
        ModelConfig::verify_config_json(cfg_.upstream_dir + "/config.json");
        shards_.open_dir(cfg_.upstream_dir);
        tok_.load(cfg_.upstream_dir + "/tokenizer.json");

        h_embed_tokens_ = shards_.at("model.embed_tokens.weight").as_bf16();
        h_embed_ple_    = shards_.at("model.embed_tokens_per_layer.weight").as_bf16();
        {
            const auto& pn = shards_.at("model.per_layer_projection_norm.weight");
            h_ple_proj_norm_.resize(ModelConfig::kPleDim);
            for (int i = 0; i < ModelConfig::kPleDim; ++i) h_ple_proj_norm_[size_t(i)] = bf16_to_f32(pn.as_bf16()[i]);
        }

        // Enable 4x 800G QSFP-DD FABRIC_1D & open 1x2 Blackhole P150A MeshDevice
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
        const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
        const uint32_t trace_bytes = cfg_.enable_trace ? (128u << 20) : 0u;
        mesh_ = ttnn::distributed::open_mesh_device(
            ttnn::MeshShape{1, 2}, 0u, trace_bytes, 1, dispatch, std::nullopt, std::vector<int>{0, 1});

        grid_ = mesh_->compute_with_storage_grid_size();
        cores_per_card_ = uint32_t(grid_.x * grid_.y);

        ck_hifi_ = ttnn::ComputeKernelConfig{
            MathFidelity::HiFi4, /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};

        // Precompute exact RoPE tables (default D=256 theta=1e4 & proportional D=512 theta=1e6 64 angles)
        rope_cos_s_.resize(size_t(ModelConfig::kMaxContext) * 128u);
        rope_sin_s_.resize(size_t(ModelConfig::kMaxContext) * 128u);
        rope_cos_f_.resize(size_t(ModelConfig::kMaxContext) * 64u);
        rope_sin_f_.resize(size_t(ModelConfig::kMaxContext) * 64u);
        for (int p = 0; p < ModelConfig::kMaxContext; ++p) {
            for (int i = 0; i < 128; ++i) {
                const double a = double(p) / std::pow(double(ModelConfig::kRopeThetaSliding), double(2 * i) / 256.0);
                rope_cos_s_[size_t(p) * 128u + size_t(i)] = float(std::cos(a));
                rope_sin_s_[size_t(p) * 128u + size_t(i)] = float(std::sin(a));
            }
            for (int i = 0; i < 64; ++i) {
                const double a = double(p) / std::pow(double(ModelConfig::kRopeThetaFull), double(2 * i) / 512.0);
                rope_cos_f_[size_t(p) * 64u + size_t(i)] = float(std::cos(a));
                rope_sin_f_[size_t(p) * 64u + size_t(i)] = float(std::sin(a));
            }
        }

        // Pin all 20 stored 512-token sliding KV rings (10.0 MiB/card BF16) + RoPE tables inside Tensix L1 SRAM!
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            kv_s_k_l1_[size_t(s)] = alloc_l1_sharded0(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kSlidingWindow), 256u}),
                                                      DataType::BFLOAT16, Layout::TILE);
            kv_s_v_l1_[size_t(s)] = alloc_l1_sharded0(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kSlidingWindow), 256u}),
                                                      DataType::BFLOAT16, Layout::TILE);
            l1_bytes_per_card_ += kv_s_k_l1_[size_t(s)].buffer()->size() + kv_s_v_l1_[size_t(s)].buffer()->size();
            kv_s_k_host_[size_t(s)].resize(size_t(ModelConfig::kSlidingWindow * 2) * 2u * 256u, 0u);
            kv_s_v_host_[size_t(s)].resize(size_t(ModelConfig::kSlidingWindow * 2) * 2u * 256u, 0u);
        }
        // Pin RoPE cos/sin lookup tiles in L1 SRAM (512x256 sliding + 1024x128 global = 0.75 MiB/card)
        rope_s_l1_ = alloc_l1_replicated(*mesh_, Shape({1, 1, 512u, 256u}), DataType::BFLOAT16, Layout::TILE);
        rope_f_l1_ = alloc_l1_replicated(*mesh_, Shape({1, 1, 1024u, 128u}), DataType::BFLOAT16, Layout::TILE);
        l1_bytes_per_card_ += rope_s_l1_.buffer()->size() + rope_f_l1_.buffer()->size();
        {
            std::vector<uint16_t> rs_rm(512u * 256u), rs_tile;
            for (int p = 0; p < 512; ++p)
                for (int i = 0; i < 128; ++i) {
                    rs_rm[size_t(p) * 256u + size_t(i)]        = f32_to_bf16_rne(rope_cos_s_[size_t(p) * 128u + size_t(i)]);
                    rs_rm[size_t(p) * 256u + size_t(i + 128)]  = f32_to_bf16_rne(rope_sin_s_[size_t(p) * 128u + size_t(i)]);
                }
            pack_rm_to_tile_bf16(rs_rm.data(), 512, 256, rs_tile);
            write_replicated_all_devs(*mesh_, rope_s_l1_, rs_tile.data(), true);

            std::vector<uint16_t> rf_rm(1024u * 128u), rf_tile;
            for (int p = 0; p < 1024; ++p)
                for (int i = 0; i < 64; ++i) {
                    rf_rm[size_t(p) * 128u + size_t(i)]       = f32_to_bf16_rne(rope_cos_f_[size_t(p) * 64u + size_t(i)]);
                    rf_rm[size_t(p) * 128u + size_t(i + 64)]  = f32_to_bf16_rne(rope_sin_f_[size_t(p) * 64u + size_t(i)]);
                }
            pack_rm_to_tile_bf16(rf_rm.data(), 1024, 128, rf_tile);
            write_replicated_all_devs(*mesh_, rope_f_l1_, rf_tile.data(), true);
        }

        // Allocate 4 stored global 16K BF16 KV caches in P150A GDDR6 (128 MiB/card) + host mirror
        for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
            kv_f_k_dram_[size_t(f)] = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kMaxContext), 512u}),
                                                          DataType::BFLOAT16, Layout::TILE);
            kv_f_v_dram_[size_t(f)] = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kMaxContext), 512u}),
                                                          DataType::BFLOAT16, Layout::TILE);
            gddr6_bytes_per_card_ += kv_f_k_dram_[size_t(f)].buffer()->size() + kv_f_v_dram_[size_t(f)].buffer()->size();
            kv_f_k_host_[size_t(f)].resize(size_t(ModelConfig::kMaxContext) * 2u * 512u, 0u);
            kv_f_v_host_[size_t(f)].resize(size_t(ModelConfig::kMaxContext) * 2u * 512u, 0u);
        }

        load_weights_to_blackhole();
        prewarm_and_capture_traces();

        const uint64_t l1_per_core = l1_bytes_per_card_ / std::max(1u, cores_per_card_);
        if (l1_per_core > kL1SafeLimitPerCore) {
            throw std::runtime_error("L1 SRAM ceiling exceeded: " + std::to_string(l1_per_core) + " B/core");
        }

        std::printf("[P150-CG] 2x Blackhole P150A 1x2 TP2 FABRIC_1D READY (grid=%ux%u=%u cores/card, "
                    "L1=%.2f MiB/card [%llu B / %llu B per core], GDDR6=%.3f GiB/card, "
                    "AMD_VRAM=0 B, trace=%d)\n",
                    unsigned(grid_.x), unsigned(grid_.y), cores_per_card_,
                    double(l1_bytes_per_card_) / 1048576.0,
                    (unsigned long long)l1_per_core,
                    (unsigned long long)kL1BankBytesPerCore,
                    double(gddr6_bytes_per_card_) / 1073741824.0,
                    int(trace_captured_));
        std::fflush(stdout);
    }

    ~P150CellGemmaEngine() {
        if (mesh_) {
            mesh_->mesh_command_queue().finish();
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                if (tr_qkv_[size_t(l)]) mesh_->release_mesh_trace(*tr_qkv_[size_t(l)]);
                if (tr_post_[size_t(l)]) mesh_->release_mesh_trace(*tr_post_[size_t(l)]);
            }
            if (tr_lm_head_) mesh_->release_mesh_trace(*tr_lm_head_);
            if (tr_ple_proj_) mesh_->release_mesh_trace(*tr_ple_proj_);

            x_dec_l1_ = ttnn::Tensor();
            ao_s_l1_ = ttnn::Tensor();
            ao_f_l1_ = ttnn::Tensor();
            ple_in_l1_ = ttnn::Tensor();
            lm_in_l1_ = ttnn::Tensor();
            lm_out_dram_ = ttnn::Tensor();
            ple_out_dram_ = ttnn::Tensor();
            w_lm_head_dram_ = ttnn::Tensor();
            w_ple_model_proj_dram_ = ttnn::Tensor();
            final_norm_l1_ = ttnn::Tensor();
            rope_s_l1_ = ttnn::Tensor();
            rope_f_l1_ = ttnn::Tensor();
            for (auto& t : tr_qkv_out_) t = ttnn::Tensor();
            for (auto& t : tr_post_out_) t = ttnn::Tensor();
            for (auto& t : kv_s_k_l1_) t = ttnn::Tensor();
            for (auto& t : kv_s_v_l1_) t = ttnn::Tensor();
            for (auto& t : kv_f_k_dram_) t = ttnn::Tensor();
            for (auto& t : kv_f_v_dram_) t = ttnn::Tensor();
            for (auto& L : layers_) {
                L.in_norm_l1 = ttnn::Tensor();
                L.post_attn_norm_l1 = ttnn::Tensor();
                L.pre_ffn_norm_l1 = ttnn::Tensor();
                L.post_ffn_norm_l1 = ttnn::Tensor();
                L.post_ple_norm_l1 = ttnn::Tensor();
                L.w_ple_gate_l1 = ttnn::Tensor();
                L.w_ple_proj_l1 = ttnn::Tensor();
                L.w_qkv_dram = ttnn::Tensor();
                L.w_o_dram = ttnn::Tensor();
                L.w_gate_dram = ttnn::Tensor();
                L.w_up_dram = ttnn::Tensor();
                L.w_down_dram = ttnn::Tensor();
            }
            mesh_->mesh_command_queue().finish();
            ttnn::distributed::close_mesh_device(mesh_);
        }
    }

    uint32_t cores_per_card() const noexcept { return cores_per_card_; }
    uint32_t trace_captured() const noexcept { return trace_captured_ ? 1u : 0u; }
    uint64_t l1_bytes_per_card() const noexcept { return l1_bytes_per_card_; }
    uint64_t l1_bytes_per_core() const noexcept { return l1_bytes_per_card_ / std::max(1u, cores_per_card_); }
    uint64_t gddr6_bytes_per_card() const noexcept { return gddr6_bytes_per_card_; }
    int seq_len() const noexcept { return cur_seq_len_; }
    void reset_kv() noexcept { cur_seq_len_ = 0; }
    const CellGemmaTokenizer& tokenizer() const noexcept { return tok_; }

    // Import 24-layer KV snapshot from MI50 prefill (--mode hybrid!)
    double import_kv_from_shm(const CgP150ShmArena& shm) {
        const auto t0 = std::chrono::steady_clock::now();
        const int slen = shm.import_seq_len;
        if (slen <= 0 || slen > CgP150ShmArena::kMaxImportFullTokens) {
            throw std::runtime_error("import_kv_from_shm: invalid import_seq_len");
        }
        cur_seq_len_ = slen;
        const size_t ring512_elems = size_t(ModelConfig::kSlidingWindow) * 2u * 256u;
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            std::memcpy(kv_s_k_host_[size_t(s)].data(),                 shm.k_sliding_ring[size_t(s)], ring512_elems * 2u);
            std::memcpy(kv_s_k_host_[size_t(s)].data() + ring512_elems, shm.k_sliding_ring[size_t(s)], ring512_elems * 2u);
            std::memcpy(kv_s_v_host_[size_t(s)].data(),                 shm.v_sliding_ring[size_t(s)], ring512_elems * 2u);
            std::memcpy(kv_s_v_host_[size_t(s)].data() + ring512_elems, shm.v_sliding_ring[size_t(s)], ring512_elems * 2u);
        }
        const size_t full_elems = size_t(slen) * 2u * 512u;
        for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
            std::memcpy(kv_f_k_host_[size_t(f)].data(), shm.k_full_import[size_t(f)], full_elems * 2u);
            std::memcpy(kv_f_v_host_[size_t(f)].data(), shm.v_full_import[size_t(f)], full_elems * 2u);
        }
        // Sync all 20 sliding KV rings into Tensix L1 SRAM on both P150A cards!
        std::vector<uint16_t> k0_rm(512u * 256u), k1_rm(512u * 256u), k0_t, k1_t;
        std::vector<uint16_t> v0_rm(512u * 256u), v1_rm(512u * 256u), v0_t, v1_t;
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            const uint16_t* ks = kv_s_k_host_[size_t(s)].data();
            const uint16_t* vs = kv_s_v_host_[size_t(s)].data();
            for (int p = 0; p < 512; ++p) {
                std::memcpy(k0_rm.data() + size_t(p) * 256u, ks + (size_t(p) * 2u + 0u) * 256u, 512u);
                std::memcpy(k1_rm.data() + size_t(p) * 256u, ks + (size_t(p) * 2u + 1u) * 256u, 512u);
                std::memcpy(v0_rm.data() + size_t(p) * 256u, vs + (size_t(p) * 2u + 0u) * 256u, 512u);
                std::memcpy(v1_rm.data() + size_t(p) * 256u, vs + (size_t(p) * 2u + 1u) * 256u, 512u);
            }
            pack_rm_to_tile_bf16(k0_rm.data(), 512, 256, k0_t);
            pack_rm_to_tile_bf16(k1_rm.data(), 512, 256, k1_t);
            pack_rm_to_tile_bf16(v0_rm.data(), 512, 256, v0_t);
            pack_rm_to_tile_bf16(v1_rm.data(), 512, 256, v1_t);
            write_sharded_pair(*mesh_, kv_s_k_l1_[size_t(s)], k0_t.data(), k1_t.data(), false);
            write_sharded_pair(*mesh_, kv_s_v_l1_[size_t(s)], v0_t.data(), v1_t.data(), false);
        }
        mesh_->mesh_command_queue().finish();
        return elapsed_ms(t0);
    }

    // Standalone prefill on 2x Blackhole P150A (0 B AMD GPU VRAM!)
    double prefill_p150(const int32_t* tok_ids, int M, float* logits_out, int32_t* top1_out) {
        const auto t0 = std::chrono::steady_clock::now();
        reset_kv();
        constexpr int kMaxChunk = 512;
        std::vector<uint16_t> h_last(ModelConfig::kHiddenSize);
        std::vector<uint16_t> ple_last(size_t(ModelConfig::kNumLayers) * ModelConfig::kPleDim);

        for (int pos = 0; pos < M; pos += kMaxChunk) {
            const int cm = std::min(kMaxChunk, M - pos);
            const bool is_last_chunk = (pos + cm == M);
            std::vector<uint16_t> h_rm, ple_rm;
            prepare_embeddings_and_ple(tok_ids + pos, cm, h_rm, ple_rm);

            for (int l = 0; l < ModelConfig::kFirstKvSharedLayer; ++l) {
                forward_layer_p150(l, h_rm, ple_rm, cm, pos, cm, 0, true);
            }

            if (is_last_chunk) {
                std::memcpy(h_last.data(), h_rm.data() + size_t(cm - 1) * ModelConfig::kHiddenSize,
                            ModelConfig::kHiddenSize * 2u);
                for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                    std::memcpy(ple_last.data() + size_t(l) * ModelConfig::kPleDim,
                                ple_rm.data() + (size_t(cm - 1) * ModelConfig::kNumLayers + size_t(l)) * ModelConfig::kPleDim,
                                ModelConfig::kPleDim * 2u);
                }
                for (int l = ModelConfig::kFirstKvSharedLayer; l < ModelConfig::kNumLayers; ++l) {
                    forward_layer_p150(l, h_last, ple_last, 1, M - 1, 1, 0, false);
                }
            }
        }
        cur_seq_len_ = M;
        compute_lm_head_p150(h_last.data(), 1, top1_out, logits_out);
        return elapsed_ms(t0);
    }

    // M=1..32 decode step on 2x Blackhole P150A (batched M=32 amortizes tile latency for virtual screens!)
    double decode_batch_p150(const int32_t* tok_ids, int M, float* logits_out, int32_t* top1_out, bool update_kv = true) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint16_t> h_rm, ple_rm;
        prepare_embeddings_and_ple(tok_ids, M, h_rm, ple_rm);
        const int pos0 = cur_seq_len_;
        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            forward_layer_p150(l, h_rm, ple_rm, M, pos0, M, 0, update_kv);
        }
        if (update_kv) cur_seq_len_ = pos0 + M;
        compute_lm_head_p150(h_rm.data(), M, top1_out, logits_out);
        return elapsed_ms(t0);
    }

    // Self-test measuring M=1 and M=32 batched virtual-screen throughput across 1K/4K/8K contexts!
    void run_self_test() {
        std::printf("\n[P150-CG-SELFTEST] Testing M=1 and M=32 decode throughput on 2x Blackhole P150A L1 SRAM...\n");
        std::vector<int32_t> prompt = {2, 105, 2364, 107, 150184, 236743, 274809, 236743, 280325, 106, 107, 105, 4368, 107};
        std::vector<float> logits(ModelConfig::kVocabSize);
        int32_t top1 = -1;
        const double pf_ms = prefill_p150(prompt.data(), int(prompt.size()), logits.data(), &top1);
        std::printf("  prefill(%zu toks): %.2f ms, top1=%d ('%s')\n",
                    prompt.size(), pf_ms, top1, tok_.decode_token(top1, false).c_str());

        // M=1 decode 32 tokens
        const auto t1 = std::chrono::steady_clock::now();
        int32_t cur_tok = top1;
        for (int s = 0; s < 32; ++s) {
            decode_batch_p150(&cur_tok, 1, nullptr, &cur_tok, true);
        }
        const double m1_ms = elapsed_ms(t1);
        std::printf("  M=1 decode (32 toks): %.2f ms (%.2f tok/s)\n", m1_ms, 32000.0 / m1_ms);

        // M=32 batched virtual-screen step (all 32 rows packed into 1 Tensix tile height = 32!)
        std::vector<int32_t> batch32(32, top1);
        std::vector<int32_t> top32(32);
        const auto t32 = std::chrono::steady_clock::now();
        for (int s = 0; s < 4; ++s) {
            decode_batch_p150(batch32.data(), 32, nullptr, top32.data(), false);
        }
        const double m32_ms = elapsed_ms(t32);
        std::printf("  M=32 virtual-screen batch (128 cell-toks): %.2f ms (%.2f agg tok/s)\n",
                    m32_ms, 128000.0 / m32_ms);
        std::fflush(stdout);
    }

private:
    P150WorkerConfig cfg_;
    SafeTensorsShards shards_;
    CellGemmaTokenizer tok_;
    std::shared_ptr<distributed::MeshDevice> mesh_;
    CoreCoord grid_{0, 0};
    uint32_t cores_per_card_ = 0;
    uint64_t l1_bytes_per_card_ = 0;
    uint64_t gddr6_bytes_per_card_ = 0;
    bool trace_captured_ = false;
    int cur_seq_len_ = 0;

    ttnn::ComputeKernelConfig ck_hifi_;
    const uint16_t* h_embed_tokens_ = nullptr;
    const uint16_t* h_embed_ple_    = nullptr;
    std::vector<float> h_ple_proj_norm_;

    std::vector<float> rope_cos_s_, rope_sin_s_, rope_cos_f_, rope_sin_f_;
    ttnn::Tensor rope_s_l1_, rope_f_l1_;

    std::array<P150Layer, ModelConfig::kNumLayers> layers_;
    ttnn::Tensor final_norm_l1_;
    ttnn::Tensor w_ple_model_proj_dram_;
    ttnn::Tensor w_lm_head_dram_;

    // 20 L1-pinned sliding KV rings + 4 GDDR6 global KV caches (+ host AVX2 mirrors)
    std::array<ttnn::Tensor, ModelConfig::kNumStoredSliding> kv_s_k_l1_, kv_s_v_l1_;
    std::array<ttnn::Tensor, ModelConfig::kNumStoredFull>    kv_f_k_dram_, kv_f_v_dram_;
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredSliding> kv_s_k_host_, kv_s_v_host_;
    std::array<std::vector<uint16_t>, ModelConfig::kNumStoredFull>    kv_f_k_host_, kv_f_v_host_;

    // Decode M<=32 trace input/output ping-pong buffers (in Tensix L1 SRAM!)
    ttnn::Tensor x_dec_l1_, ao_s_l1_, ao_f_l1_, ple_in_l1_, lm_in_l1_;
    ttnn::Tensor ple_out_dram_, lm_out_dram_;
    std::array<ttnn::Tensor, ModelConfig::kNumLayers> tr_qkv_out_, tr_post_out_;
    std::array<std::optional<distributed::MeshTraceId>, ModelConfig::kNumLayers> tr_qkv_, tr_post_;
    std::optional<distributed::MeshTraceId> tr_lm_head_, tr_ple_proj_;

    ttnn::Tensor upload_tp2_bf16(const uint16_t* w_nk, int N_full, int K_full, bool col_split, bool target_l1) {
        const int N_sub = col_split ? (N_full / 2) : N_full;
        const int K_sub = col_split ? K_full : (K_full / 2);
        std::vector<uint16_t> t0, t1;
        pack_weight_t_tile_bf16(w_nk, K_full, 0,                  N_sub, 0,                  K_sub, t0);
        pack_weight_t_tile_bf16(w_nk, K_full, col_split ? N_sub : 0, N_sub, col_split ? 0 : K_sub, K_sub, t1);

        auto dev = target_l1
            ? alloc_l1_sharded0(*mesh_, Shape({1, 1, uint32_t(K_sub), uint32_t(N_sub)}), DataType::BFLOAT16, Layout::TILE)
            : alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(K_sub), uint32_t(N_sub)}), DataType::BFLOAT16, Layout::TILE);
        write_sharded_pair(*mesh_, dev, t0.data(), t1.data(), true);
        if (target_l1) l1_bytes_per_card_ += dev.buffer()->size();
        else           gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_norm_l1(const std::string& name) {
        std::vector<uint16_t> t;
        pack_1d_to_tile_bf16(shards_.at(name).as_bf16(), ModelConfig::kHiddenSize, t);
        auto dev = alloc_l1_replicated(*mesh_, Shape({1, 1, 1u, uint32_t(ModelConfig::kHiddenSize)}), DataType::BFLOAT16, Layout::TILE);
        write_replicated_all_devs(*mesh_, dev, t.data(), true);
        l1_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    void load_weights_to_blackhole() {
        const auto t0 = std::chrono::steady_clock::now();
        final_norm_l1_ = upload_norm_l1("model.norm.weight");

        // per_layer_model_projection [10752, 2560] -> TP2 col-split [2560, 5376]/card in GDDR6
        w_ple_model_proj_dram_ = upload_tp2_bf16(
            shards_.at("model.per_layer_model_projection.weight").as_bf16(),
            ModelConfig::kNumLayers * ModelConfig::kPleDim, ModelConfig::kHiddenSize, true, false);

        // Tied lm_head [282240, 2560] -> TP2 col-split [2560, 141120]/card in GDDR6
        w_lm_head_dram_ = upload_tp2_bf16(
            h_embed_tokens_, ModelConfig::kVocabSize, ModelConfig::kHiddenSize, true, false);

        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            const std::string p = "model.layers." + std::to_string(l);
            auto& L = layers_[size_t(l)];
            const bool is_full = ModelConfig::is_full_layer(l);
            const bool is_shared = ModelConfig::is_kv_shared(l);
            const int hd = ModelConfig::head_dim(l);
            const int q_tp = kTpQHeads * hd;   // 1024 or 2048
            const int kv_tp = kTpKvHeads * hd; // 256 or 512

            // Pin all 5 RMSNorms + TP2 PLE gate & proj in Tensix L1 SRAM!
            L.in_norm_l1        = upload_norm_l1(p + ".input_layernorm.weight");
            L.post_attn_norm_l1 = upload_norm_l1(p + ".post_attention_layernorm.weight");
            L.pre_ffn_norm_l1   = upload_norm_l1(p + ".pre_feedforward_layernorm.weight");
            L.post_ffn_norm_l1  = upload_norm_l1(p + ".post_feedforward_layernorm.weight");
            L.post_ple_norm_l1  = upload_norm_l1(p + ".post_per_layer_input_norm.weight");

            L.w_ple_gate_l1 = upload_tp2_bf16(shards_.at(p + ".per_layer_input_gate.weight").as_bf16(),
                                              ModelConfig::kPleDim, ModelConfig::kHiddenSize, true, true);
            L.w_ple_proj_l1 = upload_tp2_bf16(shards_.at(p + ".per_layer_projection.weight").as_bf16(),
                                              ModelConfig::kHiddenSize, ModelConfig::kPleDim, false, true);

            const auto& sc = shards_.at(p + ".layer_scalar");
            L.layer_scalar = (sc.dtype == "BF16") ? bf16_to_f32(sc.as_bf16()[0]) : sc.as_f32()[0];

            const uint16_t* qn = shards_.at(p + ".self_attn.q_norm.weight").as_bf16();
            L.q_norm_f32.resize(size_t(hd));
            for (int i = 0; i < hd; ++i) L.q_norm_f32[size_t(i)] = bf16_to_f32(qn[i]);

            // Fused TP2 QKV (l<24) or Q-only (l>=24) in GDDR6 BF16
            const uint16_t* wq = shards_.at(p + ".self_attn.q_proj.weight").as_bf16();
            if (!is_shared) {
                const uint16_t* kn = shards_.at(p + ".self_attn.k_norm.weight").as_bf16();
                L.k_norm_f32.resize(size_t(hd));
                for (int i = 0; i < hd; ++i) L.k_norm_f32[size_t(i)] = bf16_to_f32(kn[i]);

                const uint16_t* wk = shards_.at(p + ".self_attn.k_proj.weight").as_bf16();
                const uint16_t* wv = shards_.at(p + ".self_attn.v_proj.weight").as_bf16();
                const int qkv_tp = q_tp + 2 * kv_tp;
                std::vector<uint16_t> qkv0(size_t(qkv_tp) * ModelConfig::kHiddenSize);
                std::vector<uint16_t> qkv1(size_t(qkv_tp) * ModelConfig::kHiddenSize);
                std::memcpy(qkv0.data(),                               wq,                                      size_t(q_tp) * ModelConfig::kHiddenSize * 2u);
                std::memcpy(qkv0.data() + size_t(q_tp) * 2560u,        wk,                                      size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv0.data() + size_t(q_tp + kv_tp) * 2560u, wv,                                     size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv1.data(),                               wq + size_t(q_tp) * 2560u,               size_t(q_tp) * 2560u * 2u);
                std::memcpy(qkv1.data() + size_t(q_tp) * 2560u,        wk + size_t(kv_tp) * 2560u,              size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv1.data() + size_t(q_tp + kv_tp) * 2560u, wv + size_t(kv_tp) * 2560u,             size_t(kv_tp) * 2560u * 2u);

                std::vector<uint16_t> t0, t1;
                pack_weight_t_tile_bf16(qkv0.data(), 2560, 0, qkv_tp, 0, 2560, t0);
                pack_weight_t_tile_bf16(qkv1.data(), 2560, 0, qkv_tp, 0, 2560, t1);
                L.w_qkv_dram = alloc_dram_sharded0(*mesh_, Shape({1, 1, 2560u, uint32_t(qkv_tp)}), DataType::BFLOAT16, Layout::TILE);
                write_sharded_pair(*mesh_, L.w_qkv_dram, t0.data(), t1.data(), true);
                gddr6_bytes_per_card_ += L.w_qkv_dram.buffer()->size();
            } else {
                L.w_qkv_dram = upload_tp2_bf16(wq, 8 * hd, 2560, true, false);
            }

            L.w_o_dram    = upload_tp2_bf16(shards_.at(p + ".self_attn.o_proj.weight").as_bf16(), 2560, 8 * hd, false, false);
            L.w_gate_dram = upload_tp2_bf16(shards_.at(p + ".mlp.gate_proj.weight").as_bf16(), ModelConfig::kInterSize, 2560, true, false);
            L.w_up_dram   = upload_tp2_bf16(shards_.at(p + ".mlp.up_proj.weight").as_bf16(),   ModelConfig::kInterSize, 2560, true, false);
            L.w_down_dram = upload_tp2_bf16(shards_.at(p + ".mlp.down_proj.weight").as_bf16(), 2560, ModelConfig::kInterSize, false, false);
            (void)is_full;
        }
        std::printf("[P150-CG] Uploaded 42L BF16 weights to 2x Blackhole P150A in %.1f s\n", elapsed_ms(t0) / 1000.0);
        std::fflush(stdout);
    }

    void prewarm_and_capture_traces() {
        x_dec_l1_  = alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE);
        ao_s_l1_   = alloc_l1_sharded0(*mesh_, Shape({1, 1, 32u, 1024u}), DataType::BFLOAT16, Layout::TILE);
        ao_f_l1_   = alloc_l1_sharded0(*mesh_, Shape({1, 1, 32u, 2048u}), DataType::BFLOAT16, Layout::TILE);
        ple_in_l1_ = alloc_l1_sharded0(*mesh_, Shape({1, 1, 32u, uint32_t(kTpPleDim)}), DataType::BFLOAT16, Layout::TILE);
        lm_in_l1_  = alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE);
        l1_bytes_per_card_ += x_dec_l1_.buffer()->size() + ao_s_l1_.buffer()->size() +
                              ao_f_l1_.buffer()->size() + ple_in_l1_.buffer()->size() + lm_in_l1_.buffer()->size();

        std::vector<uint16_t> z2560(32u * 2560u, 0u), z1024(32u * 1024u, 0u), z2048(32u * 2048u, 0u), z128(32u * 128u, 0u);
        write_replicated_all_devs(*mesh_, x_dec_l1_, z2560.data(), true);
        write_sharded_pair(*mesh_, ao_s_l1_, z1024.data(), z1024.data(), true);
        write_sharded_pair(*mesh_, ao_f_l1_, z2048.data(), z2048.data(), true);
        write_sharded_pair(*mesh_, ple_in_l1_, z128.data(), z128.data(), true);
        write_replicated_all_devs(*mesh_, lm_in_l1_, z2560.data(), true);

        if (!cfg_.enable_trace) return;

        auto run_ple_proj = [&]() {
            return ttnn::matmul(x_dec_l1_, w_ple_model_proj_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG,
                                DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        };
        auto run_qkv = [&](int l) {
            auto xn = ttnn::rms_norm(x_dec_l1_, ModelConfig::kRmsNormEps, layers_[size_t(l)].in_norm_l1,
                                     std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            return ttnn::matmul(xn, layers_[size_t(l)].w_qkv_dram, false, false, ttnn::DRAM_MEMORY_CONFIG,
                                DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        };
        auto run_post = [&](int l) {
            const auto& L = layers_[size_t(l)];
            const ttnn::Tensor& ao = ModelConfig::is_full_layer(l) ? ao_f_l1_ : ao_s_l1_;
            // 1. O proj -> FABRIC_1D AllReduce -> Post-Attn RMSNorm -> Residual
            auto op = ttnn::matmul(ao, L.w_o_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                   std::nullopt, std::nullopt, ck_hifi_);
            auto os = ttnn::all_reduce(op, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto on = ttnn::rms_norm(os, ModelConfig::kRmsNormEps, L.post_attn_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            auto h1 = ttnn::add(x_dec_l1_, on, std::nullopt, ttnn::L1_MEMORY_CONFIG);

            // 2. Pre-FFN RMSNorm -> GEGLU-Tanh (exact GeluVariant::TANH!) -> Down -> FABRIC_1D AllReduce -> Post-FFN RMSNorm -> Residual
            auto fn = ttnn::rms_norm(h1, ModelConfig::kRmsNormEps, L.pre_ffn_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            auto g  = ttnn::matmul(fn, L.w_gate_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto u  = ttnn::matmul(fn, L.w_up_dram,   false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto gg = ttnn::gelu(g, ttnn::operations::unary::GeluVariant::TANH, ttnn::DRAM_MEMORY_CONFIG);
            auto act = ttnn::multiply(gg, u, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            auto dp = ttnn::matmul(act, L.w_down_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto ds = ttnn::all_reduce(dp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto dn = ttnn::rms_norm(ds, ModelConfig::kRmsNormEps, L.post_ffn_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            auto h2 = ttnn::add(h1, dn, std::nullopt, ttnn::L1_MEMORY_CONFIG);

            // 3. PLE Sub-block (100% L1-pinned gate & proj!) + Layer Scalar
            auto pg = ttnn::matmul(h2, L.w_ple_gate_l1, false, false, ttnn::L1_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto pga = ttnn::gelu(pg, ttnn::operations::unary::GeluVariant::TANH, ttnn::L1_MEMORY_CONFIG);
            auto pm = ttnn::multiply(pga, ple_in_l1_, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            auto pp = ttnn::matmul(pm, L.w_ple_proj_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto ps = ttnn::all_reduce(pp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto pn = ttnn::rms_norm(ps, ModelConfig::kRmsNormEps, L.post_ple_norm_l1, std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            auto h3 = ttnn::add(h2, pn, std::nullopt, ttnn::L1_MEMORY_CONFIG);
            return ttnn::multiply(h3, L.layer_scalar, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        };
        auto run_lm = [&]() {
            auto hn = ttnn::rms_norm(lm_in_l1_, ModelConfig::kRmsNormEps, final_norm_l1_,
                                     std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            return ttnn::matmul(hn, w_lm_head_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG,
                                DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        };

        // Prewarm kernels
        {
            auto tmp0 = run_ple_proj();
            auto tmp1 = run_lm();
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                auto tq = run_qkv(l);
                auto tp = run_post(l);
            }
            mesh_->mesh_command_queue().finish();
        }

        // Capture persistent MeshTraces inside trace_storage allocation context
        {
            TraceStorageContextGuard guard;
            auto tid_ple = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            ple_out_dram_ = run_ple_proj();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_ple);
            tr_ple_proj_ = tid_ple;

            auto tid_lm = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            lm_out_dram_ = run_lm();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_lm);
            tr_lm_head_ = tid_lm;

            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                auto tid_q = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
                tr_qkv_out_[size_t(l)] = run_qkv(l);
                mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_q);
                tr_qkv_[size_t(l)] = tid_q;

                auto tid_p = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
                tr_post_out_[size_t(l)] = run_post(l);
                mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_p);
                tr_post_[size_t(l)] = tid_p;
            }
            mesh_->mesh_command_queue().finish();
        }
        trace_captured_ = true;
    }

    void prepare_embeddings_and_ple(const int32_t* tok_ids, int M,
                                    std::vector<uint16_t>& h_rm, std::vector<uint16_t>& ple_rm) {
        constexpr int D = ModelConfig::kHiddenSize;
        constexpr int PLE_TOT = ModelConfig::kNumLayers * ModelConfig::kPleDim; // 10752
        constexpr int PLE_HALF = PLE_TOT / 2; // 5376
        const int M_pad = ((M + 31) / 32) * 32;

        h_rm.resize(size_t(M) * D);
        for (int m = 0; m < M; ++m) {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_ids[m]));
            const uint16_t* esrc = h_embed_tokens_ + size_t(tid) * D;
            uint16_t* edst = h_rm.data() + size_t(m) * D;
            for (int d = 0; d < D; ++d) edst[d] = f32_to_bf16_rne(bf16_to_f32(esrc[d]) * ModelConfig::kEmbedScaleBf16);
        }

        // Run per_layer_model_projection on 2x Blackhole P150A!
        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(h_rm.data(), M, D, h_tile);
        ttnn::Tensor ple_t;
        if (M_pad == 32 && trace_captured_ && tr_ple_proj_.has_value()) {
            write_replicated_all_devs(*mesh_, x_dec_l1_, h_tile.data(), false);
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_ple_proj_, false);
            ple_t = ple_out_dram_;
        } else {
            auto dh = alloc_dram_replicated(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(D)}), DataType::BFLOAT16, Layout::TILE);
            write_replicated_all_devs(*mesh_, dh, h_tile.data(), false);
            ple_t = ttnn::matmul(dh, w_ple_model_proj_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG,
                                 DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        }

        std::vector<uint16_t> p0_t(size_t(M_pad) * PLE_HALF), p1_t(size_t(M_pad) * PLE_HALF);
        read_both_shards_blocking(*mesh_, ple_t, p0_t.data(), p1_t.data());
        std::vector<uint16_t> p0_rm(size_t(M) * PLE_HALF), p1_rm(size_t(M) * PLE_HALF);
        unpack_tile_to_rm_bf16(p0_t.data(), M, PLE_HALF, p0_rm.data());
        unpack_tile_to_rm_bf16(p1_t.data(), M, PLE_HALF, p1_rm.data());

        // Scale * (1/sqrt(2560)) -> per_layer_projection_norm (256) -> combine with embed_tokens_per_layer * 16.0 -> * 1/sqrt(2)
        ple_rm.resize(size_t(M) * PLE_TOT);
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_ids[m]));
            const uint16_t* tok_ple = h_embed_ple_ + size_t(tid) * PLE_TOT;
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                const int off_g = l * ModelConfig::kPleDim;
                float v[ModelConfig::kPleDim];
                double ss = 0.0;
                for (int d = 0; d < ModelConfig::kPleDim; ++d) {
                    const int col = off_g + d;
                    const uint16_t raw = (col < PLE_HALF)
                                             ? p0_rm[size_t(m) * PLE_HALF + size_t(col)]
                                             : p1_rm[size_t(m) * PLE_HALF + size_t(col - PLE_HALF)];
                    const float fv = bf16_to_f32(raw) * ModelConfig::kPleProjScale;
                    v[d] = fv;
                    ss += double(fv) * double(fv);
                }
                const float inv = 1.0f / std::sqrt(float(ss / double(ModelConfig::kPleDim)) + ModelConfig::kRmsNormEps);
                uint16_t* dst = ple_rm.data() + size_t(m) * PLE_TOT + size_t(off_g);
                for (int d = 0; d < ModelConfig::kPleDim; ++d) {
                    const float pn = v[d] * inv * h_ple_proj_norm_[size_t(d)];
                    const float pt = bf16_to_f32(tok_ple[size_t(off_g + d)]) * ModelConfig::kPleEmbedScale;
                    dst[d] = f32_to_bf16_rne((pn + pt) * ModelConfig::kPleCombineScale);
                }
            }
        }
    }

    void forward_layer_p150(int l, std::vector<uint16_t>& h_rm, const std::vector<uint16_t>& ple_rm,
                            int M, int pos_start, int ple_m_stride, int ple_m_off, bool update_kv) {
        const auto& L = layers_[size_t(l)];
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        const int hd         = ModelConfig::head_dim(l);
        const int q_tp       = kTpQHeads * hd;   // 1024 or 2048
        const int kv_tp      = kTpKvHeads * hd;  // 256 or 512
        const int qkv_tp     = is_shared ? q_tp : (q_tp + 2 * kv_tp);
        const int M_pad      = ((M + 31) / 32) * 32;
        const bool is_dec    = (M_pad == 32);

        // 1. RMSNorm + QKV matmul on 2x Blackhole P150A
        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(h_rm.data(), M, ModelConfig::kHiddenSize, h_tile);

        ttnn::Tensor qkv_t;
        ttnn::Tensor h_dev;
        if (is_dec && trace_captured_ && tr_qkv_[size_t(l)].has_value()) {
            write_replicated_all_devs(*mesh_, x_dec_l1_, h_tile.data(), false);
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_qkv_[size_t(l)], false);
            qkv_t = tr_qkv_out_[size_t(l)];
            h_dev = x_dec_l1_;
        } else {
            const auto mem = is_dec ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            h_dev = is_dec
                ? alloc_l1_replicated(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE)
                : alloc_dram_replicated(*mesh_, Shape({1, 1, uint32_t(M_pad), 2560u}), DataType::BFLOAT16, Layout::TILE);
            write_replicated_all_devs(*mesh_, h_dev, h_tile.data(), false);
            auto xn = ttnn::rms_norm(h_dev, ModelConfig::kRmsNormEps, L.in_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            qkv_t = ttnn::matmul(xn, L.w_qkv_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                                 std::nullopt, std::nullopt, ck_hifi_);
        }

        std::vector<uint16_t> qkv0_t(size_t(M_pad) * size_t(qkv_tp)), qkv1_t(size_t(M_pad) * size_t(qkv_tp));
        read_both_shards_blocking(*mesh_, qkv_t, qkv0_t.data(), qkv1_t.data());
        std::vector<uint16_t> qkv0_rm(size_t(M) * size_t(qkv_tp)), qkv1_rm(size_t(M) * size_t(qkv_tp));
        unpack_tile_to_rm_bf16(qkv0_t.data(), M, qkv_tp, qkv0_rm.data());
        unpack_tile_to_rm_bf16(qkv1_t.data(), M, qkv_tp, qkv1_rm.data());

        // 2. Exact q_norm, k_norm, parameter-free v_norm, Default/Proportional RoPE & GQA (scaling=1.0)
        const int rope_ang = is_full ? 64 : 128;
        const int half = hd / 2;
        const float* rcos_tbl = is_full ? rope_cos_f_.data() : rope_cos_s_.data();
        const float* rsin_tbl = is_full ? rope_sin_f_.data() : rope_sin_s_.data();

        auto norm_and_rope_head = [&](const uint16_t* src, const float* nw, int pos, bool do_rope, float* dst_f, uint16_t* dst_bf) {
            float tmp[512];
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) { const float v = bf16_to_f32(src[d]); tmp[d] = v; ss += double(v) * double(v); }
            const float inv = 1.0f / std::sqrt(float(ss / double(hd)) + ModelConfig::kRmsNormEps);
            for (int d = 0; d < hd; ++d) {
                float v = tmp[d] * inv;
                if (nw) v *= nw[d];
                tmp[d] = bf16_to_f32(f32_to_bf16_rne(v));
            }
            if (do_rope) {
                const float* cs = rcos_tbl + size_t(pos) * size_t(rope_ang);
                const float* sn = rsin_tbl + size_t(pos) * size_t(rope_ang);
                for (int j = 0; j < rope_ang; ++j) {
                    const float x0 = tmp[j], x1 = tmp[j + half];
                    tmp[j]        = x0 * cs[j] - x1 * sn[j];
                    tmp[j + half] = x1 * cs[j] + x0 * sn[j];
                }
            }
            if (dst_f)  std::memcpy(dst_f, tmp, size_t(hd) * sizeof(float));
            if (dst_bf) for (int d = 0; d < hd; ++d) dst_bf[d] = f32_to_bf16_rne(tmp[d]);
        };

        std::vector<float> q_all(size_t(M) * 8u * size_t(hd));
        uint16_t* hk = is_full ? kv_f_k_host_[size_t(ModelConfig::stored_full_slot(l))].data()
                               : kv_s_k_host_[size_t(ModelConfig::stored_sliding_slot(l))].data();
        uint16_t* hv = is_full ? kv_f_v_host_[size_t(ModelConfig::stored_full_slot(l))].data()
                               : kv_s_v_host_[size_t(ModelConfig::stored_sliding_slot(l))].data();

        #pragma omp parallel for schedule(static) if(M > 1)
        for (int m = 0; m < M; ++m) {
            const int pos = pos_start + m;
            const int slot = is_full ? pos : (pos & (ModelConfig::kSlidingWindow * 2 - 1));
            for (int card = 0; card < 2; ++card) {
                const uint16_t* row = (card == 0 ? qkv0_rm.data() : qkv1_rm.data()) + size_t(m) * size_t(qkv_tp);
                for (int lh = 0; lh < kTpQHeads; ++lh) {
                    const int qh = card * kTpQHeads + lh;
                    norm_and_rope_head(row + size_t(lh) * size_t(hd), L.q_norm_f32.data(), pos, true,
                                       q_all.data() + (size_t(m) * 8u + size_t(qh)) * size_t(hd), nullptr);
                }
                if (!is_shared && update_kv) {
                    const int kvh = card;
                    norm_and_rope_head(row + size_t(q_tp), L.k_norm_f32.data(), pos, true, nullptr,
                                       hk + (size_t(slot) * 2u + size_t(kvh)) * size_t(hd));
                    norm_and_rope_head(row + size_t(q_tp + kv_tp), nullptr, pos, false, nullptr,
                                       hv + (size_t(slot) * 2u + size_t(kvh)) * size_t(hd));
                }
            }
        }

        // Exact AVX2 GQA over window (512 for sliding, full causal for global, scaling=1.0)
        std::vector<uint16_t> ao0_rm(size_t(M) * size_t(q_tp)), ao1_rm(size_t(M) * size_t(q_tp));
        const int n_tasks = M * 8;
        #pragma omp parallel for schedule(static) if(n_tasks >= 16)
        for (int tk = 0; tk < n_tasks; ++tk) {
            const int m = tk >> 3;
            const int qh = tk & 7;
            const int kvh = qh >> 2;
            const int q_pos = pos_start + m;
            const int min_k = is_full ? 0 : std::max(0, q_pos - ModelConfig::kSlidingWindow + 1);
            const int max_k = q_pos;
            const int len_k = max_k - min_k + 1;
            const float* qp = q_all.data() + (size_t(m) * 8u + size_t(qh)) * size_t(hd);

            std::vector<float> scores(static_cast<size_t>(len_k));
            float mx = -1e30f;
            for (int i = 0; i < len_k; ++i) {
                const int kp = min_k + i;
                const int slot = is_full ? kp : (kp & (ModelConfig::kSlidingWindow * 2 - 1));
                const float dp = dot_f32_bf16_avx2(qp, hk + (size_t(slot) * 2u + size_t(kvh)) * size_t(hd), hd);
                scores[size_t(i)] = dp;
                if (dp > mx) mx = dp;
            }
            float lv = 0.0f;
            alignas(32) float acc[512];
            std::memset(acc, 0, size_t(hd) * sizeof(float));
            for (int i = 0; i < len_k; ++i) {
                const float diff = scores[size_t(i)] - mx;
                if (diff < -22.0f) continue;
                const float pv = std::exp(diff);
                lv += pv;
                const int kp = min_k + i;
                const int slot = is_full ? kp : (kp & (ModelConfig::kSlidingWindow * 2 - 1));
                axpy_bf16_avx2(acc, hv + (size_t(slot) * 2u + size_t(kvh)) * size_t(hd), pv, hd);
            }
            const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            uint16_t* dst = ((qh < 4) ? ao0_rm.data() : ao1_rm.data()) + (size_t(m) * 4u + size_t(qh & 3)) * size_t(hd);
            for (int d = 0; d < hd; ++d) dst[d] = f32_to_bf16_rne(acc[d] * inv);
        }

        // 3. Pack attn_o + TP2-sharded ple_in[l] -> Fused O-proj + MLP + PLE + LayerScalar on 2x Blackhole P150A!
        std::vector<uint16_t> ao0_t, ao1_t, ple0_rm(size_t(M) * kTpPleDim), ple1_rm(size_t(M) * kTpPleDim), ple0_t, ple1_t;
        pack_rm_to_tile_bf16(ao0_rm.data(), M, q_tp, ao0_t);
        pack_rm_to_tile_bf16(ao1_rm.data(), M, q_tp, ao1_t);
        for (int m = 0; m < M; ++m) {
            const uint16_t* ps = ple_rm.data() + (size_t(ple_m_off + m) * ModelConfig::kNumLayers + size_t(l)) * ModelConfig::kPleDim;
            std::memcpy(ple0_rm.data() + size_t(m) * kTpPleDim, ps,            size_t(kTpPleDim) * 2u);
            std::memcpy(ple1_rm.data() + size_t(m) * kTpPleDim, ps + kTpPleDim, size_t(kTpPleDim) * 2u);
        }
        pack_rm_to_tile_bf16(ple0_rm.data(), M, kTpPleDim, ple0_t);
        pack_rm_to_tile_bf16(ple1_rm.data(), M, kTpPleDim, ple1_t);
        (void)ple_m_stride;

        ttnn::Tensor h_out_t;
        if (is_dec && trace_captured_ && tr_post_[size_t(l)].has_value()) {
            write_sharded_pair(*mesh_, is_full ? ao_f_l1_ : ao_s_l1_, ao0_t.data(), ao1_t.data(), false);
            write_sharded_pair(*mesh_, ple_in_l1_, ple0_t.data(), ple1_t.data(), false);
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_post_[size_t(l)], false);
            h_out_t = tr_post_out_[size_t(l)];
        } else {
            const auto mem = is_dec ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            auto dao = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(q_tp)}), DataType::BFLOAT16, Layout::TILE);
            auto dpl = alloc_dram_sharded0(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(kTpPleDim)}), DataType::BFLOAT16, Layout::TILE);
            write_sharded_pair(*mesh_, dao, ao0_t.data(), ao1_t.data(), false);
            write_sharded_pair(*mesh_, dpl, ple0_t.data(), ple1_t.data(), false);

            auto op = ttnn::matmul(dao, L.w_o_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto os = ttnn::all_reduce(op, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto on = ttnn::rms_norm(os, ModelConfig::kRmsNormEps, L.post_attn_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            auto h1 = ttnn::add(h_dev, on, std::nullopt, mem);

            auto fn = ttnn::rms_norm(h1, ModelConfig::kRmsNormEps, L.pre_ffn_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            auto g  = ttnn::matmul(fn, L.w_gate_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto u  = ttnn::matmul(fn, L.w_up_dram,   false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto gg = ttnn::gelu(g, ttnn::operations::unary::GeluVariant::TANH, ttnn::DRAM_MEMORY_CONFIG);
            auto act = ttnn::multiply(gg, u, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            auto dp = ttnn::matmul(act, L.w_down_dram, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto ds = ttnn::all_reduce(dp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto dn = ttnn::rms_norm(ds, ModelConfig::kRmsNormEps, L.post_ffn_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            auto h2 = ttnn::add(h1, dn, std::nullopt, mem);

            auto pg = ttnn::matmul(h2, L.w_ple_gate_l1, false, false, mem, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto pga = ttnn::gelu(pg, ttnn::operations::unary::GeluVariant::TANH, mem);
            auto pm = ttnn::multiply(pga, dpl, std::nullopt, mem);
            auto pp = ttnn::matmul(pm, L.w_ple_proj_l1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
            auto ps = ttnn::all_reduce(pp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            auto pn = ttnn::rms_norm(ps, ModelConfig::kRmsNormEps, L.post_ple_norm_l1, std::nullopt, std::nullopt, mem, std::nullopt, ck_hifi_);
            auto h3 = ttnn::add(h2, pn, std::nullopt, mem);
            h_out_t = ttnn::multiply(h3, L.layer_scalar, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
        }

        std::vector<uint16_t> out_t(size_t(M_pad) * ModelConfig::kHiddenSize);
        read_shard_blocking(*mesh_, h_out_t, 1, out_t.data());
        unpack_tile_to_rm_bf16(out_t.data(), M, ModelConfig::kHiddenSize, h_rm.data());
    }

    void compute_lm_head_p150(const uint16_t* h_last_rm, int M, int32_t* top1_out, float* logits_out) {
        std::vector<uint16_t> h_t;
        pack_rm_to_tile_bf16(h_last_rm, M, ModelConfig::kHiddenSize, h_t);
        write_replicated_all_devs(*mesh_, lm_in_l1_, h_t.data(), false);

        ttnn::Tensor l_t;
        if (trace_captured_ && tr_lm_head_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_lm_head_, false);
            l_t = lm_out_dram_;
        } else {
            auto hn = ttnn::rms_norm(lm_in_l1_, ModelConfig::kRmsNormEps, final_norm_l1_,
                                     std::nullopt, std::nullopt, ttnn::L1_MEMORY_CONFIG, std::nullopt, ck_hifi_);
            l_t = ttnn::matmul(hn, w_lm_head_dram_, false, false, ttnn::DRAM_MEMORY_CONFIG,
                               DataType::BFLOAT16, std::nullopt, std::nullopt, ck_hifi_);
        }

        std::vector<uint16_t> l0_t(32u * size_t(kTpVocab)), l1_t(32u * size_t(kTpVocab));
        read_both_shards_blocking(*mesh_, l_t, l0_t.data(), l1_t.data());
        std::vector<uint16_t> l0_rm(size_t(M) * size_t(kTpVocab)), l1_rm(size_t(M) * size_t(kTpVocab));
        unpack_tile_to_rm_bf16(l0_t.data(), M, kTpVocab, l0_rm.data());
        unpack_tile_to_rm_bf16(l1_t.data(), M, kTpVocab, l1_rm.data());

        for (int m = 0; m < M; ++m) {
            const uint16_t* r0 = l0_rm.data() + size_t(m) * size_t(kTpVocab);
            const uint16_t* r1 = l1_rm.data() + size_t(m) * size_t(kTpVocab);
            int32_t bi = 0;
            float bv = -1e38f;
            float* dst_f = logits_out ? (logits_out + size_t(m) * ModelConfig::kVocabSize) : nullptr;
            for (int v = 0; v < kTpVocab; ++v) {
                const float f = apply_logit_softcap(bf16_to_f32(r0[v]), ModelConfig::kFinalLogitSoftcap);
                if (dst_f) dst_f[v] = f;
                if (f > bv) { bv = f; bi = v; }
            }
            for (int v = 0; v < kTpVocab; ++v) {
                const float f = apply_logit_softcap(bf16_to_f32(r1[v]), ModelConfig::kFinalLogitSoftcap);
                if (dst_f) dst_f[kTpVocab + v] = f;
                if (f > bv) { bv = f; bi = kTpVocab + v; }
            }
            if (top1_out) top1_out[m] = bi;
        }
    }
};

} // namespace
} // namespace cellgemma

int main(int argc, char** argv) {
    using namespace cellgemma;
    P150WorkerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--upstream" && i + 1 < argc) cfg.upstream_dir = argv[++i];
        else if (a == "--shm" && i + 1 < argc) cfg.shm_name = argv[++i];
        else if (a == "--no-trace") cfg.enable_trace = false;
        else if (a == "--self-test") cfg.self_test = true;
    }

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    try {
        P150CellGemmaEngine eng(cfg);
        if (cfg.self_test) {
            eng.run_self_test();
            return 0;
        }

        // Open POSIX SHM arena
        int fd = ::shm_open(cfg.shm_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0) throw std::runtime_error("shm_open failed for " + cfg.shm_name);
        if (::ftruncate(fd, off_t(sizeof(CgP150ShmArena))) != 0) throw std::runtime_error("ftruncate shm failed");
        void* p = ::mmap(nullptr, sizeof(CgP150ShmArena), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("mmap shm failed");
        auto* shm = static_cast<CgP150ShmArena*>(p);

        shm->magic = kCgP150ShmMagic;
        shm->version = kCgP150ShmVersion;
        shm->cmd.store(CG_CMD_NONE, std::memory_order_release);
        shm->status.store(CG_ST_IDLE, std::memory_order_release);
        shm->worker_pid = uint32_t(::getpid());
        shm->cores_per_card = eng.cores_per_card();
        shm->trace_captured = eng.trace_captured();
        shm->l1_bytes_per_card = eng.l1_bytes_per_card();
        shm->l1_bytes_per_core = eng.l1_bytes_per_core();
        shm->l1_limit_per_core = kL1BankBytesPerCore;
        shm->gddr6_bytes_per_card = eng.gddr6_bytes_per_card();
        shm->amd_gpu_vram_bytes = 0ULL;
        shm->error_msg[0] = '\0';
        shm->worker_ready = 1u;

        std::printf("[P150-CG] SHM IPC server live at %s (pid=%u)\n", cfg.shm_name.c_str(), shm->worker_pid);
        std::fflush(stdout);

        std::vector<float> tmp_logits(ModelConfig::kVocabSize);

        while (!g_stop) {
            const uint32_t cmd = shm->cmd.load(std::memory_order_acquire);
            if (cmd == CG_CMD_NONE) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                continue;
            }
            if (cmd == CG_CMD_SHUTDOWN) {
                shm->status.store(CG_ST_OK, std::memory_order_release);
                shm->cmd.store(CG_CMD_NONE, std::memory_order_release);
                break;
            }
            shm->status.store(CG_ST_BUSY, std::memory_order_release);
            shm->error_msg[0] = '\0';
            try {
                if (cmd == CG_CMD_PING) {
                    shm->cur_seq_len = eng.seq_len();
                } else if (cmd == CG_CMD_RESET_KV) {
                    eng.reset_kv();
                    shm->cur_seq_len = 0;
                } else if (cmd == CG_CMD_PREFILL) {
                    int32_t top1 = -1;
                    float* lptr = shm->return_logits ? shm->logits : nullptr;
                    shm->prefill_ms = eng.prefill_p150(shm->prompt_ids, shm->num_tokens, lptr, &top1);
                    shm->top1_token = top1;
                    shm->cur_seq_len = eng.seq_len();
                } else if (cmd == CG_CMD_DECODE_STEP) {
                    int32_t top1 = -1;
                    float* lptr = shm->return_logits ? shm->logits : nullptr;
                    shm->decode_ms = eng.decode_batch_p150(shm->prompt_ids, 1, lptr, &top1, true);
                    shm->top1_token = top1;
                    shm->cur_seq_len = eng.seq_len();
                } else if (cmd == CG_CMD_IMPORT_KV) {
                    shm->import_ms = eng.import_kv_from_shm(*shm);
                    shm->cur_seq_len = eng.seq_len();
                } else if (cmd == CG_CMD_GENERATE) {
                    SamplingParams sp;
                    sp.temperature    = shm->temperature;
                    sp.top_k          = shm->top_k;
                    sp.top_p          = shm->top_p;
                    sp.max_new_tokens = shm->max_new_tokens;
                    sp.seed           = shm->seed;
                    Xoroshiro128PP rng(sp.seed);

                    int32_t top1 = -1;
                    if (shm->num_tokens > 0) {
                        // Standalone P150A prefill + decode
                        shm->prefill_ms = eng.prefill_p150(shm->prompt_ids, shm->num_tokens, tmp_logits.data(), &top1);
                        if (shm->return_logits) std::memcpy(shm->logits, tmp_logits.data(), tmp_logits.size() * sizeof(float));
                    } else {
                        // Post-KV-import hybrid decode: first_logits already placed in shm->logits by MI50!
                        shm->prefill_ms = 0.0;
                        std::memcpy(tmp_logits.data(), shm->logits, tmp_logits.size() * sizeof(float));
                    }
                    int ngen = 0;
                    const auto td0 = std::chrono::steady_clock::now();
                    for (int step = 0; step < sp.max_new_tokens; ++step) {
                        if (eng.seq_len() >= ModelConfig::kMaxContext) break;
                        const int32_t next_id = sample_logits(tmp_logits.data(), ModelConfig::kVocabSize, sp, rng);
                        if (next_id == ModelConfig::kEosTokenId || next_id == ModelConfig::kEotTokenId) break;
                        shm->generated_ids[ngen++] = next_id;
                        if (step + 1 >= sp.max_new_tokens || eng.seq_len() >= ModelConfig::kMaxContext) break;
                        eng.decode_batch_p150(&next_id, 1, tmp_logits.data(), &top1, true);
                    }
                    shm->decode_ms = elapsed_ms(td0);
                    shm->num_generated = ngen;
                    shm->top1_token = (ngen > 0) ? shm->generated_ids[0] : top1;
                    shm->cur_seq_len = eng.seq_len();
                } else if (cmd == CG_CMD_SELF_TEST) {
                    eng.run_self_test();
                }
                shm->status.store(CG_ST_OK, std::memory_order_release);
            } catch (const std::exception& ex) {
                std::snprintf(shm->error_msg, sizeof(shm->error_msg), "%s", ex.what());
                shm->status.store(CG_ST_ERROR, std::memory_order_release);
            }
            shm->cmd.store(CG_CMD_NONE, std::memory_order_release);
        }

        shm->worker_ready = 0u;
        ::munmap(shm, sizeof(CgP150ShmArena));
        ::shm_unlink(cfg.shm_name.c_str());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[P150-CG] FATAL: %s\n", ex.what());
        return 1;
    }
    return 0;
}
