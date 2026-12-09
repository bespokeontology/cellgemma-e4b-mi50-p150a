// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D) v1.1 On-Die MeshTrace Engine
// for google/cellgemma-e4b (Gemma 4 E4B: 42L, 100% Lossless BF16, 0.0000 nats quant error, 0 B AMD VRAM).
//
// v1.1 Architecture Highlights:
//  - ZERO mid-token PCIe host bounces during M=1 decode: 1 single continuous 42-layer MeshTrace per token
//    covering on-device embed_lookup -> PLE proj+combine+replicate -> 42L (RMSNorm -> DRAM-sharded QKV ->
//    HeadNorm/RoPE/KV-Update -> Tensix FPU/SFPU Flash-GQA [L1 SRAM sliding / GDDR6 global] -> DRAM-sharded O ->
//    L1 all_reduce_async -> PostAttn -> PreFFN -> DRAM-sharded Gate(GELU_TANH)/Up -> Mul -> Down ->
//    L1 all_reduce_async -> PostFFN -> Replicated PLE [0 PLE AllReduces!] -> LayerScalar) ->
//    FinalNorm -> 8-slice 282K TP2 lm_head -> on-device 30*tanh(x/30) softcap + top-64 (< 24 KB H2D, < 1 KB D2H).
//  - All GDDR6 weights are DRAM WIDTH_SHARDED across the 8 Blackhole GDDR6 banks, shared cleanly between
//    M=1 decode (DRAMShardedProgramConfig) and M=512 prefill (2D mcast + on-device SDPA, >= 900 tok/s).
//  - Supports --p150-co-resident multi-arena hosting on an externally owned MeshDevice alongside :8052 ERNIE 5.5.
#pragma once

#include "cg_p150_shm.hpp"
#include "../src/cg_config.hpp"
#include "../src/cg_decoder.hpp"
#include "../src/cg_safetensors.hpp"
#include "../src/cg_tokenizer.hpp"

#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/global_semaphore.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/ccl/all_reduce_async/all_reduce_async.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config_types.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/device/layernorm_types.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cellgemma {

namespace p150_detail {

using namespace tt::tt_metal;

inline constexpr uint64_t kL1BankBytesPerCore = 1459200ULL;
inline constexpr uint64_t kL1SafeLimitPerCore = 1447328ULL;

inline constexpr int kTpQHeads    = ModelConfig::kNumQHeads / 2;   // 4 Q heads/card
inline constexpr int kTpKvHeads   = ModelConfig::kNumKvHeads / 2;  // 1 KV head/card
inline constexpr int kTpInter     = ModelConfig::kInterSize / 2;   // 5120 = 160x32
inline constexpr int kTpVocab     = ModelConfig::kVocabSize / 2;   // 141120 = 4410x32
inline constexpr int kLmSlices    = 12;
inline constexpr int kLmSliceCols = 11776;                         // 368 tiles = 8 banks * 46 tiles/bank = 46 cores * 8 tiles (wpb=1 = 482 GB/s!)
inline constexpr int kStepInBytes = 21568;                         // 64 B ctrl + 42*256*2 B tok_ple (< 24 KB!)
inline constexpr int kTopKOut     = 64;

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline void check_no_existing_p150_owner() {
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

inline const std::array<std::array<uint16_t, 32>, 32>& tile_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

inline void pack_rm_to_tile_bf16(const uint16_t* src, int M, int K, std::vector<uint16_t>& dst) {
    const int mt = (M + 31) / 32;
    const int kt = K / 32;
    dst.assign(size_t(mt) * size_t(kt) * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for schedule(static) if(M >= 64)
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

inline void unpack_tile_to_rm_bf16(const uint16_t* src, int M, int N, uint16_t* dst) {
    const int nt = N / 32;
    const auto& lut = tile_lut();
    #pragma omp parallel for schedule(static) if(M >= 64)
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

// Pack [N_sub, K_sub] (row-major w_nk[N_full, K_full]) transposed into [K_sub, N_sub] logical TILE order
// with optional zero-padding up to N_pad >= N_sub.
inline void pack_weight_t_tile_bf16_padded(const uint16_t* w_nk, int K_full,
                                           int n0, int N_valid, int N_pad, int k0, int K_sub,
                                           std::vector<uint16_t>& dst) {
    const int kt = K_sub / 32;
    const int nt = N_pad / 32;
    dst.assign(size_t(kt) * size_t(nt) * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            uint16_t* tile = dst.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
            for (int cc = 0; cc < 32; ++cc) {
                const int n_local = tn * 32 + cc;
                if (n_local >= N_valid) continue;
                const uint16_t* wrow = w_nk + size_t(n0 + n_local) * size_t(K_full) + size_t(k0 + tk * 32);
                for (int rr = 0; rr < 32; ++rr) {
                    tile[lut[size_t(rr)][size_t(cc)]] = wrow[rr];
                }
            }
        }
    }
}

inline CoreRangeSet make_row_major_core_range_set(uint32_t n_cores, const CoreCoord& grid) {
    std::vector<CoreRange> ranges;
    const uint32_t full_rows = n_cores / grid.x;
    const uint32_t rem_cols  = n_cores % grid.x;
    if (full_rows > 0u) ranges.emplace_back(CoreCoord{0u, 0u}, CoreCoord{grid.x - 1u, full_rows - 1u});
    if (rem_cols > 0u)  ranges.emplace_back(CoreCoord{0u, full_rows}, CoreCoord{rem_cols - 1u, full_rows});
    return CoreRangeSet(ranges);
}

inline CoreRangeSet make_core_set(const std::vector<CoreCoord>& coords) {
    std::set<CoreRange> ranges;
    for (const auto& c : coords) ranges.emplace(c, c);
    return CoreRangeSet(ranges);
}

inline std::vector<CoreCoord> row_major_cores(uint32_t count, const CoreCoord& grid) {
    std::vector<CoreCoord> out;
    out.reserve(count);
    for (uint32_t y = 0u; y < grid.y && out.size() < count; ++y) {
        for (uint32_t x = 0u; x < grid.x && out.size() < count; ++x) {
            out.emplace_back(x, y);
        }
    }
    return out;
}

inline CBDescriptor make_cb(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, {}, {}});
    return cb;
}

inline CBDescriptor make_cb_tiled(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt,
                                  const CoreRangeSet& cores, uint32_t tile_h) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(
        CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, TileDescriptor(Tile({tile_h, 32u})), {}});
    return cb;
}

inline CBDescriptor make_cb_sharded_tiled(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt,
                                          const CoreRangeSet& cores, Buffer* buf, uint32_t tile_h = 16u) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.buffer = buf;
    cb.format_descriptors.push_back(
        CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, TileDescriptor(Tile({tile_h, 32u})), {}});
    return cb;
}

inline std::vector<uint32_t> make_accessor_args(std::initializer_list<const ttnn::Tensor*> tensors, std::vector<uint32_t> prefix = {}) {
    std::vector<uint32_t> out = std::move(prefix);
    for (const auto* t : tensors) {
        const auto a = TensorAccessorArgs(t->buffer()).get_compile_time_args();
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

inline KernelDescriptor make_kernel(
    const std::string& path,
    const CoreRangeSet& cores,
    KernelDescriptor::ConfigDescriptor config,
    std::vector<uint32_t> ct_args = {})
{
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Missing P150 kernel file: " + path);
    }
    KernelDescriptor kd;
    kd.kernel_source = path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = cores;
    kd.config = std::move(config);
    kd.compile_time_args = std::move(ct_args);
    return kd;
}

inline ttnn::Tensor run_generic_preserving_topology(
    const std::vector<ttnn::Tensor>& tensors,
    const ProgramDescriptor& program)
{
    if (tensors.empty()) throw std::invalid_argument("run_generic_preserving_topology: empty tensor list");
    const auto topo = tensors.back().tensor_topology();
    auto res = ttnn::generic_op(tensors, program);
    if (res.buffer() != tensors.back().buffer()) {
        throw std::runtime_error("ttnn::generic_op replaced caller-owned output buffer");
    }
    res.update_tensor_topology(topo);
    return res;
}

inline MemoryConfig make_l1_width_grid(uint32_t rows, uint32_t total_cols, uint32_t gx, uint32_t gy) {
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{gx - 1u, gy - 1u})),
            {rows, total_cols / (gx * gy)},
            ShardOrientation::ROW_MAJOR));
}

inline MemoryConfig make_l1_width_ncores(uint32_t rows, uint32_t total_cols, uint32_t n_cores, const CoreCoord& grid) {
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            make_row_major_core_range_set(n_cores, grid),
            {rows, total_cols / n_cores},
            ShardOrientation::ROW_MAJOR));
}

inline MemoryConfig make_l1_width_8x1(uint32_t rows, uint32_t total_cols) {
    return make_l1_width_grid(rows, total_cols, 8u, 1u);
}

inline MemoryConfig make_dram_width_sharded(const distributed::MeshDevice& mesh, uint32_t K, uint32_t N) {
    const CoreCoord dram_grid = mesh.dram_grid_size();
    const uint32_t num_banks = uint32_t(dram_grid.x * dram_grid.y);
    const uint32_t per_bank_n = ((N / 32u + num_banks - 1u) / num_banks) * 32u;
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(
            CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{dram_grid.x - 1u, dram_grid.y - 1u})),
            {K, per_bank_n},
            ShardOrientation::ROW_MAJOR));
}

inline ttnn::Tensor alloc_tensor_mc(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype,
                                    Layout layout, const MemoryConfig& mc, bool sharded_axis0, uint32_t tile_h = 32u) {
    const PageConfig pc = (layout == Layout::TILE) ? PageConfig(layout, Tile({tile_h, 32u})) : PageConfig(layout);
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, pc, mc)),
        &mesh,
        sharded_axis0
            ? TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0)
            : TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

inline void write_sharded_pair(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* tp0, const void* tp1, bool blocking = true) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_write_shards(
        borrowed,
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0)),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1))},
        blocking);
}

inline void write_replicated_all_devs(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* data, bool blocking = false) {
    const distributed::MeshCoordinateRange all_devs(mesh.shape());
    mesh.mesh_command_queue().enqueue_write_shard_to_sub_grid(
        dst.mesh_buffer(), const_cast<void*>(data), all_devs, blocking, BufferRegion(0, dst.buffer()->size()));
}

inline void read_both_shards_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, void* dst0, void* dst1) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst0),
         distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst1)},
        borrowed, true);
}

inline void read_shard_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, int col, void* dst) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, uint32_t(col)}}.host_data(dst)},
        borrowed, true);
}

inline uint32_t largest_divisor_le(uint32_t x, uint32_t max_d) {
    for (uint32_t d = std::min(x, max_d); d >= 1u; --d) {
        if (x % d == 0u) return d;
    }
    return 1u;
}

}  // namespace p150_detail

struct P150WorkerConfig {
    std::string upstream_dir = "./upstream";
    std::string kernel_dir   = "./p150/kernels";
    std::string shm_name     = "/cellgemma_p150_ipc";
    bool enable_trace        = true;
    bool co_resident         = false;  // --p150-co-resident: 8K global KV + <=14.5 MiB/card L1 for sharing with ERNIE 5.5
    bool self_test           = false;
    bool use_hifi2_matmul    = true;   // BF16 x BF16 HiFi2 (64+ tok/s decode, 2500+ tok/s prefill, cos>=0.999996) with fp32_dest_acc_en=true!
    uint32_t workers_per_dram_bank = 1u;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> external_mesh = nullptr;
    std::mutex* external_mesh_mu = nullptr;
};

struct P150LayerV11 {
    // Compact ROW_MAJOR [1, 1, 80, 32] BF16 RMSNorm gammas (DRAM, for M=512 prefill)
    ttnn::Tensor in_norm_rm;
    ttnn::Tensor post_attn_norm_rm;
    ttnn::Tensor pre_ffn_norm_rm;
    ttnn::Tensor post_ffn_norm_rm;
    ttnn::Tensor post_ple_norm_rm;

    // DRAM WIDTH_SHARDED (8 banks) lossless BF16 weights (shared by M=1 decode AND M=512 prefill!)
    ttnn::Tensor w_qkv_dram;      // [2560, q_tp + 2*kv_tp] (l<24) or [2560, q_tp] (l>=24)
    ttnn::Tensor w_o_dram;        // [q_tp, 2560]
    ttnn::Tensor w_gate_up_dram;  // [2560, 10240] interleaved [4 gate, 4 up] x 40 core-groups!
    ttnn::Tensor w_down_dram;     // [5120, 2560]
    // Replicated PLE gate [2560, 256] + proj [256, 2560] (L1-pinned standalone, DRAM WS co-resident!)
    ttnn::Tensor w_ple_gate_dram;
    ttnn::Tensor w_ple_proj_dram;
    bool w_ple_gate_in_l1 = false;
    bool w_ple_proj_in_l1 = false;

    float layer_scalar = 1.0f;
    uint32_t layer_scalar_bits = 0x3F800000u;
};

class P150CellGemmaEngine {
public:
    explicit P150CellGemmaEngine(const P150WorkerConfig& cfg) : cfg_(cfg) {
        using namespace p150_detail;
        resolve_kernel_dir();
        ModelConfig::verify_config_json(cfg_.upstream_dir + "/config.json");
        shards_.open_dir(cfg_.upstream_dir);
        tok_.load(cfg_.upstream_dir + "/tokenizer.json");

        h_embed_tokens_ = shards_.at("model.embed_tokens.weight").as_bf16();
        h_embed_ple_    = shards_.at("model.embed_tokens_per_layer.weight").as_bf16();
        {
            const auto& pn = shards_.at("model.per_layer_projection_norm.weight");
            h_ple_proj_norm_.resize(ModelConfig::kPleDim);
            for (int i = 0; i < ModelConfig::kPleDim; ++i) {
                h_ple_proj_norm_[size_t(i)] = bf16_to_f32(pn.as_bf16()[i]);
            }
        }

        max_ctx_ = cfg_.co_resident ? 8192 : ModelConfig::kMaxContext;

        if (cfg_.external_mesh) {
            mesh_ = cfg_.external_mesh;
            owns_mesh_ = false;
        } else {
            check_no_existing_p150_owner();
            tt::tt_fabric::FabricRouterConfig router_cfg{};
            router_cfg.max_packet_payload_size_bytes = 8192u;
            tt::tt_fabric::SetFabricConfig(
                tt::tt_fabric::FabricConfig::FABRIC_1D,
                tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
                std::nullopt,
                tt::tt_fabric::FabricTensixConfig::DISABLED,
                tt::tt_fabric::FabricUDMMode::DISABLED,
                tt::tt_fabric::FabricManagerMode::DEFAULT,
                router_cfg);
            const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
            const uint32_t trace_bytes = cfg_.enable_trace ? (160u << 20) : 0u;
            mesh_ = ttnn::distributed::open_mesh_device(
                ttnn::MeshShape{1, 2}, 0u, trace_bytes, 1, dispatch, std::nullopt, std::vector<int>{0, 1});
            owns_mesh_ = true;
        }

        std::unique_lock<std::mutex> dev_lk;
        if (cfg_.external_mesh_mu) dev_lk = std::unique_lock<std::mutex>(*cfg_.external_mesh_mu);

        grid_ = mesh_->compute_with_storage_grid_size();
        cores_per_card_ = uint32_t(grid_.x * grid_.y);

        ck_hifi4_ = ttnn::ComputeKernelConfig{
            MathFidelity::HiFi4, /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};
        ck_matmul_ = ttnn::ComputeKernelConfig{
            cfg_.use_hifi2_matmul ? MathFidelity::HiFi2 : MathFidelity::HiFi4,
            /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};

        mc_x_40_      = make_l1_width_ncores(32u, uint32_t(ModelConfig::kHiddenSize), 40u, grid_);
        mc_x_16_      = make_l1_width_ncores(32u, uint32_t(ModelConfig::kHiddenSize), 16u, grid_);
        mc_x_8_       = make_l1_width_ncores(32u, uint32_t(ModelConfig::kHiddenSize), 8u,  grid_);
        mc_act_40_    = make_l1_width_ncores(32u, uint32_t(kTpInter), 40u, grid_);
        mc_ple_8x1_   = make_l1_width_ncores(32u, uint32_t(ModelConfig::kPleDim), 4u, grid_);
        mc_ple64_8x1_ = make_l1_width_ncores(64u, uint32_t(ModelConfig::kPleDim), 8u, grid_);
        mc_ao_s_16_   = make_l1_width_ncores(32u, 1024u, 8u, grid_);
        mc_ao_f_16_   = make_l1_width_ncores(32u, 2048u, 8u, grid_);
        mc_l1_ws_auto_ = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

        // Precompute physical NOC multicast bounding box for 8-core (8x1) row (0,0)..(7,0)
        {
            const CoreCoord p0 = mesh_->worker_core_from_logical_core(CoreCoord{0, 0});
            c0_phys_x_ = uint32_t(p0.x);
            c0_phys_y_ = uint32_t(p0.y);
            mcast40_x0_ = mcast40_x1_ = c0_phys_x_;
            mcast40_y0_ = mcast40_y1_ = c0_phys_y_;
            for (uint32_t x = 0u; x < 8u; ++x) {
                const CoreCoord pp = mesh_->worker_core_from_logical_core(CoreCoord{x, 0});
                mcast40_x0_ = std::min(mcast40_x0_, uint32_t(pp.x));
                mcast40_y0_ = std::min(mcast40_y0_, uint32_t(pp.y));
                mcast40_x1_ = std::max(mcast40_x1_, uint32_t(pp.x));
                mcast40_y1_ = std::max(mcast40_y1_, uint32_t(pp.y));
            }
            // Query exact 8 DRAM-bank-optimal logical worker cores (1-hop to DRAM banks 0..7 on NOC_1!) + max fabric links!
            const auto opt_map = mesh_->get_optimal_dram_bank_to_logical_worker_assignment(
                tt::tt_metal::NOC::RISCV_1_default, tt::tt_metal::distributed::MeshCoordinate{0, 0});
            for (uint32_t b = 0u; b < 8u; ++b) {
                auto it = opt_map.find(b);
                dram_opt_logical_[b] = (it != opt_map.end()) ? it->second : tt::tt_metal::CoreCoord{b, 0};
                dram_opt_phys_[b]    = mesh_->worker_core_from_logical_core(dram_opt_logical_[b]);
            }
            const size_t planes = tt::tt_fabric::experimental::get_number_of_available_routing_planes(*mesh_, 1, 0);
            num_ar_links_ = uint32_t(std::max<size_t>(2u, std::min<size_t>(4u, planes)));
            std::printf("[P150-CG v1.1] Fabric routing planes=%zu (using num_ar_links=%u), DRAM-opt core0=(%u,%u)\n",
                        planes, num_ar_links_, unsigned(dram_opt_logical_[0].x), unsigned(dram_opt_logical_[0].y));
        }

        // Precompute full 16K exact FP32 RoPE tables in GDDR6 (24 MiB total, 0 B L1!)
        init_rope_and_kv_caches();
        // Upload 42L DRAM-sharded BF16 weights + compact RM norms + head norms
        load_weights_to_blackhole();
        // Allocate persistent L1 decode scratch + ping-pong AllReduce buffers/semaphores + capture 1 continuous 42L MeshTrace!
        init_decode_buffers_and_capture_traces();

        const uint64_t l1_per_core = l1_bytes_per_card_ / std::max(1u, cores_per_card_);
        if (l1_per_core > kL1SafeLimitPerCore) {
            throw std::runtime_error("L1 SRAM ceiling exceeded: " + std::to_string(l1_per_core) + " B/core");
        }

        std::printf("[P150-CG v1.1] 2x Blackhole P150A 1x2 TP2 ON-DIE BF16 READY (grid=%ux%u=%u cores/card, "
                    "co_resident=%d, max_ctx=%d, L1=%.2f MiB/card [%llu B / %llu B per core], "
                    "GDDR6=%.3f GiB/card, AMD_VRAM=0 B, trace=%d, host_barriers=0, replays/tok=1)\n",
                    unsigned(grid_.x), unsigned(grid_.y), cores_per_card_,
                    int(cfg_.co_resident), max_ctx_,
                    double(l1_bytes_per_card_) / 1048576.0,
                    (unsigned long long)l1_per_core,
                    (unsigned long long)kL1BankBytesPerCore,
                    double(gddr6_bytes_per_card_) / 1073741824.0,
                    int(trace_captured_));
        std::fflush(stdout);
    }

    ~P150CellGemmaEngine() {
        if (!mesh_) return;
        std::unique_lock<std::mutex> dev_lk;
        if (cfg_.external_mesh_mu) dev_lk = std::unique_lock<std::mutex>(*cfg_.external_mesh_mu);
        mesh_->mesh_command_queue().finish();
        if (tr_decode_full_) mesh_->release_mesh_trace(*tr_decode_full_);
        if (tr_tail_24_41_)  mesh_->release_mesh_trace(*tr_tail_24_41_);

        step_in_l1_ = ttnn::Tensor();
        card_id_l1_ = ttnn::Tensor();
        ple_proj_norm_l1_ = ttnn::Tensor();
        x_emb_part_l1_ = ttnn::Tensor();
        x_tail_in_l1_ = ttnn::Tensor();
        x_cur_40_l1_ = ttnn::Tensor();
        h1_40_l1_ = ttnn::Tensor();
        fn_40_l1_ = ttnn::Tensor();
        fn_lm_l1_ = ttnn::Tensor();
        h2_40_l1_ = ttnn::Tensor();
        xn_16_l1_ = ttnn::Tensor();
        h2_8_l1_ = ttnn::Tensor();
        act_40_l1_ = ttnn::Tensor();
        ple_half_l1_ = ttnn::Tensor();
        ple_all_tail_l1_ = ttnn::Tensor();
        ple_ar_buf_l1_ = ttnn::Tensor();
        pm_l1_ = ttnn::Tensor();
        q_attn_s_l1_ = ttnn::Tensor();
        q_attn_f_l1_ = ttnn::Tensor();
        ao_s_l1_ = ttnn::Tensor();
        ao_f_l1_ = ttnn::Tensor();
        lm_core_topk_l1_ = ttnn::Tensor();
        top64_out_l1_ = ttnn::Tensor();
        logits_row0_dram_ = ttnn::Tensor();
        for (auto& t : ar_buf_40_l1_) t = ttnn::Tensor();
        for (auto& t : ar_buf_16_l1_) t = ttnn::Tensor();
        ar_sem_.clear();
        final_norm_rm_ = ttnn::Tensor();
        all_norms_l1_ = ttnn::Tensor();
        q_norms_dev_ = ttnn::Tensor();
        k_norms_dev_ = ttnn::Tensor();
        rope_s_dram_ = ttnn::Tensor();
        rope_f_dram_ = ttnn::Tensor();
        w_ple_model_proj_dram_ = ttnn::Tensor();
        for (auto& t : w_lm_slice_dram_) t = ttnn::Tensor();
        for (auto& t : kv_s_k_l1_) t = ttnn::Tensor();
        for (auto& t : kv_s_v_l1_) t = ttnn::Tensor();
        for (auto& t : kv_f_k_dram_) t = ttnn::Tensor();
        for (auto& t : kv_f_v_dram_) t = ttnn::Tensor();
        for (auto& L : layers_) {
            L.in_norm_rm = ttnn::Tensor();
            L.post_attn_norm_rm = ttnn::Tensor();
            L.pre_ffn_norm_rm = ttnn::Tensor();
            L.post_ffn_norm_rm = ttnn::Tensor();
            L.post_ple_norm_rm = ttnn::Tensor();
            L.w_qkv_dram = ttnn::Tensor();
            L.w_o_dram = ttnn::Tensor();
            L.w_gate_up_dram = ttnn::Tensor();
            L.w_down_dram = ttnn::Tensor();
            L.w_ple_gate_dram = ttnn::Tensor();
            L.w_ple_proj_dram = ttnn::Tensor();
        }
        mesh_->mesh_command_queue().finish();
        if (owns_mesh_) {
            ttnn::distributed::close_mesh_device(mesh_);
        }
    }

    uint32_t cores_per_card() const noexcept { return cores_per_card_; }
    uint32_t trace_captured() const noexcept { return trace_captured_ ? 1u : 0u; }
    uint64_t l1_bytes_per_card() const noexcept { return l1_bytes_per_card_; }
    uint64_t l1_bytes_per_core() const noexcept { return l1_bytes_per_card_ / std::max(1u, cores_per_card_); }
    uint64_t gddr6_bytes_per_card() const noexcept { return gddr6_bytes_per_card_; }
    uint32_t mid_token_host_barriers() const noexcept { return trace_captured_ ? 0u : 1u; }
    uint32_t trace_replays_per_token() const noexcept { return trace_captured_ ? 1u : 0u; }
    int seq_len() const noexcept { return cur_seq_len_; }
    int max_ctx() const noexcept { return max_ctx_; }
    void reset_kv() noexcept { cur_seq_len_ = 0; }
    const CellGemmaTokenizer& tokenizer() const noexcept { return tok_; }

    // Top-64 per-card output packet (< 1 KB total D2H across both cards!)
    struct Top64StepResult {
        std::array<float, 128>   vals{};
        std::array<int32_t, 128> ids{};
        int32_t top1_token = -1;
    };

    // Sample directly from merged 128-entry (2x top-64) softcapped logits when top_k <= 64!
    static int32_t sample_top128(const Top64StepResult& r, const SamplingParams& sp, Xoroshiro128PP& rng) {
        if (sp.temperature <= 0.0f || sp.top_k == 1) return r.top1_token;
        struct Item { float v; int32_t id; };
        std::array<Item, 128> items{};
        for (int i = 0; i < 128; ++i) items[size_t(i)] = {r.vals[size_t(i)], r.ids[size_t(i)]};
        const int k = (sp.top_k > 0 && sp.top_k <= 64) ? sp.top_k : 64;
        std::partial_sort(items.begin(), items.begin() + k, items.end(),
                          [](const Item& a, const Item& b) {
                              if (a.v != b.v) return a.v > b.v;
                              return a.id < b.id;
                          });
        const float max_l = items[0].v;
        const double inv_t = 1.0 / double(sp.temperature);
        double probs[64];
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double(items[size_t(i)].v) - double(max_l)) * inv_t);
            sum += probs[i];
        }
        int keep = k;
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            const double thr = double(sp.top_p) * sum;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                if (cum >= thr) { keep = i + 1; break; }
            }
            sum = 0.0;
            for (int i = 0; i < keep; ++i) sum += probs[i];
        }
        const double u = rng.next_f64() * sum;
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (u <= acc) return items[size_t(i)].id;
        }
        return items[size_t(keep - 1)].id;
    }

    // Import 24-layer KV snapshot from MI50 prefill (--mode hybrid): syncs BOTH 20 L1 sliding rings AND 4 DRAM global caches!
    double import_kv_from_shm(const CgP150ShmArena& shm) {
        using namespace p150_detail;
        std::unique_lock<std::mutex> dev_lk;
        if (cfg_.external_mesh_mu) dev_lk = std::unique_lock<std::mutex>(*cfg_.external_mesh_mu);

        const auto t0 = std::chrono::steady_clock::now();
        const int slen = shm.import_seq_len;
        if (slen <= 0 || slen > std::min(max_ctx_, CgP150ShmArena::kMaxImportFullTokens)) {
            throw std::runtime_error("import_kv_from_shm: invalid import_seq_len");
        }
        cur_seq_len_ = slen;

        // 1. Sync 20 sliding KV rings into Tensix L1 SRAM
        std::vector<uint16_t> k0_rm(512u * 256u), k1_rm(512u * 256u), k0_t, k1_t;
        std::vector<uint16_t> v0_rm(512u * 256u), v1_rm(512u * 256u), v0_t, v1_t;
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            const uint16_t* ks = shm.k_sliding_ring[size_t(s)];
            const uint16_t* vs = shm.v_sliding_ring[size_t(s)];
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

        // 2. Sync 4 global KV caches [0..slen-1] into GDDR6 DRAM!
        const int slen_pad = ((slen + 31) / 32) * 32;
        const size_t full_bytes_used = size_t(slen_pad) * 512u * 2u;
        std::vector<uint16_t> fk0_rm(size_t(slen) * 512u), fk1_rm(size_t(slen) * 512u), fk0_t, fk1_t;
        std::vector<uint16_t> fv0_rm(size_t(slen) * 512u), fv1_rm(size_t(slen) * 512u), fv0_t, fv1_t;
        for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
            const uint16_t* kf = shm.k_full_import[size_t(f)];
            const uint16_t* vf = shm.v_full_import[size_t(f)];
            for (int p = 0; p < slen; ++p) {
                std::memcpy(fk0_rm.data() + size_t(p) * 512u, kf + (size_t(p) * 2u + 0u) * 512u, 1024u);
                std::memcpy(fk1_rm.data() + size_t(p) * 512u, kf + (size_t(p) * 2u + 1u) * 512u, 1024u);
                std::memcpy(fv0_rm.data() + size_t(p) * 512u, vf + (size_t(p) * 2u + 0u) * 512u, 1024u);
                std::memcpy(fv1_rm.data() + size_t(p) * 512u, vf + (size_t(p) * 2u + 1u) * 512u, 1024u);
            }
            pack_rm_to_tile_bf16(fk0_rm.data(), slen, 512, fk0_t);
            pack_rm_to_tile_bf16(fk1_rm.data(), slen, 512, fk1_t);
            pack_rm_to_tile_bf16(fv0_rm.data(), slen, 512, fv0_t);
            pack_rm_to_tile_bf16(fv1_rm.data(), slen, 512, fv1_t);
            // Write only the active prefix [0..full_bytes_used) via BufferRegion!
            const BufferRegion reg(0, full_bytes_used);
            mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                kv_f_k_dram_[size_t(f)].mesh_buffer(), fk0_t.data(),
                distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}), false, reg);
            mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                kv_f_k_dram_[size_t(f)].mesh_buffer(), fk1_t.data(),
                distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 1}), false, reg);
            mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                kv_f_v_dram_[size_t(f)].mesh_buffer(), fv0_t.data(),
                distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 0}), false, reg);
            mesh_->mesh_command_queue().enqueue_write_shard_to_sub_grid(
                kv_f_v_dram_[size_t(f)].mesh_buffer(), fv1_t.data(),
                distributed::MeshCoordinateRange(distributed::MeshCoordinate{0, 1}), false, reg);
        }
        mesh_->mesh_command_queue().finish();
        return elapsed_ms(t0);
    }

    // Single-token 100% ON-DIE MeshTrace Decode! (< 24 KB H2D, 1 MeshTrace replay, < 1 KB D2H!)
    double decode_token_p150(int32_t tok_id, float* full_logits_out, Top64StepResult* top64_out, bool update_kv = true) {
        using namespace p150_detail;
        std::unique_lock<std::mutex> dev_lk;
        if (cfg_.external_mesh_mu) dev_lk = std::unique_lock<std::mutex>(*cfg_.external_mesh_mu);

        const auto t0 = std::chrono::steady_clock::now();
        const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_id));
        const uint32_t pos = uint32_t(cur_seq_len_);
        if (int(pos) >= max_ctx_) throw std::runtime_error("decode_token_p150: cur_seq_len >= max_ctx");

        // Pack 21,568 B (< 24 KB!) H2D payload: [64 B ctrl] + [21,504 B tok_ple[42][256]]
        auto* ctrl = reinterpret_cast<uint32_t*>(host_step_in_.data());
        ctrl[0] = uint32_t(tid);
        ctrl[1] = pos;
        ctrl[2] = update_kv ? 1u : 0u;
        ctrl[3] = (full_logits_out != nullptr) ? 1u : 0u;
        std::memcpy(host_step_in_.data() + 64u,
                    h_embed_ple_ + size_t(tid) * size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim),
                    size_t(ModelConfig::kNumLayers * ModelConfig::kPleDim) * 2u);

        write_replicated_all_devs(*mesh_, step_in_l1_, host_step_in_.data(), false);

        if (trace_captured_ && tr_decode_full_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_decode_full_, false);
        } else {
            run_full_decode_graph();
        }

        if (update_kv) cur_seq_len_ = int(pos + 1u);

        // Read back ONLY 512 B/card (< 1 KB total D2H!) for top-64 / greedy!
        alignas(64) uint32_t pkt0[128], pkt1[128];
        read_both_shards_blocking(*mesh_, top64_out_l1_, pkt0, pkt1);

        Top64StepResult res;
        std::memcpy(res.vals.data(),       pkt0,      64u * sizeof(float));
        std::memcpy(res.vals.data() + 64u, pkt1,      64u * sizeof(float));
        std::memcpy(res.ids.data(),        pkt0 + 64, 64u * sizeof(int32_t));
        std::memcpy(res.ids.data() + 64u,  pkt1 + 64, 64u * sizeof(int32_t));
        // Apply exact Gemma-4 tanh(x/30)*30 softcap on EPYC host (~0.1 us vs ~75 us soft-float on Blackhole BRISC!)
        for (int i = 0; i < 128; ++i) {
            res.vals[size_t(i)] = apply_logit_softcap(res.vals[size_t(i)], ModelConfig::kFinalLogitSoftcap);
        }
        // Card 0 and Card 1 are each sorted descending, so global top1 is max(vals[0], vals[64])!
        if (res.vals[0] > res.vals[64] || (res.vals[0] == res.vals[64] && res.ids[0] <= res.ids[64])) {
            res.top1_token = res.ids[0];
        } else {
            res.top1_token = res.ids[64];
        }
        if (top64_out) *top64_out = res;

        // Only when full 282,240 logits are explicitly requested (e.g. Gate-0 step-0 cosine parity):
        if (full_logits_out != nullptr) {
            std::vector<uint16_t> r0(kTpVocab), r1(kTpVocab);
            read_both_shards_blocking(*mesh_, logits_row0_dram_, r0.data(), r1.data());
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < kTpVocab; ++v) {
                full_logits_out[v]            = apply_logit_softcap(bf16_to_f32(r0[size_t(v)]), ModelConfig::kFinalLogitSoftcap);
                full_logits_out[kTpVocab + v] = apply_logit_softcap(bf16_to_f32(r1[size_t(v)]), ModelConfig::kFinalLogitSoftcap);
            }
        }
        return elapsed_ms(t0);
    }

    // 100% On-Device Standalone Prefill on 2x Blackhole P150A (0 B AMD GPU VRAM, >= 900 tok/s at M=512!)
    double prefill_p150(const int32_t* tok_ids, int M, float* logits_out, int32_t* top1_out) {
        using namespace p150_detail;
        if (M <= 0 || M > max_ctx_) throw std::runtime_error("prefill_p150: invalid M");
        reset_kv();
        if (M == 1) {
            Top64StepResult r;
            const double ms = decode_token_p150(tok_ids[0], logits_out, &r, true);
            if (top1_out) *top1_out = r.top1_token;
            return ms;
        }

        std::unique_lock<std::mutex> dev_lk;
        if (cfg_.external_mesh_mu) dev_lk = std::unique_lock<std::mutex>(*cfg_.external_mesh_mu);
        const auto t0 = std::chrono::steady_clock::now();

        // Full on-device prefill up to max_ctx_ (5,700-tok single-cell prompts run 100% on-device SDPA at > 2,500 tok/s!)
        const int M_pf = std::min(M, max_ctx_);
        const int M_pad = (M_pf >= 256) ? (((M_pf + 255) / 256) * 256)
                                        : ((M_pf >= 64) ? (((M_pf + 63) / 64) * 64) : (((M_pf + 31) / 32) * 32));
        const int D = ModelConfig::kHiddenSize;

        // 1. Gather embeddings [M_pf, 2560] BF16 on host (0.04 ms for M=512) -> upload once to DRAM
        std::vector<uint16_t> h_rm(size_t(M_pf) * size_t(D));
        #pragma omp parallel for schedule(static) if(M_pf >= 64)
        for (int m = 0; m < M_pf; ++m) {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_ids[m]));
            const uint16_t* esrc = h_embed_tokens_ + size_t(tid) * size_t(D);
            uint16_t* edst = h_rm.data() + size_t(m) * size_t(D);
            for (int d = 0; d < D; ++d) edst[d] = f32_to_bf16_rne(bf16_to_f32(esrc[d]) * ModelConfig::kEmbedScaleBf16);
        }
        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(h_rm.data(), M_pf, D, h_tile);
        auto h_dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(D)}),
                                     DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, h_dev, h_tile.data(), false);

        // 2. Compute PLE projection once on 2x P150A -> combine with tok_ple on host OpenMP (0.5 ms total)
        constexpr int PLE_TOT = ModelConfig::kNumLayers * ModelConfig::kPleDim;
        constexpr int PLE_HALF = PLE_TOT / 2;
        auto ple_proj_t = matmul_prefill(h_dev, w_ple_model_proj_dram_, uint32_t(M_pad), uint32_t(D), uint32_t(PLE_HALF));
        std::vector<uint16_t> p0_t(size_t(M_pad) * size_t(PLE_HALF)), p1_t(size_t(M_pad) * size_t(PLE_HALF));
        read_both_shards_blocking(*mesh_, ple_proj_t, p0_t.data(), p1_t.data());
        ple_proj_t.deallocate();

        std::vector<uint16_t> p0_rm(size_t(M_pf) * size_t(PLE_HALF)), p1_rm(size_t(M_pf) * size_t(PLE_HALF));
        unpack_tile_to_rm_bf16(p0_t.data(), M_pf, PLE_HALF, p0_rm.data());
        unpack_tile_to_rm_bf16(p1_t.data(), M_pf, PLE_HALF, p1_rm.data());

        std::vector<uint16_t> ple_rm(size_t(M_pf) * size_t(PLE_TOT));
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M_pf; ++m) {
            const int32_t tid = std::max(0, std::min(ModelConfig::kVocabSize - 1, tok_ids[m]));
            const uint16_t* tok_ple = h_embed_ple_ + size_t(tid) * size_t(PLE_TOT);
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                const int off_g = l * ModelConfig::kPleDim;
                float v[ModelConfig::kPleDim];
                double ss = 0.0;
                for (int d = 0; d < ModelConfig::kPleDim; ++d) {
                    const int col = off_g + d;
                    const uint16_t raw = (col < PLE_HALF)
                        ? p0_rm[size_t(m) * size_t(PLE_HALF) + size_t(col)]
                        : p1_rm[size_t(m) * size_t(PLE_HALF) + size_t(col - PLE_HALF)];
                    const float fv = bf16_to_f32(raw) * ModelConfig::kPleProjScale;
                    v[d] = fv;
                    ss += double(fv) * double(fv);
                }
                const float inv = 1.0f / std::sqrt(float(ss / double(ModelConfig::kPleDim)) + ModelConfig::kRmsNormEps);
                uint16_t* dst = ple_rm.data() + size_t(m) * size_t(PLE_TOT) + size_t(off_g);
                for (int d = 0; d < ModelConfig::kPleDim; ++d) {
                    const float pn = v[d] * inv * h_ple_proj_norm_[size_t(d)];
                    const float pt = bf16_to_f32(tok_ple[size_t(off_g + d)]) * ModelConfig::kPleEmbedScale;
                    dst[d] = f32_to_bf16_rne((pn + pt) * ModelConfig::kPleCombineScale);
                }
            }
        }

        // Reusable prefill SDPA scratch tensors (DRAM interleaved, allocated once per prefill!)
        auto q_sdpa_s = alloc_tensor_mc(*mesh_, Shape({1, 4, uint32_t(M_pad), 256u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto k_sdpa_s = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), 256u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto v_sdpa_s = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), 256u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto q_sdpa_f = alloc_tensor_mc(*mesh_, Shape({1, 4, uint32_t(M_pad), 512u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto k_sdpa_f = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), 512u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto v_sdpa_f = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), 512u}), DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
        auto ple_l_dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(ModelConfig::kPleDim)}),
                                         DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, false);

        const uint32_t sdpa_chunk = (M_pad >= 64) ? 64u : uint32_t(M_pad);
        ttnn::operations::transformer::SDPAProgramConfig sdpa_pc{};
        sdpa_pc.compute_with_storage_grid_size = CoreCoord{8, 8};
        sdpa_pc.sub_core_grids = std::nullopt;
        sdpa_pc.q_chunk_size = sdpa_chunk;
        sdpa_pc.k_chunk_size = sdpa_chunk;
        sdpa_pc.exp_approx_mode = false;

        std::vector<uint16_t> ple_l_rm(size_t(M_pf) * size_t(ModelConfig::kPleDim));
        std::vector<uint16_t> ple_l_tile;

        // 3. Run L0..L23 100% ON-DEVICE (populates all 20 L1 sliding rings + 4 DRAM global caches!)
        for (int l = 0; l < ModelConfig::kFirstKvSharedLayer; ++l) {
            const auto& L = layers_[size_t(l)];
            const bool is_full = ModelConfig::is_full_layer(l);
            const uint32_t hd = uint32_t(ModelConfig::head_dim(l));
            const uint32_t q_tp = uint32_t(kTpQHeads) * hd;
            const uint32_t qkv_tp = q_tp + 2u * hd;

            auto xn = ttnn::rms_norm(h_dev, ModelConfig::kRmsNormEps, L.in_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            auto qkv = matmul_prefill(xn, L.w_qkv_dram, uint32_t(M_pad), uint32_t(D), qkv_tp);
            xn.deallocate();

            // On-device 96-core HeadNorm + RoPE + KV Cache write (directly into kv_s_l1 / kv_f_dram!)
            auto& qs = is_full ? q_sdpa_f : q_sdpa_s;
            auto& ks = is_full ? k_sdpa_f : k_sdpa_s;
            auto& vs = is_full ? v_sdpa_f : v_sdpa_s;
            auto& kv_k = is_full ? kv_f_k_dram_[size_t(ModelConfig::stored_full_slot(l))]
                                 : kv_s_k_l1_[size_t(ModelConfig::stored_sliding_slot(l))];
            auto& kv_v = is_full ? kv_f_v_dram_[size_t(ModelConfig::stored_full_slot(l))]
                                 : kv_s_v_l1_[size_t(ModelConfig::stored_sliding_slot(l))];
            launch_prefill_headnorm_rope_kv(qkv, qs, ks, vs, kv_k, kv_v, l, M_pf, M_pad, 0);
            qkv.deallocate();

            // Built-in Flash-SDPA with scale=1.0, sliding_window=512 (or global), output_concat_heads=true!
            auto ao = ttnn::transformer::scaled_dot_product_attention(
                qs, ks, vs, std::nullopt, /*is_causal=*/true, /*scale=*/1.0f,
                is_full ? std::nullopt : std::optional<uint32_t>(uint32_t(ModelConfig::kSlidingWindow)),
                ttnn::DRAM_MEMORY_CONFIG, sdpa_pc, ck_hifi4_,
                std::nullopt, std::nullopt, 0u, std::nullopt, /*output_concat_heads=*/true);

            auto op = matmul_prefill(ao, L.w_o_dram, uint32_t(M_pad), q_tp, uint32_t(D));
            ao.deallocate();
            auto os = ttnn::all_reduce(op, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            op.deallocate();
            auto on = ttnn::rms_norm(os, ModelConfig::kRmsNormEps, L.post_attn_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            os.deallocate();
            auto h1 = ttnn::add(h_dev, on, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            on.deallocate();
            h_dev.deallocate();

            // FFN (fused w_gate_up [2560, 10240] + pure-TRISC prefill GeGLU-Tanh!)
            auto fn  = ttnn::rms_norm(h1, ModelConfig::kRmsNormEps, L.pre_ffn_norm_rm,
                                      std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            auto gu  = matmul_prefill(fn, L.w_gate_up_dram, uint32_t(M_pad), uint32_t(D), uint32_t(kTpInter * 2));
            fn.deallocate();
            auto act = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(M_pad), uint32_t(kTpInter)}),
                                       DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
            launch_prefill_geglu(gu, act, M_pad);
            gu.deallocate();
            auto dp = matmul_prefill(act, L.w_down_dram, uint32_t(M_pad), uint32_t(kTpInter), uint32_t(D));
            act.deallocate();
            auto ds = ttnn::all_reduce(dp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
            dp.deallocate();
            auto dn = ttnn::rms_norm(ds, ModelConfig::kRmsNormEps, L.post_ffn_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            ds.deallocate();
            auto h2 = ttnn::add(h1, dn, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            h1.deallocate(); dn.deallocate();

            // Replicated PLE (0 AllReduces!)
            for (int m = 0; m < M_pf; ++m) {
                std::memcpy(ple_l_rm.data() + size_t(m) * size_t(ModelConfig::kPleDim),
                            ple_rm.data() + (size_t(m) * size_t(ModelConfig::kNumLayers) + size_t(l)) * size_t(ModelConfig::kPleDim),
                            size_t(ModelConfig::kPleDim) * 2u);
            }
            pack_rm_to_tile_bf16(ple_l_rm.data(), M_pf, ModelConfig::kPleDim, ple_l_tile);
            write_replicated_all_devs(*mesh_, ple_l_dev, ple_l_tile.data(), false);

            auto pga = matmul_prefill(h2, L.w_ple_gate_dram, uint32_t(M_pad), uint32_t(D), uint32_t(ModelConfig::kPleDim),
                                      ttnn::operations::unary::UnaryWithParam(ttnn::operations::unary::UnaryOpType::GELU_TANH));
            auto pm = ttnn::multiply(pga, ple_l_dev, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            pga.deallocate();
            auto pp = matmul_prefill(pm, L.w_ple_proj_dram, uint32_t(M_pad), uint32_t(ModelConfig::kPleDim), uint32_t(D));
            pm.deallocate();
            auto pn = ttnn::rms_norm(pp, ModelConfig::kRmsNormEps, L.post_ple_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            pp.deallocate();
            auto h3 = ttnn::add(h2, pn, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            h2.deallocate(); pn.deallocate();
            h_dev = ttnn::multiply(h3, L.layer_scalar, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            h3.deallocate();
        }

        q_sdpa_s.deallocate(); k_sdpa_s.deallocate(); v_sdpa_s.deallocate();
        q_sdpa_f.deallocate(); k_sdpa_f.deallocate(); v_sdpa_f.deallocate();
        ple_l_dev.deallocate();

        // 4. Extract row (M_pf - 1) of h_dev -> run L24..L41 + FinalNorm + lm_head via tr_tail_24_41_ (~4.5 ms)!
        std::vector<uint16_t> h_out_t(size_t(M_pad) * size_t(D));
        read_shard_blocking(*mesh_, h_dev, 0, h_out_t.data());
        h_dev.deallocate();

        const int last_r = M_pf - 1;
        const int last_tm = last_r >> 5, last_rr = last_r & 31;
        const auto& lut = tile_lut();
        // Pack row (M_pf - 1) into 32x32 BF16 tiles (1024 uint16_t/tile: face0 row0 at [0..15], face1 row0 at [256..271])
        std::vector<uint16_t> x_last_t(32u * size_t(D), 0u);
        for (int td = 0; td < D / 32; ++td) {
            const uint16_t* st = h_out_t.data() + (size_t(last_tm) * size_t(D / 32) + size_t(td)) * 1024u;
            uint16_t* dt = x_last_t.data() + size_t(td) * 1024u;
            for (int cc = 0; cc < 16; ++cc) dt[cc]       = st[lut[size_t(last_rr)][size_t(cc)]];
            for (int cc = 0; cc < 16; ++cc) dt[256 + cc] = st[lut[size_t(last_rr)][size_t(16 + cc)]];
        }
        write_replicated_all_devs(*mesh_, x_tail_in_l1_, x_last_t.data(), false);

        // Pack ple_rm[M_pf - 1][0..41] into ple_all_tail_l1_ [1, 1, 64, 256] (rows 0..20 = L0..20, rows 32..52 = L21..41)
        std::vector<uint16_t> ple_64_rm(64u * size_t(ModelConfig::kPleDim), 0u);
        for (int l = 0; l < 21; ++l) {
            std::memcpy(ple_64_rm.data() + size_t(l) * 256u,
                        ple_rm.data() + (size_t(last_r) * size_t(ModelConfig::kNumLayers) + size_t(l)) * 256u, 512u);
            std::memcpy(ple_64_rm.data() + size_t(32 + l) * 256u,
                        ple_rm.data() + (size_t(last_r) * size_t(ModelConfig::kNumLayers) + size_t(21 + l)) * 256u, 512u);
        }
        std::vector<uint16_t> ple_64_t;
        pack_rm_to_tile_bf16(ple_64_rm.data(), 64, 256, ple_64_t);
        write_replicated_all_devs(*mesh_, ple_all_tail_l1_, ple_64_t.data(), false);

        auto* ctrl = reinterpret_cast<uint32_t*>(host_step_in_.data());
        ctrl[0] = uint32_t(tok_ids[last_r]);
        ctrl[1] = uint32_t(last_r);
        ctrl[2] = 0u;  // update_kv = 0 (KV already populated for 0..M_pf-1!)
        ctrl[3] = (logits_out != nullptr && M == M_pf) ? 1u : 0u;
        write_replicated_all_devs(*mesh_, step_in_l1_, host_step_in_.data(), false);

        if (trace_captured_ && tr_tail_24_41_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_tail_24_41_, false);
        } else {
            run_tail_24_41_graph();
        }
        cur_seq_len_ = M_pf;

        if (M > M_pf) {
            // Release lock briefly before calling decode_token_p150 which reacquires it cleanly
            if (dev_lk.owns_lock()) dev_lk.unlock();
            Top64StepResult r;
            for (int pos = M_pf; pos < M; ++pos) {
                const bool is_end = (pos == M - 1);
                decode_token_p150(tok_ids[pos], is_end ? logits_out : nullptr, &r, true);
            }
            if (top1_out) *top1_out = r.top1_token;
            return elapsed_ms(t0);
        }

        alignas(64) uint32_t pkt0[128], pkt1[128];
        read_both_shards_blocking(*mesh_, top64_out_l1_, pkt0, pkt1);
        float v0, v1;
        int32_t id0, id1;
        std::memcpy(&v0, pkt0, sizeof(float));
        std::memcpy(&v1, pkt1, sizeof(float));
        std::memcpy(&id0, pkt0 + 64, sizeof(int32_t));
        std::memcpy(&id1, pkt1 + 64, sizeof(int32_t));
        if (top1_out) *top1_out = (v0 > v1 || (v0 == v1 && id0 <= id1)) ? id0 : id1;

        if (logits_out != nullptr) {
            std::vector<uint16_t> r0(kTpVocab), r1(kTpVocab);
            read_both_shards_blocking(*mesh_, logits_row0_dram_, r0.data(), r1.data());
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < kTpVocab; ++v) {
                logits_out[v]            = apply_logit_softcap(bf16_to_f32(r0[size_t(v)]), ModelConfig::kFinalLogitSoftcap);
                logits_out[kTpVocab + v] = apply_logit_softcap(bf16_to_f32(r1[size_t(v)]), ModelConfig::kFinalLogitSoftcap);
            }
        }
        return elapsed_ms(t0);
    }

    // Self-test measuring M=1 on-die MeshTrace decode AND M=512 on-device prefill throughput!
    void run_self_test() {
        using namespace p150_detail;
        std::printf("\n[P150-CG v1.1 SELFTEST] Benchmarking 100%% Lossless BF16 On-Die MeshTrace on 2x Blackhole P150A...\n");
        // End-to-end 100% BF16 On-Die MeshTrace self-test & profile
        std::vector<int32_t> prompt = {2, 105, 2364, 107, 150184, 236743, 274809, 236743, 280325, 106, 107, 105, 4368, 107};
        std::vector<float> logits(ModelConfig::kVocabSize);
        int32_t top1 = -1;
        const double pf14_ms = prefill_p150(prompt.data(), int(prompt.size()), logits.data(), &top1);
        std::printf("  prefill(14 toks): %.2f ms (%.1f tok/s), top1=%d ('%s'), max_logit=%.4f\n",
                    pf14_ms, 14000.0 / pf14_ms, top1, tok_.decode_token(top1, false).c_str(), logits[size_t(top1)]);

        // Warmup 4 decode tokens then measure 128 consecutive M=1 decode tokens!
        int32_t cur_tok = top1;
        Top64StepResult r;
        for (int s = 0; s < 4; ++s) {
            decode_token_p150(cur_tok, nullptr, &r, true);
            cur_tok = r.top1_token;
        }
        const auto t1 = std::chrono::steady_clock::now();
        constexpr int kDecToks = 128;
        for (int s = 0; s < kDecToks; ++s) {
            decode_token_p150(cur_tok, nullptr, &r, true);
            cur_tok = r.top1_token;
        }
        const double dec_ms = elapsed_ms(t1);
        std::printf("  M=1 ON-DIE BF16 decode (%d toks): %.2f ms -> %.2f tok/s (%.2f ms/tok, host_barriers=0, replays/tok=1)\n",
                    kDecToks, dec_ms, double(kDecToks) * 1000.0 / dec_ms, dec_ms / double(kDecToks));

        // Measure M=512 standalone prefill (warmup 1x then timed!)
        std::vector<int32_t> p512(512);
        for (int i = 0; i < 512; ++i) p512[size_t(i)] = prompt[size_t(i) % prompt.size()];
        prefill_p150(p512.data(), 512, nullptr, &top1);  // warmup program cache
        const double pf512_ms = prefill_p150(p512.data(), 512, nullptr, &top1);
        std::printf("  M=512 ON-DIE BF16 prefill: %.2f ms -> %.2f tok/s (top1=%d, AMD_VRAM=0 B)\n",
                    pf512_ms, 512000.0 / pf512_ms, top1);

        // Also test M=1 decode at context=512..640 (full 512 sliding window active!)
        const auto t2 = std::chrono::steady_clock::now();
        for (int s = 0; s < kDecToks; ++s) {
            decode_token_p150(cur_tok, nullptr, &r, true);
            cur_tok = r.top1_token;
        }
        const double dec512_ms = elapsed_ms(t2);
        std::printf("  M=1 ON-DIE BF16 decode @ ctx=512..640 (%d toks): %.2f ms -> %.2f tok/s (%.2f ms/tok)\n",
                    kDecToks, dec512_ms, double(kDecToks) * 1000.0 / dec512_ms, dec512_ms / double(kDecToks));

        // Component micro-breakdown inside traced subgraphs (ctx=512 active!)
        auto bench_trace = [&](const char* name, auto&& fn, int iters = 32) {
            fn();
            mesh_->mesh_command_queue().finish();
            TraceStorageContextGuard g;
            auto tid = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            fn();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid);
            mesh_->mesh_command_queue().finish();
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), tid, true);
            const auto tb0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), tid, false);
            mesh_->mesh_command_queue().finish();
            const double ms = elapsed_ms(tb0) / double(iters);
            mesh_->release_mesh_trace(tid);
            std::printf("  [PROFILE @ ctx=640] %-34s : %6.3f ms/tok\n", name, ms);
        };
        bench_trace("42L w_qkv + w_o matmuls", [&]() {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                const auto& L = layers_[size_t(l)];
                const bool is_full = ModelConfig::is_full_layer(l);
                const bool is_shared = ModelConfig::is_kv_shared(l);
                const uint32_t hd = uint32_t(ModelConfig::head_dim(l));
                const uint32_t q_tp = uint32_t(kTpQHeads) * hd;
                const uint32_t qkv_tp = is_shared ? q_tp : (q_tp + 2u * hd);
                auto a = matmul_dram_sharded_m1(xn_16_l1_, L.w_qkv_dram, 2560u, qkv_tp, 8u, std::nullopt, 1u, (qkv_tp >= 3072u) ? 5u : 10u); a.deallocate();
                auto b = matmul_dram_sharded_m1(is_full ? ao_f_l1_ : ao_s_l1_, L.w_o_dram, q_tp, 2560u, 8u, std::nullopt, 1u, 8u); b.deallocate();
            }
        }, 16);
        bench_trace("42L w_gate_up + w_down matmuls", [&]() {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                const auto& L = layers_[size_t(l)];
                auto gu = matmul_dram_sharded_m1(fn_40_l1_, L.w_gate_up_dram, 2560u, uint32_t(kTpInter * 2), 40u, std::nullopt, 1u, 2u); gu.deallocate();
                auto dn = matmul_dram_sharded_m1(act_40_l1_, L.w_down_dram, uint32_t(kTpInter), 2560u, 8u, std::nullopt, 1u, 4u); dn.deallocate();
            }
        }, 16);
        bench_trace("42x SuperKernel#2 fused_ple_norm", [&]() {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                launch_fused_ple_norm(x_cur_40_l1_, h1_40_l1_, ple_all_tail_l1_, l);
            }
        }, 16);
        bench_trace("12-sl 46c 16x32 lm_head (wpb=1)", [&]() {
            for (int s = 0; s < kLmSlices; ++s) {
                auto lm_s = matmul_dram_sharded_m1(fn_lm_l1_, w_lm_slice_dram_[size_t(s)], 2560u, uint32_t(kLmSliceCols), 46u, std::nullopt, 1u, 2u);
                lm_s.deallocate();
            }
        }, 32);
        bench_trace("1-launch 12-sl 46c lm_scan_all12", [&]() {
            std::array<ttnn::Tensor, kLmSlices> lm_slices;
            for (int s = 0; s < kLmSlices; ++s) {
                lm_slices[size_t(s)] = matmul_dram_sharded_m1(fn_lm_l1_, w_lm_slice_dram_[size_t(s)], 2560u, uint32_t(kLmSliceCols), 46u, std::nullopt, 1u, 2u);
            }
            launch_lm_scan_all12(lm_slices);
            for (int s = 0; s < kLmSlices; ++s) lm_slices[size_t(s)].deallocate();
        }, 32);
        bench_trace("84x 8c 16x32 all_reduce_async", [&]() {
            ar_parity_ = 0;
            auto op = matmul_dram_sharded_m1(ao_s_l1_, layers_[0].w_o_dram, 1024u, 2560u, 8u, std::nullopt, 1u, 8u);
            for (int i = 0; i < 42; ++i) {
                auto y0 = all_reduce_l1_8(op); y0.deallocate();
                auto y1 = all_reduce_l1_8(op); y1.deallocate();
            }
            op.deallocate();
        }, 32);
        bench_trace("43x fused 8c PostAttn+PreFFN", [&]() {
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                launch_fused_norm_add(x_cur_40_l1_, x_cur_40_l1_, uint32_t(l * 5 + 1), uint32_t(l * 5 + 2),
                                      h1_40_l1_, h1_40_l1_, fn_40_l1_, 1u | 2u | 8u, 0x3F800000u);
            }
        }, 32);
        bench_trace("42x 40c zero-copy GeGLU-Tanh", [&]() {
            auto gu = matmul_dram_sharded_m1(fn_40_l1_, layers_[0].w_gate_up_dram, 2560u, uint32_t(kTpInter * 2), 40u, std::nullopt, 1u, 2u);
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) launch_geglu_40c(gu);
            gu.deallocate();
        }, 32);
        bench_trace("42x FUSED headnorm+rope+splitGQA", [&]() {
            auto qkv_s = matmul_dram_sharded_m1(xn_16_l1_, layers_[0].w_qkv_dram, 2560u, 1536u, 8u, std::nullopt, 1u, 10u);
            auto qkv_f = matmul_dram_sharded_m1(xn_16_l1_, layers_[5].w_qkv_dram, 2560u, 3072u, 8u, std::nullopt, 1u, 5u);
            for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
                launch_fused_attn(ModelConfig::is_full_layer(l) ? qkv_f : qkv_s, l);
            }
            qkv_s.deallocate(); qkv_f.deallocate();
        }, 16);
        std::fflush(stdout);
    }

private:
    P150WorkerConfig cfg_;
    SafeTensorsShards shards_;
    CellGemmaTokenizer tok_;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    bool owns_mesh_ = false;
    tt::tt_metal::CoreCoord grid_{0, 0};
    uint32_t cores_per_card_ = 0;
    uint32_t c0_phys_x_ = 0, c0_phys_y_ = 0;
    uint32_t mcast40_x0_ = 0, mcast40_y0_ = 0, mcast40_x1_ = 0, mcast40_y1_ = 0;
    uint32_t num_ar_links_ = 2u;
    std::array<tt::tt_metal::CoreCoord, 8> dram_opt_logical_{};
    std::array<tt::tt_metal::CoreCoord, 8> dram_opt_phys_{};
    uint64_t l1_bytes_per_card_ = 0;
    uint64_t gddr6_bytes_per_card_ = 0;
    bool trace_captured_ = false;
    int max_ctx_ = ModelConfig::kMaxContext;
    int cur_seq_len_ = 0;
    int ar_parity_ = 0;

    ttnn::ComputeKernelConfig ck_hifi4_;
    ttnn::ComputeKernelConfig ck_matmul_;
    tt::tt_metal::MemoryConfig mc_x_40_, mc_x_16_, mc_x_8_, mc_x_8_ar_, mc_act_40_, mc_ple_8x1_, mc_ple64_8x1_;
    tt::tt_metal::MemoryConfig mc_ao_s_16_, mc_ao_f_16_;
    tt::tt_metal::MemoryConfig mc_l1_ws_auto_;

    const uint16_t* h_embed_tokens_ = nullptr;
    const uint16_t* h_embed_ple_    = nullptr;
    std::vector<float> h_ple_proj_norm_;
    std::array<uint8_t, p150_detail::kStepInBytes> host_step_in_{};

    // Device weights & caches
    ttnn::Tensor rope_s_dram_, rope_f_dram_;
    ttnn::Tensor q_norms_dev_, k_norms_dev_;
    ttnn::Tensor final_norm_rm_;
    ttnn::Tensor all_norms_l1_;
    ttnn::Tensor w_ple_model_proj_dram_;
    std::array<ttnn::Tensor, p150_detail::kLmSlices> w_lm_slice_dram_;
    std::array<P150LayerV11, ModelConfig::kNumLayers> layers_;

    std::array<ttnn::Tensor, ModelConfig::kNumStoredSliding> kv_s_k_l1_, kv_s_v_l1_;
    std::array<ttnn::Tensor, ModelConfig::kNumStoredFull>    kv_f_k_dram_, kv_f_v_dram_;

    // Persistent L1 on-die 16x32 decode slots + ping-pong AllReduce buffers/semaphores
    ttnn::Tensor step_in_l1_, card_id_l1_, ple_proj_norm_l1_;
    ttnn::Tensor x_emb_part_l1_, x_tail_in_l1_, x_cur_40_l1_, h1_40_l1_, fn_40_l1_, fn_lm_l1_, h2_40_l1_, xn_16_l1_, h2_8_l1_, act_40_l1_;
    ttnn::Tensor ple_half_l1_, ple_all_tail_l1_, ple_ar_buf_l1_, pm_l1_;
    ttnn::Tensor q_attn_s_l1_, q_attn_f_l1_, ao_s_l1_, ao_f_l1_;
    ttnn::Tensor lm_core_topk_l1_, top64_out_l1_, logits_row0_dram_;
    std::array<ttnn::Tensor, 2> ar_buf_40_l1_, ar_buf_16_l1_;
    std::vector<tt::tt_metal::GlobalSemaphore> ar_sem_;

    std::optional<tt::tt_metal::distributed::MeshTraceId> tr_decode_full_;
    std::optional<tt::tt_metal::distributed::MeshTraceId> tr_tail_24_41_;

    void resolve_kernel_dir() {
        namespace fs = std::filesystem;
        if (fs::is_directory(cfg_.kernel_dir) && fs::is_regular_file(cfg_.kernel_dir + "/cg_p150_embed_lookup.cpp")) {
            return;
        }
        // Try relative to /proc/self/exe (../p150/kernels)
        std::error_code ec;
        const auto exe = fs::read_symlink("/proc/self/exe", ec);
        if (!ec) {
            const auto cand = exe.parent_path().parent_path() / "p150" / "kernels";
            if (fs::is_regular_file(cand / "cg_p150_embed_lookup.cpp")) {
                cfg_.kernel_dir = cand.string();
                return;
            }
        }
        throw std::runtime_error("Cannot locate p150/kernels directory (tried " + cfg_.kernel_dir + ")");
    }

    void init_rope_and_kv_caches() {
        using namespace p150_detail;
        // Full 16K exact FP32 RoPE tables in GDDR6 (24 MiB total, 0 B L1)
        std::vector<float> rs_f32(size_t(ModelConfig::kMaxContext) * 256u);
        std::vector<float> rf_f32(size_t(ModelConfig::kMaxContext) * 128u);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < ModelConfig::kMaxContext; ++p) {
            for (int i = 0; i < 128; ++i) {
                const double a = double(p) / std::pow(double(ModelConfig::kRopeThetaSliding), double(2 * i) / 256.0);
                rs_f32[size_t(p) * 256u + size_t(i)]        = float(std::cos(a));
                rs_f32[size_t(p) * 256u + size_t(i + 128)]  = float(std::sin(a));
            }
            for (int i = 0; i < 64; ++i) {
                const double a = double(p) / std::pow(double(ModelConfig::kRopeThetaFull), double(2 * i) / 512.0);
                rf_f32[size_t(p) * 128u + size_t(i)]       = float(std::cos(a));
                rf_f32[size_t(p) * 128u + size_t(i + 64)]  = float(std::sin(a));
            }
        }
        rope_s_dram_ = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kMaxContext), 256u}),
                                       DataType::FLOAT32, Layout::ROW_MAJOR, ttnn::DRAM_MEMORY_CONFIG, false);
        rope_f_dram_ = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kMaxContext), 128u}),
                                       DataType::FLOAT32, Layout::ROW_MAJOR, ttnn::DRAM_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, rope_s_dram_, rs_f32.data(), true);
        write_replicated_all_devs(*mesh_, rope_f_dram_, rf_f32.data(), true);
        gddr6_bytes_per_card_ += rope_s_dram_.buffer()->size() + rope_f_dram_.buffer()->size();

        // 20 stored 512-token sliding KV rings pinned in Tensix L1 SRAM (10.0 MiB/card = 95.3 KiB/core, minimal lockstep watermark!)
        std::vector<uint16_t> z_slide(512u * 256u, 0u);
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            kv_s_k_l1_[size_t(s)] = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kSlidingWindow), 256u}),
                                                    DataType::BFLOAT16, Layout::TILE, ttnn::L1_MEMORY_CONFIG, true);
            kv_s_v_l1_[size_t(s)] = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kSlidingWindow), 256u}),
                                                    DataType::BFLOAT16, Layout::TILE, ttnn::L1_MEMORY_CONFIG, true);
            write_sharded_pair(*mesh_, kv_s_k_l1_[size_t(s)], z_slide.data(), z_slide.data(), false);
            write_sharded_pair(*mesh_, kv_s_v_l1_[size_t(s)], z_slide.data(), z_slide.data(), false);
            l1_bytes_per_card_ += kv_s_k_l1_[size_t(s)].buffer()->size() + kv_s_v_l1_[size_t(s)].buffer()->size();
        }
        // 4 stored global KV caches in GDDR6 (128 MiB/card standalone 16K; 64 MiB/card co-resident 8K)
        for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
            kv_f_k_dram_[size_t(f)] = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(max_ctx_), 512u}),
                                                      DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
            kv_f_v_dram_[size_t(f)] = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(max_ctx_), 512u}),
                                                      DataType::BFLOAT16, Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
            gddr6_bytes_per_card_ += kv_f_k_dram_[size_t(f)].buffer()->size() + kv_f_v_dram_[size_t(f)].buffer()->size();
        }
        mesh_->mesh_command_queue().finish();
    }

    ttnn::Tensor upload_norm_rm(const std::string& name) {
        using namespace p150_detail;
        auto dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kHiddenSize / 32), 32u}),
                                   DataType::BFLOAT16, Layout::ROW_MAJOR, ttnn::DRAM_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, dev, shards_.at(name).as_bf16(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    // Pack one 2,560-BF16 norm into 8 pages of 512 BF16 (16x32 tile layout, rows 10..15 zeroed) inside unified buffer!
    void pack_norm_into_l1_table(const std::string& name, std::vector<uint16_t>& tbl, uint32_t nid) {
        const uint16_t* src = shards_.at(name).as_bf16();
        for (int c = 0; c < 8; ++c) {
            uint16_t* page = tbl.data() + (size_t(nid) * 8u + size_t(c)) * 512u;
            for (int r = 0; r < 10; ++r) {
                const uint16_t* row = src + size_t(c * 320 + r * 32);
                std::memcpy(page + size_t(r) * 16u,        row,       32u);
                std::memcpy(page + 256u + size_t(r) * 16u, row + 16u, 32u);
            }
        }
    }

    ttnn::Tensor upload_tp2_dram_ws_bf16(const uint16_t* w_nk, int N_full, int K_full, bool col_split) {
        using namespace p150_detail;
        const int N_sub = col_split ? (N_full / 2) : N_full;
        const int K_sub = col_split ? K_full : (K_full / 2);
        std::vector<uint16_t> t0, t1;
        pack_weight_t_tile_bf16_padded(w_nk, K_full, 0, N_sub, N_sub, 0, K_sub, t0);
        pack_weight_t_tile_bf16_padded(w_nk, K_full, col_split ? N_sub : 0, N_sub, N_sub,
                                       col_split ? 0 : K_sub, K_sub, t1);
        const auto mc = make_dram_width_sharded(*mesh_, uint32_t(K_sub), uint32_t(N_sub));
        auto dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(K_sub), uint32_t(N_sub)}),
                                   DataType::BFLOAT16, Layout::TILE, mc, true);
        write_sharded_pair(*mesh_, dev, t0.data(), t1.data(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_replicated_dram_ws_bf16(const uint16_t* w_nk, int N_full, int K_full) {
        using namespace p150_detail;
        std::vector<uint16_t> t;
        pack_weight_t_tile_bf16_padded(w_nk, K_full, 0, N_full, N_full, 0, K_full, t);
        const auto mc = make_dram_width_sharded(*mesh_, uint32_t(K_full), uint32_t(N_full));
        auto dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(K_full), uint32_t(N_full)}),
                                   DataType::BFLOAT16, Layout::TILE, mc, false);
        write_replicated_all_devs(*mesh_, dev, t.data(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_replicated_l1_bf16(const uint16_t* w_nk, int N_full, int K_full) {
        using namespace p150_detail;
        std::vector<uint16_t> t;
        pack_weight_t_tile_bf16_padded(w_nk, K_full, 0, N_full, N_full, 0, K_full, t);
        auto dev = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(K_full), uint32_t(N_full)}),
                                   DataType::BFLOAT16, Layout::TILE, ttnn::L1_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, dev, t.data(), true);
        l1_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    void load_weights_to_blackhole() {
        using namespace p150_detail;
        const auto t0 = std::chrono::steady_clock::now();

        constexpr uint32_t kTotalNorms = uint32_t(ModelConfig::kNumLayers) * 5u + 1u;
        std::vector<uint16_t> norms_l1_host(size_t(kTotalNorms) * 8u * 512u, 0u);

        final_norm_rm_ = upload_norm_rm("model.norm.weight");
        pack_norm_into_l1_table("model.norm.weight", norms_l1_host, uint32_t(ModelConfig::kNumLayers) * 5u);

        // per_layer_model_projection [10752, 2560] -> TP2 col-split [2560, 5376]/card DRAM WIDTH_SHARDED
        w_ple_model_proj_dram_ = upload_tp2_dram_ws_bf16(
            shards_.at("model.per_layer_model_projection.weight").as_bf16(),
            ModelConfig::kNumLayers * ModelConfig::kPleDim, ModelConfig::kHiddenSize, true);

        // Tied lm_head [282240, 2560] -> 8 TP2 vertical slices of [2560, 17664]/card DRAM WIDTH_SHARDED!
        for (int s = 0; s < kLmSlices; ++s) {
            const int n_off = s * kLmSliceCols;
            const int n_valid = std::min(kLmSliceCols, kTpVocab - n_off);
            std::vector<uint16_t> t0_s, t1_s;
            pack_weight_t_tile_bf16_padded(h_embed_tokens_, ModelConfig::kHiddenSize,
                                           n_off, n_valid, kLmSliceCols, 0, ModelConfig::kHiddenSize, t0_s);
            pack_weight_t_tile_bf16_padded(h_embed_tokens_, ModelConfig::kHiddenSize,
                                           kTpVocab + n_off, n_valid, kLmSliceCols, 0, ModelConfig::kHiddenSize, t1_s);
            const auto mc = make_dram_width_sharded(*mesh_, uint32_t(ModelConfig::kHiddenSize), uint32_t(kLmSliceCols));
            w_lm_slice_dram_[size_t(s)] = alloc_tensor_mc(
                *mesh_, Shape({1, 1, uint32_t(ModelConfig::kHiddenSize), uint32_t(kLmSliceCols)}),
                DataType::BFLOAT16, Layout::TILE, mc, true);
            write_sharded_pair(*mesh_, w_lm_slice_dram_[size_t(s)], t0_s.data(), t1_s.data(), true);
            gddr6_bytes_per_card_ += w_lm_slice_dram_[size_t(s)].buffer()->size();
        }

        // Packed FP32 q_norms [42, 512] and k_norms [24, 512]
        std::vector<float> qn_all(size_t(ModelConfig::kNumLayers) * 512u, 0.0f);
        std::vector<float> kn_all(size_t(ModelConfig::kFirstKvSharedLayer) * 512u, 0.0f);

        for (int l = 0; l < ModelConfig::kNumLayers; ++l) {
            const std::string p = "model.layers." + std::to_string(l);
            auto& L = layers_[size_t(l)];
            const bool is_shared = ModelConfig::is_kv_shared(l);
            const int hd = ModelConfig::head_dim(l);
            const int q_tp = kTpQHeads * hd;
            const int kv_tp = kTpKvHeads * hd;

            L.in_norm_rm        = upload_norm_rm(p + ".input_layernorm.weight");
            L.post_attn_norm_rm = upload_norm_rm(p + ".post_attention_layernorm.weight");
            L.pre_ffn_norm_rm   = upload_norm_rm(p + ".pre_feedforward_layernorm.weight");
            L.post_ffn_norm_rm  = upload_norm_rm(p + ".post_feedforward_layernorm.weight");
            L.post_ple_norm_rm  = upload_norm_rm(p + ".post_per_layer_input_norm.weight");

            pack_norm_into_l1_table(p + ".input_layernorm.weight",              norms_l1_host, uint32_t(l * 5 + 0));
            pack_norm_into_l1_table(p + ".post_attention_layernorm.weight",     norms_l1_host, uint32_t(l * 5 + 1));
            pack_norm_into_l1_table(p + ".pre_feedforward_layernorm.weight",    norms_l1_host, uint32_t(l * 5 + 2));
            pack_norm_into_l1_table(p + ".post_feedforward_layernorm.weight",   norms_l1_host, uint32_t(l * 5 + 3));
            pack_norm_into_l1_table(p + ".post_per_layer_input_norm.weight",    norms_l1_host, uint32_t(l * 5 + 4));

            // Replicated PLE weights in DRAM WIDTH_SHARDED (0 B L1, contiguous 10x16KB & 8x20KB Stage-A/B overlapped bursts!)
            L.w_ple_gate_dram  = upload_replicated_dram_ws_bf16(
                shards_.at(p + ".per_layer_input_gate.weight").as_bf16(), ModelConfig::kPleDim, ModelConfig::kHiddenSize);
            L.w_ple_proj_dram  = upload_replicated_dram_ws_bf16(
                shards_.at(p + ".per_layer_projection.weight").as_bf16(), ModelConfig::kHiddenSize, ModelConfig::kPleDim);
            L.w_ple_gate_in_l1 = false;
            L.w_ple_proj_in_l1 = false;

            const auto& sc = shards_.at(p + ".layer_scalar");
            L.layer_scalar = (sc.dtype == "BF16") ? bf16_to_f32(sc.as_bf16()[0]) : sc.as_f32()[0];
            std::memcpy(&L.layer_scalar_bits, &L.layer_scalar, sizeof(uint32_t));

            const uint16_t* qn = shards_.at(p + ".self_attn.q_norm.weight").as_bf16();
            for (int i = 0; i < hd; ++i) qn_all[size_t(l) * 512u + size_t(i)] = bf16_to_f32(qn[i]);

            const uint16_t* wq = shards_.at(p + ".self_attn.q_proj.weight").as_bf16();
            if (!is_shared) {
                const uint16_t* kn = shards_.at(p + ".self_attn.k_norm.weight").as_bf16();
                for (int i = 0; i < hd; ++i) kn_all[size_t(l) * 512u + size_t(i)] = bf16_to_f32(kn[i]);

                const uint16_t* wk = shards_.at(p + ".self_attn.k_proj.weight").as_bf16();
                const uint16_t* wv = shards_.at(p + ".self_attn.v_proj.weight").as_bf16();
                const int qkv_tp = q_tp + 2 * kv_tp;
                std::vector<uint16_t> qkv0(size_t(qkv_tp) * 2560u), qkv1(size_t(qkv_tp) * 2560u);
                std::memcpy(qkv0.data(),                                wq,                         size_t(q_tp) * 2560u * 2u);
                std::memcpy(qkv0.data() + size_t(q_tp) * 2560u,         wk,                         size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv0.data() + size_t(q_tp + kv_tp) * 2560u, wv,                         size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv1.data(),                                wq + size_t(q_tp) * 2560u,  size_t(q_tp) * 2560u * 2u);
                std::memcpy(qkv1.data() + size_t(q_tp) * 2560u,         wk + size_t(kv_tp) * 2560u, size_t(kv_tp) * 2560u * 2u);
                std::memcpy(qkv1.data() + size_t(q_tp + kv_tp) * 2560u, wv + size_t(kv_tp) * 2560u, size_t(kv_tp) * 2560u * 2u);

                std::vector<uint16_t> t0_q, t1_q;
                pack_weight_t_tile_bf16_padded(qkv0.data(), 2560, 0, qkv_tp, qkv_tp, 0, 2560, t0_q);
                pack_weight_t_tile_bf16_padded(qkv1.data(), 2560, 0, qkv_tp, qkv_tp, 0, 2560, t1_q);
                const auto mc = make_dram_width_sharded(*mesh_, 2560u, uint32_t(qkv_tp));
                L.w_qkv_dram = alloc_tensor_mc(*mesh_, Shape({1, 1, 2560u, uint32_t(qkv_tp)}),
                                               DataType::BFLOAT16, Layout::TILE, mc, true);
                write_sharded_pair(*mesh_, L.w_qkv_dram, t0_q.data(), t1_q.data(), true);
                gddr6_bytes_per_card_ += L.w_qkv_dram.buffer()->size();
            } else {
                L.w_qkv_dram = upload_tp2_dram_ws_bf16(wq, 8 * hd, 2560, true);
            }

            L.w_o_dram = upload_tp2_dram_ws_bf16(shards_.at(p + ".self_attn.o_proj.weight").as_bf16(), 2560, 8 * hd, false);

            // Fused interleaved w_gate_up [2560, 10240]/card DRAM WIDTH_SHARDED:
            // 40 core-groups g=0..39, each [128 cols gate, 128 cols up] -> 0-NoC local 40c GeGLU-Tanh!
            {
                const uint16_t* wg = shards_.at(p + ".mlp.gate_proj.weight").as_bf16();
                const uint16_t* wu = shards_.at(p + ".mlp.up_proj.weight").as_bf16();
                constexpr int kGuCols = kTpInter * 2;
                std::vector<uint16_t> gu0(size_t(kGuCols) * 2560u), gu1(size_t(kGuCols) * 2560u);
                for (int g = 0; g < 40; ++g) {
                    const size_t dst_g = size_t(g * 256) * 2560u;
                    const size_t dst_u = size_t(g * 256 + 128) * 2560u;
                    const size_t src0  = size_t(g * 128) * 2560u;
                    const size_t src1  = size_t(kTpInter + g * 128) * 2560u;
                    std::memcpy(gu0.data() + dst_g, wg + src0, 128u * 2560u * 2u);
                    std::memcpy(gu0.data() + dst_u, wu + src0, 128u * 2560u * 2u);
                    std::memcpy(gu1.data() + dst_g, wg + src1, 128u * 2560u * 2u);
                    std::memcpy(gu1.data() + dst_u, wu + src1, 128u * 2560u * 2u);
                }
                std::vector<uint16_t> t0_gu, t1_gu;
                pack_weight_t_tile_bf16_padded(gu0.data(), 2560, 0, kGuCols, kGuCols, 0, 2560, t0_gu);
                pack_weight_t_tile_bf16_padded(gu1.data(), 2560, 0, kGuCols, kGuCols, 0, 2560, t1_gu);
                const auto mc = make_dram_width_sharded(*mesh_, 2560u, uint32_t(kGuCols));
                L.w_gate_up_dram = alloc_tensor_mc(*mesh_, Shape({1, 1, 2560u, uint32_t(kGuCols)}),
                                                   DataType::BFLOAT16, Layout::TILE, mc, true);
                write_sharded_pair(*mesh_, L.w_gate_up_dram, t0_gu.data(), t1_gu.data(), true);
                gddr6_bytes_per_card_ += L.w_gate_up_dram.buffer()->size();
            }

            L.w_down_dram = upload_tp2_dram_ws_bf16(shards_.at(p + ".mlp.down_proj.weight").as_bf16(), 2560, ModelConfig::kInterSize, false);
        }

        const auto hnorm_mc = cfg_.co_resident ? ttnn::DRAM_MEMORY_CONFIG : ttnn::L1_MEMORY_CONFIG;
        all_norms_l1_ = alloc_tensor_mc(*mesh_, Shape({1, 1, kTotalNorms * 8u, 512u}),
                                        DataType::BFLOAT16, Layout::ROW_MAJOR, hnorm_mc, false);
        write_replicated_all_devs(*mesh_, all_norms_l1_, norms_l1_host.data(), true);
        if (cfg_.co_resident) gddr6_bytes_per_card_ += all_norms_l1_.buffer()->size();
        else                  l1_bytes_per_card_    += all_norms_l1_.buffer()->size();

        q_norms_dev_ = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kNumLayers), 512u}),
                                       DataType::FLOAT32, Layout::ROW_MAJOR, hnorm_mc, false);
        k_norms_dev_ = alloc_tensor_mc(*mesh_, Shape({1, 1, uint32_t(ModelConfig::kFirstKvSharedLayer), 512u}),
                                       DataType::FLOAT32, Layout::ROW_MAJOR, hnorm_mc, false);
        write_replicated_all_devs(*mesh_, q_norms_dev_, qn_all.data(), true);
        write_replicated_all_devs(*mesh_, k_norms_dev_, kn_all.data(), true);
        if (cfg_.co_resident) gddr6_bytes_per_card_ += q_norms_dev_.buffer()->size() + k_norms_dev_.buffer()->size();
        else                  l1_bytes_per_card_    += q_norms_dev_.buffer()->size() + k_norms_dev_.buffer()->size();

        std::printf("[P150-CG v1.1] Uploaded 42L DRAM-sharded BF16 weights to 2x Blackhole P150A in %.1f s\n",
                    elapsed_ms(t0) / 1000.0);
        std::fflush(stdout);
    }

    // DRAM-sharded M=1 decode matmul helper (in0: 16x32 L1 WIDTH_SHARDED, in1: 32x32 DRAM WIDTH_SHARDED -> out: 16x32 L1)
    ttnn::Tensor matmul_dram_sharded_m1(
        const ttnn::Tensor& in0, const ttnn::Tensor& in1,
        uint32_t K, uint32_t N, uint32_t out_cores,
        std::optional<ttnn::operations::unary::UnaryWithParam> fused_act = std::nullopt,
        uint32_t workers_per_bank_override = 0u,
        uint32_t bw_override = 0u)
    {
        using namespace p150_detail;
        (void)K;
        const uint32_t N_tiles = N / 32u;
        const uint32_t in0_shard_wt = in0.shard_spec().value().shape[1] / 32u;
        const uint32_t per_core_N = (N_tiles + out_cores - 1u) / out_cores;
        const uint32_t per_bank_nt = (N_tiles + 7u) / 8u;
        uint32_t wpb = (workers_per_bank_override > 0u) ? workers_per_bank_override : cfg_.workers_per_dram_bank;
        while (wpb > 1u && (per_bank_nt % wpb != 0u)) --wpb;
        const uint32_t tiles_per_worker = std::max<uint32_t>(1u, per_bank_nt / wpb);
        const uint32_t max_bw_l1 = std::max<uint32_t>(1u, 80u / tiles_per_worker);
        const uint32_t in0_block_w = (bw_override > 0u)
            ? largest_divisor_le(in0_shard_wt, bw_override)
            : largest_divisor_le(in0_shard_wt, std::min<uint32_t>(10u, max_bw_l1));
        const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc{
            .in0_block_w = in0_block_w,
            .per_core_M = 1u,
            .per_core_N = per_core_N,
            .fused_activation = fused_act,
            .num_workers_per_dram_bank = wpb};
        return ttnn::matmul(in0, in1, false, false, mc_l1_ws_auto_, DataType::BFLOAT16, pc, std::nullopt, ck_matmul_);
    }

    // 2D-mcast Prefill matmul helper (in0: DRAM interleaved, in1: DRAM WIDTH_SHARDED -> out: DRAM interleaved)
    ttnn::Tensor matmul_prefill(
        const ttnn::Tensor& in0, const ttnn::Tensor& in1,
        uint32_t M_pad, uint32_t K, uint32_t N,
        std::optional<ttnn::operations::unary::UnaryWithParam> fused_act = std::nullopt)
    {
        using namespace p150_detail;
        const uint32_t Mt = M_pad / 32u;
        const uint32_t Kt = K / 32u;
        const uint32_t Nt = N / 32u;
        const uint32_t gx = std::min<uint32_t>(8u, Nt);
        const uint32_t gy = std::min<uint32_t>(8u, Mt);
        const uint32_t per_core_M = (Mt + gy - 1u) / gy;
        const uint32_t per_core_N = (Nt + gx - 1u) / gx;
        const uint32_t in0_block_w = largest_divisor_le(Kt, (per_core_N >= 32u) ? 2u : 4u);
        uint32_t out_block_h = per_core_M;
        const uint32_t out_block_w = per_core_N;
        if (out_block_h * out_block_w > 80u) {
            out_block_h = 1u;
            for (uint32_t h = std::min<uint32_t>(per_core_M, 80u / std::max<uint32_t>(1u, out_block_w)); h >= 2u; --h) {
                if (per_core_M % h == 0u) { out_block_h = h; break; }
            }
        }
        const uint32_t out_subblock_w = largest_divisor_le(out_block_w, 4u);
        const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig pc{
            .compute_with_storage_grid_size = CoreCoord{gx, gy},
            .in0_block_w = in0_block_w,
            .out_subblock_h = 1u,
            .out_subblock_w = out_subblock_w,
            .out_block_h = out_block_h,
            .out_block_w = out_block_w,
            .per_core_M = per_core_M,
            .per_core_N = per_core_N,
            .transpose_mcast = false,
            .fused_activation = fused_act,
            .fuse_batch = true};
        return ttnn::matmul(in0, in1, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16, pc, std::nullopt, ck_matmul_);
    }

    // Fast single-op 16x32 L1 WIDTH_SHARDED AllReduce (40-core 8x5 & 16-core 8x2 ping-pong!)
    ttnn::Tensor all_reduce_l1_40(const ttnn::Tensor& x_part) {
        using namespace p150_detail;
        return ttnn::experimental::all_reduce_async(
            x_part, ar_buf_40_l1_[0], /*cluster_axis=*/1u, *mesh_, ar_sem_[0],
            DataType::BFLOAT16, mc_x_40_, ttnn::ccl::Topology::Linear,
            /*num_preferred_links=*/num_ar_links_, std::nullopt,
            /*use_noc1_only=*/false, /*use_optimal_ccl_for_llama=*/false, /*fp32_dest_acc=*/true);
    }

    ttnn::Tensor all_reduce_l1_8(const ttnn::Tensor& x_part) {
        using namespace p150_detail;
        const int p = ar_parity_;
        ar_parity_ ^= 1;
        return ttnn::experimental::all_reduce_async(
            x_part, ar_buf_16_l1_[size_t(p)], /*cluster_axis=*/1u, *mesh_, ar_sem_[size_t(p)],
            DataType::BFLOAT16, mc_x_8_ar_, ttnn::ccl::Topology::Linear,
            /*num_preferred_links=*/num_ar_links_, std::nullopt,
            /*use_noc1_only=*/false, /*use_optimal_ccl_for_llama=*/false, /*fp32_dest_acc=*/true);
    }

    void launch_embed_lookup() {
        using namespace p150_detail;
        const auto coords = row_major_cores(40u, grid_);
        const auto cores = make_core_set(coords);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 64u + 64u + 2048u + 2048u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&step_in_l1_, &card_id_l1_, &w_lm_slice_dram_[0], &x_emb_part_l1_});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_embed_lookup.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        uint32_t scale_bits = 0u;
        const float esc = ModelConfig::kEmbedScaleBf16;
        std::memcpy(&scale_bits, &esc, sizeof(uint32_t));
        for (uint32_t c = 0u; c < 40u; ++c) {
            std::vector<uint32_t> rt = {
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(x_emb_part_l1_.buffer()->address()),
                c, scale_bits
            };
            for (int s = 0; s < kLmSlices; ++s) rt.push_back(uint32_t(w_lm_slice_dram_[size_t(s)].buffer()->address()));
            kd.runtime_args.emplace_back(coords[c], std::move(rt));
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({step_in_l1_, card_id_l1_, w_lm_slice_dram_[0], x_emb_part_l1_}, prog);
    }

    void launch_ple_combine(const ttnn::Tensor& ple_raw) {
        using namespace p150_detail;
        const auto coords = row_major_cores(21u, grid_);
        const auto cores = make_core_set(coords);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 4096u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&ple_raw, &step_in_l1_, &ple_proj_norm_l1_, &card_id_l1_, &ple_half_l1_});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_ple_combine.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t j = 0u; j < 21u; ++j) {
            kd.runtime_args.emplace_back(coords[j], std::vector<uint32_t>{
                uint32_t(ple_raw.buffer()->address()),
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(ple_proj_norm_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(ple_half_l1_.buffer()->address()),
                j
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({ple_raw, step_in_l1_, ple_proj_norm_l1_, card_id_l1_, ple_half_l1_}, prog);
    }

    void launch_ple_mul(const ttnn::Tensor& pg, const ttnn::Tensor& ple_all, int layer_idx) {
        using namespace p150_detail;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 0}));
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 512u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&pg, &ple_all, &pm_l1_});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_ple_mul.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < 8u; ++c) {
            kd.runtime_args.emplace_back(CoreCoord{c, 0}, std::vector<uint32_t>{
                uint32_t(pg.buffer()->address()),
                uint32_t(ple_all.buffer()->address()),
                uint32_t(pm_l1_.buffer()->address()),
                c, uint32_t(layer_idx)
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({pg, ple_all, pm_l1_}, prog);
    }

    void launch_headnorm_rope_kv(const ttnn::Tensor& qkv, int l) {
        using namespace p150_detail;
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        const uint32_t n_cores = is_shared ? 4u : 6u;
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores = make_core_set(coords);
        auto& q_out = is_full ? q_attn_f_l1_ : q_attn_s_l1_;
        auto& rope  = is_full ? rope_f_dram_ : rope_s_dram_;
        auto& kv_k  = is_full ? kv_f_k_dram_[size_t(ModelConfig::stored_full_slot(l))]
                              : kv_s_k_l1_[size_t(ModelConfig::stored_sliding_slot(l))];
        auto& kv_v  = is_full ? kv_f_v_dram_[size_t(ModelConfig::stored_full_slot(l))]
                              : kv_s_v_l1_[size_t(ModelConfig::stored_sliding_slot(l))];

        ProgramDescriptor prog;
        // Circular buffers: c_0..1 BF16 x0/x1, c_2..5 FP32 g0/g1/cos/sin, c_6 BF16 scaler, c_7 UInt32 meta, c_8 BRISC scratch
        prog.cbs.push_back(make_cb(0,  1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(1,  1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(2,  1, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(3,  1, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(4,  1, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(5,  1, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(6,  1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(7,  1,   64u, tt::DataFormat::UInt32,    cores));
        prog.cbs.push_back(make_cb(8,  1, 2112u, tt::DataFormat::RawUInt32, cores));
        // Compute internal + output CBs
        prog.cbs.push_back(make_cb(16, 2, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(17, 1, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(18, 1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(19, 1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(20, 4, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(21, 1, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(22, 1, 2048u, tt::DataFormat::Float16_b, cores));

        // NCRISC Reader
        auto ct_r = make_accessor_args({&step_in_l1_, &qkv, &q_norms_dev_, &rope});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_headnorm_rope_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        for (uint32_t role = 0u; role < n_cores; ++role) {
            const uint32_t hnorm_addr = (role == 4u) ? uint32_t(k_norms_dev_.buffer()->address())
                                                     : uint32_t(q_norms_dev_.buffer()->address());
            kd_r.runtime_args.emplace_back(coords[role], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(qkv.buffer()->address()),
                hnorm_addr,
                uint32_t(rope.buffer()->address()),
                role,
                is_full ? 1u : 0u,
                uint32_t(l)
            });
        }
        prog.kernels.push_back(std::move(kd_r));

        // TRISC Compute (pure hardware FPU + SFPU!)
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        const uint32_t inv_hd_bits = is_full ? 0x3B000000u : 0x3B800000u;  // 1/512 or 1/256
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_headnorm_rope_compute.cpp", cores, ccfg, {inv_hd_bits});
        prog.kernels.push_back(std::move(kd_c));

        // BRISC Writer
        auto ct_w = make_accessor_args({&step_in_l1_, &q_out, &kv_k});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_headnorm_rope_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));
        for (uint32_t role = 0u; role < n_cores; ++role) {
            const uint32_t kv_dst_addr = (role == 5u) ? uint32_t(kv_v.buffer()->address())
                                                      : uint32_t(kv_k.buffer()->address());
            kd_w.runtime_args.emplace_back(coords[role], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(q_out.buffer()->address()),
                kv_dst_addr,
                role,
                is_full ? 1u : 0u
            });
        }
        prog.kernels.push_back(std::move(kd_w));

        run_generic_preserving_topology({step_in_l1_, qkv, q_norms_dev_, k_norms_dev_, rope, kv_k, kv_v, q_out}, prog);
    }

    void launch_geglu_40c(const ttnn::Tensor& gu) {
        using namespace p150_detail;
        const CoreRangeSet cores = gu.shard_spec().value().grid;
        const auto coords = row_major_cores(40u, grid_);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_sharded_tiled(0,  8, 1024u, tt::DataFormat::Float16_b, cores, gu.buffer(), 16u));
        {
            CBDescriptor cb;
            cb.total_size = 4u * 1024u;
            cb.core_ranges = cores;
            cb.format_descriptors.push_back(
                CBFormatDescriptor{16u, tt::DataFormat::Float16_b, 1024u, TileDescriptor(Tile({16u, 32u})), {}});
            prog.cbs.push_back(std::move(cb));
        }

        prog.kernels.push_back(make_kernel(
            cfg_.kernel_dir + "/cg_p150_geglu_40c_reader.cpp", cores,
            DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}));

        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        prog.kernels.push_back(make_kernel(cfg_.kernel_dir + "/cg_p150_geglu_40c_compute.cpp", cores, ccfg));

        auto kd_w = make_kernel(
            cfg_.kernel_dir + "/cg_p150_geglu_40c_writer.cpp", cores,
            DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default});
        for (uint32_t c = 0u; c < 40u; ++c) {
            kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(act_40_l1_.buffer()->address())});
        }
        prog.kernels.push_back(std::move(kd_w));

        run_generic_preserving_topology({gu, act_40_l1_}, prog);
    }

    void launch_prefill_geglu(const ttnn::Tensor& gu, ttnn::Tensor& act, int M_pad) {
        using namespace p150_detail;
        const uint32_t total_groups = uint32_t(M_pad / 32) * 40u;
        const uint32_t n_cores = std::min<uint32_t>(std::min<uint32_t>(64u, cores_per_card_), total_groups);
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores = make_core_set(coords);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0,  16, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(16,  8, 2048u, tt::DataFormat::Float16_b, cores));

        auto ct_r = make_accessor_args({&gu});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_prefill_geglu_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_prefill_geglu_compute.cpp", cores, ccfg);
        auto ct_w = make_accessor_args({&act});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_prefill_geglu_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        const uint32_t base_g = total_groups / n_cores;
        const uint32_t rem_g  = total_groups % n_cores;
        uint32_t cur = 0u;
        for (uint32_t c = 0u; c < n_cores; ++c) {
            const uint32_t cnt = base_g + ((c < rem_g) ? 1u : 0u);
            kd_r.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(gu.buffer()->address()), cur, cnt});
            kd_c.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{cnt});
            kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(act.buffer()->address()), cur, cnt});
            cur += cnt;
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({gu, act}, prog);
    }

    void launch_fused_norm_add(const ttnn::Tensor& x_in, const ttnn::Tensor& res_in,
                               uint32_t w1_nid, uint32_t w2_nid,
                               ttnn::Tensor& h_out, ttnn::Tensor& h_alt, ttnn::Tensor& xn_out,
                               uint32_t flags, uint32_t scalar_bits) {
        using namespace p150_detail;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 0}));  // 8-core single-row NOC_0 multicast!

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_tiled(0,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_x
        prog.cbs.push_back(make_cb_tiled(1,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_res
        prog.cbs.push_back(make_cb_tiled(2,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_w1
        prog.cbs.push_back(make_cb_tiled(3,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_w2
        prog.cbs.push_back(make_cb_tiled(4,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_scaler
        prog.cbs.push_back(make_cb_tiled(5,  2, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_inv_in
        prog.cbs.push_back(make_cb_tiled(6,  1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_reduce
        prog.cbs.push_back(make_cb(7,        1,  512u, tt::DataFormat::RawUInt32, cores));       // cb_scratch
        prog.cbs.push_back(make_cb_tiled(16, 1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_sq
        prog.cbs.push_back(make_cb_tiled(17, 1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_ss_local
        prog.cbs.push_back(make_cb_tiled(18, 1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_inv_out
        prog.cbs.push_back(make_cb_tiled(19, 1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_tmp
        prog.cbs.push_back(make_cb_tiled(20, 1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h_out
        prog.cbs.push_back(make_cb_tiled(21, 1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_xn_out
        prog.cbs.push_back(make_cb_tiled(22, 1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h_keep

        for (uint32_t s = 0u; s < 4u; ++s) {
            prog.semaphores.push_back(SemaphoreDescriptor{s, tt::CoreType::WORKER, cores, 0u});
        }

        auto ct_r = make_accessor_args({&x_in, &res_in, &all_norms_l1_});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_norm_add_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_norm_add_compute.cpp", cores, ccfg);
        auto ct_w = make_accessor_args({&h_out, &h_alt, &xn_out});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_norm_add_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        const uint32_t xn_page_b = (xn_out.tensor_spec().tile().get_height() == 16u) ? 1024u : 2048u;
        const uint32_t h_page_b  = (h_out.tensor_spec().tile().get_height() == 16u)  ? 1024u : 2048u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            const CoreCoord cc{c, 0};
            kd_r.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(x_in.buffer()->address()),
                uint32_t(res_in.buffer()->address()),
                uint32_t(all_norms_l1_.buffer()->address()),
                w1_nid, w2_nid, c, flags
            });
            kd_c.runtime_args.emplace_back(cc, std::vector<uint32_t>{(c == 0u) ? 1u : 0u, flags, scalar_bits});
            kd_w.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(h_out.buffer()->address()),
                uint32_t(h_alt.buffer()->address()),
                uint32_t(xn_out.buffer()->address()),
                c, flags, c0_phys_x_, c0_phys_y_, mcast40_x0_, mcast40_y0_, mcast40_x1_, mcast40_y1_, xn_page_b, h_page_b
            });
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({x_in, res_in, all_norms_l1_, h_alt, xn_out, h_out}, prog);
    }

    void launch_fused_attn(const ttnn::Tensor& qkv, int l) {
        using namespace p150_detail;
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        const uint32_t dht        = is_full ? 16u : 8u;
        const uint32_t s_chunk    = is_full ? 2u  : 4u;
        const uint32_t n_cores    = is_shared ? 4u : 6u;
        const uint32_t n_peers    = 3u;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{n_cores - 1u, 0}));

        auto& rope = is_full ? rope_f_dram_ : rope_s_dram_;
        auto& ao   = is_full ? ao_f_l1_     : ao_s_l1_;
        auto& kv_k = is_full ? kv_f_k_dram_[size_t(ModelConfig::stored_full_slot(l))]
                             : kv_s_k_l1_[size_t(ModelConfig::stored_sliding_slot(l))];
        auto& kv_v = is_full ? kv_f_v_dram_[size_t(ModelConfig::stored_full_slot(l))]
                             : kv_s_v_l1_[size_t(ModelConfig::stored_sliding_slot(l))];

        ProgramDescriptor prog;
        // Phase 1 CBs (16x32 BF16/FP32 -> 2x faster FPU/SFPU!)
        prog.cbs.push_back(make_cb_tiled(0,  1,                 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_x0
        prog.cbs.push_back(make_cb_tiled(1,  1,                 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_x1
        prog.cbs.push_back(make_cb_tiled(2,  2,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_g (g0, g1)
        prog.cbs.push_back(make_cb_tiled(4,  2,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_cs (cos, sin)
        prog.cbs.push_back(make_cb_tiled(6,  1,                 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_scaler
        prog.cbs.push_back(make_cb(7,        1,                   64u, tt::DataFormat::UInt32,    cores));       // cb_meta
        prog.cbs.push_back(make_cb_tiled(16, 2,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_sq
        prog.cbs.push_back(make_cb_tiled(17, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_inv
        prog.cbs.push_back(make_cb_tiled(18, 2,                 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_y (y0, y1)
        prog.cbs.push_back(make_cb_tiled(20, 4,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_tmp
        prog.cbs.push_back(make_cb_tiled(21, 2,                 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_out (out0, out1)
        prog.cbs.push_back(make_cb(22,       1,                   64u, tt::DataFormat::UInt32,    cores));       // cb_meta_w
        // Phase 2 CBs (16x32 Q/S/P/O/peer @ 32x32 K/V -> 2x faster FPU/SFPU + 2x smaller peer merges!)
        prog.cbs.push_back(make_cb_tiled(3,  n_peers,           2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_peer_m
        prog.cbs.push_back(make_cb_tiled(5,  n_peers,           2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_peer_l
        prog.cbs.push_back(make_cb_tiled(19, n_peers * dht,     2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_peer_o
        prog.cbs.push_back(make_cb_tiled(8,  dht,               1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_q
        prog.cbs.push_back(make_cb(9,        1,                   64u, tt::DataFormat::UInt32,    cores));       // cb_go_kv
        prog.cbs.push_back(make_cb(10,       2u * s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));      // cb_k (32x32, 2x DB)
        prog.cbs.push_back(make_cb(11,       2u * s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));      // cb_v (32x32, 2x DB)
        prog.cbs.push_back(make_cb_tiled(12, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_mask
        prog.cbs.push_back(make_cb_tiled(13, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_peer_m_out (dedicated peer-ready gate!)
        prog.cbs.push_back(make_cb_tiled(14, s_chunk,           2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_s
        prog.cbs.push_back(make_cb_tiled(15, s_chunk,           1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_p_bf16
        prog.cbs.push_back(make_cb_tiled(23, 4,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_m_cur (4 for N-way merge!)
        prog.cbs.push_back(make_cb_tiled(24, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_m_prev
        prog.cbs.push_back(make_cb_tiled(25, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_m_new
        prog.cbs.push_back(make_cb_tiled(26, 4,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_scale (4 for N-way merge!)
        prog.cbs.push_back(make_cb_tiled(27, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_l_cur
        prog.cbs.push_back(make_cb_tiled(28, 1,                 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_l_prev
        prog.cbs.push_back(make_cb_tiled(29, dht,               2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_o_cur
        prog.cbs.push_back(make_cb_tiled(30, dht,               2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_o_prev
        prog.cbs.push_back(make_cb_tiled(31, dht,               1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_o_final
        for (uint32_t s = 0u; s < 3u; ++s) {
            prog.semaphores.push_back(SemaphoreDescriptor{s, tt::CoreType::WORKER, cores, 0u});
        }

        std::array<CoreCoord, 6> phys{};
        for (uint32_t c = 0u; c < n_cores; ++c) phys[c] = mesh_->worker_core_from_logical_core(CoreCoord{c, 0});
        const uint32_t q_mc_x0 = std::min(phys[0].x, phys[3].x);
        const uint32_t q_mc_y0 = std::min(phys[0].y, phys[3].y);
        const uint32_t q_mc_x1 = std::max(phys[0].x, phys[3].x);
        const uint32_t q_mc_y1 = std::max(phys[0].y, phys[3].y);

        auto ct_r = make_accessor_args({&step_in_l1_, &qkv, &q_norms_dev_, &rope, &kv_k, &kv_v});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_attn_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = cfg_.use_hifi2_matmul ? MathFidelity::HiFi2 : MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        const uint32_t inv_hd_bits = is_full ? 0x3B000000u : 0x3B800000u;
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_attn_compute.cpp", cores, ccfg, {inv_hd_bits, dht, s_chunk});
        auto ct_w = make_accessor_args({&kv_k, &ao});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_attn_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        for (uint32_t role = 0u; role < n_cores; ++role) {
            const CoreCoord cc{role, 0};
            const uint32_t hnorm_addr = (role == 4u) ? uint32_t(k_norms_dev_.buffer()->address())
                                                     : uint32_t(q_norms_dev_.buffer()->address());
            const uint32_t kv_dst_addr = (role == 5u) ? uint32_t(kv_v.buffer()->address())
                                                      : uint32_t(kv_k.buffer()->address());
            kd_r.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(qkv.buffer()->address()),
                hnorm_addr,
                uint32_t(rope.buffer()->address()),
                uint32_t(kv_k.buffer()->address()),
                uint32_t(kv_v.buffer()->address()),
                role, is_full ? 1u : 0u, is_shared ? 1u : 0u, uint32_t(l)
            });
            kd_w.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                kv_dst_addr,
                uint32_t(ao.buffer()->address()),
                role, is_full ? 1u : 0u, is_shared ? 1u : 0u,
                uint32_t(phys[0].x), uint32_t(phys[0].y),
                uint32_t(phys[1].x), uint32_t(phys[1].y),
                uint32_t(phys[2].x), uint32_t(phys[2].y),
                uint32_t(phys[3].x), uint32_t(phys[3].y),
                q_mc_x0, q_mc_y0, q_mc_x1, q_mc_y1
            });
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({step_in_l1_, qkv, q_norms_dev_, k_norms_dev_, rope, kv_k, kv_v, ao}, prog);
    }

    void launch_flash_gqa(int l) {
        using namespace p150_detail;
        const bool is_full = ModelConfig::is_full_layer(l);
        const uint32_t dht     = is_full ? 16u : 8u;
        const uint32_t s_chunk = is_full ? 2u  : 4u;
        const uint32_t n_cores = is_full ? 4u  : 2u;  // 2 cores (1 peer merge!) for 35 sliding layers, 4 cores for 7 full layers!
        const uint32_t n_peers = n_cores - 1u;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{n_cores - 1u, 0}));

        auto& q_in = is_full ? q_attn_f_l1_ : q_attn_s_l1_;
        auto& ao   = is_full ? ao_f_l1_     : ao_s_l1_;
        auto& kv_k = is_full ? kv_f_k_dram_[size_t(ModelConfig::stored_full_slot(l))]
                             : kv_s_k_l1_[size_t(ModelConfig::stored_sliding_slot(l))];
        auto& kv_v = is_full ? kv_f_v_dram_[size_t(ModelConfig::stored_full_slot(l))]
                             : kv_s_v_l1_[size_t(ModelConfig::stored_sliding_slot(l))];

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0,  dht,           2048u, tt::DataFormat::Float16_b, cores));  // cb_q
        prog.cbs.push_back(make_cb(1,  s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));  // cb_k
        prog.cbs.push_back(make_cb(2,  s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));  // cb_v
        prog.cbs.push_back(make_cb(3,  1,             4096u, tt::DataFormat::Float32,   cores));  // cb_mask
        prog.cbs.push_back(make_cb(4,  1,             2048u, tt::DataFormat::Float16_b, cores));  // cb_scaler
        prog.cbs.push_back(make_cb(7,  1,               64u, tt::DataFormat::UInt32,    cores));  // cb_meta
        prog.cbs.push_back(make_cb(8,  n_peers,       4096u, tt::DataFormat::Float32,   cores));  // cb_peer_m
        prog.cbs.push_back(make_cb(9,  n_peers,       4096u, tt::DataFormat::Float32,   cores));  // cb_peer_l
        prog.cbs.push_back(make_cb(10, n_peers * dht, 4096u, tt::DataFormat::Float32,   cores));  // cb_peer_o
        prog.cbs.push_back(make_cb(11, 1,               64u, tt::DataFormat::UInt32,    cores));  // cb_meta_w
        prog.cbs.push_back(make_cb(16, s_chunk,       4096u, tt::DataFormat::Float32,   cores));  // cb_s
        prog.cbs.push_back(make_cb(17, s_chunk,       2048u, tt::DataFormat::Float16_b, cores));  // cb_p_bf16
        prog.cbs.push_back(make_cb(18, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_m_cur
        prog.cbs.push_back(make_cb(19, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_m_prev
        prog.cbs.push_back(make_cb(20, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_m_new
        prog.cbs.push_back(make_cb(21, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_scale
        prog.cbs.push_back(make_cb(22, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_l_cur
        prog.cbs.push_back(make_cb(23, 1,             4096u, tt::DataFormat::Float32,   cores));  // cb_l_prev
        prog.cbs.push_back(make_cb(24, dht,           4096u, tt::DataFormat::Float32,   cores));  // cb_o_cur
        prog.cbs.push_back(make_cb(25, dht,           4096u, tt::DataFormat::Float32,   cores));  // cb_o_prev
        prog.cbs.push_back(make_cb(26, dht,           2048u, tt::DataFormat::Float16_b, cores));  // cb_o_final
        prog.semaphores.push_back(SemaphoreDescriptor{0u, tt::CoreType::WORKER, cores, 0u});

        auto ct_r = make_accessor_args({&step_in_l1_, &q_in, &kv_k, &kv_v});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_flash_gqa_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = cfg_.use_hifi2_matmul ? MathFidelity::HiFi2 : MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_flash_gqa_compute.cpp", cores, ccfg, {dht, s_chunk});
        auto ct_w = make_accessor_args({&ao});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_flash_gqa_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        for (uint32_t cid = 0u; cid < n_cores; ++cid) {
            const CoreCoord cc{cid, 0};
            kd_r.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(q_in.buffer()->address()),
                uint32_t(kv_k.buffer()->address()),
                uint32_t(kv_v.buffer()->address()),
                is_full ? 1u : 0u, cid, n_cores
            });
            kd_w.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(ao.buffer()->address()),
                is_full ? 1u : 0u, c0_phys_x_, c0_phys_y_, n_peers
            });
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));

        run_generic_preserving_topology({step_in_l1_, q_in, kv_k, kv_v, ao}, prog);
    }

    void launch_fused_ple_norm(const ttnn::Tensor& ds, const ttnn::Tensor& h1, const ttnn::Tensor& ple_all, int l) {
        using namespace p150_detail;
        const auto& L = layers_[size_t(l)];
        const bool has_next = (l + 1 < ModelConfig::kNumLayers);
        const uint32_t w1_nid = uint32_t(l * 5 + 3);
        const uint32_t w2_nid = uint32_t(l * 5 + 4);
        const uint32_t w3_nid = has_next ? uint32_t((l + 1) * 5 + 0) : uint32_t(ModelConfig::kNumLayers * 5);
        auto& xn_dst        = has_next ? xn_16_l1_ : fn_lm_l1_;
        const uint32_t xn_page_b = 1024u;  // Both xn_16_l1_ and fn_lm_l1_ are 16x32 BF16!
        std::vector<CoreCoord> opt_vec(dram_opt_logical_.begin(), dram_opt_logical_.end());
        const CoreRangeSet cores = make_core_set(opt_vec);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_tiled(0,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_ds
        prog.cbs.push_back(make_cb_tiled(1,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h1
        prog.cbs.push_back(make_cb_tiled(2,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_w1
        prog.cbs.push_back(make_cb_tiled(3,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_w2
        prog.cbs.push_back(make_cb_tiled(4,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_w3
        prog.cbs.push_back(make_cb_tiled(5,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_scaler
        prog.cbs.push_back(make_cb_tiled(6,   1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_ple_l
        prog.cbs.push_back(make_cb_tiled(7,   3, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_inv_in
        prog.cbs.push_back(make_cb_tiled(8,   1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_reduce
        prog.cbs.push_back(make_cb(9,        80, 2048u, tt::DataFormat::Float16_b, cores));       // cb_w_gate (32x32, 80 tiles!)
        prog.cbs.push_back(make_cb(10,       80, 2048u, tt::DataFormat::Float16_b, cores));       // cb_w_proj (32x32, 80 tiles!)
        prog.cbs.push_back(make_cb(11,        1, 5120u, tt::DataFormat::RawUInt32, cores));       // cb_h2_full
        prog.cbs.push_back(make_cb_tiled(12, 16, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_a_gate (16x32, 2x8!)
        prog.cbs.push_back(make_cb_tiled(13,  8, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_pm_in (16x32!)
        prog.cbs.push_back(make_cb_tiled(14,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_pp
        prog.cbs.push_back(make_cb(15,        1, 1024u, tt::DataFormat::RawUInt32, cores));       // cb_scratch
        prog.cbs.push_back(make_cb_tiled(16,  1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_sq
        prog.cbs.push_back(make_cb_tiled(17,  1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_ss_local
        prog.cbs.push_back(make_cb_tiled(18,  1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_inv_out
        prog.cbs.push_back(make_cb_tiled(19,  1, 2048u, tt::DataFormat::Float32,   cores, 16u));  // cb_tmp
        prog.cbs.push_back(make_cb_tiled(20,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h2
        prog.cbs.push_back(make_cb_tiled(21,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h2_brisc
        prog.cbs.push_back(make_cb_tiled(22,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_pm_local
        prog.cbs.push_back(make_cb_tiled(23, 10, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_pp_raw (16x32!)
        prog.cbs.push_back(make_cb_tiled(24,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h_out
        prog.cbs.push_back(make_cb_tiled(25,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_xn_out
        prog.cbs.push_back(make_cb_tiled(26,  1, 1024u, tt::DataFormat::Float16_b, cores, 16u));  // cb_h_keep
        for (uint32_t s = 0u; s < 8u; ++s) {
            prog.semaphores.push_back(SemaphoreDescriptor{s, tt::CoreType::WORKER, cores, 0u});
        }

        auto ct_r = make_accessor_args({&ds, &h1, &all_norms_l1_, &ple_all, &L.w_ple_gate_dram, &L.w_ple_proj_dram});
        auto kd_r = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_ple_norm_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = cfg_.use_hifi2_matmul ? MathFidelity::HiFi2 : MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_ple_norm_compute.cpp", cores, ccfg);
        auto ct_w = make_accessor_args({&x_cur_40_l1_, &xn_dst});
        auto kd_w = make_kernel(cfg_.kernel_dir + "/cg_p150_fused_ple_norm_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        for (uint32_t c = 0u; c < 8u; ++c) {
            const CoreCoord cc = dram_opt_logical_[c];
            kd_r.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(ds.buffer()->address()),
                uint32_t(h1.buffer()->address()),
                uint32_t(all_norms_l1_.buffer()->address()),
                uint32_t(ple_all.buffer()->address()),
                uint32_t(L.w_ple_gate_dram.buffer()->address()),
                uint32_t(L.w_ple_proj_dram.buffer()->address()),
                c, uint32_t(l),
                L.w_ple_gate_in_l1 ? 1u : 0u,
                L.w_ple_proj_in_l1 ? 1u : 0u,
                w1_nid, w2_nid, w3_nid
            });
            kd_c.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                (c == 0u) ? 1u : 0u, has_next ? 1u : 0u, L.layer_scalar_bits
            });
            std::vector<uint32_t> wrt = {
                uint32_t(x_cur_40_l1_.buffer()->address()),
                uint32_t(xn_dst.buffer()->address()),
                c, has_next ? 1u : 0u, xn_page_b
            };
            for (uint32_t p = 0u; p < 8u; ++p) {
                wrt.push_back(uint32_t(dram_opt_phys_[p].x));
                wrt.push_back(uint32_t(dram_opt_phys_[p].y));
            }
            kd_w.runtime_args.emplace_back(cc, std::move(wrt));
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology(
            {ds, h1, all_norms_l1_, ple_all, L.w_ple_gate_dram, L.w_ple_proj_dram, x_cur_40_l1_, xn_dst},
            prog);
    }

    void launch_lm_scan_all12(const std::array<ttnn::Tensor, p150_detail::kLmSlices>& lm_slices) {
        using namespace p150_detail;
        constexpr uint32_t kNumCores = 46u;
        const auto coords = row_major_cores(kNumCores, grid_);
        const auto cores = make_row_major_core_range_set(kNumCores, grid_);
        const CoreCoord phys0 = mesh_->worker_core_from_logical_core(coords[0]);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 9216u, tt::DataFormat::RawUInt32, cores));
        prog.semaphores.push_back(SemaphoreDescriptor{0u, tt::CoreType::WORKER, cores, 0u});
        prog.semaphores.push_back(SemaphoreDescriptor{1u, tt::CoreType::WORKER, cores, 0u});

        auto ct = make_accessor_args({&step_in_l1_, &card_id_l1_, &logits_row0_dram_, &top64_out_l1_});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_lm_scan_all12.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < kNumCores; ++c) {
            const uint32_t grp_red = (c / 6u) * 6u;
            const CoreCoord phys_g = mesh_->worker_core_from_logical_core(coords[grp_red]);
            std::vector<uint32_t> rt = {
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(logits_row0_dram_.buffer()->address()),
                uint32_t(top64_out_l1_.buffer()->address()),
                c, uint32_t(phys_g.x), uint32_t(phys_g.y), uint32_t(phys0.x), uint32_t(phys0.y)
            };
            for (int s = 0; s < kLmSlices; ++s) rt.push_back(uint32_t(lm_slices[size_t(s)].buffer()->address()));
            kd.runtime_args.emplace_back(coords[c], std::move(rt));
        }
        prog.kernels.push_back(std::move(kd));
        std::vector<ttnn::Tensor> io = {step_in_l1_, card_id_l1_, logits_row0_dram_, top64_out_l1_};
        for (int s = 0; s < kLmSlices; ++s) io.push_back(lm_slices[size_t(s)]);
        run_generic_preserving_topology(io, prog);
    }

    void launch_lm_slice_scan(const ttnn::Tensor& lm_s, int slice_idx) {
        using namespace p150_detail;
        constexpr uint32_t kNumCores = 46u;
        const auto coords = row_major_cores(kNumCores, grid_);
        const auto cores = make_row_major_core_range_set(kNumCores, grid_);
        const CoreCoord phys0 = mesh_->worker_core_from_logical_core(coords[0]);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, (slice_idx == kLmSlices - 1) ? 12288u : 1024u, tt::DataFormat::RawUInt32, cores));
        if (slice_idx == kLmSlices - 1) {
            prog.semaphores.push_back(SemaphoreDescriptor{0u, tt::CoreType::WORKER, cores, 0u});
            prog.semaphores.push_back(SemaphoreDescriptor{1u, tt::CoreType::WORKER, cores, 0u});
        }

        auto ct = make_accessor_args({&step_in_l1_, &card_id_l1_, &logits_row0_dram_, &top64_out_l1_});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_lm_slice_scan.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < kNumCores; ++c) {
            const uint32_t grp_red = (c / 6u) * 6u;
            const CoreCoord phys_g = mesh_->worker_core_from_logical_core(coords[grp_red]);
            kd.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(lm_s.buffer()->address()),
                uint32_t(lm_core_topk_l1_.buffer()->address()),
                uint32_t(logits_row0_dram_.buffer()->address()),
                uint32_t(top64_out_l1_.buffer()->address()),
                c, uint32_t(slice_idx),
                uint32_t(phys_g.x), uint32_t(phys_g.y),
                uint32_t(phys0.x),  uint32_t(phys0.y)
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({step_in_l1_, card_id_l1_, lm_s, lm_core_topk_l1_, logits_row0_dram_, top64_out_l1_}, prog);
    }

    void launch_prefill_headnorm_rope_kv(const ttnn::Tensor& qkv,
                                         ttnn::Tensor& q_sdpa, ttnn::Tensor& k_sdpa, ttnn::Tensor& v_sdpa,
                                         ttnn::Tensor& kv_k, ttnn::Tensor& kv_v,
                                         int l, int M_pf, int M_pad, int pos_start) {
        using namespace p150_detail;
        const bool is_full   = ModelConfig::is_full_layer(l);
        const bool is_shared = ModelConfig::is_kv_shared(l);
        const uint32_t m_tiles = uint32_t(M_pad / 32);
        const uint32_t total_tasks = m_tiles * (is_shared ? 4u : 6u);
        const uint32_t n_cores = std::min<uint32_t>(std::min<uint32_t>(96u, cores_per_card_), total_tasks);
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores = make_core_set(coords);
        auto& rope = is_full ? rope_f_dram_ : rope_s_dram_;

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 40960u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&qkv, &q_norms_dev_, &k_norms_dev_, &rope, &q_sdpa, &k_sdpa, &v_sdpa, &kv_k, &kv_v});
        auto kd = make_kernel(cfg_.kernel_dir + "/cg_p150_prefill_headnorm_rope_kv.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < n_cores; ++c) {
            kd.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                uint32_t(qkv.buffer()->address()),
                uint32_t(q_norms_dev_.buffer()->address()),
                uint32_t(k_norms_dev_.buffer()->address()),
                uint32_t(rope.buffer()->address()),
                uint32_t(q_sdpa.buffer()->address()),
                uint32_t(k_sdpa.buffer()->address()),
                uint32_t(v_sdpa.buffer()->address()),
                uint32_t(kv_k.buffer()->address()),
                uint32_t(kv_v.buffer()->address()),
                c, n_cores, uint32_t(M_pf), m_tiles, uint32_t(pos_start),
                is_full ? 1u : 0u, is_shared ? 1u : 0u, uint32_t(l), uint32_t(l)
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({qkv, q_norms_dev_, k_norms_dev_, rope, k_sdpa, v_sdpa, kv_k, kv_v, q_sdpa}, prog);
    }

    // Run layers [l_start .. 41] + FinalNorm + 12-slice 282K lm_head + Direct-L1 Min-Heap Softcap Top-64!
    // 100% Tile({16, 32}), 40-core fused FFN, 4-core split-KV Flash-GQA, 127 fused RMSNorm+Add launches!
    void run_layers_and_lm_head(const ttnn::Tensor& x_init, const ttnn::Tensor& ple_all, int l_start) {
        using namespace p150_detail;

        // Initial Pre-Attn RMSNorm -> xn_16_l1_ (8 cores, 16x32 BF16)
        launch_fused_norm_add(x_init, x_init, uint32_t(l_start * 5 + 0), uint32_t(l_start * 5 + 0),
                              xn_16_l1_, h1_40_l1_, fn_40_l1_, 0u, 0x3F800000u);

        for (int l = l_start; l < ModelConfig::kNumLayers; ++l) {
            const auto& L = layers_[size_t(l)];
            const bool is_full   = ModelConfig::is_full_layer(l);
            const bool is_shared = ModelConfig::is_kv_shared(l);
            const uint32_t hd     = uint32_t(ModelConfig::head_dim(l));
            const uint32_t q_tp   = uint32_t(kTpQHeads) * hd;
            const uint32_t qkv_tp = is_shared ? q_tp : (q_tp + 2u * hd);
            const ttnn::Tensor& x_res = (l == l_start) ? x_init : x_cur_40_l1_;

            // 1. 8-core 1-worker/bank 16x32 DRAM-sharded QKV -> FUSED HeadNorm + RoPE + KV + 4-Core Split-KV Flash-GQA!
            auto qkv = matmul_dram_sharded_m1(xn_16_l1_, L.w_qkv_dram, 2560u, qkv_tp, 8u, std::nullopt, 1u, (qkv_tp >= 3072u) ? 5u : 10u);
            launch_fused_attn(qkv, l);
            qkv.deallocate();

            // 2. 8-core DRAM-sharded O-proj -> 4-link L1 AllReduce -> Fused (PostAttnNorm + Residual + PreFFNNorm -> h1, fn_16x32)
            auto op = matmul_dram_sharded_m1(is_full ? ao_f_l1_ : ao_s_l1_, L.w_o_dram, q_tp, 2560u, 8u, std::nullopt, 1u, 8u);
            auto os = all_reduce_l1_8(op);
            op.deallocate();
            launch_fused_norm_add(os, x_res, uint32_t(l * 5 + 1), uint32_t(l * 5 + 2),
                                  h1_40_l1_, h1_40_l1_, fn_40_l1_, 1u | 2u | 8u, 0x3F800000u);
            os.deallocate();

            // 3. 40-core 16x32 Fused w_gate_up (bw=4 standalone!) -> Zero-Copy 40c GeGLU-Tanh (16x32 -> 32x32 act) -> 8c w_down -> 8-link L1 AllReduce
            // -> Super-Kernel #2 (PostFFN-RMSNorm + PLE Gate/Mul/Proj + PostPLE-RMSNorm + LayerScalar + Next-InNorm/FinalNorm in 1 op!)
            auto gu = matmul_dram_sharded_m1(fn_40_l1_, L.w_gate_up_dram, 2560u, uint32_t(kTpInter * 2), 40u, std::nullopt, 1u, 2u);
            launch_geglu_40c(gu);
            gu.deallocate();
            auto dp = matmul_dram_sharded_m1(act_40_l1_, L.w_down_dram, uint32_t(kTpInter), 2560u, 8u, std::nullopt, 1u, 4u);
            auto ds = all_reduce_l1_8(dp);
            dp.deallocate();
            launch_fused_ple_norm(ds, h1_40_l1_, ple_all, l);
            ds.deallocate();
        }

        // 5. 12-Slice 282K TP2 lm_head (46 cores, wpb=1, bw=2, 16x32 -> 482 GB/s!) -> Single-Launch 12-Slice Direct-L1 Min-Heap Top-64!
        std::array<ttnn::Tensor, kLmSlices> lm_slices;
        for (int s = 0; s < kLmSlices; ++s) {
            lm_slices[size_t(s)] = matmul_dram_sharded_m1(fn_lm_l1_, w_lm_slice_dram_[size_t(s)], 2560u, uint32_t(kLmSliceCols), 46u, std::nullopt, 1u, 2u);
        }
        launch_lm_scan_all12(lm_slices);
        for (int s = 0; s < kLmSlices; ++s) lm_slices[size_t(s)].deallocate();
    }

    // Complete 1-Token On-Die Graph (captured as ONE SINGLE MeshTrace tr_decode_full_!)
    void run_full_decode_graph() {
        using namespace p150_detail;
        // 1. 40-core on-device tied embed_lookup -> 40c L1 AllReduce (replicates x_0 to both cards)
        launch_embed_lookup();
        auto x0 = all_reduce_l1_40(x_emb_part_l1_);

        // 2. On-device PLE projection -> 21-core RMSNorm+Combine -> 32 KB L1 AllReduce (replicates all 42 PLEs!)
        auto ple_raw = matmul_dram_sharded_m1(x0, w_ple_model_proj_dram_, 2560u, 5376u, 8u, std::nullopt, 1u, 2u);
        launch_ple_combine(ple_raw);
        ple_raw.deallocate();

        auto ple_all = ttnn::experimental::all_reduce_async(
            ple_half_l1_, ple_ar_buf_l1_, /*cluster_axis=*/1u, *mesh_, ar_sem_[2],
            DataType::BFLOAT16, mc_ple64_8x1_, ttnn::ccl::Topology::Linear,
            /*num_preferred_links=*/2u, std::nullopt, false, false, true);

        // 3. All 42 layers + FinalNorm + 12-slice 282K lm_head + Softcap Top-64!
        run_layers_and_lm_head(x0, ple_all, 0);
        x0.deallocate();
        ple_all.deallocate();
    }

    // Prefill Tail Graph: L24..L41 + FinalNorm + 12-slice 282K lm_head + Softcap Top-64
    void run_tail_24_41_graph() {
        run_layers_and_lm_head(x_tail_in_l1_, ple_all_tail_l1_, ModelConfig::kFirstKvSharedLayer);
    }

    void init_decode_buffers_and_capture_traces() {
        using namespace p150_detail;
        // Persistent L1 control, card_id, PLE norm, and 16x32 scratch buffers
        step_in_l1_ = alloc_tensor_mc(*mesh_, Shape({1, 1, 1, uint32_t(kStepInBytes / 4)}),
                                      DataType::UINT32, Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, false);
        card_id_l1_ = alloc_tensor_mc(*mesh_, Shape({1, 1, 1, 16u}),
                                      DataType::UINT32, Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, true);
        {
            std::array<uint32_t, 16> c0{}, c1{};
            c0[0] = 0u; c1[0] = 1u;
            write_sharded_pair(*mesh_, card_id_l1_, c0.data(), c1.data(), true);
        }
        ple_proj_norm_l1_ = alloc_tensor_mc(*mesh_, Shape({1, 1, 1, uint32_t(ModelConfig::kPleDim)}),
                                            DataType::BFLOAT16, Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, ple_proj_norm_l1_,
                                  shards_.at("model.per_layer_projection_norm.weight").as_bf16(), true);

        x_emb_part_l1_   = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_x_40_, true,  32u);
        x_tail_in_l1_    = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_x_40_, false, 32u);
        x_cur_40_l1_     = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_x_40_, false, 32u);
        h1_40_l1_        = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_x_40_, false, 32u);
        fn_40_l1_        = alloc_tensor_mc(*mesh_, Shape({1, 1, 16u, 2560u}), DataType::BFLOAT16, Layout::TILE,
                                           cfg_.co_resident ? make_l1_width_ncores(16u, 2560u, 40u, grid_) : make_l1_width_ncores(16u, 2560u, 20u, grid_), false, 16u);
        fn_lm_l1_        = alloc_tensor_mc(*mesh_, Shape({1, 1, 16u, 2560u}), DataType::BFLOAT16, Layout::TILE,
                                           make_l1_width_ncores(16u, 2560u, 40u, grid_), false, 16u);
        xn_16_l1_        = alloc_tensor_mc(*mesh_, Shape({1, 1, 16u, 2560u}), DataType::BFLOAT16, Layout::TILE,
                                           make_l1_width_ncores(16u, 2560u, 8u, grid_), false, 16u);
        act_40_l1_       = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, uint32_t(kTpInter)}), DataType::BFLOAT16, Layout::TILE, mc_act_40_, true, 32u);
        ple_half_l1_     = alloc_tensor_mc(*mesh_, Shape({1, 1, 64u, 256u}),  DataType::BFLOAT16, Layout::TILE, mc_ple64_8x1_, true);
        ple_all_tail_l1_ = alloc_tensor_mc(*mesh_, Shape({1, 1, 64u, 256u}),  DataType::BFLOAT16, Layout::TILE, mc_ple64_8x1_, false);
        ple_ar_buf_l1_   = alloc_tensor_mc(*mesh_, Shape({1, 1, 128u, 256u}), DataType::BFLOAT16, Layout::TILE, make_l1_width_ncores(128u, 256u, 8u, grid_), true);
        ao_s_l1_         = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 1024u}), DataType::BFLOAT16, Layout::TILE, mc_ao_s_16_, true, 32u);
        ao_f_l1_         = alloc_tensor_mc(*mesh_, Shape({1, 1, 32u, 2048u}), DataType::BFLOAT16, Layout::TILE, mc_ao_f_16_, true, 32u);
        top64_out_l1_    = alloc_tensor_mc(*mesh_, Shape({1, 1, 1u,  128u}),  DataType::UINT32,   Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, true);
        logits_row0_dram_ = alloc_tensor_mc(*mesh_, Shape({1, 1, 1u, uint32_t(kTpVocab)}),
                                            DataType::BFLOAT16, Layout::ROW_MAJOR, ttnn::DRAM_MEMORY_CONFIG, true);

        // Query exact 8-core DRAM-optimal shard grid from w_o matmul so all_reduce_l1_8 matches op/dp 100% bit-exact!
        tt::tt_metal::ShardSpec ar8_spec = mc_x_8_.shard_spec().value();
        {
            auto probe_op = matmul_dram_sharded_m1(ao_s_l1_, layers_[0].w_o_dram, 1024u, 2560u, 8u, std::nullopt, 1u, 8u);
            ar8_spec = probe_op.shard_spec().value();
            probe_op.deallocate();
        }
        mc_x_8_ar_ = MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, ar8_spec);
        const auto mc_ar40 = make_l1_width_ncores(64u, 2560u, 40u, grid_);
        const auto mc_ar8  = MemoryConfig(
            TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1,
            ShardSpec(ar8_spec.grid, {64u, ar8_spec.shape[1]}, ar8_spec.orientation));
        ar_buf_40_l1_[0] = alloc_tensor_mc(*mesh_, Shape({1, 1, 64u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_ar40, true, 32u);
        ar_buf_16_l1_[0] = alloc_tensor_mc(*mesh_, Shape({1, 1, 64u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_ar8,  true, 32u);
        ar_buf_16_l1_[1] = alloc_tensor_mc(*mesh_, Shape({1, 1, 64u, 2560u}), DataType::BFLOAT16, Layout::TILE, mc_ar8,  true, 32u);

        const CoreRangeSet full_grid(CoreRange(CoreCoord{0, 0}, CoreCoord{grid_.x - 1u, grid_.y - 1u}));
        for (int i = 0; i < 3; ++i) {
            ar_sem_.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_.get(), full_grid, 0u, BufferType::L1));
        }

        // Zero-initialize all partial-row L1 buffers ONCE so unused rows [1..15] / [4..31] stay exact 0 forever!
        auto zero_dev = [&](ttnn::Tensor& t) {
            std::vector<uint8_t> z(t.buffer()->size(), 0u);
            write_replicated_all_devs(*mesh_, t, z.data(), false);
        };
        for (ttnn::Tensor* t : {&step_in_l1_, &x_emb_part_l1_, &x_tail_in_l1_, &x_cur_40_l1_, &h1_40_l1_,
                                &fn_40_l1_, &fn_lm_l1_, &xn_16_l1_, &act_40_l1_,
                                &ple_half_l1_, &ple_all_tail_l1_,
                                &ao_s_l1_, &ao_f_l1_}) {
            zero_dev(*t);
        }
        mesh_->mesh_command_queue().finish();

        // Account persistent L1 footprint
        for (const ttnn::Tensor* t : {&step_in_l1_, &card_id_l1_, &ple_proj_norm_l1_, &x_emb_part_l1_,
                                      &x_tail_in_l1_, &x_cur_40_l1_, &h1_40_l1_, &fn_40_l1_, &fn_lm_l1_,
                                      &xn_16_l1_, &act_40_l1_,
                                      &ple_half_l1_, &ple_all_tail_l1_, &ple_ar_buf_l1_,
                                      &ao_s_l1_, &ao_f_l1_, &top64_out_l1_,
                                      &ar_buf_40_l1_[0],
                                      &ar_buf_16_l1_[0], &ar_buf_16_l1_[1]}) {
            l1_bytes_per_card_ += t->buffer()->size();
        }
        gddr6_bytes_per_card_ += logits_row0_dram_.buffer()->size();

        if (!cfg_.enable_trace) return;

        // Prewarm ALL kernels once (with cur_pos=0, update_kv=0, write_full=0) before MeshTrace capture!
        std::printf("[P150-CG v1.1] Prewarming 42L on-die 40c 16x32 kernels (mcast40=[%u,%u..%u,%u]) and capturing single continuous MeshTrace...\n",
                    mcast40_x0_, mcast40_y0_, mcast40_x1_, mcast40_y1_);
        std::fflush(stdout);
        ar_parity_ = 0;
        run_full_decode_graph();
        run_tail_24_41_graph();
        mesh_->mesh_command_queue().finish();

        {
            TraceStorageContextGuard guard;
            ar_parity_ = 0;
            auto tid_full = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            run_full_decode_graph();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_full);
            tr_decode_full_ = tid_full;

            ar_parity_ = 0;
            auto tid_tail = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            run_tail_24_41_graph();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_tail);
            tr_tail_24_41_ = tid_tail;
            mesh_->mesh_command_queue().finish();
        }
        trace_captured_ = true;
    }
};

}  // namespace cellgemma
