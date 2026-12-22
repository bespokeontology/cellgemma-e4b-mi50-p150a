// SPDX-License-Identifier: Apache-2.0
// POSIX Shared-Memory IPC Protocol for 2x Blackhole P150A (1x2 TP2 FABRIC_1D L1 SRAM) CellGemma-E4B Worker.
#pragma once

#include "../src/cg_config.hpp"

#include <atomic>
#include <cstdint>

namespace cellgemma {

inline constexpr uint32_t kCgP150ShmMagic   = 0x43475031u; // "CGP1"
inline constexpr uint32_t kCgP150ShmVersion = 1u;

enum CgP150Cmd : uint32_t {
    CG_CMD_NONE            = 0,
    CG_CMD_PING            = 1,
    CG_CMD_RESET_KV        = 2,
    CG_CMD_PREFILL         = 3, // Prefill prompt_ids[0..num_tokens-1] standalone on 2x P150A -> logits_out
    CG_CMD_DECODE_STEP     = 4, // Decode single token_id at cur_seq_len_ on 2x P150A -> logits_out
    CG_CMD_IMPORT_KV       = 5, // --mode hybrid: import 24-layer KV snapshot from MI50 prefill!
    CG_CMD_GENERATE        = 6, // Full standalone or post-import decode loop up to max_new_tokens
    CG_CMD_SELF_TEST       = 7, // Run internal L1/parity/throughput check
    CG_CMD_SHUTDOWN        = 99
};

enum CgP150Status : uint32_t {
    CG_ST_IDLE  = 0,
    CG_ST_BUSY  = 1,
    CG_ST_OK    = 2,
    CG_ST_ERROR = 3
};

// Fixed-size IPC arena (~290 MiB in /dev/shm): holds up to 16K prompt/gen tokens, full 282,240 FP32 logits,
// AND full 24-layer KV import payload (20 sliding 512-rings = 20 MiB + 4 global 16K = 256 MiB)!
struct alignas(64) CgP150ShmArena {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint32_t> cmd;
    std::atomic<uint32_t> status;
    std::atomic<uint64_t> seq;
    uint32_t worker_ready;
    uint32_t worker_pid;

    // Telemetry filled at worker startup
    uint32_t cores_per_card;
    uint32_t trace_captured;
    uint64_t l1_bytes_per_card;
    uint64_t l1_bytes_per_core;
    uint64_t l1_limit_per_core;
    uint64_t gddr6_bytes_per_card;
    uint64_t amd_gpu_vram_bytes; // strictly 0 in standalone --mode p150!

    // Request parameters
    int32_t  num_tokens;
    int32_t  max_new_tokens;
    int32_t  top_k;
    int32_t  import_seq_len;
    float    temperature;
    float    top_p;
    uint64_t seed;
    uint32_t return_logits;
    uint32_t mid_token_host_barriers;  // v1.1 telemetry: strictly 0 on-die MeshTrace!

    // Response metrics
    int32_t  cur_seq_len;
    int32_t  num_generated;
    int32_t  top1_token;
    uint32_t trace_replays_per_token;  // v1.1 telemetry: strictly 1 single 42L MeshTrace/tok!
    double   prefill_ms;
    double   decode_ms;
    double   import_ms;
    char     error_msg[512];

    // Token buffers
    int32_t  prompt_ids[ModelConfig::kMaxContext];
    int32_t  generated_ids[ModelConfig::kMaxContext];

    // Full 282,240-vocab FP32 softcapped logits
    float    logits[ModelConfig::kVocabSize];

    // --mode hybrid 24-layer KV transfer slots (20 sliding 512-rings + 4 global max_context)
    // Sliding: [20][512 * 2 * 256] BF16 (20 MiB K + 20 MiB V? Wait: 20 * 512 * 512 * 2 B = 10 MiB K + 10 MiB V = 20 MiB total!)
    uint16_t k_sliding_ring[ModelConfig::kNumStoredSliding][ModelConfig::kSlidingWindow * 2 * ModelConfig::kHeadDimSliding];
    uint16_t v_sliding_ring[ModelConfig::kNumStoredSliding][ModelConfig::kSlidingWindow * 2 * ModelConfig::kHeadDimSliding];
    // Full: up to 8192 prefill tokens imported cleanly ([4][8192 * 2 * 512] BF16 = 64 MiB K + 64 MiB V = 128 MiB total)
    static constexpr int kMaxImportFullTokens = 8192;
    uint16_t k_full_import[ModelConfig::kNumStoredFull][kMaxImportFullTokens * 2 * ModelConfig::kHeadDimFull];
    uint16_t v_full_import[ModelConfig::kNumStoredFull][kMaxImportFullTokens * 2 * ModelConfig::kHeadDimFull];
};

} // namespace cellgemma
