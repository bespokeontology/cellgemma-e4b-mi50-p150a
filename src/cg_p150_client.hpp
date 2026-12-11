// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 SHM IPC Client for 2x Blackhole P150A CellGemma-E4B Worker (supports --mode p150 and --mode hybrid).
#pragma once

#include "../p150/cg_p150_shm.hpp"
#include "../mi50/cg_mi50_runtime.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cellgemma {

class P150Client {
public:
    P150Client() = default;
    ~P150Client() { disconnect(); }
    P150Client(const P150Client&) = delete;
    P150Client& operator=(const P150Client&) = delete;

    void connect(const std::string& shm_name = "/cellgemma_p150_ipc", int timeout_ms = 120000) {
        disconnect();
        const auto t0 = std::chrono::steady_clock::now();
        while (true) {
            int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
            if (fd >= 0) {
                void* p = ::mmap(nullptr, sizeof(CgP150ShmArena), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                ::close(fd);
                if (p != MAP_FAILED) {
                    auto* a = static_cast<CgP150ShmArena*>(p);
                    if (a->magic == kCgP150ShmMagic && a->worker_ready == 1u) {
                        shm_ = a;
                        shm_name_ = shm_name;
                        return;
                    }
                    ::munmap(p, sizeof(CgP150ShmArena));
                }
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) {
                throw std::runtime_error("P150Client: timed out waiting for worker at " + shm_name);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void disconnect() noexcept {
        if (shm_) {
            ::munmap(shm_, sizeof(CgP150ShmArena));
            shm_ = nullptr;
        }
    }

    bool connected() const noexcept { return shm_ != nullptr && shm_->worker_ready == 1u; }
    const CgP150ShmArena& arena() const { return *shm_; }

    void send_and_wait(CgP150Cmd cmd) {
        if (!connected()) throw std::runtime_error("P150Client: not connected");
        shm_->status.store(CG_ST_IDLE, std::memory_order_release);
        shm_->cmd.store(uint32_t(cmd), std::memory_order_release);
        while (shm_->cmd.load(std::memory_order_acquire) != CG_CMD_NONE) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        const uint32_t st = shm_->status.load(std::memory_order_acquire);
        if (st == CG_ST_ERROR) {
            throw std::runtime_error(std::string("P150 worker error: ") + shm_->error_msg);
        }
    }

    double prefill(const std::vector<int32_t>& prompt_ids, std::vector<float>& logits_out, int32_t* top1_out = nullptr) {
        // The arena's prompt_ids[] is a fixed int32_t[kMaxContext] followed by
        // generated_ids[], logits[] and the KV import slots: an over-long prompt
        // would silently corrupt all of them (and eventually leave the mapping).
        if (prompt_ids.size() > size_t(ModelConfig::kMaxContext)) {
            throw std::runtime_error("P150Client: prompt of " + std::to_string(prompt_ids.size()) +
                                     " tokens exceeds kMaxContext (" +
                                     std::to_string(ModelConfig::kMaxContext) + ")");
        }
        shm_->num_tokens = int32_t(prompt_ids.size());
        std::memcpy(shm_->prompt_ids, prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
        shm_->return_logits = 1u;
        send_and_wait(CG_CMD_PREFILL);
        logits_out.assign(shm_->logits, shm_->logits + ModelConfig::kVocabSize);
        if (top1_out) *top1_out = shm_->top1_token;
        return shm_->prefill_ms;
    }

    mi50::Mi50Runtime::GenerateResult generate_standalone(const std::vector<int32_t>& prompt_ids,
                                                          const SamplingParams& sp,
                                                          std::vector<float>* step0_logits_out = nullptr) {
        if (prompt_ids.size() > size_t(ModelConfig::kMaxContext)) {
            throw std::runtime_error("P150Client: prompt of " + std::to_string(prompt_ids.size()) +
                                     " tokens exceeds kMaxContext (" +
                                     std::to_string(ModelConfig::kMaxContext) + ")");
        }
        shm_->num_tokens = int32_t(prompt_ids.size());
        std::memcpy(shm_->prompt_ids, prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
        shm_->temperature = sp.temperature;
        shm_->top_k = sp.top_k;
        shm_->top_p = sp.top_p;
        shm_->max_new_tokens = sp.max_new_tokens;
        shm_->seed = sp.seed;
        shm_->return_logits = step0_logits_out ? 1u : 0u;
        send_and_wait(CG_CMD_GENERATE);

        mi50::Mi50Runtime::GenerateResult res;
        res.prompt_tokens = int(prompt_ids.size());
        res.prefill_ms = shm_->prefill_ms;
        res.decode_ms = shm_->decode_ms;
        res.prefill_tok_s = (res.prefill_ms > 0.0) ? (1000.0 * double(res.prompt_tokens) / res.prefill_ms) : 0.0;
        // num_generated comes from the worker through shared memory: clamp it to
        // the generated_ids[] capacity before copying out.
        const int32_t n_gen = std::max(0, std::min(shm_->num_generated, int32_t(ModelConfig::kMaxContext)));
        res.generated_ids.assign(shm_->generated_ids, shm_->generated_ids + n_gen);
        res.decode_tok_s = (res.decode_ms > 0.0 && !res.generated_ids.empty())
                               ? (1000.0 * double(res.generated_ids.size()) / res.decode_ms) : 0.0;
        if (step0_logits_out) step0_logits_out->assign(shm_->logits, shm_->logits + ModelConfig::kVocabSize);
        return res;
    }

    // --mode hybrid: import 24-layer KV snapshot from MI50 prefill -> decode on 2x Blackhole P150A L1 SRAM!
    mi50::Mi50Runtime::GenerateResult generate_hybrid_from_kv(const mi50::HybridKvSnapshot& snap,
                                                             const SamplingParams& sp,
                                                             double* import_ms_out = nullptr) {
        // The k_full_import[] slots hold kMaxImportFullTokens positions, but the
        // MI50 snapshot is only bounded by max_context: an 8193..16384-token prompt
        // would copy up to 32 MiB past each slot (and off the end of the arena).
        if (size_t(snap.seq_len) > size_t(CgP150ShmArena::kMaxImportFullTokens)) {
            throw std::runtime_error("P150Client: hybrid KV import of " +
                                     std::to_string(snap.seq_len) + " tokens exceeds kMaxImportFullTokens (" +
                                     std::to_string(CgP150ShmArena::kMaxImportFullTokens) + ")");
        }
        shm_->import_seq_len = snap.seq_len;
        for (int s = 0; s < ModelConfig::kNumStoredSliding; ++s) {
            std::memcpy(shm_->k_sliding_ring[size_t(s)], snap.k_sliding_ring[size_t(s)].data(),
                        snap.k_sliding_ring[size_t(s)].size() * 2u);
            std::memcpy(shm_->v_sliding_ring[size_t(s)], snap.v_sliding_ring[size_t(s)].data(),
                        snap.v_sliding_ring[size_t(s)].size() * 2u);
        }
        const size_t full_bytes = size_t(snap.seq_len) * 2u * ModelConfig::kHeadDimFull * 2u;
        for (int f = 0; f < ModelConfig::kNumStoredFull; ++f) {
            std::memcpy(shm_->k_full_import[size_t(f)], snap.k_full[size_t(f)].data(), full_bytes);
            std::memcpy(shm_->v_full_import[size_t(f)], snap.v_full[size_t(f)].data(), full_bytes);
        }
        send_and_wait(CG_CMD_IMPORT_KV);
        if (import_ms_out) *import_ms_out = shm_->import_ms;

        // Place MI50 step-0 logits into shm_->logits and run decode-only loop on 2x P150A!
        std::memcpy(shm_->logits, snap.first_logits.data(), ModelConfig::kVocabSize * sizeof(float));
        shm_->num_tokens = 0; // signals post-import decode!
        shm_->temperature = sp.temperature;
        shm_->top_k = sp.top_k;
        shm_->top_p = sp.top_p;
        shm_->max_new_tokens = sp.max_new_tokens;
        shm_->seed = sp.seed;
        shm_->return_logits = 0u;
        send_and_wait(CG_CMD_GENERATE);

        mi50::Mi50Runtime::GenerateResult res;
        res.prompt_tokens = snap.seq_len;
        res.prefill_ms = snap.prefill_ms;
        res.decode_ms = shm_->decode_ms;
        res.prefill_tok_s = (res.prefill_ms > 0.0) ? (1000.0 * double(snap.seq_len) / res.prefill_ms) : 0.0;
        // num_generated comes from the worker through shared memory: clamp it to
        // the generated_ids[] capacity before copying out.
        const int32_t n_gen = std::max(0, std::min(shm_->num_generated, int32_t(ModelConfig::kMaxContext)));
        res.generated_ids.assign(shm_->generated_ids, shm_->generated_ids + n_gen);
        res.decode_tok_s = (res.decode_ms > 0.0 && !res.generated_ids.empty())
                               ? (1000.0 * double(res.generated_ids.size()) / res.decode_ms) : 0.0;
        return res;
    }

    void shutdown_worker() {
        if (connected()) send_and_wait(CG_CMD_SHUTDOWN);
        disconnect();
    }

private:
    CgP150ShmArena* shm_ = nullptr;
    std::string shm_name_;
};

} // namespace cellgemma
