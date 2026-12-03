// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 Tenstorrent Blackhole P150A (1x2 TP2 FABRIC_1D) Standalone & Co-Resident Worker Daemon
// for google/cellgemma-e4b (v1.1 On-Die 42L MeshTrace, 100% Lossless BF16, 0 B AMD GPU VRAM).

#include "cg_p150_engine.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

}  // namespace

int main(int argc, char** argv) {
    using namespace cellgemma;
    P150WorkerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--upstream" && i + 1 < argc) cfg.upstream_dir = argv[++i];
        else if (a == "--kernel-dir" && i + 1 < argc) cfg.kernel_dir = argv[++i];
        else if (a == "--shm" && i + 1 < argc) cfg.shm_name = argv[++i];
        else if (a == "--no-trace") cfg.enable_trace = false;
        else if (a == "--p150-co-resident") cfg.co_resident = true;
        else if (a == "--hifi4") cfg.use_hifi2_matmul = false;
        else if (a == "--wpb" && i + 1 < argc) cfg.workers_per_dram_bank = uint32_t(std::atoi(argv[++i]));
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
        shm->l1_limit_per_core = p150_detail::kL1BankBytesPerCore;
        shm->gddr6_bytes_per_card = eng.gddr6_bytes_per_card();
        shm->amd_gpu_vram_bytes = 0ULL;
        shm->mid_token_host_barriers = eng.mid_token_host_barriers();
        shm->trace_replays_per_token = eng.trace_replays_per_token();
        shm->error_msg[0] = '\0';
        shm->worker_ready = 1u;

        std::printf("[P150-CG v1.1] SHM IPC server live at %s (pid=%u)\n", cfg.shm_name.c_str(), shm->worker_pid);
        std::fflush(stdout);

        std::vector<float> tmp_logits(ModelConfig::kVocabSize);

        while (!g_stop) {
            const uint32_t cmd = shm->cmd.load(std::memory_order_acquire);
            if (cmd == CG_CMD_NONE) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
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
                    P150CellGemmaEngine::Top64StepResult r;
                    float* lptr = shm->return_logits ? shm->logits : nullptr;
                    shm->decode_ms = eng.decode_token_p150(shm->prompt_ids[0], lptr, &r, true);
                    shm->top1_token = r.top1_token;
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

                    const bool fast_top64 = (sp.temperature <= 0.0f || (sp.top_k > 0 && sp.top_k <= 64));
                    int32_t top1 = -1;
                    int32_t next_id = -1;

                    if (shm->num_tokens > 0) {
                        const bool need_full_step0 = (shm->return_logits != 0u || !fast_top64 || sp.temperature > 0.0f);
                        shm->prefill_ms = eng.prefill_p150(shm->prompt_ids, shm->num_tokens,
                                                           need_full_step0 ? tmp_logits.data() : nullptr, &top1);
                        if (shm->return_logits) {
                            std::memcpy(shm->logits, tmp_logits.data(), tmp_logits.size() * sizeof(float));
                        }
                        next_id = need_full_step0
                            ? sample_logits(tmp_logits.data(), ModelConfig::kVocabSize, sp, rng)
                            : top1;
                    } else {
                        // Post-KV-import hybrid decode: first_logits already placed in shm->logits by MI50!
                        shm->prefill_ms = 0.0;
                        std::memcpy(tmp_logits.data(), shm->logits, tmp_logits.size() * sizeof(float));
                        next_id = sample_logits(tmp_logits.data(), ModelConfig::kVocabSize, sp, rng);
                    }

                    int ngen = 0;
                    const auto td0 = std::chrono::steady_clock::now();
                    for (int step = 0; step < sp.max_new_tokens; ++step) {
                        if (eng.seq_len() >= eng.max_ctx()) break;
                        if (next_id == ModelConfig::kEosTokenId || next_id == ModelConfig::kEotTokenId) break;
                        shm->generated_ids[ngen++] = next_id;
                        if (step + 1 >= sp.max_new_tokens || eng.seq_len() >= eng.max_ctx()) break;

                        if (fast_top64) {
                            P150CellGemmaEngine::Top64StepResult r;
                            eng.decode_token_p150(next_id, nullptr, &r, true);
                            next_id = P150CellGemmaEngine::sample_top128(r, sp, rng);
                        } else {
                            P150CellGemmaEngine::Top64StepResult r;
                            eng.decode_token_p150(next_id, tmp_logits.data(), &r, true);
                            next_id = sample_logits(tmp_logits.data(), ModelConfig::kVocabSize, sp, rng);
                        }
                    }
                    shm->decode_ms = p150_detail::elapsed_ms(td0);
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
        std::fprintf(stderr, "[P150-CG v1.1] FATAL: %s\n", ex.what());
        return 1;
    }
    return 0;
}
