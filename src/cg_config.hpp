// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Architectural Constants, BF16/FP16 Bit Conversions & Deterministic Sampler for google/cellgemma-e4b.
#pragma once

#include "cg_json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace cellgemma {

// Locked against google/cellgemma-e4b config.json & Safetensors headers (Rule 0).
struct ModelConfig {
    static constexpr int   kNumLayers           = 42;
    static constexpr int   kNumKvSharedLayers   = 18;
    static constexpr int   kFirstKvSharedLayer  = kNumLayers - kNumKvSharedLayers; // 24
    static constexpr int   kSharedSlidingSrc    = 22; // Last concrete sliding_attention layer (< 24)
    static constexpr int   kSharedFullSrc       = 23; // Last concrete full_attention layer (< 24)
    static constexpr int   kNumStoredSliding    = 20;
    static constexpr int   kNumStoredFull       = 4;

    static constexpr int   kHiddenSize          = 2560;
    static constexpr int   kInterSize           = 10240;
    static constexpr int   kNumQHeads           = 8;
    static constexpr int   kNumKvHeads          = 2;
    static constexpr int   kGqaGroupSize        = kNumQHeads / kNumKvHeads; // 4
    static constexpr int   kHeadDimSliding      = 256;
    static constexpr int   kHeadDimFull         = 512;
    static constexpr int   kSlidingWindow       = 512;

    static constexpr int   kPleDim              = 256;
    static constexpr int   kVocabSize           = 282240;
    static constexpr int   kMaxContext          = 16384; // Runtime KV allocation ceiling (model max_pos=131072)

    static constexpr int   kPadTokenId          = 0;
    static constexpr int   kEosTokenId          = 1;
    static constexpr int   kBosTokenId          = 2;
    static constexpr int   kUnkTokenId          = 3;
    static constexpr int   kSotTokenId          = 105; // <|turn>
    static constexpr int   kEotTokenId          = 106; // <turn|>

    static constexpr float kRmsNormEps          = 1.0e-6f;
    static constexpr float kFinalLogitSoftcap   = 30.0f;
    static constexpr float kRopeThetaSliding    = 10000.0f;
    static constexpr float kRopeThetaFull       = 1000000.0f;
    static constexpr float kFullPartialRotary   = 0.25f; // 64 rotated angle pairs out of 256 pairs (D=512)
    static constexpr float kEmbedScaleBf16      = 50.5f; // bf16(sqrt(2560)) = bf16(50.59644) = 50.5f (0x424a)
    static constexpr float kPleEmbedScale       = 16.0f; // sqrt(256) exact
    static constexpr float kPleProjScale        = 0.01976423537605237f; // 1 / sqrt(2560)
    static constexpr float kPleCombineScale     = 0.7071067811865475f;  // 1 / sqrt(2)

    static constexpr bool is_full_layer(int l) noexcept {
        return (l % 6) == 5; // 5, 11, 17, 23, 29, 35, 41
    }
    static constexpr int head_dim(int l) noexcept {
        return is_full_layer(l) ? kHeadDimFull : kHeadDimSliding;
    }
    static constexpr bool is_kv_shared(int l) noexcept {
        return l >= kFirstKvSharedLayer; // 24..41
    }
    static constexpr int kv_source_layer(int l) noexcept {
        if (l < kFirstKvSharedLayer) return l;
        return is_full_layer(l) ? kSharedFullSrc : kSharedSlidingSrc;
    }
    // Dense index 0..19 for stored sliding layers, 0..3 for stored full layers
    static constexpr int stored_sliding_slot(int l) noexcept {
        const int src = kv_source_layer(l);
        // src in 0..22, skipping 5, 11, 17 -> subtract (src / 6)
        return src - (src / 6);
    }
    static constexpr int stored_full_slot(int l) noexcept {
        const int src = kv_source_layer(l);
        return src / 6; // 5->0, 11->1, 17->2, 23->3
    }

    static void verify_config_json(const std::string& config_path) {
        const JsonValue cfg = JsonParser::parse_file(config_path);
        auto req_eq = [&](const char* k, int64_t expected) {
            if (!cfg.has(k) || cfg.at(k).as_int() != expected) {
                throw std::runtime_error(std::string("Config mismatch for ") + k);
            }
        };
        req_eq("num_hidden_layers", kNumLayers);
        req_eq("num_kv_shared_layers", kNumKvSharedLayers);
        req_eq("hidden_size", kHiddenSize);
        req_eq("intermediate_size", kInterSize);
        req_eq("num_attention_heads", kNumQHeads);
        req_eq("num_key_value_heads", kNumKvHeads);
        req_eq("head_dim", kHeadDimSliding);
        req_eq("sliding_window", kSlidingWindow);
        req_eq("hidden_size_per_layer_input", kPleDim);
        req_eq("vocab_size", kVocabSize);
        req_eq("bos_token_id", kBosTokenId);
        req_eq("eos_token_id", kEosTokenId);
        if (cfg.at("attention_k_eq_v").as_bool(true)) {
            throw std::runtime_error("Config mismatch: expected attention_k_eq_v == false");
        }
        const auto& lt = cfg.at("layer_types").arr_val;
        if (int(lt.size()) != kNumLayers) throw std::runtime_error("layer_types length mismatch");
        for (int l = 0; l < kNumLayers; ++l) {
            const bool is_f = (lt[size_t(l)].as_string() == "full_attention");
            if (is_f != is_full_layer(l)) {
                throw std::runtime_error("layer_types mismatch at layer " + std::to_string(l));
            }
        }
    }
};

// ---- Bit-exact BF16 / FP16 <-> FP32 helpers ----
inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u); // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            float v = float(m) * (1.0f / 16777216.0f);
            std::memcpy(&out, &v, sizeof(out));
            out |= s;
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t rb = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
        return uint16_t(sign | ((mant + rb) >> shift));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return uint16_t(sign | 0x7E00u | (mant >> 13));
        return uint16_t(sign | 0x7C00u);
    }
    const uint32_t rb = 0x0FFFu + ((mant >> 13) & 1u);
    mant += rb;
    if (mant & 0x00800000u) {
        mant = 0;
        if (exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
        return uint16_t(sign | (uint32_t(exp + 1) << 10));
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// Exact gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline float gelu_pytorch_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

inline float apply_logit_softcap(float x, float cap = ModelConfig::kFinalLogitSoftcap) noexcept {
    return cap * std::tanh(x / cap);
}

// Deterministic Xoroshiro128++ PRNG (identical random streams across MI50 BF16, HLUT4, and P150A!)
struct Xoroshiro128PP {
    uint64_t s[2];

    explicit Xoroshiro128PP(uint64_t seed = 42ULL) noexcept {
        auto splitmix = [](uint64_t& x) -> uint64_t {
            uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        uint64_t st = seed;
        s[0] = splitmix(st);
        s[1] = splitmix(st);
    }

    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = rotl(s0 + s1, 17) + s0;
        s1 ^= s0;
        s[0] = rotl(s0, 49) ^ s1 ^ (s1 << 21);
        s[1] = rotl(s1, 28);
        return result;
    }

    // Uniform double in [0, 1)
    inline double next_f64() noexcept {
        return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SamplingParams {
    float    temperature = 0.7f; // 0.0f = greedy deterministic
    int      top_k       = 64;   // matches generation_config.json (0 = disabled)
    float    top_p       = 0.95f;// matches generation_config.json (1.0 = disabled)
    int      max_new_tokens = 8192;
    uint64_t seed        = 42ULL;
};

// Exact FP64-accumulated sampler matching HuggingFace generation_config (temperature + top_k + top_p).
inline int32_t sample_logits(const float* logits, int vocab, const SamplingParams& sp, Xoroshiro128PP& rng) {
    if (sp.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        }
        return best_id;
    }

    const int K = (sp.top_k > 0 && sp.top_k < vocab) ? sp.top_k : vocab;
    const float inv_t = 1.0f / sp.temperature;

    struct Cand { float v; int32_t id; };
    std::vector<Cand> cands;
    if (K < vocab) {
        cands.reserve(size_t(K) + 64u);
        // Fast single-pass threshold maintenance via min-heap of size K
        std::vector<Cand> heap;
        heap.reserve(size_t(K));
        auto cmp_min = [](const Cand& a, const Cand& b) {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        };
        for (int i = 0; i < K; ++i) heap.push_back({logits[i], i});
        std::make_heap(heap.begin(), heap.end(), cmp_min);
        float thresh = heap.front().v;
        for (int i = K; i < vocab; ++i) {
            const float v = logits[i];
            if (v > thresh) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = {v, i};
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                thresh = heap.front().v;
            }
        }
        cands = std::move(heap);
    } else {
        cands.resize(size_t(vocab));
        for (int i = 0; i < vocab; ++i) cands[size_t(i)] = {logits[i], i};
    }

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.v > b.v) || (a.v == b.v && a.id < b.id);
    });

    const double max_s = double(cands[0].v) * double(inv_t);
    std::vector<double> probs(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double e = std::exp(double(cands[i].v) * double(inv_t) - max_s);
        probs[i] = e;
        sum += e;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    size_t keep = cands.size();
    if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += probs[i] * inv_sum;
            if (cum >= double(sp.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    double p_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) p_sum += probs[i];
    const double u = rng.next_f64() * p_sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

} // namespace cellgemma
