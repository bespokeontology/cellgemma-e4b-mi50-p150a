// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Hugging Face Gemma-4 / CellGemma Tokenizer (Two-Tier Added-Token Trie + Metaspace + BPE + ByteFallback).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cellgemma {

class CellGemmaTokenizer {
public:
    CellGemmaTokenizer();
    ~CellGemmaTokenizer();
    CellGemmaTokenizer(CellGemmaTokenizer&&) noexcept;
    CellGemmaTokenizer& operator=(CellGemmaTokenizer&&) noexcept;

    void load(const std::string& tokenizer_json_path);
    bool loaded() const noexcept;

    // Exact encode matching AutoTokenizer(..., add_special_tokens=false)
    std::vector<int32_t> encode(const std::string& text) const;

    // Exact decode matching tokenizer.decode(..., skip_special_tokens=...)
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    int32_t token_to_id(const std::string& tok) const noexcept;
    const std::string& id_to_piece(int32_t id) const;
    bool is_special_id(int32_t id) const noexcept;
    int vocab_size() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cellgemma
