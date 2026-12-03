// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Gemma-4 / CellGemma Tokenizer matching HF tokenizers (two-tier LeftmostLongest added_tokens +
// Replace(" "->"▁") normalizer + BPE with 514,906 merges + <0xXX> byte fallback).
#include "cg_tokenizer.hpp"
#include "cg_json.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cellgemma {
namespace {

constexpr const char* kMetaspace = "\xe2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK

struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> edges;
    int32_t tok_id = -1;

    int32_t next(uint8_t c) const noexcept {
        for (const auto& kv : edges) {
            if (kv.first == c) return kv.second;
        }
        return -1;
    }
};

struct LeftmostLongestTrie {
    std::vector<TrieNode> nodes;
    std::array<int32_t, 256> root_jump{};

    LeftmostLongestTrie() {
        nodes.emplace_back();
        root_jump.fill(-1);
    }

    void insert(const std::string& s, int32_t id) {
        if (s.empty()) return;
        const uint8_t c0 = static_cast<uint8_t>(s[0]);
        int32_t cur = root_jump[c0];
        if (cur < 0) {
            cur = int32_t(nodes.size());
            root_jump[c0] = cur;
            nodes[0].edges.emplace_back(c0, cur);
            nodes.emplace_back();
        }
        for (size_t i = 1; i < s.size(); ++i) {
            const uint8_t c = static_cast<uint8_t>(s[i]);
            int32_t nxt = nodes[size_t(cur)].next(c);
            if (nxt < 0) {
                nxt = int32_t(nodes.size());
                nodes[size_t(cur)].edges.emplace_back(c, nxt);
                nodes.emplace_back();
            }
            cur = nxt;
        }
        nodes[size_t(cur)].tok_id = id;
    }

    struct SplitPiece {
        bool is_tok = false;
        int32_t tok_id = -1;
        size_t beg = 0;
        size_t end = 0;
    };

    // Exact Rust aho_corasick MatchKind::LeftmostLongest scan
    void split(const std::string& text, std::vector<SplitPiece>& out) const {
        out.clear();
        const size_t n = text.size();
        size_t plain_start = 0;
        size_t i = 0;
        while (i < n) {
            int32_t cur = root_jump[static_cast<uint8_t>(text[i])];
            if (cur < 0) {
                ++i;
                continue;
            }
            int32_t best_id = -1;
            size_t best_len = 0;
            size_t j = i;
            while (cur >= 0) {
                if (nodes[size_t(cur)].tok_id >= 0) {
                    best_id = nodes[size_t(cur)].tok_id;
                    best_len = (j - i) + 1u;
                }
                ++j;
                if (j >= n) break;
                cur = nodes[size_t(cur)].next(static_cast<uint8_t>(text[j]));
            }
            if (best_id >= 0) {
                if (i > plain_start) out.push_back({false, -1, plain_start, i});
                out.push_back({true, best_id, i, i + best_len});
                i += best_len;
                plain_start = i;
            } else {
                ++i;
            }
        }
        if (plain_start < n) out.push_back({false, -1, plain_start, n});
    }
};

std::string normalize_metaspace(const std::string& s, size_t beg, size_t end) {
    std::string out;
    out.reserve((end - beg) + 64u);
    for (size_t i = beg; i < end; ++i) {
        if (s[i] == ' ') out.append(kMetaspace, 3);
        else out.push_back(s[i]);
    }
    return out;
}

std::string byte_token_str(uint8_t b) {
    static const char kHex[] = "0123456789ABCDEF";
    char buf[7] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 0x0Fu], '>', '\0'};
    return std::string(buf, 6);
}

int parse_byte_token(const std::string& s) noexcept {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    const int hi = hex(s[3]), lo = hex(s[4]);
    if (hi < 0 || lo < 0) return -1;
    return (hi << 4) | lo;
}

std::vector<std::string> split_utf8_chars(const std::string& s, size_t beg, size_t end) {
    std::vector<std::string> out;
    size_t i = beg;
    while (i < end) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = 1;
        if ((c & 0xE0u) == 0xC0u) n = 2;
        else if ((c & 0xF0u) == 0xE0u) n = 3;
        else if ((c & 0xF8u) == 0xF0u) n = 4;
        if (i + n > end) n = end - i;
        out.emplace_back(s, i, n);
        i += n;
    }
    return out;
}

} // namespace

struct CellGemmaTokenizer::Impl {
    bool is_loaded = false;
    int vocab_sz = 0;
    int32_t unk_id = 3;
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_tok;
    std::vector<uint8_t> id_is_special;
    std::unordered_map<std::string, int32_t> merge_rank;
    LeftmostLongestTrie trie_non_norm;
    LeftmostLongestTrie trie_norm;

    void bpe_encode_segment(const std::string& seg, size_t beg, size_t end, std::vector<int32_t>& out) const {
        if (beg >= end) return;
        std::vector<std::string> raw_chars = split_utf8_chars(seg, beg, end);
        std::vector<std::string> syms;
        syms.reserve(raw_chars.size());
        for (const auto& ch : raw_chars) {
            if (vocab.find(ch) != vocab.end()) {
                syms.push_back(ch);
            } else {
                // ByteFallback: split unknown char into <0xXX> byte tokens
                for (unsigned char b : ch) syms.push_back(byte_token_str(b));
            }
        }
        if (syms.empty()) return;

        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_pos = std::string::npos;
            std::string key;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                key.clear();
                key.reserve(syms[i].size() + 1u + syms[i + 1].size());
                key += syms[i];
                key.push_back('\x01');
                key += syms[i + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = i;
                }
            }
            if (best_pos == std::string::npos) break;
            const std::string a = syms[best_pos];
            const std::string b = syms[best_pos + 1];
            const std::string ab = a + b;
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    next.push_back(ab);
                    i += 2;
                } else {
                    next.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms = std::move(next);
        }

        bool prev_unk = false;
        for (const auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) {
                out.push_back(it->second);
                prev_unk = false;
            } else {
                // Fallback to byte tokens if somehow not in vocab
                bool all_bytes_ok = true;
                std::vector<int32_t> bids;
                for (unsigned char b : s) {
                    auto bit = vocab.find(byte_token_str(b));
                    if (bit != vocab.end()) bids.push_back(bit->second);
                    else { all_bytes_ok = false; break; }
                }
                if (all_bytes_ok && !bids.empty()) {
                    out.insert(out.end(), bids.begin(), bids.end());
                    prev_unk = false;
                } else if (!prev_unk) {
                    out.push_back(unk_id);
                    prev_unk = true;
                }
            }
        }
    }
};

CellGemmaTokenizer::CellGemmaTokenizer() : impl_(std::make_unique<Impl>()) {}
CellGemmaTokenizer::~CellGemmaTokenizer() = default;
CellGemmaTokenizer::CellGemmaTokenizer(CellGemmaTokenizer&&) noexcept = default;
CellGemmaTokenizer& CellGemmaTokenizer::operator=(CellGemmaTokenizer&&) noexcept = default;

bool CellGemmaTokenizer::loaded() const noexcept { return impl_ && impl_->is_loaded; }

void CellGemmaTokenizer::load(const std::string& path) {
    const JsonValue root = JsonParser::parse_file(path);
    const auto& model = root.at("model");
    const auto& vobj = model.at("vocab").obj_val;

    int max_id = 0;
    for (const auto& kv : vobj) {
        const int id = int(kv.second.as_int());
        if (id > max_id) max_id = id;
    }
    if (root.has("added_tokens")) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int id = int(at.at("id").as_int());
            if (id > max_id) max_id = id;
        }
    }

    impl_->vocab_sz = max_id + 1;
    impl_->id_to_tok.assign(size_t(impl_->vocab_sz), "");
    impl_->id_is_special.assign(size_t(impl_->vocab_sz), 0u);
    impl_->vocab.clear();
    impl_->vocab.reserve(vobj.size() + 4096u);

    for (const auto& kv : vobj) {
        const int32_t id = int32_t(kv.second.as_int());
        impl_->vocab.emplace(kv.first, id);
        if (id >= 0 && id < impl_->vocab_sz) impl_->id_to_tok[size_t(id)] = kv.first;
    }
    if (model.has("unk_token") && model.at("unk_token").is_string()) {
        auto it = impl_->vocab.find(model.at("unk_token").as_string());
        if (it != impl_->vocab.end()) impl_->unk_id = it->second;
    }

    if (root.has("added_tokens")) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int32_t id = int32_t(at.at("id").as_int());
            const std::string& content = at.at("content").as_string();
            const bool special = at.has("special") && at.at("special").as_bool();
            const bool normalized = at.has("normalized") && at.at("normalized").as_bool();
            if (id >= 0 && id < impl_->vocab_sz) {
                impl_->id_to_tok[size_t(id)] = content;
                impl_->id_is_special[size_t(id)] = special ? 1u : 0u;
            }
            impl_->vocab[content] = id;
            if (normalized && !special) {
                const std::string norm_content = normalize_metaspace(content, 0, content.size());
                impl_->trie_norm.insert(norm_content, id);
            } else {
                impl_->trie_non_norm.insert(content, id);
            }
        }
    }

    impl_->merge_rank.clear();
    if (model.has("merges")) {
        const auto& merges = model.at("merges").arr_val;
        impl_->merge_rank.reserve(merges.size() + 1024u);
        std::string key;
        for (size_t r = 0; r < merges.size(); ++r) {
            const auto& m = merges[r];
            key.clear();
            if (m.is_array() && m.arr_val.size() == 2) {
                key += m.arr_val[0].as_string();
                key.push_back('\x01');
                key += m.arr_val[1].as_string();
            } else if (m.is_string()) {
                const std::string& s = m.as_string();
                const size_t sp = s.find(' ');
                if (sp == std::string::npos) continue;
                key.append(s, 0, sp);
                key.push_back('\x01');
                key.append(s, sp + 1, s.size() - sp - 1);
            } else {
                continue;
            }
            impl_->merge_rank.emplace(key, int32_t(r));
        }
    }
    impl_->is_loaded = true;
}

std::vector<int32_t> CellGemmaTokenizer::encode(const std::string& text) const {
    if (!loaded()) throw std::runtime_error("CellGemmaTokenizer: not loaded");
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 16u);

    std::vector<LeftmostLongestTrie::SplitPiece> stage1;
    std::vector<LeftmostLongestTrie::SplitPiece> stage2;
    impl_->trie_non_norm.split(text, stage1);

    for (const auto& p1 : stage1) {
        if (p1.is_tok) {
            out.push_back(p1.tok_id);
            continue;
        }
        const std::string norm = normalize_metaspace(text, p1.beg, p1.end);
        impl_->trie_norm.split(norm, stage2);
        for (const auto& p2 : stage2) {
            if (p2.is_tok) {
                out.push_back(p2.tok_id);
            } else {
                // Split on '\n' chunks? Wait: in Gemma4 BPE merges can cross? Let's keep segment intact
                // except note pre_tokenizer splits on literal " " (already replaced by "▁" in normalizer).
                // However, long gene-less segments can be BPE-encoded directly; note BPE merges never
                // cross word boundaries except with ▁ prefix, so splitting before "▁" when not at start?
                // NO — do NOT artificially split on "▁" because Gemma4 has merges containing "▁" like
                // ("▁", "roh") or ("\n", "\n")! Run exact BPE over the normalized piece.
                // To prevent O(N^2) on huge prose pieces, split safely only at exact '\n' if '\n' never merges?
                // Wait: check if merges contain '\n': split only at pieces >= 512 bytes if needed,
                // in CellGemma prompts every gene is already an added_token so non-added gaps are tiny (< 64 B)!
                impl_->bpe_encode_segment(norm, p2.beg, p2.end, out);
            }
        }
    }
    return out;
}

std::string CellGemmaTokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return "";
    if (skip_special_tokens && impl_->id_is_special[size_t(id)]) return "";
    const std::string& piece = impl_->id_to_tok[size_t(id)];
    const int bv = parse_byte_token(piece);
    if (bv >= 0) return std::string(1, char(uint8_t(bv)));
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        if (i + 3 <= piece.size() && std::memcmp(piece.data() + i, kMetaspace, 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(piece[i++]);
        }
    }
    return out;
}

std::string CellGemmaTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 6u);
    for (int32_t id : ids) out += decode_token(id, skip_special_tokens);
    return out;
}

int32_t CellGemmaTokenizer::token_to_id(const std::string& tok) const noexcept {
    if (!loaded()) return -1;
    auto it = impl_->vocab.find(tok);
    return (it != impl_->vocab.end()) ? it->second : -1;
}

const std::string& CellGemmaTokenizer::id_to_piece(int32_t id) const {
    static const std::string kEmpty;
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return kEmpty;
    return impl_->id_to_tok[size_t(id)];
}

bool CellGemmaTokenizer::is_special_id(int32_t id) const noexcept {
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return false;
    return impl_->id_is_special[size_t(id)] != 0u;
}

int CellGemmaTokenizer::vocab_size() const noexcept {
    return loaded() ? impl_->vocab_sz : 0;
}

} // namespace cellgemma
