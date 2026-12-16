/*
 * Model-independent tokenizer contract.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <stdexcept>

namespace dc::ml {
struct SpecialTokens {
    std::int32_t bos = -1;
    std::int32_t eos = -1;
    std::int32_t unknown = -1;
};
struct TokenizerMetadata {
    std::string implementation;
    std::string vocabulary_id;
    std::uint32_t vocabulary_size = 0;
    SpecialTokens special;
};
class ITokenizer {
public:
    virtual ~ITokenizer() = default;
    virtual const TokenizerMetadata& metadata() const noexcept = 0;
    virtual std::vector<std::uint32_t> encode(std::string_view text,
                                               bool add_bos) const = 0;
    virtual std::string decode(const std::vector<std::uint32_t>& ids,
                               bool skip_special) const = 0;
    void validate_ids(const std::vector<std::uint32_t>& ids) const {
        const auto& m=metadata();
        if (!m.vocabulary_size) throw std::invalid_argument("tokenizer vocabulary is empty");
        for (auto id:ids) if(id>=m.vocabulary_size)
            throw std::out_of_range("token ID outside tokenizer vocabulary");
    }
    void validate_model_vocabulary(std::uint32_t model_vocab) const {
        if (!model_vocab || model_vocab!=metadata().vocabulary_size)
            throw std::invalid_argument("tokenizer/model vocabulary mismatch");
    }
};
} // namespace dc::ml
