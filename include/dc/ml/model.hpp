/*
 * Executable decoder-only transformer API.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "dc/ml/model_config.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dc::ml {

struct LayerWeights {
    std::vector<float> attention_norm;
    std::vector<float> query;
    std::vector<float> key;
    std::vector<float> value;
    std::vector<float> attention_output;
    std::vector<float> feed_forward_norm;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> down;
};

struct ModelWeights {
    std::vector<float> token_embedding;
    std::vector<LayerWeights> layers;
    std::vector<float> final_norm;
    std::vector<float> vocabulary_projection;
};

class KVCache {
public:
    explicit KVCache(const ModelConfig& config,
                     DataType storage_type = DataType::FP32);
    void reset() noexcept;
    std::size_t length() const noexcept { return length_; }
    std::size_t capacity() const noexcept { return capacity_; }
    DataType storage_type() const noexcept { return storage_type_; }

private:
    friend class TransformerModel;
    struct LayerCache {
        std::vector<float> keys;
        std::vector<float> values;
        std::vector<std::uint16_t> keys_fp16;
        std::vector<std::uint16_t> values_fp16;
    };
    std::size_t capacity_ = 0;
    std::size_t length_ = 0;
    std::size_t kv_width_ = 0;
    DataType storage_type_ = DataType::FP32;
    std::vector<LayerCache> layers_;
};

class TransformerModel {
public:
    TransformerModel(ModelConfig config, ModelWeights weights);
    const ModelConfig& config() const noexcept { return config_; }
    KVCache make_cache(DataType storage_type = DataType::FP32) const;
    std::vector<float> forward(std::uint32_t token, KVCache& cache) const;
    std::uint32_t select_greedy(const std::vector<float>& logits) const;

private:
    ModelConfig config_;
    ModelWeights weights_;
    std::size_t head_dim_ = 0;
    std::size_t kv_width_ = 0;
};

} // namespace dc::ml
