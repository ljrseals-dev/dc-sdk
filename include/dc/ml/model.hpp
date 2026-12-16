/*
 * Executable decoder-only transformer API and reusable execution scratch.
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
 std::vector<float> attention_norm,query,key,value,attention_output;
 std::vector<float> feed_forward_norm,gate,up,down;
};
struct ModelWeights {
 std::vector<float> token_embedding;
 std::vector<LayerWeights> layers;
 std::vector<float> final_norm,vocabulary_projection;
};
struct TransformerScratch {
 std::vector<float> x,normalized,q,k,v,scores,attended,projected;
 std::vector<float> gate,up,hidden,down;
 void initialize(const ModelConfig& config);
 std::size_t allocated_bytes() const noexcept;
};
class KVCache {
public:
 explicit KVCache(const ModelConfig& config);
 void reset() noexcept;
 std::size_t length() const noexcept { return length_; }
 std::size_t capacity() const noexcept { return capacity_; }
 std::size_t allocated_bytes() const noexcept;
private:
 friend class TransformerModel;
 struct LayerCache { std::vector<float> keys,values; };
 ModelConfig config_;
 std::size_t capacity_=0,length_=0,kv_width_=0;
 std::vector<LayerCache> layers_;
};
class TransformerModel {
public:
 TransformerModel(ModelConfig config,ModelWeights weights);
 const ModelConfig& config() const noexcept { return config_; }
 KVCache make_cache() const;
 void forward_into(std::uint32_t token,KVCache& cache,
                   TransformerScratch& scratch,std::vector<float>& logits) const;
 std::vector<float> forward(std::uint32_t token,KVCache& cache) const;
 std::uint32_t select_greedy(const std::vector<float>& logits) const;
private:
 ModelConfig config_;
 ModelWeights weights_;
 std::size_t head_dim_=0,kv_width_=0;
};
} // namespace dc::ml
