/*
 * Portable autoregressive decoder-only transformer execution.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/model.hpp"
#include "dc/ml/operators.hpp"
#include "dc/ml/architecture.hpp"
#include "dc/ml/quantized.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace dc::ml {
namespace {
void require_size(const std::vector<float>& values, std::size_t expected,
                  const char* name) {
    if (values.size() != expected)
        throw std::invalid_argument(std::string("weight size mismatch: ") + name);
    for (float value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument(std::string("non-finite weight: ") + name);
}

void linear(const std::vector<float>& weights, const float* input,
            std::size_t in_width, float* output, std::size_t out_width) {
    for (std::size_t row = 0; row < out_width; ++row) {
        double sum = 0.0;
        const float* w = weights.data() + row * in_width;
        for (std::size_t col = 0; col < in_width; ++col)
            sum += static_cast<double>(w[col]) * input[col];
        output[row] = static_cast<float>(sum);
    }
}

void validate_weights(const ModelConfig& c, const ModelWeights& w) {
    const std::size_t h = c.hidden_size;
    const std::size_t d = h / c.attention_heads;
    const std::size_t kv = c.key_value_heads * d;
    const std::size_t f = c.feed_forward_size;
    require_size(w.token_embedding, static_cast<std::size_t>(c.vocab_size) * h,
                 "token_embedding");
    require_size(w.final_norm, h, "final_norm");
    require_size(w.vocabulary_projection, static_cast<std::size_t>(c.vocab_size) * h,
                 "vocabulary_projection");
    if (w.layers.size() != c.layers)
        throw std::invalid_argument("weight layer count does not match model config");
    for (const auto& layer : w.layers) {
        require_size(layer.attention_norm, h, "attention_norm");
        require_size(layer.query, h * h, "query");
        require_size(layer.key, kv * h, "key");
        require_size(layer.value, kv * h, "value");
        require_size(layer.attention_output, h * h, "attention_output");
        require_size(layer.feed_forward_norm, h, "feed_forward_norm");
        require_size(layer.gate, f * h, "gate");
        require_size(layer.up, f * h, "up");
        require_size(layer.down, h * f, "down");
    }
}

template <typename Layer>\nfloat cache_read(const Layer& state, bool keys,
                 DataType type, std::size_t index) {
    if (type == DataType::FP16) {
        const auto& values = keys ? state.keys_fp16 : state.values_fp16;
        return fp16_to_float(values[index]);
    }
    const auto& values = keys ? state.keys : state.values;
    return values[index];
}
} // namespace

KVCache::KVCache(const ModelConfig& config, DataType storage_type)
    : storage_type_(storage_type) {
    if (!config.valid())
        throw std::invalid_argument("cannot allocate KV cache for invalid config");
    if (storage_type != DataType::FP32 && storage_type != DataType::FP16)
        throw std::invalid_argument("KV cache supports FP32 or FP16 storage only");
    capacity_ = config.context_length;
    kv_width_ = static_cast<std::size_t>(config.key_value_heads) *
                (config.hidden_size / config.attention_heads);
    if (capacity_ > std::numeric_limits<std::size_t>::max() / kv_width_)
        throw std::length_error("KV cache element count overflows size_t");
    const std::size_t elements = capacity_ * kv_width_;
    layers_.resize(config.layers);
    for (auto& layer : layers_) {
        if (storage_type_ == DataType::FP16) {
            layer.keys_fp16.resize(elements);
            layer.values_fp16.resize(elements);
        } else {
            layer.keys.resize(elements);
            layer.values.resize(elements);
        }
    }
}

void KVCache::reset() noexcept {
    length_ = 0;
}

TransformerModel::TransformerModel(ModelConfig config, ModelWeights weights)
    : config_(std::move(config)), weights_(std::move(weights)) {
    if (!config_.valid())
        throw std::invalid_argument("invalid transformer model config");
    const auto architecture = architecture_capabilities(
        static_cast<Architecture>(config_.architecture));
    if (!architecture || !architecture->inference_available ||
        architecture->architecture != Architecture::DecoderOnly)
        throw std::invalid_argument("architecture has no executable decoder backend");
    if (config_.normalization != Normalization::RMSNorm ||
        config_.position_encoding != PositionEncoding::RoPE ||
        config_.activation != Activation::SwiGLU ||
        config_.weight_type != DataType::FP32)
        throw std::invalid_argument("portable runner currently supports FP32 weights with RMSNorm/RoPE/SwiGLU");
    head_dim_ = config_.hidden_size / config_.attention_heads;
    kv_width_ = config_.key_value_heads * head_dim_;
    validate_weights(config_, weights_);
}

KVCache TransformerModel::make_cache(DataType storage_type) const {
    return KVCache(config_, storage_type);
}

std::vector<float> TransformerModel::forward(std::uint32_t token, KVCache& cache) const {
    if (token >= config_.vocab_size)
        throw std::out_of_range("input token is outside model vocabulary");
    if (cache.capacity_ != config_.context_length ||
        cache.kv_width_ != kv_width_ || cache.layers_.size() != config_.layers)
        throw std::invalid_argument("KV cache does not match model configuration");
    if (cache.length_ >= cache.capacity_)
        throw std::length_error("KV cache context capacity exhausted");

    const std::size_t h = config_.hidden_size;
    const std::size_t f = config_.feed_forward_size;
    const std::size_t q_width = h;
    const std::size_t pos = cache.length_;
    std::vector<float> x(h);
    std::copy_n(weights_.token_embedding.data() + static_cast<std::size_t>(token) * h,
                h, x.data());

    for (std::size_t li = 0; li < config_.layers; ++li) {
        const auto& w = weights_.layers[li];
        auto& state = cache.layers_[li];
        std::vector<float> normalized = x;
        ops::rms_norm(normalized.data(), w.attention_norm.data(), h,
                      config_.norm_epsilon);

        std::vector<float> q(q_width), k(kv_width_), v(kv_width_);
        linear(w.query, normalized.data(), h, q.data(), q_width);
        linear(w.key, normalized.data(), h, k.data(), kv_width_);
        linear(w.value, normalized.data(), h, v.data(), kv_width_);
        ops::rope(q.data(), k.data(), config_.attention_heads,
                  config_.key_value_heads, head_dim_, pos, config_.rope_theta);

        const std::size_t offset = pos * kv_width_;
        if (cache.storage_type_ == DataType::FP16) {
            for (std::size_t i = 0; i < kv_width_; ++i) {
                state.keys_fp16[offset + i] = float_to_fp16(k[i]);
                state.values_fp16[offset + i] = float_to_fp16(v[i]);
            }
        } else {
            std::copy(k.begin(), k.end(), state.keys.begin() +
                      static_cast<std::ptrdiff_t>(offset));
            std::copy(v.begin(), v.end(), state.values.begin() +
                      static_cast<std::ptrdiff_t>(offset));
        }

        std::vector<float> attended(h, 0.0f);
        const std::size_t tokens = pos + 1;
        const std::size_t group = config_.attention_heads / config_.key_value_heads;
        std::vector<float> scores(tokens);
        for (std::size_t head = 0; head < config_.attention_heads; ++head) {
            const std::size_t kv_head = head / group;
            for (std::size_t t = 0; t < tokens; ++t) {
                const std::size_t key_offset = t * kv_width_ + kv_head * head_dim_;
                double dot = 0.0;
                for (std::size_t j = 0; j < head_dim_; ++j)
                    dot += static_cast<double>(q[head * head_dim_ + j]) *
                           cache_read(state, true, cache.storage_type_, key_offset + j);
                scores[t] = static_cast<float>(dot / std::sqrt(static_cast<float>(head_dim_)));
            }
            ops::softmax(scores.data(), scores.size());
            for (std::size_t j = 0; j < head_dim_; ++j) {
                double sum = 0.0;
                for (std::size_t t = 0; t < tokens; ++t) {
                    const std::size_t value_offset = t * kv_width_ +
                                                     kv_head * head_dim_ + j;
                    sum += static_cast<double>(scores[t]) *
                           cache_read(state, false, cache.storage_type_, value_offset);
                }
                attended[head * head_dim_ + j] = static_cast<float>(sum);
            }
        }

        std::vector<float> projected(h);
        linear(w.attention_output, attended.data(), h, projected.data(), h);
        for (std::size_t i = 0; i < h; ++i) x[i] += projected[i];

        normalized = x;
        ops::rms_norm(normalized.data(), w.feed_forward_norm.data(), h,
                      config_.norm_epsilon);
        std::vector<float> gate(f), up(f), hidden(f), down(h);
        linear(w.gate, normalized.data(), h, gate.data(), f);
        linear(w.up, normalized.data(), h, up.data(), f);
        ops::swiglu(gate.data(), up.data(), hidden.data(), f);
        linear(w.down, hidden.data(), f, down.data(), h);
        for (std::size_t i = 0; i < h; ++i) x[i] += down[i];
    }

    ops::rms_norm(x.data(), weights_.final_norm.data(), h, config_.norm_epsilon);
    std::vector<float> logits(config_.vocab_size);
    linear(weights_.vocabulary_projection, x.data(), h, logits.data(),
           config_.vocab_size);
    for (float value : logits)
        if (!std::isfinite(value))
            throw std::runtime_error("model produced non-finite logits");
    ++cache.length_;
    return logits;
}

std::uint32_t TransformerModel::select_greedy(const std::vector<float>& logits) const {
    if (logits.size() != config_.vocab_size || logits.empty())
        throw std::invalid_argument("logit vector does not match model vocabulary");
    for (float value : logits)
        if (!std::isfinite(value))
            throw std::invalid_argument("cannot sample non-finite logits");
    return static_cast<std::uint32_t>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
}

} // namespace dc::ml
