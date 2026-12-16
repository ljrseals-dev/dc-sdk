/*
 * DC-ML executable transformer tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/model.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace dc::ml;
static void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

static ModelWeights zero_weights(const ModelConfig& c) {
    const std::size_t h = c.hidden_size;
    const std::size_t d = h / c.attention_heads;
    const std::size_t kv = c.key_value_heads * d;
    const std::size_t f = c.feed_forward_size;
    ModelWeights w;
    w.token_embedding.resize(static_cast<std::size_t>(c.vocab_size) * h);
    w.final_norm.assign(h, 1.0f);
    w.vocabulary_projection.resize(static_cast<std::size_t>(c.vocab_size) * h);
    w.layers.resize(c.layers);
    for (auto& layer : w.layers) {
        layer.attention_norm.assign(h, 1.0f);
        layer.query.resize(h * h);
        layer.key.resize(kv * h);
        layer.value.resize(kv * h);
        layer.attention_output.resize(h * h);
        layer.feed_forward_norm.assign(h, 1.0f);
        layer.gate.resize(f * h);
        layer.up.resize(f * h);
        layer.down.resize(h * f);
    }
    return w;
}

int main() {
    try {
        ModelConfig config;
        config.layers = 5;
        config.hidden_size = 8;
        config.vocab_size = 4;
        config.context_length = 3;
        config.attention_heads = 2;
        config.key_value_heads = 1;
        config.feed_forward_size = 8;
        TransformerModel model(config, zero_weights(config));
        KVCache cache = model.make_cache();
        check(cache.length() == 0 && cache.capacity() == 3, "initial cache state");

        auto logits0 = model.forward(1, cache);
        check(logits0.size() == config.vocab_size, "first forward logits shape");
        check(cache.length() == 1, "cache advances after first token");
        check(model.select_greedy(logits0) == 0, "deterministic greedy tie break");

        auto logits1 = model.forward(2, cache);
        check(logits1.size() == config.vocab_size && cache.length() == 2,
              "second token reuses persistent cache");
        (void)model.forward(3, cache);
        check(cache.length() == 3, "context capacity reached");

        bool full_rejected = false;
        try { (void)model.forward(0, cache); }
        catch (const std::length_error&) { full_rejected = true; }
        check(full_rejected && cache.length() == 3, "cache overflow rejected");

        cache.reset();
        check(cache.length() == 0, "cache reset");
        bool token_rejected = false;
        try { (void)model.forward(4, cache); }
        catch (const std::out_of_range&) { token_rejected = true; }
        check(token_rejected && cache.length() == 0, "out-of-vocabulary token rejected");

        auto half_cache = model.make_cache(DataType::FP16);
        check(half_cache.storage_type() == DataType::FP16 &&
              half_cache.capacity() == config.context_length,
              "FP16 KV cache allocation metadata");
        const auto half_logits0 = model.forward(1, half_cache);
        const auto half_logits1 = model.forward(2, half_cache);
        check(half_logits0.size() == config.vocab_size &&
              half_logits1.size() == config.vocab_size &&
              half_cache.length() == 2, "FP16 KV cache forward path");

        bool unsupported_cache_rejected = false;
        try { (void)model.make_cache(DataType::INT8); }
        catch (const std::invalid_argument&) { unsupported_cache_rejected = true; }
        check(unsupported_cache_rejected, "unsupported KV cache type rejected");

        bool shape_rejected = false;
        auto bad = zero_weights(config);
        bad.layers.pop_back();
        try { TransformerModel invalid(config, std::move(bad)); }
        catch (const std::invalid_argument&) { shape_rejected = true; }
        check(shape_rejected, "incomplete model weights rejected");

        std::cout << "DC-ML executable model tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
}
