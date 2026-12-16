/*
 * Checked decoder memory planning.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/memory.hpp"

#include <limits>
#include <stdexcept>

namespace dc::ml {
namespace {
std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("decoder memory estimate addition overflow");
    return a + b;
}
std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("decoder memory estimate multiplication overflow");
    return a * b;
}
std::size_t scalar_bytes(DataType type) {
    switch (type) {
    case DataType::FP32: return 4;
    case DataType::FP16: return 2;
    case DataType::INT8: return 1;
    case DataType::INT4: return 0;
    }
    throw std::invalid_argument("unsupported memory estimate data type");
}
std::size_t groups_for(std::size_t rows, std::size_t columns,
                       std::size_t group_size) {
    const std::size_t groups_per_row =
        columns / group_size + (columns % group_size != 0 ? 1U : 0U);
    return checked_mul(rows, groups_per_row);
}
}

DecoderMemoryEstimate estimate_decoder_memory(
    const ModelConfig& c, DataType weight_type, DataType kv_type,
    std::size_t group_size) {
    if (!c.valid())
        throw std::invalid_argument("cannot estimate memory for invalid model config");
    if (kv_type != DataType::FP32 && kv_type != DataType::FP16)
        throw std::invalid_argument("KV cache estimate supports FP32 or FP16 only");
    const bool quantized = weight_type == DataType::INT8 ||
                           weight_type == DataType::INT4;
    if (quantized && group_size == 0)
        throw std::invalid_argument("quantized memory estimate group size is zero");
    const std::size_t scalar = scalar_bytes(weight_type);

    const std::size_t h = c.hidden_size;
    const std::size_t vocab = c.vocab_size;
    const std::size_t layers = c.layers;
    const std::size_t context = c.context_length;
    const std::size_t heads = c.attention_heads;
    const std::size_t kv_heads = c.key_value_heads;
    const std::size_t ff = c.feed_forward_size;
    const std::size_t head_dim = h / heads;
    const std::size_t kv_width = checked_mul(kv_heads, head_dim);

    std::size_t params = 0;
    std::size_t scale_count = 0;
    const auto add_tensor = [&](std::size_t rows, std::size_t columns) {
        const std::size_t count = checked_mul(rows, columns);
        params = checked_add(params, count);
        if (quantized)
            scale_count = checked_add(scale_count, groups_for(rows, columns, group_size));
    };

    add_tensor(vocab, h); // token embeddings
    add_tensor(1, h);     // final norm
    add_tensor(vocab, h); // vocabulary projection
    for (std::size_t layer = 0; layer < layers; ++layer) {
        add_tensor(1, h);       // attention norm
        add_tensor(h, h);       // query
        add_tensor(kv_width, h);// key
        add_tensor(kv_width, h);// value
        add_tensor(h, h);       // attention output
        add_tensor(1, h);       // feed-forward norm
        add_tensor(ff, h);      // gate
        add_tensor(ff, h);      // up
        add_tensor(h, ff);      // down
    }

    DecoderMemoryEstimate result;
    result.parameter_count = params;
    if (weight_type == DataType::INT4) {
        result.weight_payload_bytes = packed_int4_size(params);
    } else {
        result.weight_payload_bytes = checked_mul(params, scalar);
    }
    result.weight_scale_bytes = quantized ? checked_mul(scale_count, sizeof(float)) : 0;

    const std::size_t kv_elements = checked_mul(
        checked_mul(checked_mul(layers, context), kv_width), 2U);
    result.kv_cache_bytes = checked_mul(
        kv_elements, kv_type == DataType::FP32 ? 4U : 2U);

    // Conservative upper bound for simultaneously live forward-pass vectors:
    // 8*hidden + 2*KV-width + 3*FF-width + context scores + vocabulary logits.
    std::size_t scratch_floats = checked_mul(8U, h);
    scratch_floats = checked_add(scratch_floats, checked_mul(2U, kv_width));
    scratch_floats = checked_add(scratch_floats, checked_mul(3U, ff));
    scratch_floats = checked_add(scratch_floats, context);
    scratch_floats = checked_add(scratch_floats, vocab);
    result.scratch_bytes = checked_mul(scratch_floats, sizeof(float));

    result.total_bytes = checked_add(result.weight_payload_bytes,
                                     result.weight_scale_bytes);
    result.total_bytes = checked_add(result.total_bytes, result.kv_cache_bytes);
    result.total_bytes = checked_add(result.total_bytes, result.scratch_bytes);
    return result;
}
} // namespace dc::ml
