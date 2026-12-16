/*
 * DC-ML model configuration.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>

namespace dc::ml {
enum class Architecture : std::uint32_t {
    DecoderOnly = 1, EncoderOnly = 2, EncoderDecoder = 3,
    MixtureOfExperts = 4, HybridStateSpace = 5
};
enum class Normalization : std::uint32_t { RMSNorm = 1, LayerNorm = 2 };
enum class PositionEncoding : std::uint32_t { RoPE = 1, None = 2 };
enum class Activation : std::uint32_t { SwiGLU = 1, GELU = 2, ReLU = 3 };
enum class DataType : std::uint32_t { FP32 = 1, INT8 = 2, INT4 = 3, FP16 = 4 };

struct ModelConfig {
    std::uint32_t architecture = static_cast<std::uint32_t>(Architecture::DecoderOnly);
    std::uint32_t layers = 5;
    std::uint32_t hidden_size = 64;
    std::uint32_t vocab_size = 512;
    std::uint32_t context_length = 128;
    std::uint32_t attention_heads = 8;
    std::uint32_t key_value_heads = 4;
    std::uint32_t feed_forward_size = 128;
    float norm_epsilon = 1.0e-5f;
    float rope_theta = 10000.0f;
    Normalization normalization = Normalization::RMSNorm;
    PositionEncoding position_encoding = PositionEncoding::RoPE;
    Activation activation = Activation::SwiGLU;
    DataType weight_type = DataType::FP32;

    bool valid() const noexcept {
        const bool known_architecture =
            architecture >= static_cast<std::uint32_t>(Architecture::DecoderOnly) &&
            architecture <= static_cast<std::uint32_t>(Architecture::HybridStateSpace);
        const bool known_normalization =
            normalization == Normalization::RMSNorm || normalization == Normalization::LayerNorm;
        const bool known_position =
            position_encoding == PositionEncoding::RoPE || position_encoding == PositionEncoding::None;
        const bool known_activation =
            activation == Activation::SwiGLU || activation == Activation::GELU ||
            activation == Activation::ReLU;
        const bool known_weight_type =
            weight_type == DataType::FP32 || weight_type == DataType::FP16 ||
            weight_type == DataType::INT8 || weight_type == DataType::INT4;
        if (!known_architecture || !known_normalization || !known_position ||
            !known_activation || !known_weight_type || layers < 5 || !hidden_size ||
            !vocab_size || !context_length || !attention_heads || !key_value_heads ||
            !feed_forward_size || hidden_size % attention_heads != 0 ||
            attention_heads % key_value_heads != 0 ||
            !std::isfinite(norm_epsilon) || !std::isfinite(rope_theta) ||
            norm_epsilon <= 0.0f || rope_theta <= 0.0f)
            return false;
        return position_encoding != PositionEncoding::RoPE ||
               (hidden_size / attention_heads) % 2 == 0;
    }
};
} // namespace dc::ml
