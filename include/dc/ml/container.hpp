/*
 * DCM1 bounded model container interface.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dc::ml {
enum class ContainerDType : std::uint8_t { FP32 = 1, FP16 = 2, INT8 = 3, INT4 = 4 };
struct ContainerTensor {
    std::string name;
    ContainerDType dtype;
    std::vector<std::uint32_t> dimensions;
    std::uint64_t offset;
    std::uint64_t length;
};
struct ContainerConfig {
    std::uint32_t layers=0, hidden_size=0, vocab_size=0, context_length=0;
    std::uint32_t attention_heads=0, key_value_heads=0, feed_forward_size=0;
    std::uint32_t normalization=0, position_encoding=0, activation=0;
    float norm_epsilon=0.0f, rope_theta=0.0f;
};
struct DCM1Container {
    std::uint32_t architecture = 0;
    ContainerConfig config;
    std::vector<ContainerTensor> tensors;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_length = 0;
};
using Sha256Digest = std::array<std::uint8_t, 32>;
Sha256Digest sha256(const std::uint8_t* data, std::size_t length);
DCM1Container parse_dcm1(const std::vector<std::uint8_t>& bytes);
} // namespace dc::ml
