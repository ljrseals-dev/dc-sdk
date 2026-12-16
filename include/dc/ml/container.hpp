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
struct DCM1Container {
    std::uint32_t architecture = 0;
    std::vector<ContainerTensor> tensors;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_length = 0;
};
using Sha256Digest = std::array<std::uint8_t, 32>;
Sha256Digest sha256(const std::uint8_t* data, std::size_t length);
DCM1Container parse_dcm1(const std::vector<std::uint8_t>& bytes);
} // namespace dc::ml
