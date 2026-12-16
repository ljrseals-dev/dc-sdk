/*
 * Portable quantized inference primitives.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace dc::ml {

enum class QuantizationKind : std::uint8_t {
    Symmetric = 0,
    Asymmetric = 1
};

struct Int8MatrixView {
    const std::int8_t* weights = nullptr;
    const float* scales = nullptr;
    const std::int8_t* zero_points = nullptr;
    std::size_t rows = 0;
    std::size_t columns = 0;
    std::size_t group_size = 0;
    std::size_t scale_count = 0;
    QuantizationKind kind = QuantizationKind::Symmetric;
};

void int8_matvec(const Int8MatrixView& matrix,
                 const std::int8_t* input,
                 std::size_t input_size,
                 float input_scale,
                 float* output,
                 std::size_t output_size);

// Signed two's-complement INT4: low nibble first, odd final high nibble zero.
std::size_t packed_int4_size(std::size_t value_count);
void pack_int4(const std::int8_t* values, std::size_t value_count,
               std::uint8_t* packed, std::size_t packed_size);
void unpack_int4(const std::uint8_t* packed, std::size_t packed_size,
                 std::size_t value_count, std::int8_t* values,
                 std::size_t values_size);

// Row-major INT4 weights with symmetric per-row/per-input-group scales.
// Packed storage is the flattened row-major matrix, two values per byte.
void int4_matvec(const std::uint8_t* packed_weights,
                 std::size_t packed_size,
                 std::size_t rows,
                 std::size_t columns,
                 std::size_t group_size,
                 const float* scales,
                 std::size_t scale_count,
                 const float* input,
                 std::size_t input_size,
                 float* output,
                 std::size_t output_size);

// IEEE-754 binary16 conversion using round-to-nearest, ties-to-even.
std::uint16_t float_to_fp16(float value) noexcept;
float fp16_to_float(std::uint16_t value) noexcept;

} // namespace dc::ml
