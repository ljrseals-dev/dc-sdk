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

// Row-major signed INT8 weights. Scales and zero points are stored per
// contiguous group of input columns, independently for each output row.
// scale_count must equal rows * ceil(columns / group_size).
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

// Computes y = W*x. Activations are signed INT8 with a single positive
// scale. Accumulation is int64; dequantization is performed group by group.
// Output must contain at least matrix.rows floats. No allocation occurs.
void int8_matvec(const Int8MatrixView& matrix,
                 const std::int8_t* input,
                 std::size_t input_size,
                 float input_scale,
                 float* output,
                 std::size_t output_size);

// Signed two's-complement INT4 packing. The first value occupies the low
// nibble; the second occupies the high nibble. Values must be in [-8, 7].
// For odd counts, the unused high nibble of the final byte is zero.
std::size_t packed_int4_size(std::size_t value_count);
void pack_int4(const std::int8_t* values, std::size_t value_count,
               std::uint8_t* packed, std::size_t packed_size);
void unpack_int4(const std::uint8_t* packed, std::size_t packed_size,
                 std::size_t value_count, std::int8_t* values,
                 std::size_t values_size);

// IEEE-754 binary16 conversion using round-to-nearest, ties-to-even.
// NaN payloads are retained where representable; infinities are preserved.
std::uint16_t float_to_fp16(float value) noexcept;
float fp16_to_float(std::uint16_t value) noexcept;

} // namespace dc::ml
