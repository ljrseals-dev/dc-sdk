/*
 * Portable grouped INT8 matrix-vector kernel.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/quantized.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace dc::ml {
namespace {
std::size_t checked_group_count(std::size_t columns, std::size_t group_size) {
    if (group_size == 0) throw std::invalid_argument("INT8 group size is zero");
    return columns / group_size + (columns % group_size != 0 ? 1U : 0U);
}
}

void int8_matvec(const Int8MatrixView& m, const std::int8_t* input,
                 std::size_t input_size, float input_scale,
                 float* output, std::size_t output_size) {
    if (!m.weights || !m.scales || !input || !output ||
        m.rows == 0 || m.columns == 0)
        throw std::invalid_argument("INT8 matvec received null or empty input");
    if (input_size != m.columns || output_size < m.rows)
        throw std::invalid_argument("INT8 matvec dimension mismatch");
    if (!std::isfinite(input_scale) || input_scale <= 0.0f)
        throw std::invalid_argument("INT8 activation scale must be finite and positive");
    if (m.kind != QuantizationKind::Symmetric &&
        m.kind != QuantizationKind::Asymmetric)
        throw std::invalid_argument("unsupported INT8 quantization kind");
    if (m.kind == QuantizationKind::Asymmetric && !m.zero_points)
        throw std::invalid_argument("asymmetric INT8 requires zero points");

    const std::size_t groups = checked_group_count(m.columns, m.group_size);
    if (m.rows > std::numeric_limits<std::size_t>::max() / groups ||
        m.scale_count != m.rows * groups)
        throw std::invalid_argument("INT8 scale metadata count mismatch");
    if (m.rows > std::numeric_limits<std::size_t>::max() / m.columns)
        throw std::length_error("INT8 matrix element count overflows size_t");

    // Worst-case centered product is 255*128. Bound the number of terms
    // before entering the loop so signed int64 accumulation cannot overflow.
    constexpr std::uint64_t max_product = 255U * 128U;
    const auto max_acc_terms =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) /
        max_product;
    if (m.columns > max_acc_terms)
        throw std::length_error("INT8 dot product exceeds safe int64 accumulator bound");

    for (std::size_t row = 0; row < m.rows; ++row) {
        double result = 0.0;
        const std::size_t row_offset = row * m.columns;
        const std::size_t metadata_offset = row * groups;
        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t begin = group * m.group_size;
            const std::size_t remaining = m.columns - begin;
            const std::size_t end = begin + (remaining < m.group_size
                                                  ? remaining : m.group_size);
            const float weight_scale = m.scales[metadata_offset + group];
            if (!std::isfinite(weight_scale) || weight_scale <= 0.0f)
                throw std::invalid_argument("INT8 weight scale must be finite and positive");
            const std::int8_t zero =
                m.kind == QuantizationKind::Asymmetric
                    ? m.zero_points[metadata_offset + group] : 0;
            std::int64_t accumulator = 0;
            for (std::size_t col = begin; col < end; ++col) {
                const auto w = static_cast<std::int32_t>(m.weights[row_offset + col]);
                const auto x = static_cast<std::int32_t>(input[col]);
                accumulator += static_cast<std::int64_t>(
                    w - static_cast<std::int32_t>(zero)) * x;
            }
            result += static_cast<double>(accumulator) *
                      static_cast<double>(input_scale) *
                      static_cast<double>(weight_scale);
        }
        output[row] = static_cast<float>(result);
    }
}
} // namespace dc::ml
