/*
 * Portable grouped INT8, packed INT4, and FP16 primitives.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/quantized.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace dc::ml {
namespace {
std::size_t checked_group_count(std::size_t columns, std::size_t group_size) {
    if (group_size == 0) throw std::invalid_argument("quantization group size is zero");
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

std::size_t packed_int4_size(std::size_t count) {
    return count / 2U + count % 2U;
}

void pack_int4(const std::int8_t* values, std::size_t count,
               std::uint8_t* packed, std::size_t packed_size) {
    const std::size_t required = packed_int4_size(count);
    if ((count != 0 && (!values || !packed)) || packed_size < required)
        throw std::invalid_argument("INT4 pack buffer is null or too small");
    for (std::size_t i = 0; i < count; ++i) {
        if (values[i] < -8 || values[i] > 7)
            throw std::invalid_argument("INT4 value is outside signed nibble range");
    }
    for (std::size_t i = 0; i < required; ++i) packed[i] = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto nibble = static_cast<std::uint8_t>(
            static_cast<std::uint8_t>(values[i]) & 0x0fU);
        const unsigned shift = (i & 1U) == 0U ? 0U : 4U;
        packed[i / 2U] = static_cast<std::uint8_t>(
            packed[i / 2U] | static_cast<std::uint8_t>(nibble << shift));
    }
}

void unpack_int4(const std::uint8_t* packed, std::size_t packed_size,
                 std::size_t count, std::int8_t* values,
                 std::size_t values_size) {
    const std::size_t required = packed_int4_size(count);
    if ((count != 0 && (!packed || !values)) ||
        packed_size < required || values_size < count)
        throw std::invalid_argument("INT4 unpack buffer is null or too small");
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned shift = (i & 1U) == 0U ? 0U : 4U;
        const std::uint8_t nibble = static_cast<std::uint8_t>(
            (packed[i / 2U] >> shift) & 0x0fU);
        values[i] = nibble < 8U
            ? static_cast<std::int8_t>(nibble)
            : static_cast<std::int8_t>(static_cast<int>(nibble) - 16);
    }
}

void int4_matvec(const std::uint8_t* packed, std::size_t packed_bytes,
                 std::size_t rows, std::size_t columns, std::size_t group_size,
                 const float* scales, std::size_t scale_count,
                 const float* input, std::size_t input_size,
                 float* output, std::size_t output_size) {
    if (!packed || !scales || !input || !output || rows == 0 || columns == 0)
        throw std::invalid_argument("INT4 matvec received null or empty input");
    if (input_size != columns || output_size < rows)
        throw std::invalid_argument("INT4 matvec dimension mismatch");
    if (rows > std::numeric_limits<std::size_t>::max() / columns)
        throw std::length_error("INT4 matrix element count overflows size_t");
    const std::size_t elements = rows * columns;
    if (packed_bytes < packed_int4_size(elements))
        throw std::invalid_argument("INT4 packed weight buffer is too small");
    const std::size_t groups = checked_group_count(columns, group_size);
    if (rows > std::numeric_limits<std::size_t>::max() / groups ||
        scale_count != rows * groups)
        throw std::invalid_argument("INT4 scale metadata count mismatch");

    for (std::size_t row = 0; row < rows; ++row) {
        double sum = 0.0;
        for (std::size_t group = 0; group < groups; ++group) {
            const float scale = scales[row * groups + group];
            if (!std::isfinite(scale) || scale <= 0.0f)
                throw std::invalid_argument("INT4 weight scale must be finite and positive");
            const std::size_t begin = group * group_size;
            const std::size_t remaining = columns - begin;
            const std::size_t end = begin + (remaining < group_size ? remaining : group_size);
            double partial = 0.0;
            for (std::size_t col = begin; col < end; ++col) {
                const std::size_t index = row * columns + col;
                const unsigned shift = (index & 1U) == 0U ? 0U : 4U;
                const std::uint8_t nibble = static_cast<std::uint8_t>(
                    (packed[index / 2U] >> shift) & 0x0fU);
                const int q = nibble < 8U ? static_cast<int>(nibble)
                                          : static_cast<int>(nibble) - 16;
                partial += static_cast<double>(q) * input[col];
            }
            sum += partial * static_cast<double>(scale);
        }
        output[row] = static_cast<float>(sum);
    }
}

std::uint16_t float_to_fp16(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        if (mantissa == 0U) return static_cast<std::uint16_t>(sign | 0x7c00U);
        std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13U);
        if (payload == 0U) payload = 1U;
        return static_cast<std::uint16_t>(sign | 0x7c00U | payload | 0x0200U);
    }
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00U);
    if (half_exponent <= 0) {
        if (half_exponent < -10) return sign;
        const std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder = significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (rounded & 1U)))
            ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    std::uint32_t half_mantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (half_mantissa & 1U))) {
        ++half_mantissa;
        if (half_mantissa == 0x400U) {
            half_mantissa = 0U;
            if (half_exponent + 1 >= 31)
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint16_t>(half_exponent + 1) << 10U));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint16_t>(half_exponent) << 10U) |
        static_cast<std::uint16_t>(half_mantissa));
}

float fp16_to_float(std::uint16_t value) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x03ffU;
    std::uint32_t bits = 0;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x03ffU;
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
                   (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
} // namespace dc::ml
