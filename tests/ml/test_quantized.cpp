/*
 * Host tests for portable grouped INT8 inference primitives.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/quantized.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void near(float actual, float expected, float tolerance, const char* message) {
    require(std::fabs(actual - expected) <= tolerance, message);
}
}

int main() {
    try {
        // Two output rows, five columns, group size three. The final group
        // is intentionally partial to exercise boundary handling.
        const std::int8_t weights[] = {
            2, 4, 6, 8, 10,
            -2, -4, -6, -8, -10
        };
        const std::int8_t input[] = {1, 2, 3, 4, 5};
        const float scales[] = {0.5f, 0.25f, 0.5f, 0.25f};
        const float activation_scale = 0.5f;
        float output[2] = {};
        dc::ml::Int8MatrixView symmetric{
            weights, scales, nullptr, 2, 5, 3, 4,
            dc::ml::QuantizationKind::Symmetric
        };
        dc::ml::int8_matvec(symmetric, input, 5, activation_scale, output, 2);
        near(output[0], 14.5f, 1e-6f, "symmetric row 0 mismatch");
        near(output[1], -14.5f, 1e-6f, "symmetric row 1 mismatch");

        const std::int8_t asymmetric_weights[] = {11, 12, 13};
        const std::int8_t asymmetric_zeros[] = {10, 10};
        const float asymmetric_scales[] = {0.5f, 0.25f};
        const std::int8_t asymmetric_input[] = {2, 2, 2};
        float asymmetric_output[1] = {};
        dc::ml::Int8MatrixView asymmetric{
            asymmetric_weights, asymmetric_scales, asymmetric_zeros,
            1, 3, 2, 2, dc::ml::QuantizationKind::Asymmetric
        };
        dc::ml::int8_matvec(asymmetric, asymmetric_input, 3, 0.5f,
                            asymmetric_output, 1);
        near(asymmetric_output[0], 1.25f, 1e-6f, "asymmetric result mismatch");

        bool rejected = false;
        try {
            dc::ml::int8_matvec(symmetric, input, 4, 0.5f, output, 2);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "dimension mismatch was not rejected");

        rejected = false;
        const float invalid_scales[] = {0.5f, 0.0f, 0.5f, 0.25f};
        symmetric.scales = invalid_scales;
        try {
            dc::ml::int8_matvec(symmetric, input, 5, 0.5f, output, 2);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "zero quantization scale was not rejected");

        rejected = false;
        asymmetric.zero_points = nullptr;
        try {
            dc::ml::int8_matvec(asymmetric, asymmetric_input, 3, 0.5f,
                                asymmetric_output, 1);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "missing asymmetric zero points were not rejected");

        std::cout << "INT8 quantized kernel tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "INT8 quantized kernel tests failed: " << error.what() << '\n';
        return 1;
    }
}
