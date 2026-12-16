/*
 * Host tests for portable quantized inference primitives.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/quantized.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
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
        const std::int8_t weights[] = {2,4,6,8,10,-2,-4,-6,-8,-10};
        const std::int8_t input[] = {1,2,3,4,5};
        const float scales[] = {0.5f,0.25f,0.5f,0.25f};
        float output[2] = {};
        dc::ml::Int8MatrixView symmetric{
            weights,scales,nullptr,2,5,3,4,dc::ml::QuantizationKind::Symmetric
        };
        dc::ml::int8_matvec(symmetric,input,5,0.5f,output,2);
        near(output[0],17.25f,1e-6f,"symmetric row 0 mismatch");
        near(output[1],-17.25f,1e-6f,"symmetric row 1 mismatch");

        const std::int8_t asymmetric_weights[] = {11,12,13};
        const std::int8_t asymmetric_zeros[] = {10,10};
        const float asymmetric_scales[] = {0.5f,0.25f};
        const std::int8_t asymmetric_input[] = {2,2,2};
        float asymmetric_output[1] = {};
        dc::ml::Int8MatrixView asymmetric{
            asymmetric_weights,asymmetric_scales,asymmetric_zeros,
            1,3,2,2,dc::ml::QuantizationKind::Asymmetric
        };
        dc::ml::int8_matvec(asymmetric,asymmetric_input,3,0.5f,asymmetric_output,1);
        near(asymmetric_output[0],2.25f,1e-6f,"asymmetric result mismatch");

        bool rejected = false;
        try { dc::ml::int8_matvec(symmetric,input,4,0.5f,output,2); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"dimension mismatch was not rejected");

        rejected = false;
        const float invalid_scales[] = {0.5f,0.0f,0.5f,0.25f};
        symmetric.scales = invalid_scales;
        try { dc::ml::int8_matvec(symmetric,input,5,0.5f,output,2); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"zero quantization scale was not rejected");

        rejected = false;
        asymmetric.zero_points = nullptr;
        try { dc::ml::int8_matvec(asymmetric,asymmetric_input,3,0.5f,asymmetric_output,1); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"missing asymmetric zero points were not rejected");

        const std::int8_t nibble_values[] = {-8,-1,0,7,3, 1,2,3,4,5};
        std::uint8_t packed[5] = {};
        dc::ml::pack_int4(nibble_values,10,packed,sizeof(packed));
        std::int8_t unpacked[10] = {};
        dc::ml::unpack_int4(packed,sizeof(packed),10,unpacked,10);
        for (std::size_t i=0;i<10;++i)
            require(unpacked[i]==nibble_values[i],"INT4 pack/unpack round trip mismatch");

        const float int4_scales[] = {0.5f,0.25f,1.0f,0.5f};
        const float int4_input[] = {1,2,3,4,5};
        const std::int8_t int4_matrix[] = {2,4,6,8,10,-2,-4,-6,-8,-10};
        std::uint8_t int4_packed[5] = {};
        dc::ml::pack_int4(int4_matrix,10,int4_packed,sizeof(int4_packed));
        float int4_output[2] = {};
        dc::ml::int4_matvec(int4_packed,sizeof(int4_packed),2,5,3,
                            int4_scales,4,int4_input,5,int4_output,2);
        near(int4_output[0],17.25f,1e-6f,"INT4 row 0 matvec mismatch");
        near(int4_output[1],-34.5f,1e-6f,"INT4 row 1 matvec mismatch");

        rejected = false;
        const std::int8_t invalid_nibble[] = {8};
        try { dc::ml::pack_int4(invalid_nibble,1,int4_packed,sizeof(int4_packed)); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"out-of-range INT4 value was accepted");

        require(dc::ml::float_to_fp16(1.0f)==0x3c00U,"FP16 1.0 encoding mismatch");
        require(dc::ml::float_to_fp16(-2.0f)==0xc000U,"FP16 -2.0 encoding mismatch");
        require(dc::ml::float_to_fp16(0.0f)==0x0000U,"FP16 zero encoding mismatch");
        require(dc::ml::float_to_fp16(65504.0f)==0x7bffU,"FP16 max finite encoding mismatch");
        near(dc::ml::fp16_to_float(0x0001U),std::ldexp(1.0f,-24),0.0f,
             "FP16 minimum subnormal decode mismatch");
        near(dc::ml::fp16_to_float(0x3c00U),1.0f,0.0f,"FP16 decode mismatch");
        require(std::isinf(dc::ml::fp16_to_float(0x7c00U)),"FP16 infinity decode mismatch");
        require(std::isnan(dc::ml::fp16_to_float(dc::ml::float_to_fp16(
            std::numeric_limits<float>::quiet_NaN()))),"FP16 NaN round trip mismatch");
        require(dc::ml::float_to_fp16(std::ldexp(1.0f,-24))==0x0001U,
                "FP16 minimum subnormal encode mismatch");
        require(dc::ml::float_to_fp16(std::ldexp(1.0f,-25))==0x0000U,
                "FP16 ties-to-even underflow mismatch");

        std::cout << "quantized inference primitive tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "quantized inference primitive tests failed: " << error.what() << '\n';
        return 1;
    }
}
