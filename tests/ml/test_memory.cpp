/*
 * Host tests for checked decoder memory planning.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/memory.hpp"

#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() {
    try {
        dc::ml::ModelConfig config;
        const auto fp32 = dc::ml::estimate_decoder_memory(
            config,dc::ml::DataType::FP32,dc::ml::DataType::FP32);
        const auto fp16 = dc::ml::estimate_decoder_memory(
            config,dc::ml::DataType::FP16,dc::ml::DataType::FP16);
        const auto int8 = dc::ml::estimate_decoder_memory(
            config,dc::ml::DataType::INT8,dc::ml::DataType::FP16,64);
        const auto int4 = dc::ml::estimate_decoder_memory(
            config,dc::ml::DataType::INT4,dc::ml::DataType::FP16,64);
        require(fp32.parameter_count == fp16.parameter_count,
                "parameter count changed with storage type");
        require(fp32.weight_payload_bytes == fp32.parameter_count * 4U,
                "FP32 payload size mismatch");
        require(fp16.weight_payload_bytes == fp16.parameter_count * 2U,
                "FP16 payload size mismatch");
        require(int8.weight_payload_bytes == int8.parameter_count,
                "INT8 payload size mismatch");
        require(int4.weight_payload_bytes == int4.parameter_count / 2U +
                int4.parameter_count % 2U,"INT4 packed payload size mismatch");
        require(int8.weight_scale_bytes > 0 && int4.weight_scale_bytes > 0,
                "quantized scale metadata was not counted");
        require(fp16.kv_cache_bytes * 2U == fp32.kv_cache_bytes,
                "FP16 KV estimate is not half of FP32");
        require(fp32.total_bytes == fp32.weight_payload_bytes +
                fp32.weight_scale_bytes + fp32.kv_cache_bytes + fp32.scratch_bytes,
                "FP32 total estimate mismatch");

        bool rejected = false;
        try {
            (void)dc::ml::estimate_decoder_memory(
                config,dc::ml::DataType::INT4,dc::ml::DataType::FP16,0);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"zero quantization group size was accepted");

        rejected = false;
        try {
            (void)dc::ml::estimate_decoder_memory(
                config,dc::ml::DataType::INT8,dc::ml::DataType::INT8,64);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected,"unsupported quantized KV estimate was accepted");

        std::cout << "decoder memory estimate tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "decoder memory estimate tests failed: " << error.what() << '\n';
        return 1;
    }
}
