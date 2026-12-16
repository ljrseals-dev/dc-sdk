/*
 * Checked decoder memory planning.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "dc/ml/model_config.hpp"
#include <cstddef>

namespace dc::ml {

struct DecoderMemoryEstimate {
    std::size_t parameter_count = 0;
    std::size_t weight_payload_bytes = 0;
    std::size_t weight_scale_bytes = 0;
    std::size_t kv_cache_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t total_bytes = 0;
};

// Estimates the current decoder tensor layout. INT8/INT4 include FP32
// per-row/per-group symmetric weight scales. KV cache estimates are limited
// to FP32/FP16. Scratch is a conservative host-side forward-pass upper bound.
// This is a planning estimate, not an allocator-enforced runtime budget.
DecoderMemoryEstimate estimate_decoder_memory(
    const ModelConfig& config,
    DataType weight_type,
    DataType kv_cache_type = DataType::FP32,
    std::size_t quantization_group_size = 64);

} // namespace dc::ml
