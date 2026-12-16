/*
 * Portable reference operators. SH-4 kernels must preserve these semantics.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "dc/ml/tensor.hpp"
#include <cstddef>
#include <vector>

namespace dc::ml::ops {
Tensor matmul(const Tensor& a, const Tensor& b);
void rms_norm(float* x, const float* weight, std::size_t n, float epsilon);
void softmax(float* values, std::size_t n);
void rope(float* q, float* k, std::size_t heads, std::size_t kv_heads,
          std::size_t head_dim, std::size_t position, float theta);
void swiglu(const float* gate, const float* up, float* out, std::size_t n);
void causal_gqa_attention(const float* q, const float* key_cache,
                          const float* value_cache, float* output,
                          std::size_t query_heads, std::size_t kv_heads,
                          std::size_t head_dim, std::size_t position);
} // namespace dc::ml::ops
