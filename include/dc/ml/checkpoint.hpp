/*
 * Strict DCM1-to-ModelWeights architecture adapter.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "dc/ml/container.hpp"
#include "dc/ml/model.hpp"
#include <cstdint>
#include <vector>

namespace dc::ml {
// Loads the exact FP32 Llama 3.2 state-dict naming contract documented in
// LLAMA32_CHECKPOINT_MAPPING.md. Re-parses bytes; caller metadata is not trusted.
ModelWeights load_llama32_dcm1(const std::vector<std::uint8_t>& bytes,
                                ModelConfig* loaded_config = nullptr);
} // namespace dc::ml
