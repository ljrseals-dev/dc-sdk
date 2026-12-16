/*
 * Model architecture registry. Unsupported families are discoverable but not executable.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "dc/ml/model_config.hpp"
#include <cstdint>

namespace dc::ml {
struct ArchitectureCapabilities {
    Architecture architecture;
    bool inference_available;
    bool causal_attention;
    bool grouped_query_attention;
    const char* name;
};
const ArchitectureCapabilities* architecture_capabilities(Architecture id) noexcept;
} // namespace dc::ml
