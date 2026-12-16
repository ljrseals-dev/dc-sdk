/*
 * Minimal contiguous tensor for the Dreamcast inference core.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include <cstddef>
#include <vector>
#include <stdexcept>
#include <limits>

namespace dc::ml {
class Tensor {
public:
    Tensor() = default;
    explicit Tensor(const std::vector<std::size_t>& shape, float value = 0.0f)
        : shape_(shape), data_(element_count(shape), value) {}
    const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    std::size_t size() const noexcept { return data_.size(); }
    float* data() noexcept { return data_.data(); }
    const float* data() const noexcept { return data_.data(); }
    float& operator[](std::size_t i) { return data_.at(i); }
    const float& operator[](std::size_t i) const { return data_.at(i); }
    static std::size_t element_count(const std::vector<std::size_t>& shape) {
        if (shape.empty()) throw std::invalid_argument("tensor shape is empty");
        std::size_t n = 1;
        for (const auto d : shape) {
            if (!d || n > std::numeric_limits<std::size_t>::max() / d)
                throw std::invalid_argument("invalid or overflowing tensor shape");
            n *= d;
        }
        return n;
    }
private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
};
} // namespace dc::ml
