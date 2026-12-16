/*
 * Prompt prefill, generation session, reusable workspace and memory accounting.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "dc/ml/model.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
namespace dc::ml {
class InferenceWorkspace {
public:
 explicit InferenceWorkspace(const ModelConfig& config);
 void reset() noexcept;
 void forward_token(const TransformerModel& model,std::uint32_t token);
 const std::vector<float>& logits() const noexcept { return logits_; }
 std::size_t cache_length() const noexcept { return cache_.length(); }
 std::size_t cache_capacity() const noexcept { return cache_.capacity(); }
 std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
 std::size_t used_bytes() const noexcept;
 std::size_t available_bytes() const noexcept { return capacity_bytes_>used_bytes()?capacity_bytes_-used_bytes():0; }
 std::size_t allocated_bytes() const noexcept;
 std::size_t active_bytes() const noexcept { return used_bytes(); }
 std::size_t peak_bytes() const noexcept { return peak_bytes_; }
private:
 friend class GenerationSession;
 ModelConfig config_;
 KVCache cache_;
 TransformerScratch scratch_;
 std::vector<float> logits_;
 std::size_t capacity_bytes_=0,peak_bytes_=0;
 void update_peak() noexcept;
};
struct GenerationOptions {
 std::size_t max_new_tokens=32;
 std::uint32_t eos_token_id=0;
 std::function<std::uint32_t(const std::vector<float>&)> sampler;
 std::function<void(std::uint32_t)> token_callback;
};
struct GenerationResult {
 std::vector<std::uint32_t> tokens;
 bool eos_reached=false,context_limited=false;
 std::size_t prompt_tokens=0,cache_tokens=0;
};
class GenerationSession {
public:
 explicit GenerationSession(const TransformerModel& model);
 const std::vector<float>& prefill(const std::vector<std::uint32_t>& prompt,
                                   InferenceWorkspace& workspace) const;
 GenerationResult generate(const std::vector<std::uint32_t>& prompt,
                           const GenerationOptions& options,
                           InferenceWorkspace& workspace) const;
private:
 const TransformerModel& model_;
};
struct MemoryEstimate {
 std::size_t model_weight_bytes=0,kv_cache_bytes=0,activation_bytes=0;
 std::size_t workspace_bytes=0,tokenizer_bytes=0,runtime_overhead_bytes=0;
 std::size_t required_bytes=0,total_runtime_bytes=0,context_tokens=0;
};
MemoryEstimate estimate_memory(const ModelConfig& config,std::size_t tokenizer_bytes=0,
                                std::size_t runtime_overhead_bytes=0);
class InferenceBackend {
public:
 virtual ~InferenceBackend()=default;
 virtual const char* name() const noexcept=0;
 virtual bool supports(const ModelConfig& config) const noexcept=0;
};
class PortableCpp17Backend final:public InferenceBackend {
public:
 const char* name() const noexcept override { return "portable-cpp17"; }
 bool supports(const ModelConfig& c) const noexcept override {
  return c.valid()&&c.weight_type==DataType::FP32;
 }
};
} // namespace dc::ml
