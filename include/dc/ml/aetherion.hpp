/*
 * Stable Aetherion Studio inference facade.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#pragma once
#include "dc/ml/model_config.hpp"
#include "dc/ml/tokenizer.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dc::ml {
enum class AetherionErrorCode {
    InvalidArtifact, UnsupportedArchitecture, TokenizerMismatch,
    InvalidPrompt, ContextLimit, SessionNotReady
};
class AetherionError final : public std::runtime_error {
public:
    AetherionError(AetherionErrorCode code,const std::string& message)
        :std::runtime_error(message),code_(code){}
    AetherionErrorCode code() const noexcept { return code_; }
private:
    AetherionErrorCode code_;
};
struct AetherionMemoryUsage {
    std::size_t model_weight_estimate_bytes=0;
    std::size_t workspace_allocated_bytes=0;
    std::size_t workspace_active_bytes=0;
    bool tokenizer_bytes_known=false;
};
class AetherionRuntime {
public:
    static std::unique_ptr<AetherionRuntime> load_dcm1(
        const std::vector<std::uint8_t>& verified_artifact,
        std::unique_ptr<ITokenizer> tokenizer);
    ~AetherionRuntime();
    AetherionRuntime(const AetherionRuntime&)=delete;
    AetherionRuntime& operator=(const AetherionRuntime&)=delete;
    AetherionRuntime(AetherionRuntime&&) noexcept;
    AetherionRuntime& operator=(AetherionRuntime&&) noexcept;

    const ModelConfig& model_config() const noexcept;
    void prefill(std::string_view prompt,bool add_bos=true);
    void begin_generation(std::size_t max_new_tokens);
    bool generate_next(std::uint32_t& token);
    void stop() noexcept;
    void reset() noexcept;
    std::string decode_generated(bool skip_special=true) const;
    std::size_t generated_token_count() const noexcept;
    AetherionMemoryUsage memory_usage() const;
private:
    struct Impl;
    explicit AetherionRuntime(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
} // namespace dc::ml
