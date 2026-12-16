/*
 * Stable Aetherion Studio inference facade implementation.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/aetherion.hpp"
#include "dc/ml/checkpoint.hpp"
#include "dc/ml/inference.hpp"
#include "dc/ml/model.hpp"
#include <algorithm>
#include <utility>

namespace dc::ml {
struct AetherionRuntime::Impl {
    std::unique_ptr<TransformerModel> model;
    std::unique_ptr<ITokenizer> tokenizer;
    std::unique_ptr<InferenceWorkspace> workspace;
    std::vector<std::uint32_t> prompt_tokens;
    std::vector<std::uint32_t> generated_tokens;
    std::size_t generation_limit=0;
    bool prefetched=false;
    bool stopped=false;
};

AetherionRuntime::AetherionRuntime(std::unique_ptr<Impl> impl):impl_(std::move(impl)){}
AetherionRuntime::~AetherionRuntime()=default;
AetherionRuntime::AetherionRuntime(AetherionRuntime&&) noexcept=default;
AetherionRuntime& AetherionRuntime::operator=(AetherionRuntime&&) noexcept=default;

std::unique_ptr<AetherionRuntime> AetherionRuntime::load_dcm1(
    const std::vector<std::uint8_t>& artifact,std::unique_ptr<ITokenizer> tokenizer) {
    if(!tokenizer)
        throw AetherionError(AetherionErrorCode::TokenizerMismatch,"Aetherion requires an application tokenizer");
    ModelConfig config;
    ModelWeights weights;
    try {
        weights=load_llama32_dcm1(artifact,&config);
    } catch(const std::exception& error) {
        throw AetherionError(AetherionErrorCode::InvalidArtifact,error.what());
    }
    try {
        tokenizer->validate_model_vocabulary(config.vocab_size);
        const auto& special=tokenizer->metadata().special;
        const std::int32_t ids[]={special.bos,special.eos,special.unknown};
        for(const auto id:ids)
            if(id < -1 || (id >= 0 && static_cast<std::uint32_t>(id) >= config.vocab_size))
                throw std::out_of_range("tokenizer special token ID outside model vocabulary");
    } catch(const std::exception& error) {
        throw AetherionError(AetherionErrorCode::TokenizerMismatch,error.what());
    }
    try {
        auto impl=std::make_unique<Impl>();
        impl->model=std::make_unique<TransformerModel>(config,std::move(weights));
        impl->workspace=std::make_unique<InferenceWorkspace>(config);
        impl->tokenizer=std::move(tokenizer);
        return std::unique_ptr<AetherionRuntime>(new AetherionRuntime(std::move(impl)));
    } catch(const std::exception& error) {
        throw AetherionError(AetherionErrorCode::UnsupportedArchitecture,error.what());
    }
}

const ModelConfig& AetherionRuntime::model_config() const noexcept {
    return impl_->model->config();
}
void AetherionRuntime::prefill(std::string_view prompt,bool add_bos) {
    std::vector<std::uint32_t> encoded;
    try {
        encoded=impl_->tokenizer->encode(prompt,add_bos);
        impl_->tokenizer->validate_ids(encoded);
    } catch(const std::exception& error) {
        throw AetherionError(AetherionErrorCode::InvalidPrompt,error.what());
    }
    if(encoded.empty())
        throw AetherionError(AetherionErrorCode::InvalidPrompt,"tokenizer produced an empty prompt");
    if(encoded.size()>impl_->model->config().context_length)
        throw AetherionError(AetherionErrorCode::ContextLimit,"prompt exceeds model context window");
    impl_->workspace->reset();
    for(const auto token:encoded) impl_->workspace->forward_token(*impl_->model,token);
    impl_->prompt_tokens=std::move(encoded);
    impl_->generated_tokens.clear();
    impl_->generation_limit=0;
    impl_->prefetched=true;
    impl_->stopped=false;
}
void AetherionRuntime::begin_generation(std::size_t max_new_tokens) {
    if(!impl_->prefetched)
        throw AetherionError(AetherionErrorCode::SessionNotReady,"prefill must complete before generation");
    const auto context=static_cast<std::size_t>(impl_->model->config().context_length);
    const auto remaining=context-impl_->prompt_tokens.size()+1U;
    impl_->generation_limit=std::min(max_new_tokens,remaining);
    impl_->generated_tokens.clear();
    impl_->generated_tokens.reserve(impl_->generation_limit);
    impl_->stopped=impl_->generation_limit==0;
}
bool AetherionRuntime::generate_next(std::uint32_t& token) {
    if(!impl_->prefetched)
        throw AetherionError(AetherionErrorCode::SessionNotReady,"prefill must complete before generation");
    if(impl_->stopped||impl_->generated_tokens.size()>=impl_->generation_limit) return false;
    token=impl_->model->select_greedy(impl_->workspace->logits());
    impl_->generated_tokens.push_back(token);
    const auto eos=impl_->tokenizer->metadata().special.eos;
    if((eos>=0&&token==static_cast<std::uint32_t>(eos))||
       impl_->generated_tokens.size()>=impl_->generation_limit) {
        impl_->stopped=true;
        return true;
    }
    if(impl_->workspace->cache_length()>=impl_->model->config().context_length) {
        impl_->stopped=true;
        return true;
    }
    impl_->workspace->forward_token(*impl_->model,token);
    return true;
}
void AetherionRuntime::stop() noexcept { impl_->stopped=true; }
void AetherionRuntime::reset() noexcept {
    impl_->workspace->reset();
    impl_->prompt_tokens.clear();
    impl_->generated_tokens.clear();
    impl_->generation_limit=0;
    impl_->prefetched=false;
    impl_->stopped=false;
}
std::string AetherionRuntime::decode_generated(bool skip_special) const {
    return impl_->tokenizer->decode(impl_->generated_tokens,skip_special);
}
std::size_t AetherionRuntime::generated_token_count() const noexcept {
    return impl_->generated_tokens.size();
}
AetherionMemoryUsage AetherionRuntime::memory_usage() const {
    const auto estimate=estimate_memory(impl_->model->config());
    AetherionMemoryUsage usage;
    usage.model_weight_estimate_bytes=estimate.model_weight_bytes;
    usage.workspace_allocated_bytes=impl_->workspace->allocated_bytes();
    usage.workspace_active_bytes=impl_->workspace->active_bytes();
    return usage;
}
} // namespace dc::ml
