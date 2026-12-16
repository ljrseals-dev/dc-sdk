/*
 * Portable prompt prefill and zero-allocation incremental autoregressive generation.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/inference.hpp"
#include <limits>
#include <stdexcept>
namespace dc::ml {
namespace {
std::size_t add(std::size_t a,std::size_t b) {
 if(a>std::numeric_limits<std::size_t>::max()-b) throw std::overflow_error("memory estimate addition overflow");
 return a+b;
}
std::size_t mul(std::size_t a,std::size_t b) {
 if(b&&a>std::numeric_limits<std::size_t>::max()/b) throw std::overflow_error("memory estimate multiplication overflow");
 return a*b;
}
}
InferenceWorkspace::InferenceWorkspace(const ModelConfig& c):config_(c),cache_(c) {
 if(!c.valid()||c.weight_type!=DataType::FP32)
  throw std::invalid_argument("workspace requires a valid FP32 model configuration");
 scratch_.initialize(c);
 logits_.resize(c.vocab_size);
 capacity_bytes_=add(cache_.allocated_bytes(),scratch_.allocated_bytes());
 capacity_bytes_=add(capacity_bytes_,logits_.capacity()*sizeof(float));
 update_peak();
}
void InferenceWorkspace::reset() noexcept { cache_.reset(); update_peak(); }
std::size_t InferenceWorkspace::used_bytes() const noexcept {
 const std::size_t width=static_cast<std::size_t>(config_.key_value_heads)*
                         (config_.hidden_size/config_.attention_heads);
 return cache_.length()*static_cast<std::size_t>(config_.layers)*width*2U*sizeof(float)+
        logits_.size()*sizeof(float);
}
std::size_t InferenceWorkspace::allocated_bytes() const noexcept { return capacity_bytes_; }
void InferenceWorkspace::update_peak() noexcept { if(used_bytes()>peak_bytes_) peak_bytes_=used_bytes(); }
GenerationSession::GenerationSession(const TransformerModel& model):model_(model){}
const std::vector<float>& GenerationSession::prefill(const std::vector<std::uint32_t>& prompt,
                                                      InferenceWorkspace& w) const {
 if(prompt.empty()) throw std::invalid_argument("prompt must contain at least one token");
 if(prompt.size()>model_.config().context_length) throw std::length_error("prompt exceeds model context window");
 if(w.config_.architecture!=model_.config().architecture||w.config_.layers!=model_.config().layers||
    w.config_.hidden_size!=model_.config().hidden_size||w.config_.vocab_size!=model_.config().vocab_size||
    w.config_.context_length!=model_.config().context_length||
    w.config_.attention_heads!=model_.config().attention_heads||
    w.config_.key_value_heads!=model_.config().key_value_heads||
    w.config_.feed_forward_size!=model_.config().feed_forward_size||
    w.config_.norm_epsilon!=model_.config().norm_epsilon||w.config_.rope_theta!=model_.config().rope_theta||
    w.config_.normalization!=model_.config().normalization||
    w.config_.position_encoding!=model_.config().position_encoding||
    w.config_.activation!=model_.config().activation||w.config_.weight_type!=model_.config().weight_type)
  throw std::invalid_argument("inference workspace does not match model configuration");
 w.reset();
 for(const auto token:prompt) model_.forward_into(token,w.cache_,w.scratch_,w.logits_);
 w.update_peak();
 return w.logits_;
}
GenerationResult GenerationSession::generate(const std::vector<std::uint32_t>& prompt,
 const GenerationOptions& options,InferenceWorkspace& w) const {
 if(options.eos_token_id>=model_.config().vocab_size)
  throw std::out_of_range("EOS token is outside model vocabulary");
 const auto& logits=prefill(prompt,w);
 GenerationResult result;
 result.prompt_tokens=prompt.size();
 const std::size_t max_context=static_cast<std::size_t>(model_.config().context_length)-prompt.size()+1U;
 const std::size_t limit=options.max_new_tokens<max_context?options.max_new_tokens:max_context;
 result.tokens.reserve(limit);
 for(std::size_t i=0;i<limit;++i) {
  const auto token=options.sampler?options.sampler(w.logits_):model_.select_greedy(logits);
  if(token>=model_.config().vocab_size) throw std::out_of_range("sampler returned token outside model vocabulary");
  result.tokens.push_back(token);
  if(token==options.eos_token_id) { result.eos_reached=true; break; }
  if(i+1U<limit) model_.forward_into(token,w.cache_,w.scratch_,w.logits_);
  w.update_peak();
 }
 result.context_limited=options.max_new_tokens>limit;
 result.cache_tokens=w.cache_.length();
 return result;
}
MemoryEstimate estimate_memory(const ModelConfig& c,std::size_t tokenizer_bytes) {
 if(!c.valid()||c.weight_type!=DataType::FP32)
  throw std::invalid_argument("memory estimator supports valid FP32 configurations only");
 const std::size_t h=c.hidden_size,v=c.vocab_size,f=c.feed_forward_size;
 const std::size_t d=h/c.attention_heads,kv=mul(c.key_value_heads,d);
 std::size_t per_layer=0;
 per_layer=add(per_layer,h); per_layer=add(per_layer,mul(h,h));
 per_layer=add(per_layer,mul(kv,h)); per_layer=add(per_layer,mul(kv,h));
 per_layer=add(per_layer,mul(h,h)); per_layer=add(per_layer,h);
 per_layer=add(per_layer,mul(f,h)); per_layer=add(per_layer,mul(f,h)); per_layer=add(per_layer,mul(h,f));
 std::size_t weights=mul(v,h); weights=add(weights,mul(v,h)); weights=add(weights,h);
 weights=add(weights,mul(c.layers,per_layer)); weights=mul(weights,sizeof(float));
 const auto cache=mul(mul(mul(mul(c.layers,c.context_length),kv),2U),sizeof(float));
 const auto scratch_floats=add(mul(h,7U),add(mul(f,3U),c.context_length));
 const auto scratch=mul(scratch_floats,sizeof(float));
 const auto logits=mul(v,sizeof(float));
 const auto workspace=add(add(cache,scratch),logits);
 const auto total=add(add(add(weights,cache),scratch),add(logits,tokenizer_bytes));
 MemoryEstimate out; out.model_weight_bytes=weights; out.kv_cache_bytes=cache;
 out.activation_bytes=add(scratch,logits); out.workspace_bytes=workspace;
 out.tokenizer_bytes=tokenizer_bytes; out.total_runtime_bytes=total; out.context_tokens=c.context_length;
 return out;
}
} // namespace dc::ml
