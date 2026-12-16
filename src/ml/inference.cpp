/*
 * Portable prompt prefill and incremental autoregressive generation.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/inference.hpp"
#include <limits>
#include <stdexcept>

namespace dc::ml {
namespace {
std::size_t add(std::size_t a,std::size_t b) {
 if(a>std::numeric_limits<std::size_t>::max()-b)
  throw std::overflow_error("memory estimate addition overflow");
 return a+b;
}
std::size_t mul(std::size_t a,std::size_t b) {
 if(b && a>std::numeric_limits<std::size_t>::max()/b)
  throw std::overflow_error("memory estimate multiplication overflow");
 return a*b;
}
}
InferenceWorkspace::InferenceWorkspace(const ModelConfig& c) : config_(c), cache_(c) {
 const auto kv=mul(static_cast<std::size_t>(c.layers),
                   mul(static_cast<std::size_t>(c.context_length),
                       mul(static_cast<std::size_t>(c.key_value_heads),
                           static_cast<std::size_t>(c.hidden_size/c.attention_heads))));
 const auto cache_bytes=mul(mul(kv,2U),sizeof(float));
 const auto logits_bytes=mul(static_cast<std::size_t>(c.vocab_size),sizeof(float));
 cache_bytes_per_token_=mul(mul(static_cast<std::size_t>(c.layers),
     mul(static_cast<std::size_t>(c.key_value_heads),
         static_cast<std::size_t>(c.hidden_size/c.attention_heads))),
     2U*sizeof(float));
 capacity_bytes_=add(cache_bytes,logits_bytes);
 logits_.reserve(c.vocab_size);
}
void InferenceWorkspace::reset() noexcept {
 cache_.reset();
 logits_.clear();
}
std::size_t InferenceWorkspace::used_bytes() const noexcept {
 return cache_.length()*cache_bytes_per_token_+logits_.capacity()*sizeof(float);
}
GenerationSession::GenerationSession(const TransformerModel& model):model_(model){}
const std::vector<float>& GenerationSession::prefill(
 const std::vector<std::uint32_t>& prompt,InferenceWorkspace& workspace) const {
 if(prompt.empty()) throw std::invalid_argument("prompt must contain at least one token");
 if(prompt.size()>model_.config().context_length)
  throw std::length_error("prompt exceeds model context window");
 workspace.reset();
 for(const auto token:prompt) workspace.logits_=model_.forward(token,workspace.cache_);
 return workspace.logits_;
}
GenerationResult GenerationSession::generate(
 const std::vector<std::uint32_t>& prompt,const GenerationOptions& options,
 InferenceWorkspace& workspace) const {
 if(options.eos_token_id>=model_.config().vocab_size)
  throw std::out_of_range("EOS token is outside model vocabulary");
 GenerationResult result;
 const auto& logits=prefill(prompt,workspace);
 result.prompt_tokens=prompt.size();
 const auto max_by_context=static_cast<std::size_t>(model_.config().context_length)-prompt.size()+1U;
 const auto limit=options.max_new_tokens<max_by_context?options.max_new_tokens:max_by_context;
 for(std::size_t i=0;i<limit;++i) {
  const auto token=options.sampler?options.sampler(workspace.logits_):
                                   model_.select_greedy(workspace.logits_);
  if(token>=model_.config().vocab_size)
   throw std::out_of_range("sampler returned token outside model vocabulary");
  result.tokens.push_back(token);
  if(token==options.eos_token_id) { result.eos_reached=true; break; }
  if(i+1U<limit) workspace.logits_=model_.forward(token,workspace.cache_);
 }
 result.context_limited=!result.eos_reached && result.tokens.size()==limit &&
                        options.max_new_tokens>limit;
 result.cache_tokens=workspace.cache_.length();
 (void)logits;
 return result;
}
MemoryEstimate estimate_memory(const ModelConfig& c,std::size_t tokenizer_bytes) {
 if(!c.valid() || c.weight_type!=DataType::FP32)
  throw std::invalid_argument("memory estimator supports valid FP32 configurations only");
 const std::size_t h=c.hidden_size, v=c.vocab_size, f=c.feed_forward_size;
 const std::size_t d=h/c.attention_heads, kv=mul(c.key_value_heads,d);
 std::size_t per_layer=0;
 per_layer=add(per_layer,mul(h,1U)); // attention norm
 per_layer=add(per_layer,mul(h,h)); // query
 per_layer=add(per_layer,mul(kv,h)); // key
 per_layer=add(per_layer,mul(kv,h)); // value
 per_layer=add(per_layer,mul(h,h)); // attention output
 per_layer=add(per_layer,mul(h,1U)); // FFN norm
 per_layer=add(per_layer,mul(f,h)); // gate
 per_layer=add(per_layer,mul(f,h)); // up
 per_layer=add(per_layer,mul(h,f)); // down
 std::size_t weights=mul(v,h); // embedding
 weights=add(weights,mul(v,h)); // output projection (tied weights are materialized)
 weights=add(weights,h);
 weights=add(weights,mul(c.layers,per_layer));
 weights=mul(weights,sizeof(float));
 const auto cache_floats=mul(mul(mul(c.layers,c.context_length),kv),2U);
 const auto cache_bytes=mul(cache_floats,sizeof(float));
 const auto activation_floats=add(add(mul(h,8U),add(mul(f,3U),mul(v,1U))),
                                  static_cast<std::size_t>(c.context_length));
 const auto activation_bytes=mul(activation_floats,sizeof(float));
 const auto workspace_bytes=activation_bytes;
 auto total=add(weights,cache_bytes);
 total=add(total,activation_bytes);
 total=add(total,tokenizer_bytes);
 MemoryEstimate out;
 out.model_weight_bytes=weights; out.kv_cache_bytes=cache_bytes;
 out.activation_bytes=activation_bytes; out.workspace_bytes=workspace_bytes;
 out.tokenizer_bytes=tokenizer_bytes; out.total_runtime_bytes=total;
 out.context_tokens=c.context_length;
 return out;
}
} // namespace dc::ml
