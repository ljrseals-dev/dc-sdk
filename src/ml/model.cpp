/*
 * Portable autoregressive decoder-only transformer execution.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/model.hpp"
#include "dc/ml/operators.hpp"
#include "dc/ml/architecture.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
namespace dc::ml {
namespace {
std::size_t checked_mul(std::size_t a,std::size_t b) {
 if(b && a>std::numeric_limits<std::size_t>::max()/b)
  throw std::overflow_error("transformer workspace size overflow");
 return a*b;
}
void require_size(const std::vector<float>& values,std::size_t expected,const char* name) {
 if(values.size()!=expected) throw std::invalid_argument(std::string("weight size mismatch: ")+name);
 for(float value:values) if(!std::isfinite(value))
  throw std::invalid_argument(std::string("non-finite weight: ")+name);
}
void linear_into(const std::vector<float>& weights,const float* input,
                 std::size_t in_width,float* output,std::size_t out_width) {
 for(std::size_t row=0;row<out_width;++row) {
  double sum=0.0;
  const float* w=weights.data()+row*in_width;
  for(std::size_t col=0;col<in_width;++col)
   sum+=static_cast<double>(w[col])*input[col];
  output[row]=static_cast<float>(sum);
 }
}
void validate_weights(const ModelConfig& c,const ModelWeights& w) {
 const std::size_t h=c.hidden_size,d=h/c.attention_heads;
 const std::size_t kv=static_cast<std::size_t>(c.key_value_heads)*d,f=c.feed_forward_size;
 require_size(w.token_embedding,checked_mul(c.vocab_size,h),"token_embedding");
 require_size(w.final_norm,h,"final_norm");
 require_size(w.vocabulary_projection,checked_mul(c.vocab_size,h),"vocabulary_projection");
 if(w.layers.size()!=c.layers) throw std::invalid_argument("weight layer count does not match model config");
 for(const auto& l:w.layers) {
  require_size(l.attention_norm,h,"attention_norm"); require_size(l.query,checked_mul(h,h),"query");
  require_size(l.key,checked_mul(kv,h),"key"); require_size(l.value,checked_mul(kv,h),"value");
  require_size(l.attention_output,checked_mul(h,h),"attention_output");
  require_size(l.feed_forward_norm,h,"feed_forward_norm");
  require_size(l.gate,checked_mul(f,h),"gate"); require_size(l.up,checked_mul(f,h),"up");
  require_size(l.down,checked_mul(h,f),"down");
 }
}
}
void TransformerScratch::initialize(const ModelConfig& c) {
 if(!c.valid()) throw std::invalid_argument("cannot initialize scratch for invalid config");
 const std::size_t h=c.hidden_size,f=c.feed_forward_size;
 const std::size_t kv=static_cast<std::size_t>(c.key_value_heads)*(h/c.attention_heads);
 x.resize(h); normalized.resize(h); q.resize(h); k.resize(kv); v.resize(kv);
 scores.resize(c.context_length); attended.resize(h); projected.resize(h);
 gate.resize(f); up.resize(f); hidden.resize(f); down.resize(h);
}
std::size_t TransformerScratch::allocated_bytes() const noexcept {
 const std::vector<float>* arrays[]={&x,&normalized,&q,&k,&v,&scores,&attended,&projected,&gate,&up,&hidden,&down};
 std::size_t total=0;
 for(const auto* a:arrays) total+=a->capacity()*sizeof(float);
 return total;
}
KVCache::KVCache(const ModelConfig& c):config_(c) {
 if(!c.valid()) throw std::invalid_argument("cannot allocate KV cache for invalid config");
 capacity_=c.context_length;
 kv_width_=checked_mul(c.key_value_heads,c.hidden_size/c.attention_heads);
 const auto layer_values=checked_mul(checked_mul(capacity_,kv_width_),2U);
 layers_.resize(c.layers);
 for(auto& layer:layers_) layer.storage.resize(layer_values);
}
void KVCache::reset() noexcept { length_=0; }
std::size_t KVCache::allocated_bytes() const noexcept {
 std::size_t total=0;
 for(const auto& layer:layers_) total+=layer.storage.capacity()*sizeof(float);
 return total;
}
TransformerModel::TransformerModel(ModelConfig c,ModelWeights w):config_(std::move(c)),weights_(std::move(w)) {
 if(!config_.valid()) throw std::invalid_argument("invalid transformer model config");
 const auto architecture=architecture_capabilities(static_cast<Architecture>(config_.architecture));
 if(!architecture||!architecture->inference_available||architecture->architecture!=Architecture::DecoderOnly)
  throw std::invalid_argument("architecture has no executable decoder backend");
 if(config_.normalization!=Normalization::RMSNorm||config_.position_encoding!=PositionEncoding::RoPE||
    config_.activation!=Activation::SwiGLU||config_.weight_type!=DataType::FP32)
  throw std::invalid_argument("portable runner currently supports FP32 RMSNorm/RoPE/SwiGLU");
 head_dim_=config_.hidden_size/config_.attention_heads;
 kv_width_=static_cast<std::size_t>(config_.key_value_heads)*head_dim_;
 validate_weights(config_,weights_);
}
KVCache TransformerModel::make_cache() const { return KVCache(config_); }
void TransformerModel::forward_into(std::uint32_t token,KVCache& cache,
                                    TransformerScratch& s,std::vector<float>& logits) const {
 if(token>=config_.vocab_size) throw std::out_of_range("input token is outside model vocabulary");
 const auto& cc=cache.config_;
 if(cc.architecture!=config_.architecture||cc.layers!=config_.layers||cc.hidden_size!=config_.hidden_size||
    cc.vocab_size!=config_.vocab_size||cc.context_length!=config_.context_length||
    cc.attention_heads!=config_.attention_heads||cc.key_value_heads!=config_.key_value_heads||
    cc.feed_forward_size!=config_.feed_forward_size||cc.norm_epsilon!=config_.norm_epsilon||
    cc.rope_theta!=config_.rope_theta||cc.normalization!=config_.normalization||
    cc.position_encoding!=config_.position_encoding||cc.activation!=config_.activation||
    cc.weight_type!=config_.weight_type||cache.capacity_!=config_.context_length||
    cache.kv_width_!=kv_width_||cache.layers_.size()!=config_.layers)
  throw std::invalid_argument("KV cache does not match model configuration");
 const std::size_t h=config_.hidden_size,f=config_.feed_forward_size,pos=cache.length_;
 if(pos>=cache.capacity_) throw std::length_error("KV cache context capacity exhausted");
 if(s.x.size()<h||s.normalized.size()<h||s.q.size()<h||s.k.size()<kv_width_||
    s.v.size()<kv_width_||s.scores.size()<pos+1U||s.attended.size()<h||
    s.projected.size()<h||s.gate.size()<f||s.up.size()<f||s.hidden.size()<f||s.down.size()<h||
    logits.capacity()<config_.vocab_size)
  throw std::invalid_argument("transformer scratch capacity is insufficient");
 std::copy_n(weights_.token_embedding.data()+static_cast<std::size_t>(token)*h,h,s.x.data());
 const std::size_t group=config_.attention_heads/config_.key_value_heads;
 for(std::size_t li=0;li<config_.layers;++li) {
  const auto& w=weights_.layers[li]; auto& state=cache.layers_[li];
  std::copy_n(s.x.data(),h,s.normalized.data());
  ops::rms_norm(s.normalized.data(),w.attention_norm.data(),h,config_.norm_epsilon);
  linear_into(w.query,s.normalized.data(),h,s.q.data(),h);
  linear_into(w.key,s.normalized.data(),h,s.k.data(),kv_width_);
  linear_into(w.value,s.normalized.data(),h,s.v.data(),kv_width_);
  ops::rope(s.q.data(),s.k.data(),config_.attention_heads,config_.key_value_heads,
            head_dim_,pos,config_.rope_theta);
  const auto offset=pos*kv_width_;
  float* const key_base=state.storage.data();
  float* const value_base=key_base+cache.capacity_*kv_width_;
  std::copy_n(s.k.data(),kv_width_,key_base+offset);
  std::copy_n(s.v.data(),kv_width_,value_base+offset);
  std::fill_n(s.attended.data(),h,0.0f);
  const std::size_t tokens=pos+1U;
  for(std::size_t head=0;head<config_.attention_heads;++head) {
   const std::size_t kv_head=head/group;
   for(std::size_t t=0;t<tokens;++t) {
    const float* key=key_base+t*kv_width_+kv_head*head_dim_;
    double dot=0.0;
    for(std::size_t j=0;j<head_dim_;++j)
     dot+=static_cast<double>(s.q[head*head_dim_+j])*key[j];
    s.scores[t]=static_cast<float>(dot/std::sqrt(static_cast<float>(head_dim_)));
   }
   ops::softmax(s.scores.data(),tokens);
   for(std::size_t j=0;j<head_dim_;++j) {
    double sum=0.0;
    for(std::size_t t=0;t<tokens;++t) {
     const float* value=value_base+t*kv_width_+kv_head*head_dim_;
     sum+=static_cast<double>(s.scores[t])*value[j];
    }
    s.attended[head*head_dim_+j]=static_cast<float>(sum);
   }
  }
  linear_into(w.attention_output,s.attended.data(),h,s.projected.data(),h);
  for(std::size_t i=0;i<h;++i) s.x[i]+=s.projected[i];
  std::copy_n(s.x.data(),h,s.normalized.data());
  ops::rms_norm(s.normalized.data(),w.feed_forward_norm.data(),h,config_.norm_epsilon);
  linear_into(w.gate,s.normalized.data(),h,s.gate.data(),f);
  linear_into(w.up,s.normalized.data(),h,s.up.data(),f);
  ops::swiglu(s.gate.data(),s.up.data(),s.hidden.data(),f);
  linear_into(w.down,s.hidden.data(),f,s.down.data(),h);
  for(std::size_t i=0;i<h;++i) s.x[i]+=s.down[i];
 }
 ops::rms_norm(s.x.data(),weights_.final_norm.data(),h,config_.norm_epsilon);
 logits.resize(config_.vocab_size);
 linear_into(weights_.vocabulary_projection,s.x.data(),h,logits.data(),config_.vocab_size);
 for(float value:logits) if(!std::isfinite(value))
  throw std::runtime_error("model produced non-finite logits");
 ++cache.length_;
}
std::vector<float> TransformerModel::forward(std::uint32_t token,KVCache& cache) const {
 // Independent allocating reference path retained for numerical parity tests.
 if(token>=config_.vocab_size) throw std::out_of_range("input token is outside model vocabulary");
 const auto& cc=cache.config_;
 if(cc.architecture!=config_.architecture||cc.layers!=config_.layers||cc.hidden_size!=config_.hidden_size||
    cc.vocab_size!=config_.vocab_size||cc.context_length!=config_.context_length||
    cc.attention_heads!=config_.attention_heads||cc.key_value_heads!=config_.key_value_heads||
    cc.feed_forward_size!=config_.feed_forward_size||cc.norm_epsilon!=config_.norm_epsilon||
    cc.rope_theta!=config_.rope_theta||cc.normalization!=config_.normalization||
    cc.position_encoding!=config_.position_encoding||cc.activation!=config_.activation||
    cc.weight_type!=config_.weight_type||cache.capacity_!=config_.context_length||
    cache.kv_width_!=kv_width_||cache.layers_.size()!=config_.layers)
  throw std::invalid_argument("KV cache does not match model configuration");
 if(cache.length_>=cache.capacity_) throw std::length_error("KV cache context capacity exhausted");
 const std::size_t h=config_.hidden_size,f=config_.feed_forward_size,pos=cache.length_;
 std::vector<float> x(h);
 std::copy_n(weights_.token_embedding.data()+static_cast<std::size_t>(token)*h,h,x.data());
 const std::size_t group=config_.attention_heads/config_.key_value_heads;
 for(std::size_t li=0;li<config_.layers;++li) {
  const auto& w=weights_.layers[li]; auto& state=cache.layers_[li];
  std::vector<float> normalized=x;
  ops::rms_norm(normalized.data(),w.attention_norm.data(),h,config_.norm_epsilon);
  std::vector<float> q(h),k(kv_width_),v(kv_width_);
  linear_into(w.query,normalized.data(),h,q.data(),h);
  linear_into(w.key,normalized.data(),h,k.data(),kv_width_);
  linear_into(w.value,normalized.data(),h,v.data(),kv_width_);
  ops::rope(q.data(),k.data(),config_.attention_heads,config_.key_value_heads,
            head_dim_,pos,config_.rope_theta);
  const std::size_t offset=pos*kv_width_;
  float* const key_base=state.storage.data();
  float* const value_base=key_base+cache.capacity_*kv_width_;
  std::copy(k.begin(),k.end(),key_base+offset);
  std::copy(v.begin(),v.end(),value_base+offset);
  std::vector<float> attended(h,0.0f);
  const std::size_t tokens=pos+1U;
  std::vector<float> scores(tokens);
  for(std::size_t head=0;head<config_.attention_heads;++head) {
   const std::size_t kv_head=head/group;
   for(std::size_t t=0;t<tokens;++t) {
    const float* key=key_base+t*kv_width_+kv_head*head_dim_;
    double dot=0.0;
    for(std::size_t j=0;j<head_dim_;++j)
     dot+=static_cast<double>(q[head*head_dim_+j])*key[j];
    scores[t]=static_cast<float>(dot/std::sqrt(static_cast<float>(head_dim_)));
   }
   ops::softmax(scores.data(),scores.size());
   for(std::size_t j=0;j<head_dim_;++j) {
    double sum=0.0;
    for(std::size_t t=0;t<tokens;++t) {
     const float* value=value_base+t*kv_width_+kv_head*head_dim_;
     sum+=static_cast<double>(scores[t])*value[j];
    }
    attended[head*head_dim_+j]=static_cast<float>(sum);
   }
  }
  std::vector<float> projected(h);
  linear_into(w.attention_output,attended.data(),h,projected.data(),h);
  for(std::size_t i=0;i<h;++i) x[i]+=projected[i];
  normalized=x;
  ops::rms_norm(normalized.data(),w.feed_forward_norm.data(),h,config_.norm_epsilon);
  std::vector<float> gate(f),up(f),hidden(f),down(h);
  linear_into(w.gate,normalized.data(),h,gate.data(),f);
  linear_into(w.up,normalized.data(),h,up.data(),f);
  ops::swiglu(gate.data(),up.data(),hidden.data(),f);
  linear_into(w.down,hidden.data(),f,down.data(),h);
  for(std::size_t i=0;i<h;++i) x[i]+=down[i];
 }
 ops::rms_norm(x.data(),weights_.final_norm.data(),h,config_.norm_epsilon);
 std::vector<float> logits(config_.vocab_size);
 linear_into(weights_.vocabulary_projection,x.data(),h,logits.data(),config_.vocab_size);
 for(float value:logits) if(!std::isfinite(value))
  throw std::runtime_error("model produced non-finite logits");
 ++cache.length_;
 return logits;
}
std::uint32_t TransformerModel::select_greedy(const std::vector<float>& logits) const {
 if(logits.size()!=config_.vocab_size||logits.empty())
  throw std::invalid_argument("logit vector does not match model vocabulary");
 for(float value:logits) if(!std::isfinite(value))
  throw std::invalid_argument("cannot sample non-finite logits");
 return static_cast<std::uint32_t>(std::distance(logits.begin(),
        std::max_element(logits.begin(),logits.end())));
}
} // namespace dc::ml
