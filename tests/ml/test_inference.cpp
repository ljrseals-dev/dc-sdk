/*
 * Prompt prefill, generation, workspace, allocation and memory-estimator tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/inference.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
static std::atomic<bool> track_allocations{false};
static std::atomic<std::size_t> allocation_count{0};
void* operator new(std::size_t n) {
 if(track_allocations.load(std::memory_order_relaxed)) allocation_count.fetch_add(1,std::memory_order_relaxed);
 if(void* p=std::malloc(n?n:1U)) return p;
 throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
 if(track_allocations.load(std::memory_order_relaxed)) allocation_count.fetch_add(1,std::memory_order_relaxed);
 if(void* p=std::malloc(n?n:1U)) return p;
 throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
using namespace dc::ml;
namespace {
void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
ModelWeights weights(const ModelConfig& c) {
 const std::size_t h=c.hidden_size,d=h/c.attention_heads,kv=c.key_value_heads*d,f=c.feed_forward_size;
 ModelWeights w; w.token_embedding.resize(static_cast<std::size_t>(c.vocab_size)*h);
 w.final_norm.assign(h,1.0f);w.vocabulary_projection.resize(static_cast<std::size_t>(c.vocab_size)*h);
 const auto fill=[](std::vector<float>& values,float scale) {
  for(std::size_t i=0;i<values.size();++i)
   values[i]=static_cast<float>(static_cast<int>(i%11U)-5)*scale;
 };
 fill(w.token_embedding,0.01f);fill(w.vocabulary_projection,0.02f);
 w.layers.resize(c.layers);
 for(auto& l:w.layers) {
  l.attention_norm.assign(h,1.0f);l.query.resize(h*h);l.key.resize(kv*h);
  l.value.resize(kv*h);l.attention_output.resize(h*h);
  l.feed_forward_norm.assign(h,1.0f);l.gate.resize(f*h);l.up.resize(f*h);
  l.down.resize(h*f);
  fill(l.query,0.015f);fill(l.key,0.012f);fill(l.value,0.013f);
  fill(l.attention_output,0.01f);fill(l.gate,0.008f);fill(l.up,0.009f);fill(l.down,0.01f);
 }
 return w;
}
template<class F> void rejects(F f,const char* m) {
 bool rejected=false;try{f();}catch(const std::exception&){rejected=true;}check(rejected,m);
}
}
int main() {
 try {
  ModelConfig c;c.layers=5;c.hidden_size=8;c.vocab_size=4;c.context_length=8;
  c.attention_heads=2;c.key_value_heads=1;c.feed_forward_size=8;
  TransformerModel model(c,weights(c));
  GenerationSession session(model);InferenceWorkspace workspace(c);
  check(workspace.allocated_bytes()==workspace.capacity_bytes(),"allocated workspace bytes reported");
  check(workspace.active_bytes()>0&&workspace.peak_bytes()>=workspace.active_bytes(),"active and peak workspace bytes reported");
  check(workspace.available_bytes()<=workspace.capacity_bytes(),"available workspace capacity bounded");
  const std::vector<std::uint32_t> prompt{1,2};
  const auto logits=session.prefill(prompt,workspace);
  KVCache sequential=model.make_cache();std::vector<float> reference;
  for(auto token:prompt)reference=model.forward(token,sequential);
  check(logits==reference,"prefill matches sequential token execution");
  check(workspace.cache_length()==2,"prefill populated persistent cache");
  const auto allocated=workspace.allocated_bytes();
  session.prefill(prompt,workspace);
  check(workspace.allocated_bytes()==allocated,"workspace buffers reused after reset");
  GenerationOptions greedy;greedy.max_new_tokens=2;greedy.eos_token_id=3;
  const auto first=session.generate(prompt,greedy,workspace);
  const auto second=session.generate(prompt,greedy,workspace);
  check(first.tokens==second.tokens&&first.tokens.size()==2,"greedy generation deterministic");
  check(workspace.cache_length()==3,"incremental generation reuses cache");
  GenerationOptions eos;eos.max_new_tokens=4;eos.eos_token_id=3;
  std::size_t streamed_tokens=0;
  eos.sampler=[](const std::vector<float>&){return 3U;};
  eos.token_callback=[&](std::uint32_t){++streamed_tokens;};
  const auto ended=session.generate(prompt,eos,workspace);
  check(ended.eos_reached&&ended.tokens.size()==1&&streamed_tokens==1,
        "EOS terminates generation and token callback streams output");
  GenerationOptions limited;limited.max_new_tokens=10;limited.eos_token_id=3;
  limited.sampler=[](const std::vector<float>&){return 1U;};
  const auto overflow=session.generate({0,1,2,3,0,1,2,3},limited,workspace);
  check(overflow.context_limited&&overflow.tokens.size()==1,"generation context limit enforced");
  rejects([&]{(void)session.prefill({},workspace);},"empty prompt rejected");
  rejects([&]{(void)session.prefill({4},workspace);},"invalid prompt token rejected");
  ModelConfig incompatible=c;incompatible.norm_epsilon=2.0e-5f;
  KVCache foreign(incompatible);
  rejects([&]{(void)model.forward(0,foreign);},"incompatible cache rejected");
  InferenceWorkspace foreign_workspace(incompatible);
  rejects([&]{(void)session.prefill(prompt,foreign_workspace);},"incompatible workspace rejected");
  const auto estimate=estimate_memory(c,128,4096);
  check(estimate.kv_cache_bytes==5U*8U*1U*4U*2U*4U,"KV cache byte estimate");
  check(estimate.tokenizer_bytes==128&&estimate.runtime_overhead_bytes==4096&&
        estimate.required_bytes==estimate.total_runtime_bytes&&
        estimate.total_runtime_bytes>estimate.model_weight_bytes,
        "runtime estimate includes tokenizer and caller overhead");
  check(estimate.total_runtime_bytes==estimate.model_weight_bytes+estimate.workspace_bytes+128U+4096U,
        "required bytes include runtime overhead estimate");
  check(estimate.workspace_bytes==estimate.kv_cache_bytes+estimate.activation_bytes,
        "workspace estimate includes cache and activations");
  ModelConfig huge=c;huge.hidden_size=4294967294U;huge.attention_heads=1;
  huge.key_value_heads=1;huge.feed_forward_size=2;huge.vocab_size=2;
  rejects([&]{(void)estimate_memory(huge);},"memory estimator overflow rejected");
  PortableCpp17Backend backend;check(backend.supports(c),"portable backend advertises FP32");

  // Warm up all code paths before enabling the global allocation counter.
  workspace.reset();
  workspace.forward_token(model,0);
  workspace.reset();
  allocation_count.store(0,std::memory_order_relaxed);
  track_allocations.store(true,std::memory_order_relaxed);
  for(std::uint32_t token=0;token<6;++token)
   workspace.forward_token(model,token%c.vocab_size);
  track_allocations.store(false,std::memory_order_relaxed);
  check(allocation_count.load(std::memory_order_relaxed)==0,
        "steady-state forward_into performs zero heap allocations");
  check(workspace.cache_length()==6,"zero-allocation loop advanced KV cache");

  // Multi-head attention and a different context size remain configuration-safe.
  ModelConfig mha=c;mha.key_value_heads=2;mha.context_length=6;
  TransformerModel mha_model(mha,weights(mha));
  InferenceWorkspace mha_workspace(mha);
  GenerationSession mha_session(mha_model);
  const auto mha_prefill=mha_session.prefill(prompt,mha_workspace);
  KVCache mha_reference=mha_model.make_cache();
  std::vector<float> mha_reference_logits;
  for(const auto token:prompt)mha_reference_logits=mha_model.forward(token,mha_reference);
  check(mha_prefill==mha_reference_logits,"multi-head prefill matches allocating reference");
  check(mha_workspace.cache_length()==prompt.size(),"multi-head KV cache populated");

  std::cout<<"DC-ML inference tests passed\n";return 0;
 } catch(const std::exception& e) {
  track_allocations.store(false,std::memory_order_relaxed);
  std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;
 }
}
