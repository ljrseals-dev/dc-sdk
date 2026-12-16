/*
 * Reproducible host benchmark for DC-ML inference stages.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/inference.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>
using namespace dc::ml;
using Clock=std::chrono::steady_clock;
template<class F> double measure_ms(F&& fn) {
 const auto start=Clock::now(); fn();
 return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
ModelWeights make_weights(const ModelConfig& c) {
 const std::size_t h=c.hidden_size,d=h/c.attention_heads;
 const std::size_t kv=static_cast<std::size_t>(c.key_value_heads)*d,f=c.feed_forward_size;
 ModelWeights w;
 w.token_embedding.assign(static_cast<std::size_t>(c.vocab_size)*h,0.0f);
 w.final_norm.assign(h,1.0f);
 w.vocabulary_projection.assign(static_cast<std::size_t>(c.vocab_size)*h,0.0f);
 w.layers.resize(c.layers);
 for(auto& l:w.layers) {
  l.attention_norm.assign(h,1.0f);l.query.assign(h*h,0.0f);
  l.key.assign(kv*h,0.0f);l.value.assign(kv*h,0.0f);
  l.attention_output.assign(h*h,0.0f);l.feed_forward_norm.assign(h,1.0f);
  l.gate.assign(f*h,0.0f);l.up.assign(f*h,0.0f);l.down.assign(h*f,0.0f);
 }
 return w;
}
int main() {
 ModelConfig c;c.layers=5;c.hidden_size=32;c.vocab_size=64;c.context_length=512;
 c.attention_heads=4;c.key_value_heads=2;c.feed_forward_size=64;
 double model_construct_ms=0.0;
 TransformerModel model= [&] {
  TransformerModel* unused=nullptr;(void)unused;
  const auto start=Clock::now();
  TransformerModel value(c,make_weights(c));
  model_construct_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
  return value;
 }();
 double workspace_init_ms=0.0;
 InferenceWorkspace workspace= [&] {
  const auto start=Clock::now(); InferenceWorkspace value(c);
  workspace_init_ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
  return value;
 }();
 GenerationSession session(model);
 const std::vector<std::uint32_t> prompt{1,2,3,4,5,6,7,8};
 const double prefill_ms=measure_ms([&]{(void)session.prefill(prompt,workspace);});
 const std::size_t reset_count=1000;
 const double kv_reset_ms=measure_ms([&]{for(std::size_t i=0;i<reset_count;++i)workspace.reset();});
 const std::size_t token_count=128;
 const double token_loop_ms=measure_ms([&]{
  workspace.reset();
  for(std::size_t i=0;i<token_count;++i)
   workspace.forward_token(model,static_cast<std::uint32_t>(i%c.vocab_size));
 });
 GenerationOptions options;options.max_new_tokens=64;options.eos_token_id=c.vocab_size-1U;
 double generation_ms=0.0;
 GenerationResult result;
 generation_ms=measure_ms([&]{result=session.generate(prompt,options,workspace);});
 const double ms_per_token=token_loop_ms/static_cast<double>(token_count);
 const double tokens_per_second=1000.0/ms_per_token;
 std::cout<<"DC-ML benchmark (synthetic zero-weight model; host only)\n"
  <<"backend=portable-cpp17\n"
  <<"compiler="<<__VERSION__<<"\n"
  <<"cplusplus="<<__cplusplus<<"\n"
  <<"layers="<<c.layers<<" hidden="<<c.hidden_size<<" vocab="<<c.vocab_size
  <<" context="<<c.context_length<<" q_heads="<<c.attention_heads
  <<" kv_heads="<<c.key_value_heads<<" ffn="<<c.feed_forward_size<<"\n"
  <<"checkpoint_load_ms=NOT_RUN (no serialized trained checkpoint supplied)\n"
  <<"synthetic_model_setup_ms="<<model_construct_ms<<"\n"
  <<"workspace_init_ms="<<workspace_init_ms<<"\n"
  <<"prefill_prompt_tokens="<<prompt.size()<<" prefill_ms="<<prefill_ms<<"\n"
  <<"token_forward_count="<<token_count<<" token_loop_ms="<<token_loop_ms
  <<" ms_per_token="<<ms_per_token<<" tokens_per_second="<<tokens_per_second<<"\n"
  <<"kv_reset_count="<<reset_count<<" kv_reset_ms="<<kv_reset_ms<<"\n"
  <<"generation_tokens="<<result.tokens.size()<<" generation_ms="<<generation_ms<<"\n"
  <<"workspace_allocated_bytes="<<workspace.allocated_bytes()
  <<" workspace_active_bytes="<<workspace.active_bytes()
  <<" workspace_peak_bytes="<<workspace.peak_bytes()<<"\n"
  <<"allocation_count=see_test_inference_allocation_instrumentation\n"
  <<"dreamcast_sh4_measurements=NOT_RUN\n";
 return 0;
}
