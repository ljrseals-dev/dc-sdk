/*
 * Synthetic serialized DCM1 -> ModelWeights adapter tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/aetherion.hpp"
#include "dc/ml/checkpoint.hpp""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace dc::ml;
namespace {
void put16(std::vector<std::uint8_t>& b,std::size_t p,std::uint16_t v) {
 b[p]=static_cast<std::uint8_t>(v); b[p+1]=static_cast<std::uint8_t>(v>>8U);
}
void put32(std::vector<std::uint8_t>& b,std::size_t p,std::uint32_t v) {
 for(unsigned i=0;i<4;++i)b[p+i]=static_cast<std::uint8_t>(v>>(8U*i));
}
void put64(std::vector<std::uint8_t>& b,std::size_t p,std::uint64_t v) {
 for(unsigned i=0;i<8;++i)b[p+i]=static_cast<std::uint8_t>(v>>(8U*i));
}
std::size_t align16(std::size_t n){return (n+15U)&~std::size_t(15U);}
struct Record { std::string name; std::vector<std::uint32_t> shape; std::uint64_t off=0; std::uint64_t len=0; std::uint8_t dtype=1; };
std::vector<std::uint8_t> fixture(const std::string& mutation={}) {
 const std::uint32_t layers=5,h=8,vocab=4,heads=2,kvheads=1,ff=8;
 std::vector<Record> r;
 const auto add=[&](const std::string& n,std::vector<std::uint32_t> s) {
  Record x; x.name=n; x.shape=std::move(s); r.push_back(std::move(x));
 };
 add("embed_tokens.weight",{vocab,h}); add("lm_head.weight",{vocab,h}); add("norm.weight",{h});
 for(std::uint32_t i=0;i<layers;++i) {
  const auto p="layers."+std::to_string(i)+".";
  add(p+"input_layernorm.weight",{h}); add(p+"attn.q_proj.weight",{h,h});
  add(p+"attn.k_proj.weight",{4,h}); add(p+"attn.v_proj.weight",{4,h});
  add(p+"attn.o_proj.weight",{h,h}); add(p+"post_attention_layernorm.weight",{h});
  add(p+"mlp.gate_proj.weight",{ff,h}); add(p+"mlp.up_proj.weight",{ff,h});
  add(p+"mlp.down_proj.weight",{h,ff});
 }
 if(mutation=="missing") r.pop_back();
 if(mutation=="extra") add("unexpected.weight",{1});
 if(mutation=="duplicate") r[1].name=r[0].name;
 if(mutation=="dtype") r[0].dtype=2;
 if(mutation=="shape") r[0].shape={vocab,h+1};
 
 std::size_t manifest_len=0;
 for(auto& x:r) {
  std::size_t n=1; for(auto d:x.shape)n*=d;
  x.len=n*(x.dtype==1?4U:2U);
  manifest_len+=4U+x.shape.size()*4U+16U+x.name.size();
 }
 const std::size_t payload_off=align16(136U+manifest_len);
 std::size_t payload_len=0;
 for(auto& x:r) { payload_len=align16(payload_len); x.off=payload_len; payload_len+=static_cast<std::size_t>(x.len); }
 std::vector<std::uint8_t> b(payload_off+payload_len,0);
 b[0]='D';b[1]='C';b[2]='M';b[3]='1';put16(b,4,1);put16(b,6,136);
 put32(b,8,1);put32(b,12,static_cast<std::uint32_t>(r.size()));
 put64(b,16,136);put64(b,24,manifest_len);put64(b,32,payload_off);put64(b,40,payload_len);
 put32(b,80,layers);put32(b,84,h);put32(b,88,vocab);put32(b,92,8);
 put32(b,96,heads);put32(b,100,kvheads);put32(b,104,ff);put32(b,108,1);
 put32(b,112,1);put32(b,116,1);put32(b,120,0x3727c5acU);put32(b,124,0x461c4000U);
 std::size_t p=136;
 for(const auto& x:r) {
  put16(b,p,static_cast<std::uint16_t>(x.name.size()));b[p+2]=x.dtype;
  b[p+3]=static_cast<std::uint8_t>(x.shape.size());p+=4;
  for(auto d:x.shape){put32(b,p,d);p+=4;}
  put64(b,p,x.off);p+=8;put64(b,p,x.len);p+=8;
  std::copy(x.name.begin(),x.name.end(),b.begin()+static_cast<std::ptrdiff_t>(p));p+=x.name.size();
 }
 if(mutation=="untied" && r.size()>1) b[payload_off+static_cast<std::size_t>(r[1].off)] = 1U;
 const auto digest=sha256(b.data()+payload_off,payload_len);
 std::copy(digest.begin(),digest.end(),b.begin()+48);
 return b;
}
class FixtureTokenizer final : public ITokenizer {
public:
 explicit FixtureTokenizer(std::uint32_t vocab=4) {
  metadata_.implementation="fixture";
  metadata_.vocabulary_id="fixture-v1";
  metadata_.vocabulary_size=vocab;
  metadata_.special.bos=1;
  metadata_.special.eos=3;
 }
 const TokenizerMetadata& metadata() const noexcept override { return metadata_; }
 std::vector<std::uint32_t> encode(std::string_view,bool add_bos) const override {
  return add_bos?std::vector<std::uint32_t>{1}:std::vector<std::uint32_t>{0};
 }
 std::string decode(const std::vector<std::uint32_t>& ids,bool skip_special) const override {
  std::string out;
  for(auto id:ids) {
   if(skip_special&&(id==static_cast<std::uint32_t>(metadata_.special.bos)||
                     id==static_cast<std::uint32_t>(metadata_.special.eos))) continue;
   out.push_back(static_cast<char>('a'+id));
  }
  return out;
 }
private:
 TokenizerMetadata metadata_;
};
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
template<class F> void rejects(F f,const char* message) {
 bool rejected=false; try{f();}catch(const std::exception&){rejected=true;}
 check(rejected,message);
}
}
int main() {
 try {
  ModelConfig c;
  auto bytes=fixture();
  auto weights=load_llama32_dcm1(bytes,&c);
  check(c.layers==5&&c.hidden_size==8&&c.vocab_size==4,"loaded architecture config");
  check(weights.layers.size()==5&&weights.token_embedding.size()==32,
        "all synthetic model weight fields mapped");
  rejects([&]{(void)load_llama32_dcm1(fixture("missing"));},"missing tensor rejected");
  rejects([&]{(void)load_llama32_dcm1(fixture("extra"));},"unexpected tensor rejected");
  rejects([&]{(void)load_llama32_dcm1(fixture("duplicate"));},"duplicate tensor rejected");
  rejects([&]{(void)load_llama32_dcm1(fixture("shape"));},"shape mismatch rejected");
  rejects([&]{(void)load_llama32_dcm1(fixture("dtype"));},"dtype mismatch rejected");
  rejects([&]{(void)load_llama32_dcm1(fixture("untied"));},"tied output mismatch rejected");
  TransformerModel model(c,std::move(weights));
  (void)model;
  auto runtime=AetherionRuntime::load_dcm1(bytes,std::make_unique<FixtureTokenizer>());
  check(runtime->model_config().layers==5,"Aetherion exposes verified model configuration");
  runtime->prefill("fixture prompt");
  runtime->begin_generation(2);
  std::uint32_t next=99;
  check(runtime->generate_next(next)&&next==0,"Aetherion greedy token generation");
  check(runtime->generated_token_count()==1,"Aetherion generation state");
  check(runtime->generate_next(next)&&next==0,"Aetherion incremental token generation");
  check(!runtime->generate_next(next),"Aetherion generation limit");
  check(runtime->memory_usage().workspace_allocated_bytes>0,
        "Aetherion reports actual workspace allocation");
  check(runtime->memory_usage().model_weight_estimate_bytes>0,
        "Aetherion labels model weights as an estimate");
  check(runtime->decode_generated()=="aa","Aetherion tokenizer decode");
  runtime->reset();
  bool not_ready=false;
  try { runtime->begin_generation(1); }
  catch(const AetherionError& e) { not_ready=e.code()==AetherionErrorCode::SessionNotReady; }
  check(not_ready,"Aetherion explicit session error code");
  bool vocab_mismatch=false;
  try { (void)AetherionRuntime::load_dcm1(bytes,std::make_unique<FixtureTokenizer>(5)); }
  catch(const AetherionError& e) { vocab_mismatch=e.code()==AetherionErrorCode::TokenizerMismatch; }
  check(vocab_mismatch,"Aetherion rejects tokenizer vocabulary mismatch");
  std::cout<<"DC-ML checkpoint adapter tests passed\n";
  return 0;
 } catch(const std::exception& e) {
  std::cerr<<"FAIL: "<<e.what()<<"\n"; return 1;
 }
}
