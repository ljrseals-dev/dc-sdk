/*
 * Strict Llama 3.2 DCM1 adapter; no transposition or dtype conversion.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/checkpoint.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace dc::ml {
namespace {
std::size_t checked_product(const std::vector<std::uint32_t>& dims) {
    std::size_t n=1;
    for (const auto d : dims) {
        if (!d || n > std::numeric_limits<std::size_t>::max()/d)
            throw std::runtime_error("checkpoint tensor shape overflow");
        n*=d;
    }
    return n;
}
std::vector<float> read_fp32(const ContainerTensor& t,
                             const std::vector<std::uint8_t>& bytes,
                             std::uint64_t payload_offset) {
    if (t.dtype != ContainerDType::FP32)
        throw std::runtime_error("Llama adapter accepts FP32 tensors only");
    if (t.length > std::numeric_limits<std::size_t>::max() ||
        payload_offset > std::numeric_limits<std::uint64_t>::max()-t.offset)
        throw std::runtime_error("checkpoint tensor range overflow");
    const auto start=payload_offset+t.offset;
    if (start>bytes.size() || t.length>bytes.size()-static_cast<std::size_t>(start))
        throw std::runtime_error("checkpoint tensor outside serialized payload");
    const auto count=checked_product(t.dimensions);
    if (count>std::numeric_limits<std::size_t>::max()/4U ||
        t.length!=static_cast<std::uint64_t>(count)*4U)
        throw std::runtime_error("checkpoint FP32 byte length mismatch");
    std::vector<float> out(count);
    for(std::size_t i=0;i<count;++i) {
        const auto p=static_cast<std::size_t>(start)+i*4U;
        const std::uint32_t bits=static_cast<std::uint32_t>(bytes[p]) |
            (static_cast<std::uint32_t>(bytes[p+1])<<8U) |
            (static_cast<std::uint32_t>(bytes[p+2])<<16U) |
            (static_cast<std::uint32_t>(bytes[p+3])<<24U);
        std::memcpy(&out[i],&bits,sizeof(float));
        if(!std::isfinite(out[i]))
            throw std::runtime_error("non-finite checkpoint weight");
    }
    return out;
}
void expect_shape(const ContainerTensor& t,
                  std::initializer_list<std::uint32_t> shape) {
    if(t.dimensions != std::vector<std::uint32_t>(shape))
        throw std::runtime_error("checkpoint tensor shape mismatch: "+t.name);
}
} // namespace

ModelWeights load_llama32_dcm1(const std::vector<std::uint8_t>& bytes,
                               ModelConfig* loaded_config) {
    const auto c=parse_dcm1(bytes);
    if(c.architecture!=1U)
        throw std::runtime_error("unsupported DCM1 architecture identifier");
    const auto& x=c.config;
    if(x.layers<5 || x.hidden_size==0 || x.vocab_size==0 ||
       x.context_length==0 || x.attention_heads==0 || x.key_value_heads==0 ||
       x.feed_forward_size==0 || x.hidden_size%x.attention_heads ||
       x.attention_heads%x.key_value_heads ||
       (x.hidden_size/x.attention_heads)%2U ||
       x.normalization!=1U || x.position_encoding!=1U || x.activation!=1U)
        throw std::runtime_error("invalid Llama decoder configuration");
    ModelConfig cfg;
    cfg.architecture=1U; cfg.layers=x.layers; cfg.hidden_size=x.hidden_size;
    cfg.vocab_size=x.vocab_size; cfg.context_length=x.context_length;
    cfg.attention_heads=x.attention_heads; cfg.key_value_heads=x.key_value_heads;
    cfg.feed_forward_size=x.feed_forward_size; cfg.norm_epsilon=x.norm_epsilon;
    cfg.rope_theta=x.rope_theta; cfg.normalization=Normalization::RMSNorm;
    cfg.position_encoding=PositionEncoding::RoPE; cfg.activation=Activation::SwiGLU;
    cfg.weight_type=DataType::FP32;
    if(!cfg.valid()) throw std::runtime_error("Llama model config rejected");

    std::unordered_map<std::string,const ContainerTensor*> by_name;
    for(const auto& t:c.tensors) {
        if(!by_name.emplace(t.name,&t).second)
            throw std::runtime_error("duplicate checkpoint tensor name");
    }
    std::unordered_set<std::string> expected;
    const auto add=[&](const std::string& n){expected.insert(n);};
    add("embed_tokens.weight"); add("lm_head.weight"); add("norm.weight");
    const std::size_t h=cfg.hidden_size, d=h/cfg.attention_heads;
    const std::size_t kv=cfg.key_value_heads*d, f=cfg.feed_forward_size;
    const auto name=[&](std::size_t i,const char* suffix) {
        return std::string("layers.")+std::to_string(i)+"."+suffix;
    };
    for(std::size_t i=0;i<cfg.layers;++i) {
        add(name(i,"input_layernorm.weight")); add(name(i,"attn.q_proj.weight"));
        add(name(i,"attn.k_proj.weight")); add(name(i,"attn.v_proj.weight"));
        add(name(i,"attn.o_proj.weight")); add(name(i,"post_attention_layernorm.weight"));
        add(name(i,"mlp.gate_proj.weight")); add(name(i,"mlp.up_proj.weight"));
        add(name(i,"mlp.down_proj.weight"));
    }
    if(by_name.size()!=expected.size())
        throw std::runtime_error("checkpoint tensor set has missing or unexpected entries");
    for(const auto& n:expected) if(by_name.find(n)==by_name.end())
        throw std::runtime_error("missing checkpoint tensor: "+n);

    ModelWeights w;
    const auto tensor=[&](const std::string& n,
                          std::initializer_list<std::uint32_t> shape) {
        const auto* t=by_name.at(n); expect_shape(*t,shape);
        return read_fp32(*t,bytes,c.payload_offset);
    };
    w.token_embedding=tensor("embed_tokens.weight",
        {cfg.vocab_size,cfg.hidden_size});
    auto output=tensor("lm_head.weight",{cfg.vocab_size,cfg.hidden_size});
    if(output!=w.token_embedding)
        throw std::runtime_error("Llama tied embedding/output weights differ");
    w.vocabulary_projection=std::move(output);
    w.final_norm=tensor("norm.weight",{cfg.hidden_size});
    w.layers.resize(cfg.layers);
    for(std::size_t i=0;i<cfg.layers;++i) {
        auto& l=w.layers[i];
        l.attention_norm=tensor(name(i,"input_layernorm.weight"),{cfg.hidden_size});
        l.query=tensor(name(i,"attn.q_proj.weight"),{cfg.hidden_size,cfg.hidden_size});
        l.key=tensor(name(i,"attn.k_proj.weight"),{static_cast<std::uint32_t>(kv),cfg.hidden_size});
        l.value=tensor(name(i,"attn.v_proj.weight"),{static_cast<std::uint32_t>(kv),cfg.hidden_size});
        l.attention_output=tensor(name(i,"attn.o_proj.weight"),{cfg.hidden_size,cfg.hidden_size});
        l.feed_forward_norm=tensor(name(i,"post_attention_layernorm.weight"),{cfg.hidden_size});
        l.gate=tensor(name(i,"mlp.gate_proj.weight"),{cfg.feed_forward_size,cfg.hidden_size});
        l.up=tensor(name(i,"mlp.up_proj.weight"),{cfg.feed_forward_size,cfg.hidden_size});
        l.down=tensor(name(i,"mlp.down_proj.weight"),{cfg.hidden_size,cfg.feed_forward_size});
    }
    if(loaded_config) *loaded_config=cfg;
    return w;
}
} // namespace dc::ml
