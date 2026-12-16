/*
 * Model-driven architecture configuration validation tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/architecture.hpp"
#include "dc/ml/model_config.hpp"
#include <iostream>
#include <stdexcept>

using namespace dc::ml;
static void check(bool value,const char* message) {
    if(!value) throw std::runtime_error(message);
}
int main() {
    try {
        ModelConfig reduced;
        reduced.layers=5; reduced.hidden_size=8; reduced.vocab_size=16;
        reduced.context_length=32; reduced.attention_heads=2;
        reduced.key_value_heads=1; reduced.feed_forward_size=16;
        check(reduced.valid(),"five-layer reduced GQA configuration");
        ModelConfig larger=reduced; larger.layers=32;
        check(larger.valid(),"larger layer count is not capped at five");
        ModelConfig mha=reduced; mha.key_value_heads=mha.attention_heads;
        check(mha.valid(),"MHA configuration");
        ModelConfig bad_head=reduced; bad_head.hidden_size=10;
        check(!bad_head.valid(),"invalid head dimension rejected");
        ModelConfig bad_layers=reduced; bad_layers.layers=4;
        check(!bad_layers.valid(),"fewer than five layers rejected");
        ModelConfig bad_vocab=reduced; bad_vocab.vocab_size=0;
        check(!bad_vocab.valid(),"zero vocabulary rejected");
        ModelConfig bad_activation=reduced;
        bad_activation.activation=static_cast<Activation>(99);
        check(!bad_activation.valid(),"unknown activation rejected");
        ModelConfig bad_architecture=reduced; bad_architecture.architecture=99;
        check(!bad_architecture.valid(),"unknown architecture rejected");
        ModelConfig bad_dimensions=reduced; bad_dimensions.key_value_heads=3;
        check(!bad_dimensions.valid(),"incompatible attention dimensions rejected");
        const auto* decoder=architecture_capabilities(Architecture::DecoderOnly);
        const auto* encoder=architecture_capabilities(Architecture::EncoderOnly);
        check(decoder && decoder->inference_available,"decoder backend discoverable");
        check(encoder && !encoder->inference_available,"unsupported encoder explicitly unavailable");
        std::cout<<"DC-ML architecture configuration tests passed\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<"FAIL: "<<error.what()<<"\n";
        return 1;
    }
}
