/*
 * DC-ML portable reference operator tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/model_config.hpp"
#include "dc/ml/operators.hpp"
#include "dc/ml/architecture.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace dc::ml;
static void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
static bool near(float a,float b,float e=1e-4f){return std::fabs(a-b)<=e;}
int main(){
    try {
        ModelConfig cfg;
        check(cfg.valid() && cfg.layers==5,"five-layer baseline config");
        cfg.layers=7; check(cfg.valid(),"configurable layer count");
        cfg.attention_heads=7; check(!cfg.valid(),"invalid GQA dimensions rejected");
        Tensor a({2,2}),b({2,2}); a[0]=1;a[1]=2;a[2]=3;a[3]=4;
        b[0]=5;b[1]=6;b[2]=7;b[3]=8;
        Tensor c=ops::matmul(a,b);
        check(near(c[0],19)&&near(c[1],22)&&near(c[2],43)&&near(c[3],50),"matmul");
        float x[]={3,4},w[]={1,1}; ops::rms_norm(x,w,2,1e-5f);
        check(near(x[0],0.848528f)&&near(x[1],1.13137f),"RMSNorm");
        float p[]={1,2,3}; ops::softmax(p,3);
        check(near(p[0]+p[1]+p[2],1.0f),"softmax sum");
        float qrope[]={1,0},krope[]={1,0};
        ops::rope(qrope,krope,1,1,2,1,10000.0f);
        check(near(qrope[0],std::cos(1.0f))&&near(qrope[1],std::sin(1.0f)),"RoPE");
        float gate[]={0,1},up[]={2,3},out[2]; ops::swiglu(gate,up,out,2);
        check(near(out[0],0)&&out[1]>2.0f,"SwiGLU");
        const float q[]={1,0,0,1};
        const float keys[]={1,0,0,1};
        const float values[]={1,2,3,4};
        float attended[4]={};
        ops::causal_gqa_attention(q,keys,values,attended,2,1,2,1);
        check(near(attended[0],1.537883f)&&near(attended[1],2.537883f),"GQA query head 0");
        check(near(attended[2],2.462117f)&&near(attended[3],3.462117f),"GQA query head 1");
        check(architecture_capabilities(Architecture::DecoderOnly)->inference_available,"decoder capability");
        check(!architecture_capabilities(Architecture::MixtureOfExperts)->inference_available,"MoE not falsely enabled");
        bool rejected=false; try { Tensor invalid({2,0}); } catch(const std::invalid_argument&) { rejected=true; }
        check(rejected,"invalid tensor dimensions rejected");
        std::cout<<"DC-ML reference tests passed\\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\\n";return 1;}
}
