/*
 * Portable reference kernels for DC-ML.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/operators.hpp"
#include "dc/ml/architecture.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dc::ml::ops {
Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().size()!=2 || b.shape().size()!=2 || a.shape()[1]!=b.shape()[0])
        throw std::invalid_argument("matmul shape mismatch");
    const std::size_t m=a.shape()[0], k=a.shape()[1], n=b.shape()[1];
    Tensor out({m,n});
    for(std::size_t i=0;i<m;++i)
        for(std::size_t p=0;p<k;++p) {
            const float av=a[i*k+p];
            for(std::size_t j=0;j<n;++j) out[i*n+j]+=av*b[p*n+j];
        }
    return out;
}
void rms_norm(float* x,const float* w,std::size_t n,float eps) {
    if(!x||!w||!n||!(eps>0.0f)) throw std::invalid_argument("invalid RMSNorm input");
    double sum=0.0;
    for(std::size_t i=0;i<n;++i) sum+=static_cast<double>(x[i])*x[i];
    const float scale=1.0f/std::sqrt(static_cast<float>(sum/n)+eps);
    for(std::size_t i=0;i<n;++i) x[i]=x[i]*scale*w[i];
}
void softmax(float* x,std::size_t n) {
    if(!x||!n) throw std::invalid_argument("invalid softmax input");
    float mx=-std::numeric_limits<float>::infinity();
    for(std::size_t i=0;i<n;++i) mx=std::max(mx,x[i]);
    double sum=0.0;
    for(std::size_t i=0;i<n;++i){ x[i]=std::exp(x[i]-mx); sum+=x[i]; }
    if(!(sum>0.0) || !std::isfinite(sum)) throw std::runtime_error("softmax normalization failed");
    for(std::size_t i=0;i<n;++i) x[i]=static_cast<float>(x[i]/sum);
}
void rope(float* q,float* k,std::size_t heads,std::size_t kv_heads,
          std::size_t d,std::size_t pos,float theta) {
    if(!q||!k||!heads||!kv_heads||heads%kv_heads||!d||d%2||!(theta>0.0f))
        throw std::invalid_argument("invalid RoPE dimensions");
    for(std::size_t h=0;h<heads;++h) for(std::size_t i=0;i<d;i+=2) {
        const float angle=static_cast<float>(pos)/std::pow(theta,static_cast<float>(i)/d);
        const float c=std::cos(angle),s=std::sin(angle);
        float* v=q+h*d+i; const float a=v[0],b=v[1];
        v[0]=a*c-b*s; v[1]=a*s+b*c;
    }
    for(std::size_t h=0;h<kv_heads;++h) for(std::size_t i=0;i<d;i+=2) {
        const float angle=static_cast<float>(pos)/std::pow(theta,static_cast<float>(i)/d);
        const float c=std::cos(angle),s=std::sin(angle);
        float* v=k+h*d+i; const float a=v[0],b=v[1];
        v[0]=a*c-b*s; v[1]=a*s+b*c;
    }
}
void swiglu(const float* g,const float* u,float* out,std::size_t n) {
    if(!g||!u||!out||!n) throw std::invalid_argument("invalid SwiGLU input");
    for(std::size_t i=0;i<n;++i) {
        const float sigmoid=1.0f/(1.0f+std::exp(-g[i]));
        out[i]=(g[i]*sigmoid)*u[i];
    }
}
void causal_gqa_attention(const float* q,const float* kc,const float* vc,float* out,
                          std::size_t qh,std::size_t kvh,std::size_t d,std::size_t pos) {
    if(!q||!kc||!vc||!out||!qh||!kvh||qh%kvh||!d)
        throw std::invalid_argument("invalid GQA dimensions");
    const std::size_t tokens=pos+1, group=qh/kvh;
    std::vector<float> scores(tokens);
    for(std::size_t h=0;h<qh;++h) {
        const std::size_t kh=h/group;
        for(std::size_t t=0;t<tokens;++t) {
            double dot=0.0;
            const float* key=kc+(kh*tokens+t)*d;
            for(std::size_t j=0;j<d;++j) dot+=q[h*d+j]*key[j];
            scores[t]=static_cast<float>(dot/std::sqrt(static_cast<float>(d)));
        }
        softmax(scores.data(),tokens);
        for(std::size_t j=0;j<d;++j) {
            double sum=0.0;
            for(std::size_t t=0;t<tokens;++t) sum+=scores[t]*vc[(kh*tokens+t)*d+j];
            out[h*d+j]=static_cast<float>(sum);
        }
    }
}
} // namespace dc::ml::ops

namespace dc::ml {
const ArchitectureCapabilities* architecture_capabilities(Architecture id) noexcept {
    static const ArchitectureCapabilities entries[] = {
        {Architecture::DecoderOnly,true,true,true,"decoder-only"},
        {Architecture::EncoderOnly,false,false,false,"encoder-only"},
        {Architecture::EncoderDecoder,false,false,false,"encoder-decoder"},
        {Architecture::MixtureOfExperts,false,false,false,"mixture-of-experts"},
        {Architecture::HybridStateSpace,false,false,false,"hybrid-transformer-state-space"}
    };
    for(const auto& e:entries) if(e.architecture==id) return &e;
    return nullptr;
}
} // namespace dc::ml
