/*
 * DCM1 parser and SHA-256 integrity verifier.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/container.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dc::ml {
namespace {
constexpr std::size_t kHeaderSize = 136;
constexpr std::uint64_t kAlignment = 16;
std::uint16_t u16(const std::vector<std::uint8_t>& b, std::size_t p) {
    return static_cast<std::uint16_t>(b[p]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(b[p+1]) << 8);
}
std::uint32_t u32(const std::vector<std::uint8_t>& b, std::size_t p) {
    return static_cast<std::uint32_t>(b[p]) |
        (static_cast<std::uint32_t>(b[p+1]) << 8) |
        (static_cast<std::uint32_t>(b[p+2]) << 16) |
        (static_cast<std::uint32_t>(b[p+3]) << 24);
}
std::uint64_t u64(const std::vector<std::uint8_t>& b, std::size_t p) {
    return static_cast<std::uint64_t>(u32(b,p)) |
           (static_cast<std::uint64_t>(u32(b,p+4)) << 32);
}
bool range(std::uint64_t off, std::uint64_t len, std::size_t total) {
    return off <= total && len <= static_cast<std::uint64_t>(total) - off;
}
std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32U-n)); }
constexpr std::array<std::uint32_t,64> K = {{
0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U}};
} // namespace

Sha256Digest sha256(const std::uint8_t* data, std::size_t length) {
    if (!data && length) throw std::invalid_argument("null SHA-256 input");
    std::array<std::uint32_t,8> h = {{0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
                                      0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U}};
    if (length > std::numeric_limits<std::size_t>::max() - 72U ||
        length > std::numeric_limits<std::uint64_t>::max() / 8U)
        throw std::length_error("SHA-256 input is too large");
    const std::uint64_t bit_length = static_cast<std::uint64_t>(length) * 8U;
    const std::size_t blocks = (length + 72U) / 64U;
    std::vector<std::uint8_t> padded(blocks * 64U, 0);
    if (length) std::memcpy(padded.data(), data, length);
    padded[length] = 0x80U;
    for (unsigned i=0;i<8;++i) padded[padded.size()-1U-i] =
        static_cast<std::uint8_t>(bit_length >> (8U*i));
    for (std::size_t off=0;off<padded.size();off+=64U) {
        std::uint32_t w[64]{};
        for (unsigned i=0;i<16;++i) {
            const std::size_t p=off+4U*i;
            w[i]=(static_cast<std::uint32_t>(padded[p])<<24)|
                 (static_cast<std::uint32_t>(padded[p+1])<<16)|
                 (static_cast<std::uint32_t>(padded[p+2])<<8)|
                  static_cast<std::uint32_t>(padded[p+3]);
        }
        for(unsigned i=16;i<64;++i) {
            const auto s0=rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            const auto s1=rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i]=w[i-16]+s0+w[i-7]+s1;
        }
        auto a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for(unsigned i=0;i<64;++i) {
            const auto s1=rotr(e,6)^rotr(e,11)^rotr(e,25);
            const auto ch=(e&f)^(~e&g);
            const auto t1=hh+s1+ch+K[i]+w[i];
            const auto s0=rotr(a,2)^rotr(a,13)^rotr(a,22);
            const auto maj=(a&b)^(a&c)^(b&c);
            const auto t2=s0+maj;
            hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    Sha256Digest out{};
    for(unsigned i=0;i<8;++i) for(unsigned j=0;j<4;++j)
        out[i*4U+j]=static_cast<std::uint8_t>(h[i]>>(24U-8U*j));
    return out;
}

DCM1Container parse_dcm1(const std::vector<std::uint8_t>& b) {
    if (b.size() < kHeaderSize) throw std::runtime_error("truncated DCM1 header");
    if (b[0]!='D'||b[1]!='C'||b[2]!='M'||b[3]!='1') throw std::runtime_error("invalid DCM1 magic");
    if (u16(b,4)!=1) throw std::runtime_error("unsupported DCM1 version");
    if (u16(b,6)!=kHeaderSize) throw std::runtime_error("invalid DCM1 header size");
    DCM1Container out;
    out.architecture=u32(b,8);
    out.config.layers=u32(b,80);
    out.config.hidden_size=u32(b,84);
    out.config.vocab_size=u32(b,88);
    out.config.context_length=u32(b,92);
    out.config.attention_heads=u32(b,96);
    out.config.key_value_heads=u32(b,100);
    out.config.feed_forward_size=u32(b,104);
    out.config.normalization=u32(b,108);
    out.config.position_encoding=u32(b,112);
    out.config.activation=u32(b,116);
    const auto eps_bits=u32(b,120);
    const auto theta_bits=u32(b,124);
    std::memcpy(&out.config.norm_epsilon,&eps_bits,sizeof(float));
    std::memcpy(&out.config.rope_theta,&theta_bits,sizeof(float));
    const auto count=u32(b,12);
    const auto mo=u64(b,16), ml=u64(b,24);
    out.payload_offset=u64(b,32);
    out.payload_length=u64(b,40);
    if (!out.architecture || count>65535U || !out.config.layers ||
        !out.config.hidden_size || !out.config.vocab_size || !out.config.context_length ||
        !out.config.attention_heads || !out.config.key_value_heads ||
        !out.config.feed_forward_size || out.config.hidden_size%out.config.attention_heads ||
        out.config.attention_heads%out.config.key_value_heads ||
        (out.config.hidden_size/out.config.attention_heads)%2U ||
        out.config.normalization!=1U || out.config.position_encoding!=1U ||
        out.config.activation!=1U ||
        b[128]!=0 || b[129]!=0 || b[130]!=0 || b[131]!=0 ||
        b[132]!=0 || b[133]!=0 || b[134]!=0 || b[135]!=0 ||
        !(out.config.norm_epsilon>0.0f) || !(out.config.rope_theta>0.0f) ||
        !std::isfinite(out.config.norm_epsilon) || !std::isfinite(out.config.rope_theta))
        throw std::runtime_error("invalid DCM1 architecture or model configuration");
    if (!range(mo,ml,b.size()) || !range(out.payload_offset,out.payload_length,b.size()) ||
        mo<kHeaderSize || out.payload_offset<kHeaderSize || mo+ml>out.payload_offset)
        throw std::runtime_error("DCM1 section bounds invalid");
    if (out.payload_offset%kAlignment) throw std::runtime_error("DCM1 payload alignment invalid");
    const auto digest=sha256(b.data()+static_cast<std::size_t>(out.payload_offset),
                             static_cast<std::size_t>(out.payload_length));
    if (!std::equal(digest.begin(),digest.end(),b.begin()+48))
        throw std::runtime_error("DCM1 payload SHA-256 mismatch");
    std::size_t p=static_cast<std::size_t>(mo), end=p+static_cast<std::size_t>(ml);
    for(std::uint32_t i=0;i<count;++i) {
        if (p>end || end-p<20U) throw std::runtime_error("truncated DCM1 tensor record");
        const auto nl=u16(b,p); const auto type=b[p+2]; const auto rank=b[p+3]; p+=4;
        if (!nl || rank==0 || rank>8 || end-p<static_cast<std::size_t>(rank)*4U+16U+nl)
            throw std::runtime_error("invalid DCM1 tensor record");
        ContainerTensor t;
        if(type<1 || type>4) throw std::runtime_error("unsupported DCM1 tensor dtype");
        t.dtype=static_cast<ContainerDType>(type);
        for(unsigned d=0;d<rank;++d) { const auto dim=u32(b,p);p+=4;
            if(!dim) throw std::runtime_error("zero DCM1 tensor dimension");
            t.dimensions.push_back(dim); }
        t.offset=u64(b,p);p+=8;t.length=u64(b,p);p+=8;
        t.name.assign(reinterpret_cast<const char*>(b.data()+p),nl);p+=nl;
        if(t.name.find('\0')!=std::string::npos || t.offset%kAlignment ||
           !range(t.offset,t.length,static_cast<std::size_t>(out.payload_length)))
            throw std::runtime_error("invalid DCM1 tensor name, alignment, or bounds");
        std::uint64_t elements=1;
        for(auto dim:t.dimensions) {
            if(elements>std::numeric_limits<std::uint64_t>::max()/dim)
                throw std::runtime_error("DCM1 tensor dimensions overflow");
            elements*=dim;
        }
        std::uint64_t expected_bytes=elements;
        if (t.dtype==ContainerDType::FP32 || t.dtype==ContainerDType::FP16) {
            const std::uint64_t width=t.dtype==ContainerDType::FP32?4U:2U;
            if(elements>std::numeric_limits<std::uint64_t>::max()/width)
                throw std::runtime_error("DCM1 tensor byte length overflow");
            expected_bytes=elements*width;
        } else if (t.dtype==ContainerDType::INT4) {
            expected_bytes=elements/2U+elements%2U;
        }
        if(expected_bytes!=t.length)
            throw std::runtime_error("DCM1 tensor byte length mismatch");
        for(const auto& prior:out.tensors) if(prior.name==t.name)
            throw std::runtime_error("duplicate DCM1 tensor name");
        out.tensors.push_back(std::move(t));
    }
    if(p!=end) throw std::runtime_error("unexpected trailing DCM1 manifest bytes");
    for(std::size_t i=0;i<out.tensors.size();++i) for(std::size_t j=i+1;j<out.tensors.size();++j) {
        const auto a=out.tensors[i].offset, ae=a+out.tensors[i].length;
        const auto c=out.tensors[j].offset, ce=c+out.tensors[j].length;
        if(a<ce && c<ae) throw std::runtime_error("overlapping DCM1 tensors");
    }
    return out;
}
} // namespace dc::ml
