/*
 * DCM1 serialization and integrity tests.
 * Copyright (c) Lewis James Seals Jr.
 * SPDX-License-Identifier: MIT
 */
#include "dc/ml/container.hpp"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace dc::ml;
static void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
static void put16(std::vector<std::uint8_t>& b,std::size_t p,std::uint16_t v){
 b[p]=static_cast<std::uint8_t>(v);b[p+1]=static_cast<std::uint8_t>(v>>8);}
static void put32(std::vector<std::uint8_t>& b,std::size_t p,std::uint32_t v){
 for(unsigned i=0;i<4;++i)b[p+i]=static_cast<std::uint8_t>(v>>(8U*i));}
static void put64(std::vector<std::uint8_t>& b,std::size_t p,std::uint64_t v){
 for(unsigned i=0;i<8;++i)b[p+i]=static_cast<std::uint8_t>(v>>(8U*i));}
static std::vector<std::uint8_t> fixture(){
 std::vector<std::uint8_t> b(192,0);
 b[0]='D';b[1]='C';b[2]='M';b[3]='1';put16(b,4,1);put16(b,6,136);
 put32(b,8,1);put32(b,12,1);put64(b,16,136);put64(b,24,25);
 put64(b,32,176);put64(b,40,16);
 put32(b,80,5);put32(b,84,8);put32(b,88,4);put32(b,92,128);
 put32(b,96,2);put32(b,100,1);put32(b,104,8);put32(b,108,1);
 put32(b,112,1);put32(b,116,1);put32(b,120,0x3727c5acU);put32(b,124,0x461c4000U);
 put16(b,136,1);b[138]=1;b[139]=1;put32(b,140,4);
 put64(b,144,0);put64(b,152,16);b[160]='x';
 for(std::size_t i=176;i<192;++i)b[i]=static_cast<std::uint8_t>(i-176);
 const auto digest=sha256(b.data()+176,16);
 for(std::size_t i=0;i<digest.size();++i)b[48+i]=digest[i];
 return b;
}
int main(){
 try{
  const std::string abc="abc";
  const auto hash=sha256(reinterpret_cast<const std::uint8_t*>(abc.data()),abc.size());
  const std::uint8_t expected[4]={0xba,0x78,0x16,0xbf};
  check(hash[0]==expected[0]&&hash[1]==expected[1]&&hash[2]==expected[2]&&hash[3]==expected[3],
        "SHA-256 known vector prefix");
  auto bytes=fixture();const auto parsed=parse_dcm1(bytes);
  check(parsed.architecture==1&&parsed.tensors.size()==1&&parsed.config.layers==5,
        "valid DCM1 fixture and model config");
  check(parsed.tensors[0].name=="x"&&parsed.tensors[0].length==16,"tensor manifest parsed");
  auto changed=bytes;changed[178]^=1;bool digest_rejected=false;
  try{(void)parse_dcm1(changed);}catch(const std::runtime_error&){digest_rejected=true;}
  check(digest_rejected,"modified payload rejected");
  auto truncated=bytes;truncated.pop_back();bool trunc_rejected=false;
  try{(void)parse_dcm1(truncated);}catch(const std::runtime_error&){trunc_rejected=true;}
  check(trunc_rejected,"truncated payload rejected");
  auto bad=bytes;bad[0]='X';bool magic_rejected=false;
  try{(void)parse_dcm1(bad);}catch(const std::runtime_error&){magic_rejected=true;}
  check(magic_rejected,"malformed header rejected");
  std::cout<<"DCM1 container tests passed\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
