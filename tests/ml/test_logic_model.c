#include "dc/ml/logic_model.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static void test_batch_boundaries(void)
{
 const uint32_t counts[7]={1u,31u,32u,33u,65u,1024u,32768u};
 const dc_logic_gate gates[2]={{0xE8u,0u,1u,2u},{0x96u,0u,1u,3u}};
 const uint32_t refs[2]={4u,3u};dc_logic_model m={3u,2u,2u,gates,refs};
 uint32_t in[3][1024],out[2][1024],work[2];uint8_t si[3],so[2],sw[2];
 unsigned ci,w,s;
 for(ci=0;ci<7u;ci++){
  const uint32_t count=counts[ci],words=(count+31u)/32u;
  for(w=0;w<words;w++){
   in[0][w]=UINT32_C(0xA5A5A5A5)^(w*UINT32_C(0x9E3779B9));
   in[1][w]=UINT32_C(0x3C3C3C3C)^(w*UINT32_C(0x7F4A7C15));
   in[2][w]=UINT32_C(0xF00FF00F)^(w*UINT32_C(0x85EBCA6B));
   if(w+1u==words&&(count&31u)){uint32_t mask=dc_logic_tail_mask(count&31u);in[0][w]&=mask;in[1][w]&=mask;in[2][w]&=mask;}
   {uint32_t features[3]={in[0][w],in[1][w],in[2][w]},tmp[2];
    assert(dc_logic_model_eval_packed(&m,features,3u,tmp,2u,work,sizeof(work))==DC_LOGIC_OK);
    out[0][w]=tmp[0];out[1][w]=tmp[1];}
  }
  for(s=0;s<count;s++){
   w=s/32u;si[0]=(uint8_t)((in[0][w]>>(s&31u))&1u);si[1]=(uint8_t)((in[1][w]>>(s&31u))&1u);si[2]=(uint8_t)((in[2][w]>>(s&31u))&1u);
   assert(dc_logic_model_eval(&m,si,3u,so,2u,sw,sizeof(sw))==DC_LOGIC_OK);
   assert(((out[0][w]>>(s&31u))&1u)==so[0]);
   assert(((out[1][w]>>(s&31u))&1u)==so[1]);
  }
 }
}
int main(void){
 const dc_logic_gate gates[2]={{0xE8u,0u,1u,2u},{0x96u,0u,1u,3u}};
 const uint32_t outputs[2]={4u,3u};dc_logic_model m={3u,2u,2u,gates,outputs};
 uint8_t in[3]={1u,1u,0u},out[2],ws[2];uint32_t pin[3]={0xAAAAAAAAu,0xCCCCCCCCu,0xF0F0F0F0u},pout[2],pws[2];
 assert(dc_logic_model_validate(&m)==DC_LOGIC_OK);
 assert(dc_logic_model_eval(&m,in,3u,out,2u,ws,sizeof(ws))==DC_LOGIC_OK);assert(out[0]==1u&&out[1]==1u);
 assert(dc_logic_model_eval(&m,in,3u,out,2u,ws,1u)==DC_LOGIC_WORKSPACE_TOO_SMALL);
 assert(dc_logic_model_eval_packed(&m,pin,3u,pout,2u,pws,sizeof(pws))==DC_LOGIC_OK);
 assert(pout[1]==dc_logic_eval3x32(0xE8u,pin[0],pin[1],pin[2]));
 assert(pout[0]==dc_logic_eval3x32(0x96u,pin[0],pin[1],pout[1]));
 {const dc_logic_gate badg={0u,0u,1u,5u};dc_logic_model bad={3u,1u,1u,&badg,outputs};assert(dc_logic_model_validate(&bad)==DC_LOGIC_INVALID_TOPOLOGY);}
 {const uint32_t badout=99u;dc_logic_model bad={3u,0u,1u,0,&badout};assert(dc_logic_model_validate(&bad)==DC_LOGIC_INVALID_TOPOLOGY);}
 test_batch_boundaries();\n puts("DC-ML logic model tests passed (topology; scalar; packed; workspace; batch boundaries)");return 0;
}
