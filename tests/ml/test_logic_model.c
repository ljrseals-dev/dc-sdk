#include "dc/ml/logic_model.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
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
 puts("DC-ML logic model tests passed (topology; scalar; packed; workspace)");return 0;
}
