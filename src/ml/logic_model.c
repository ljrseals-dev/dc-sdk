#include "dc/ml/logic_model.h"
#include <stdint.h>
dc_logic_status dc_logic_model_validate(const dc_logic_model *m){
 uint32_t i;
 if(!m||!m->input_count||!m->output_count||(m->gate_count&&!m->gates)||!m->outputs)return DC_LOGIC_INVALID_ARGUMENT;
#if SIZE_MAX <= UINT32_MAX
 if(m->gate_count>SIZE_MAX/sizeof(uint32_t))return DC_LOGIC_INVALID_ARGUMENT;
#endif
 for(i=0;i<m->gate_count;i++){uint32_t lim=m->input_count+i;if(lim<m->input_count||m->gates[i].input_a>=lim||m->gates[i].input_b>=lim||m->gates[i].input_c>=lim)return DC_LOGIC_INVALID_TOPOLOGY;}
 for(i=0;i<m->output_count;i++){uint32_t lim=m->input_count+m->gate_count;if(lim<m->input_count||m->outputs[i]>=lim)return DC_LOGIC_INVALID_TOPOLOGY;}
 return DC_LOGIC_OK;
}
size_t dc_logic_model_workspace_bytes(const dc_logic_model*m){return m?(size_t)m->gate_count*sizeof(uint8_t):0u;}
size_t dc_logic_model_packed_workspace_bytes(const dc_logic_model*m){
 if(!m)return 0u;
#if SIZE_MAX <= UINT32_MAX
 if(m->gate_count>SIZE_MAX/sizeof(uint32_t))return 0u;
#endif
 return (size_t)m->gate_count*sizeof(uint32_t);
}
dc_logic_status dc_logic_model_eval(const dc_logic_model*m,const uint8_t*in,size_t ni,uint8_t*out,size_t no,void*work,size_t n){
 uint8_t*g=(uint8_t*)work;uint32_t i;dc_logic_status s=dc_logic_model_validate(m);if(s)return s;
 if(!in||!out||ni!=m->input_count||no<m->output_count)return DC_LOGIC_INVALID_ARGUMENT;
 if(n<dc_logic_model_workspace_bytes(m)||(m->gate_count&&!work))return DC_LOGIC_WORKSPACE_TOO_SMALL;
 for(i=0;i<m->gate_count;i++){const dc_logic_gate*q=&m->gates[i];uint32_t r[3]={q->input_a,q->input_b,q->input_c};uint8_t v[3];unsigned k;
 for(k=0;k<3;k++)v[k]=r[k]<m->input_count?(uint8_t)(in[r[k]]&1u):g[r[k]-m->input_count];
 g[i]=dc_logic_eval3(q->truth_table,v[0],v[1],v[2]);}
 for(i=0;i<m->output_count;i++)out[i]=m->outputs[i]<m->input_count?(uint8_t)(in[m->outputs[i]]&1u):g[m->outputs[i]-m->input_count];
 return DC_LOGIC_OK;
}
dc_logic_status dc_logic_model_eval_packed(const dc_logic_model*m,const uint32_t*in,size_t ni,uint32_t*out,size_t no,void*work,size_t n){
 uint32_t*g=(uint32_t*)work,i;dc_logic_status s=dc_logic_model_validate(m);if(s)return s;
 if(!in||!out||ni!=m->input_count||no<m->output_count)return DC_LOGIC_INVALID_ARGUMENT;
 if(n<dc_logic_model_packed_workspace_bytes(m)||(m->gate_count&&!work))return DC_LOGIC_WORKSPACE_TOO_SMALL;
 for(i=0;i<m->gate_count;i++){const dc_logic_gate*q=&m->gates[i];uint32_t a=q->input_a<m->input_count?in[q->input_a]:g[q->input_a-m->input_count];uint32_t b=q->input_b<m->input_count?in[q->input_b]:g[q->input_b-m->input_count];uint32_t c=q->input_c<m->input_count?in[q->input_c]:g[q->input_c-m->input_count];g[i]=dc_logic_eval3x32(q->truth_table,a,b,c);}
 for(i=0;i<m->output_count;i++)out[i]=m->outputs[i]<m->input_count?in[m->outputs[i]]:g[m->outputs[i]-m->input_count];
 return DC_LOGIC_OK;
}
