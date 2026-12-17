#include "dc/ml/logic_dcm1.h"
#include <stdint.h>
#define HS 32u
#define GS 13u
static uint16_t r16(const uint8_t*p){return (uint16_t)(p[0]|((uint16_t)p[1]<<8));}
static uint32_t r32(const uint8_t*p){return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);}
static uint32_t crc(const uint8_t*p,size_t n){uint32_t c=UINT32_C(0xffffffff);size_t i;unsigned b;for(i=0;i<n;i++){c^=p[i];for(b=0;b<8;b++)c=(c>>1)^((c&1u)?UINT32_C(0xedb88320):0u);}return c^UINT32_C(0xffffffff);}
dc_logic_status dc_logic_dcm1_read(const uint8_t*b,size_t n,dc_logic_gate*g,size_t gc,uint32_t*o,size_t oc,dc_logic_model*m){
 uint32_t ni,ng,no,sz;size_t ex,off,i;
 if(!b||!m||n<HS)return DC_LOGIC_INVALID_ARGUMENT;
 if(b[0]!='D'||b[1]!='C'||b[2]!='M'||b[3]!='1'||r16(b+4)!=1||r16(b+6)!=1||r32(b+28)!=0)return DC_LOGIC_INVALID_ARGUMENT;
 ni=r32(b+8);ng=r32(b+12);no=r32(b+16);sz=r32(b+20);
 if(!ni||ni>3||!no||no>32||ng>100000)return DC_LOGIC_INVALID_ARGUMENT;
 if((size_t)ng>(SIZE_MAX-(size_t)no*4u)/GS)return DC_LOGIC_INVALID_ARGUMENT;
 ex=(size_t)ng*GS+(size_t)no*4u;
 if(ex!=sz||n!=HS+ex||ng>gc||no>oc||(ng&&!g)||!o)return DC_LOGIC_INVALID_ARGUMENT;
 if(crc(b+HS,ex)!=r32(b+24))return DC_LOGIC_INVALID_ARGUMENT;
 off=HS;
 for(i=0;i<ng;i++,off+=GS){g[i].truth_table=b[off];g[i].input_a=r32(b+off+1);g[i].input_b=r32(b+off+5);g[i].input_c=r32(b+off+9);}
 for(i=0;i<no;i++,off+=4)o[i]=r32(b+off);
 m->input_count=ni;m->gate_count=ng;m->output_count=no;m->gates=g;m->outputs=o;
 return dc_logic_model_validate(m);
}
