#include "dc/ml/logic_dcm1.h"
#include <assert.h>
#include <stdio.h>
int main(void){dc_logic_model m;dc_logic_gate g[1];uint32_t o[1];const uint8_t bad[32]={0};assert(dc_logic_dcm1_read(bad,sizeof(bad),g,1,o,1,&m)==DC_LOGIC_INVALID_ARGUMENT);puts("DC-ML DCM1 malformed-header rejection passed");return 0;}
