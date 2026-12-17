#ifndef DC_ML_LOGIC_DCM1_H
#define DC_ML_LOGIC_DCM1_H
#include "dc/ml/logic_model.h"
#ifdef __cplusplus
extern "C" {
#endif
dc_logic_status dc_logic_dcm1_read(const uint8_t*,size_t,dc_logic_gate*,size_t,uint32_t*,size_t,dc_logic_model*);
#ifdef __cplusplus
}
#endif
#endif
