#ifndef DC_ML_LOGIC_MODEL_H
#define DC_ML_LOGIC_MODEL_H
#include "dc/ml/logic.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct dc_logic_gate { uint8_t truth_table; uint32_t input_a,input_b,input_c; } dc_logic_gate;
typedef struct dc_logic_model { uint32_t input_count,gate_count,output_count; const dc_logic_gate *gates; const uint32_t *outputs; } dc_logic_model;
typedef enum dc_logic_status { DC_LOGIC_OK=0, DC_LOGIC_INVALID_ARGUMENT=1, DC_LOGIC_INVALID_TOPOLOGY=2, DC_LOGIC_WORKSPACE_TOO_SMALL=3 } dc_logic_status;
/* References [0,input_count) name inputs; input_count+i names gate i. */
dc_logic_status dc_logic_model_validate(const dc_logic_model *model);
size_t dc_logic_model_workspace_bytes(const dc_logic_model *model);
dc_logic_status dc_logic_model_eval(const dc_logic_model*,const uint8_t*,size_t,uint8_t*,size_t,void*,size_t);
size_t dc_logic_model_packed_workspace_bytes(const dc_logic_model *model);
dc_logic_status dc_logic_model_eval_packed(const dc_logic_model*,const uint32_t*,size_t,uint32_t*,size_t,void*,size_t);
#ifdef __cplusplus
}
#endif
#endif
