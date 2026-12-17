#ifndef DC_ML_LOGIC_H
#define DC_ML_LOGIC_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Truth-table index: a | (b << 1) | (c << 2). */
uint8_t dc_logic_eval3(uint8_t truth_table, uint8_t a, uint8_t b, uint8_t c);
/* Each bit lane is an independent sample; no allocation or hidden state. */
uint32_t dc_logic_eval3x32(uint8_t truth_table, uint32_t a, uint32_t b, uint32_t c);
/* Mask the lowest sample_count lanes. 0 -> 0; >=32 -> UINT32_MAX. */
uint32_t dc_logic_tail_mask(uint32_t sample_count);
#ifdef __cplusplus
}
#endif
#endif
