#include "dc/ml/logic.h"
uint8_t dc_logic_eval3(uint8_t truth_table, uint8_t a, uint8_t b, uint8_t c)
{
    const uint8_t index = (uint8_t)((a & 1u) | ((b & 1u) << 1u) | ((c & 1u) << 2u));
    return (uint8_t)((truth_table >> index) & 1u);
}
uint32_t dc_logic_eval3x32(uint8_t truth_table, uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t result = 0u;
    uint32_t bit;
    for (bit = 0u; bit < 8u; ++bit) {
        const uint32_t am = (bit & 1u) ? a : ~a;
        const uint32_t bm = (bit & 2u) ? b : ~b;
        const uint32_t cm = (bit & 4u) ? c : ~c;
        if ((truth_table & (uint8_t)(1u << bit)) != 0u) result |= am & bm & cm;
    }
    return result;
}
uint32_t dc_logic_tail_mask(uint32_t sample_count)
{
    if (sample_count == 0u) return 0u;
    if (sample_count >= 32u) return UINT32_MAX;
    return (UINT32_C(1) << sample_count) - UINT32_C(1);
}
