#include "dc/ml/logic.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
static void test_truth_tables(void)
{
    unsigned truth, input;
    for (truth = 0; truth < 256u; ++truth)
        for (input = 0; input < 8u; ++input)
            assert(dc_logic_eval3((uint8_t)truth, (uint8_t)(input & 1u),
                (uint8_t)((input >> 1u) & 1u), (uint8_t)((input >> 2u) & 1u))
                == ((truth >> input) & 1u));
}
static void test_packed_parity(void)
{
    unsigned truth, lane;
    for (truth = 0; truth < 256u; ++truth) {
        const uint32_t a = UINT32_C(0xA53C96E1), b = UINT32_C(0x5AC3697E);
        const uint32_t c = UINT32_C(0xF00FF00F);
        const uint32_t packed = dc_logic_eval3x32((uint8_t)truth, a, b, c);
        for (lane = 0; lane < 32u; ++lane)
            assert(((packed >> lane) & 1u) == dc_logic_eval3((uint8_t)truth,
                (uint8_t)((a >> lane) & 1u), (uint8_t)((b >> lane) & 1u),
                (uint8_t)((c >> lane) & 1u)));
    }
}
int main(void)
{
    test_truth_tables();
    test_packed_parity();
    assert(dc_logic_tail_mask(0u) == 0u);
    assert(dc_logic_tail_mask(1u) == UINT32_C(1));
    assert(dc_logic_tail_mask(31u) == UINT32_C(0x7fffffff));
    assert(dc_logic_tail_mask(32u) == UINT32_MAX);
    assert(dc_logic_tail_mask(33u) == UINT32_MAX);
    puts("DC-ML Boolean LUT3 tests passed (256 x 8; packed parity; tail masks)");
    return 0;
}
