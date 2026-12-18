#include "dc/ml/dcml12_nav.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    dcml12_nav_state a, b;
    uint8_t oa[64], ob[64];
    int32_t ra = 0, rb = 0;
    float observation[6];
    uint32_t i;
    assert(dcml12_nav_init(&a, oa, sizeof(oa), 8u, 24u, 42u, 0u) == DCML12_NAV_OK);
    assert(dcml12_nav_init(&b, ob, sizeof(ob), 8u, 24u, 42u, 0u) == DCML12_NAV_OK);
    assert(a.x == b.x && a.y == b.y && a.goal_x == b.goal_x && a.goal_y == b.goal_y);
    assert(memcmp(oa, ob, sizeof(oa)) == 0);
    assert(dcml12_nav_observation(&a, observation) == DCML12_NAV_OK);
    for (i = 0u; i < 24u && a.done == 0u; ++i) {
        uint32_t action = i % 5u;
        assert(dcml12_nav_step(&a, action, &ra) == DCML12_NAV_OK);
        assert(dcml12_nav_step(&b, action, &rb) == DCML12_NAV_OK);
        assert(ra == rb);
        assert(a.x == b.x && a.y == b.y && a.steps == b.steps && a.done == b.done);
    }
    assert(dcml12_nav_reset(&a) == DCML12_NAV_OK);
    assert(a.steps == 0 && a.done == 0u && a.reset_count == 1u);
    assert(dcml12_nav_init(&b, ob, 8u, 8u, 24u, 42u, 0u) == DCML12_NAV_BUFFER_TOO_SMALL);
    puts("DC-ML-12 C11 navigation tests passed");
    return 0;
}
