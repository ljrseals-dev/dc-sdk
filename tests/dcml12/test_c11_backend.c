#include "dc/ml/dcml12_nav.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    dcml12_nav_state a, b, batch[2];
    uint8_t oa[64], ob[64], batch_obstacles[2][64], wire[128];
    int32_t ra = 0, rb = 0, batch_rewards[2];
    float observation[6];
    size_t written = 0u;
    uint32_t i;
    uint32_t batch_actions[2] = {4u, 3u};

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
    assert(dcml12_nav_serialized_size(&a) == 128u);
    assert(dcml12_nav_serialize(&a, wire, sizeof(wire), &written) == DCML12_NAV_OK);
    assert(written == 128u);
    assert(dcml12_nav_deserialize(&b, ob, sizeof(ob), wire, written) == DCML12_NAV_OK);
    assert(a.x == b.x && a.y == b.y && a.goal_x == b.goal_x && a.goal_y == b.goal_y);
    assert(a.steps == b.steps && a.done == b.done && a.success == b.success);
    assert(memcmp(oa, ob, sizeof(oa)) == 0);
    wire[16u] ^= 1u;
    assert(dcml12_nav_deserialize(&b, ob, sizeof(ob), wire, written) == DCML12_NAV_INVALID_STATE);
    wire[16u] ^= 1u;
    wire[written - 1u] ^= 1u;
    assert(dcml12_nav_deserialize(&b, ob, sizeof(ob), wire, written) == DCML12_NAV_INVALID_STATE);
    assert(dcml12_nav_reset(&a) == DCML12_NAV_OK);
    assert(a.steps == 0 && a.done == 0u && a.reset_count == 1u);
    assert(dcml12_nav_init(&b, ob, 8u, 8u, 24u, 42u, 0u) == DCML12_NAV_BUFFER_TOO_SMALL);
    assert(dcml12_nav_init(&b, ob, sizeof(ob), 8u, UINT32_MAX, 42u, 0u) == DCML12_NAV_INVALID_ARGUMENT);

    assert(dcml12_nav_init(&batch[0], batch_obstacles[0], sizeof(batch_obstacles[0]),
                           8u, 24u, 1u, 0u) == DCML12_NAV_OK);
    assert(dcml12_nav_init(&batch[1], batch_obstacles[1], sizeof(batch_obstacles[1]),
                           8u, 24u, 2u, 0u) == DCML12_NAV_OK);
    assert(dcml12_nav_batch_step(batch, batch_actions, batch_rewards, 2u) == DCML12_NAV_OK);
    puts("DC-ML-12 C11 navigation tests passed");
    return 0;
}
