#include "dc/ml/dcml12_nav.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    dcml12_nav_state state;
    uint8_t obstacles[64];
    int i;
    if (argc < 5) return 2;
    if (dcml12_nav_init(&state, obstacles, sizeof(obstacles), 8u, 24u, 42u, 0u) != DCML12_NAV_OK) return 3;
    memset(obstacles, 0, sizeof(obstacles));
    state.x = (int32_t)strtol(argv[1], NULL, 10);
    state.y = (int32_t)strtol(argv[2], NULL, 10);
    state.goal_x = (int32_t)strtol(argv[3], NULL, 10);
    state.goal_y = (int32_t)strtol(argv[4], NULL, 10);
    state.steps = 0;
    state.done = 0u;
    state.success = 0u;
    for (i = 5; i < argc; ++i) {
        int32_t reward = 0;
        uint32_t action = (uint32_t)strtoul(argv[i], NULL, 10);
        if (dcml12_nav_step(&state, action, &reward) != DCML12_NAV_OK) return 4;
        (void)printf("%ld,%ld,%ld,%u,%ld\n", (long)state.x, (long)state.y,
                     (long)state.steps, (unsigned)state.done, (long)reward);
        if (state.done != 0u) break;
    }
    return 0;
}
