#include "dc/ml/dcml12_nav.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_state(char tag, const dcml12_nav_state *state)
{
    size_t i;
    (void)printf("%c,%ld,%ld,%ld,%ld,%u,%u,", tag,
                 (long)state->x, (long)state->y, (long)state->goal_x,
                 (long)state->goal_y, (unsigned)state->rng_state,
                 (unsigned)state->reset_count);
    for (i = 0u; i < (size_t)state->width * state->width; ++i) {
        (void)printf("%u", (unsigned)state->obstacles[i]);
    }
    (void)putchar('\n');
}

int main(int argc, char **argv)
{
    dcml12_nav_state state;
    uint8_t obstacles[64];
    int i;
    if (argc < 5) return 2;
    if (dcml12_nav_init(&state, obstacles, sizeof(obstacles), 8u, 24u, 42u,
                        UINT32_C(429496729)) != DCML12_NAV_OK) return 3;
    print_state('I', &state);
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
        (void)printf("T,%ld,%ld,%ld,%u,%ld\n", (long)state.x, (long)state.y,
                     (long)state.steps, (unsigned)state.done, (long)reward);
        if (state.done != 0u) break;
    }
    if (dcml12_nav_reset(&state) != DCML12_NAV_OK) return 5;
    print_state('R', &state);
    return 0;
}
