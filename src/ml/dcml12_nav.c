#include "dc/ml/dcml12_nav.h"

#include <limits.h>

static uint32_t dcml12_rng_next(dcml12_nav_state *state)
{
    uint32_t x = state->rng_state;
    if (x == 0u) {
        x = UINT32_C(0x6d2b79f5);
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state->rng_state = x;
    return x;
}

static uint32_t dcml12_randbelow(dcml12_nav_state *state, uint32_t limit)
{
    return dcml12_rng_next(state) % limit;
}

static int32_t dcml12_abs_i32(int32_t value)
{
    return value < 0 ? -value : value;
}

dcml12_nav_status dcml12_nav_validate(const dcml12_nav_state *state)
{
    size_t required;
    if (state == NULL || state->obstacles == NULL) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    if (state->width < 4u || state->width > DCML12_NAV_MAX_WIDTH ||
        state->max_steps == 0u) {
        return DCML12_NAV_INVALID_STATE;
    }
    required = (size_t)state->width * (size_t)state->width;
    if (required > state->obstacle_capacity) {
        return DCML12_NAV_BUFFER_TOO_SMALL;
    }
    if (state->x < 0 || state->y < 0 || state->goal_x < 0 ||
        state->goal_y < 0 || (uint32_t)state->x >= state->width ||
        (uint32_t)state->y >= state->width ||
        (uint32_t)state->goal_x >= state->width ||
        (uint32_t)state->goal_y >= state->width ||
        state->steps < 0 || (uint32_t)state->steps > state->max_steps ||
        state->done > 1u || state->success > 1u) {
        return DCML12_NAV_INVALID_STATE;
    }
    if (state->obstacles[(size_t)state->y * state->width + (uint32_t)state->x] != 0u ||
        state->obstacles[(size_t)state->goal_y * state->width + (uint32_t)state->goal_x] != 0u) {
        return DCML12_NAV_INVALID_STATE;
    }
    return DCML12_NAV_OK;
}

dcml12_nav_status dcml12_nav_init(dcml12_nav_state *state,
                                  uint8_t *obstacle_buffer,
                                  size_t obstacle_capacity,
                                  uint32_t width,
                                  uint32_t max_steps,
                                  uint32_t seed,
                                  uint32_t obstacle_threshold)
{
    size_t cells;
    size_t i;
    uint32_t attempts;
    if (state == NULL || obstacle_buffer == NULL || width < 4u ||
        width > DCML12_NAV_MAX_WIDTH || max_steps == 0u) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    cells = (size_t)width * (size_t)width;
    if (cells > obstacle_capacity) {
        return DCML12_NAV_BUFFER_TOO_SMALL;
    }
    state->width = width;
    state->max_steps = max_steps;
    state->seed = seed == 0u ? UINT32_C(0x6d2b79f5) : seed;
    state->rng_state = state->seed;
    state->obstacle_threshold = obstacle_threshold;
    state->reset_count = 0u;
    state->obstacles = obstacle_buffer;
    state->obstacle_capacity = obstacle_capacity;
    for (i = 0u; i < cells; ++i) {
        state->obstacles[i] =
            (dcml12_rng_next(state) < obstacle_threshold) ? 1u : 0u;
    }
    state->x = (int32_t)dcml12_randbelow(state, width);
    state->y = (int32_t)dcml12_randbelow(state, width);
    state->obstacles[(size_t)state->y * width + (uint32_t)state->x] = 0u;
    attempts = 0u;
    while (attempts < width * width * 4u) {
        state->goal_x = (int32_t)dcml12_randbelow(state, width);
        state->goal_y = (int32_t)dcml12_randbelow(state, width);
        ++attempts;
        if ((state->goal_x != state->x || state->goal_y != state->y) &&
            state->obstacles[(size_t)state->goal_y * width + (uint32_t)state->goal_x] == 0u) {
            break;
        }
    }
    if (attempts == width * width * 4u &&
        (state->goal_x == state->x && state->goal_y == state->y ||
         state->obstacles[(size_t)state->goal_y * width + (uint32_t)state->goal_x] != 0u)) {
        for (i = 0u; i < cells; ++i) {
            if (state->obstacles[i] == 0u &&
                ((int32_t)(i % width) != state->x ||
                 (int32_t)(i / width) != state->y)) {
                state->goal_x = (int32_t)(i % width);
                state->goal_y = (int32_t)(i / width);
                break;
            }
        }
        if (i == cells) {
            return DCML12_NAV_INVALID_STATE;
        }
    }
    state->steps = 0;
    state->done = 0u;
    state->success = 0u;
    return dcml12_nav_validate(state);
}

dcml12_nav_status dcml12_nav_step(dcml12_nav_state *state,
                                  uint32_t action,
                                  int32_t *reward_centi)
{
    static const int32_t dx[DCML12_NAV_ACTION_COUNT] = {0, 0, -1, 1, 0};
    static const int32_t dy[DCML12_NAV_ACTION_COUNT] = {-1, 1, 0, 0, 0};
    int32_t old_distance;
    int32_t new_distance;
    int32_t nx;
    int32_t ny;
    dcml12_nav_status status;
    if (state == NULL || reward_centi == NULL || action >= DCML12_NAV_ACTION_COUNT) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    status = dcml12_nav_validate(state);
    if (status != DCML12_NAV_OK) {
        return status;
    }
    if (state->done != 0u) {
        return DCML12_NAV_ALREADY_DONE;
    }
    old_distance = dcml12_abs_i32(state->goal_x - state->x) +
                   dcml12_abs_i32(state->goal_y - state->y);
    nx = state->x + dx[action];
    ny = state->y + dy[action];
    if (nx < 0) nx = 0;
    if (ny < 0) ny = 0;
    if ((uint32_t)nx >= state->width) nx = (int32_t)state->width - 1;
    if ((uint32_t)ny >= state->width) ny = (int32_t)state->width - 1;
    if (state->obstacles[(size_t)ny * state->width + (uint32_t)nx] == 0u) {
        state->x = nx;
        state->y = ny;
    }
    new_distance = dcml12_abs_i32(state->goal_x - state->x) +
                   dcml12_abs_i32(state->goal_y - state->y);
    *reward_centi = -1 + 5 * (old_distance - new_distance);
    ++state->steps;
    if (state->x == state->goal_x && state->y == state->goal_y) {
        *reward_centi += 100;
        state->done = 1u;
        state->success = 1u;
    } else if ((uint32_t)state->steps >= state->max_steps) {
        *reward_centi -= 10;
        state->done = 1u;
    }
    return dcml12_nav_validate(state);
}

dcml12_nav_status dcml12_nav_reset(dcml12_nav_state *state)
{
    uint32_t next_seed;
    uint32_t width;
    uint32_t max_steps;
    uint32_t threshold;
    uint8_t *obstacles;
    size_t capacity;
    uint32_t reset_count;
    if (state == NULL) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    width = state->width;
    max_steps = state->max_steps;
    threshold = state->obstacle_threshold;
    obstacles = state->obstacles;
    capacity = state->obstacle_capacity;
    reset_count = state->reset_count + 1u;
    next_seed = state->seed + reset_count;
    if (next_seed == 0u) {
        next_seed = UINT32_C(0x6d2b79f5);
    }
    {
        dcml12_nav_status status = dcml12_nav_init(
            state, obstacles, capacity, width, max_steps, next_seed, threshold);
        state->reset_count = reset_count;
        return status;
    }
}

dcml12_nav_status dcml12_nav_observation(const dcml12_nav_state *state,
                                         float output[6])
{
    float scale;
    dcml12_nav_status status;
    if (output == NULL) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    status = dcml12_nav_validate(state);
    if (status != DCML12_NAV_OK) {
        return status;
    }
    scale = (float)(state->width - 1u);
    output[0] = (float)state->x / scale;
    output[1] = (float)state->y / scale;
    output[2] = (float)state->goal_x / scale;
    output[3] = (float)state->goal_y / scale;
    output[4] = (float)(state->goal_x - state->x) / scale;
    output[5] = (float)(state->goal_y - state->y) / scale;
    return DCML12_NAV_OK;
}

dcml12_nav_status dcml12_nav_batch_step(dcml12_nav_state *states,
                                        const uint32_t *actions,
                                        int32_t *rewards,
                                        size_t count)
{
    size_t i;
    if (states == NULL || actions == NULL || rewards == NULL || count == 0u) {
        return DCML12_NAV_INVALID_ARGUMENT;
    }
    for (i = 0u; i < count; ++i) {
        dcml12_nav_status status = dcml12_nav_step(&states[i], actions[i], &rewards[i]);
        if (status != DCML12_NAV_OK) {
            return status;
        }
    }
    return DCML12_NAV_OK;
}
