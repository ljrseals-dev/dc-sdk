#ifndef DC_ML_DCML12_NAV_H
#define DC_ML_DCML12_NAV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DCML12_NAV_MAX_WIDTH 64u
#define DCML12_NAV_ACTION_COUNT 5u

typedef enum dcml12_nav_status {
    DCML12_NAV_OK = 0,
    DCML12_NAV_INVALID_ARGUMENT = 1,
    DCML12_NAV_BUFFER_TOO_SMALL = 2,
    DCML12_NAV_INVALID_STATE = 3,
    DCML12_NAV_ALREADY_DONE = 4
} dcml12_nav_status;

typedef struct dcml12_nav_state {
    uint32_t width;
    uint32_t max_steps;
    uint32_t seed;
    uint32_t rng_state;
    uint32_t obstacle_threshold;
    uint32_t reset_count;
    int32_t x;
    int32_t y;
    int32_t goal_x;
    int32_t goal_y;
    int32_t steps;
    uint8_t done;
    uint8_t success;
    uint8_t *obstacles;
    size_t obstacle_capacity;
} dcml12_nav_state;

/* Caller owns the width*width obstacle buffer; no heap allocation is performed. */
dcml12_nav_status dcml12_nav_init(dcml12_nav_state *state,
                                  uint8_t *obstacle_buffer,
                                  size_t obstacle_capacity,
                                  uint32_t width,
                                  uint32_t max_steps,
                                  uint32_t seed,
                                  uint32_t obstacle_threshold);
dcml12_nav_status dcml12_nav_validate(const dcml12_nav_state *state);
dcml12_nav_status dcml12_nav_step(dcml12_nav_state *state,
                                  uint32_t action,
                                  int32_t *reward_centi);
dcml12_nav_status dcml12_nav_reset(dcml12_nav_state *state);
dcml12_nav_status dcml12_nav_observation(const dcml12_nav_state *state,
                                         float output[6]);
size_t dcml12_nav_serialized_size(const dcml12_nav_state *state);
dcml12_nav_status dcml12_nav_serialize(const dcml12_nav_state *state,
                                       uint8_t *output,
                                       size_t output_capacity,
                                       size_t *written);
dcml12_nav_status dcml12_nav_deserialize(dcml12_nav_state *state,
                                         uint8_t *obstacle_buffer,
                                         size_t obstacle_capacity,
                                         const uint8_t *input,
                                         size_t input_size);
dcml12_nav_status dcml12_nav_batch_step(dcml12_nav_state *states,
                                        const uint32_t *actions,
                                        int32_t *rewards,
                                        size_t count);

#ifdef __cplusplus
}
#endif
#endif
