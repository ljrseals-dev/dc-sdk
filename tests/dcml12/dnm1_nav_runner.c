#include "dc/ml/dcml12_nav.h"
#include "dc/ml/dcml12_model.h"
#include <stdio.h>
#include <stdlib.h>

#define ENVS 32u
#define WIDTH 8u
#define MAX_STEPS 24u
#define SEED 100042u

int main(int argc, char **argv)
{
    uint8_t model_bytes[DCML12_MODEL_MAX_BYTES];
    uint8_t obstacles[ENVS][WIDTH * WIDTH];
    dcml12_nav_state envs[ENVS];
    dcml12_model model;
    float observation[DCML12_MODEL_INPUTS];
    uint32_t action;
    uint32_t i, step, successes = 0u, done_count = 0u;
    int64_t total_reward_centi = 0;
    uint64_t total_steps = 0u;
    FILE *file;
    size_t size;
    if (argc != 2) return 2;
    file = fopen(argv[1], "rb");
    if (file == NULL) return 3;
    size = fread(model_bytes, 1u, sizeof(model_bytes), file);
    if (ferror(file) || fgetc(file) != EOF) {
        (void)fclose(file);
        return 4;
    }
    (void)fclose(file);
    if (dcml12_model_init(&model, model_bytes, size) != DCML12_MODEL_OK) return 5;
    for (i = 0u; i < ENVS; ++i) {
        if (dcml12_nav_init(&envs[i], obstacles[i], sizeof(obstacles[i]),
                            WIDTH, MAX_STEPS, SEED + i, 0u) != DCML12_NAV_OK) return 6;
    }
    for (step = 0u; step < MAX_STEPS && done_count < ENVS; ++step) {
        for (i = 0u; i < ENVS; ++i) {
            int32_t reward;
            if (envs[i].done != 0u) continue;
            if (dcml12_nav_observation(&envs[i], observation) != DCML12_NAV_OK ||
                dcml12_model_predict(&model, observation, &action, NULL) != DCML12_MODEL_OK ||
                dcml12_nav_step(&envs[i], action, &reward) != DCML12_NAV_OK) return 7;
            total_reward_centi += reward;
            if (envs[i].done != 0u) {
                ++done_count;
                if (envs[i].success != 0u) ++successes;
            }
        }
    }
    for (i = 0u; i < ENVS; ++i) total_steps += (uint64_t)envs[i].steps;
    (void)printf("C DNM1 navigation success: %u/%u\n",
                 (unsigned)successes, (unsigned)ENVS);
    (void)printf("C DNM1 navigation total_reward_centi: %lld\n",
                 (long long)total_reward_centi);
    (void)printf("C DNM1 navigation total_steps: %llu\n",
                 (unsigned long long)total_steps);
    return (successes >= 30u && done_count == ENVS) ? 0 : 8;
}
