/*
 * DC-ML-12 Dreamcast neural navigation acceptance demo.
 * The trained DNM1 actor controls all 32 deterministic environments.
 */
#include <kos.h>
#include <dc/biosfont.h>
#include <dc/video.h>
#include <arch/timer.h>
#include <stdint.h>
#include <stdio.h>
#include "dc/ml/dcml12_nav.h"
#include "dc/ml/dcml12_model.h"
#include "model/navigation_dnm1.h"

#define DEMO_ENVS 32u
#define DEMO_WIDTH 8u
#define DEMO_MAX_STEPS 24u
#define DEMO_SEED 100042u
#define DEMO_OBSTACLE_THRESHOLD 0u
#define DEMO_MIN_SUCCESS 30u
#define BENCH_ITERATIONS 1000u

static dcml12_nav_state environments[DEMO_ENVS];
static uint8_t obstacle_storage[DEMO_ENVS][DEMO_WIDTH * DEMO_WIDTH];
static char display_line[112];
static int video_row = 8;

static void report(const char *line)
{
    dbgio_printf("%s\n", line);
    bfont_draw_str(vram_s + (video_row * 640), 640, 1, line);
    video_row += BFONT_HEIGHT;
}

int main(int argc, char **argv)
{
    dcml12_model model;
    dcml12_nav_state step_benchmark_environment;
    float observation[DCML12_MODEL_INPUTS];
    float logits[DCML12_MODEL_ACTIONS];
    uint32_t action;
    uint32_t successes = 0u;
    uint32_t done_count = 0u;
    uint32_t step, env_index;
    uint64_t evaluation_start, evaluation_elapsed;
    uint64_t inference_start, inference_elapsed;
    uint64_t step_start, step_elapsed;
    uint64_t inference_calls = 0u;
    uint64_t environment_steps = 0u;
    int32_t reward_centi;
    dcml12_nav_status nav_status;
    (void)argc;
    (void)argv;

    vid_set_mode(DM_640x480, PM_RGB565);
    vid_clear(0, 0, 0);
    (void)dbgio_dev_select("fs_dcload");
    report("DC-ML-12 / SH-4 neural navigation");
    report("Loading embedded DNM1 v1 actor...");

    if (dcml12_model_init(&model, dcml12_dnm1_model,
                          dcml12_dnm1_model_size) != DCML12_MODEL_OK) {
        report("TEST_FAIL: DNM1 model validation");
        dbgio_flush();
        return 1;
    }
    (void)snprintf(display_line, sizeof(display_line),
                   "DNM1: %u bytes; SHA256 %.16s",
                   (unsigned)dcml12_dnm1_model_size, dcml12_dnm1_model_sha256);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Static arrays: %u bytes; model workspace: %u bytes",
                   (unsigned)(sizeof(environments) + sizeof(obstacle_storage) +
                              sizeof(display_line)),
                   (unsigned)(sizeof(observation) + sizeof(logits) +
                              DCML12_MODEL_HIDDEN * sizeof(float) +
                              DCML12_MODEL_ACTIONS * sizeof(float)));
    report(display_line);

    for (env_index = 0u; env_index < DEMO_ENVS; ++env_index) {
        nav_status = dcml12_nav_init(&environments[env_index],
                                     obstacle_storage[env_index],
                                     sizeof(obstacle_storage[env_index]),
                                     DEMO_WIDTH, DEMO_MAX_STEPS,
                                     DEMO_SEED + env_index,
                                     DEMO_OBSTACLE_THRESHOLD);
        if (nav_status != DCML12_NAV_OK) {
            report("TEST_FAIL: C11 environment initialization");
            dbgio_flush();
            return 2;
        }
    }

    evaluation_start = timer_ms_gettime64();
    for (step = 0u; step < DEMO_MAX_STEPS && done_count < DEMO_ENVS; ++step) {
        for (env_index = 0u; env_index < DEMO_ENVS; ++env_index) {
            dcml12_nav_state *env = &environments[env_index];
            if (env->done != 0u) {
                continue;
            }
            if (dcml12_nav_observation(env, observation) != DCML12_NAV_OK ||
                dcml12_model_predict(&model, observation, &action, logits) != DCML12_MODEL_OK) {
                report("TEST_FAIL: observation or neural inference");
                dbgio_flush();
                return 3;
            }
            ++inference_calls;
            nav_status = dcml12_nav_step(env, action, &reward_centi);
            if (nav_status != DCML12_NAV_OK) {
                report("TEST_FAIL: navigation transition");
                dbgio_flush();
                return 4;
            }
            ++environment_steps;
            if (env->done != 0u) {
                ++done_count;
                if (env->success != 0u) {
                    ++successes;
                }
            }
        }
    }
    evaluation_elapsed = timer_ms_gettime64() - evaluation_start;

    (void)snprintf(display_line, sizeof(display_line),
                   "Navigation success: %u/%u", (unsigned)successes, (unsigned)DEMO_ENVS);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Evaluation: %llu ms; %llu inference calls",
                   (unsigned long long)evaluation_elapsed,
                   (unsigned long long)inference_calls);
    report(display_line);
    if (successes < DEMO_MIN_SUCCESS || done_count != DEMO_ENVS) {
        report("TEST_FAIL: policy acceptance threshold or episode completion");
        dbgio_flush();
        return 5;
    }

    inference_start = timer_ms_gettime64();
    for (step = 0u; step < BENCH_ITERATIONS; ++step) {
        if (dcml12_nav_observation(&environments[0], observation) != DCML12_NAV_OK ||
            dcml12_model_predict(&model, observation, &action, logits) != DCML12_MODEL_OK) {
            report("TEST_FAIL: inference benchmark");
            dbgio_flush();
            return 6;
        }
    }
    inference_elapsed = timer_ms_gettime64() - inference_start;
    (void)snprintf(display_line, sizeof(display_line),
                   "Inference benchmark: %u calls; %llu ms",
                   (unsigned)BENCH_ITERATIONS,
                   (unsigned long long)inference_elapsed);
    report(display_line);

    step_benchmark_environment = environments[0];
    step_start = timer_ms_gettime64();
    for (step = 0u; step < BENCH_ITERATIONS; ++step) {
        if (step_benchmark_environment.done != 0u &&
            dcml12_nav_reset(&step_benchmark_environment) != DCML12_NAV_OK) {
            report("TEST_FAIL: environment-step benchmark reset");
            dbgio_flush();
            return 7;
        }
        if (dcml12_nav_step(&step_benchmark_environment, 4u,
                            &reward_centi) != DCML12_NAV_OK) {
            report("TEST_FAIL: environment-step benchmark");
            dbgio_flush();
            return 8;
        }
    }
    step_elapsed = timer_ms_gettime64() - step_start;
    (void)snprintf(display_line, sizeof(display_line),
                   "Environment benchmark: %u steps; %llu ms",
                   (unsigned)BENCH_ITERATIONS,
                   (unsigned long long)step_elapsed);
    report(display_line);

    report("TEST_PASS: trained DNM1 neural navigation");
    dbgio_flush();
    return 0;
}
