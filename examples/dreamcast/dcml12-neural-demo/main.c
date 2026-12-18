/*
 * DC-ML-12-R6.2 Dreamcast neural navigation acceptance demo.
 * The trained DNM1 actor controls all 32 deterministic environments.
 */
#include <kos.h>
#include <dc/biosfont.h>
#include <dc/video.h>
#include <arch/timer.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dc/ml/dcml12_nav.h"
#include "dc/ml/dcml12_model.h"
#include "dc/ml/dcml12_sha256.h"
#include "model/navigation_dnm1.h"

#define DEMO_ENVS 32u
#define DEMO_WIDTH 8u
#define DEMO_MAX_STEPS 24u
#define DEMO_SEED 100042u
#define DEMO_OBSTACLE_THRESHOLD 0u
#define DEMO_MIN_SUCCESS 30u
#define BENCH_ITERATIONS 1000u
#define EXPECTED_MODEL_SHA256 "13f4516ea350fb8bdba290fd867f286d61ca0a62441f33753b8a07f7295a0b8d"

static dcml12_nav_state environments[DEMO_ENVS];
static uint8_t obstacle_storage[DEMO_ENVS][DEMO_WIDTH * DEMO_WIDTH];
static int32_t episode_rewards[DEMO_ENVS];
static uint64_t inference_samples_ns[BENCH_ITERATIONS];
static uint64_t step_samples_ns[BENCH_ITERATIONS];
static uint64_t sorted_samples_us[BENCH_ITERATIONS];
static char display_line[112];
static uint32_t video_row = 0u;
static int serial_ready = 0;
static int serial_failed = 0;
static int framebuffer_ready = 0;

static void report(const char *line)
{
    if (serial_ready && !serial_failed) {
        dbgio_printf("%s\n", line);
        if (dbgio_flush() != 0) serial_failed = 1;
    }
    if (framebuffer_ready && vid_mode != NULL && vram_s != NULL &&
        video_row + BFONT_HEIGHT <= vid_mode->height) {
        char screen_line[64];
        size_t max_chars = vid_mode->width / BFONT_THIN_WIDTH;
        size_t length = strlen(line);
        size_t copy = length < max_chars ? length : max_chars;
        if (copy >= sizeof(screen_line)) copy = sizeof(screen_line) - 1u;
        memcpy(screen_line, line, copy);
        screen_line[copy] = '\0';
        bfont_draw_str(vram_s + ((size_t)video_row * vid_mode->width),
                       vid_mode->width, 1, screen_line);
        video_row += BFONT_HEIGHT;
    }
}

static int compare_u64(const void *left, const void *right)
{
    const uint64_t a = *(const uint64_t *)left;
    const uint64_t b = *(const uint64_t *)right;
    return (a > b) - (a < b);
}

static uint64_t integer_sqrt(uint64_t value)
{
    uint64_t result = 0u;
    uint64_t bit = UINT64_C(1) << 62;
    while (bit > value) {
        bit >>= 2;
    }
    while (bit != 0u) {
        if (value >= result + bit) {
            value -= result + bit;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    return result;
}

static void report_latency(const char *label, const uint64_t *samples)
{
    uint64_t sum_us = 0u;
    uint64_t mean_us;
    uint64_t variance_sum = 0u;
    uint64_t min_us, max_us, median_us, stddev_us;
    uint32_t i;

    for (i = 0u; i < BENCH_ITERATIONS; ++i) {
        sorted_samples_us[i] = samples[i] / 1000u;
        sum_us += sorted_samples_us[i];
    }
    qsort(sorted_samples_us, BENCH_ITERATIONS, sizeof(sorted_samples_us[0]), compare_u64);
    min_us = sorted_samples_us[0];
    max_us = sorted_samples_us[BENCH_ITERATIONS - 1u];
    median_us = (sorted_samples_us[(BENCH_ITERATIONS / 2u) - 1u] +
                 sorted_samples_us[BENCH_ITERATIONS / 2u]) / 2u;
    mean_us = sum_us / BENCH_ITERATIONS;
    for (i = 0u; i < BENCH_ITERATIONS; ++i) {
        const int64_t delta = (int64_t)sorted_samples_us[i] - (int64_t)mean_us;
        variance_sum += (uint64_t)(delta * delta);
    }
    stddev_us = integer_sqrt(variance_sum / BENCH_ITERATIONS);

    (void)snprintf(display_line, sizeof(display_line),
                   "%s latency mean: %llu us", label,
                   (unsigned long long)mean_us);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "%s latency median: %llu us", label,
                   (unsigned long long)median_us);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "%s latency min/max: %llu/%llu us", label,
                   (unsigned long long)min_us,
                   (unsigned long long)max_us);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "%s latency stddev: %llu us", label,
                   (unsigned long long)stddev_us);
    report(display_line);
}

int main(int argc, char **argv)
{
    dcml12_model model;
    dcml12_nav_state step_benchmark_environment;
    float observation[DCML12_MODEL_INPUTS];
    float logits[DCML12_MODEL_ACTIONS];
    uint32_t action;
    uint32_t successes = 0u;
    uint32_t failures = 0u;
    uint32_t completed = 0u;
    uint32_t step, env_index;
    uint64_t evaluation_start, evaluation_elapsed;
    uint64_t step_start;
    uint64_t inference_calls = 0u;
    uint64_t environment_steps = 0u;
    uint64_t total_episode_steps = 0u;
    int64_t total_reward_centi = 0;
    int32_t reward_centi;
    dcml12_nav_status nav_status;
    (void)argc;
    (void)argv;

    if (dbgio_dev_select("scif") != 0) {
        (void)fprintf(stderr, "DC-ML-12-R6.2: SCIF initialization failed\n");
        return 9;
    }
    dbgio_enable();
    serial_ready = 1;
    report("DC-ML-12-R6.2");
    report("KallistiOS initialized: PASS");
    report("SH-4 application initialized: PASS");
    report("SCIF serial output: PASS");
    vid_set_mode(DM_640x480, PM_RGB565);
    if (vid_mode != NULL && vram_s != NULL && vid_mode->width == 640u &&
        vid_mode->height >= BFONT_HEIGHT && vid_mode->pm == PM_RGB565) {
        framebuffer_ready = 1;
        vid_clear(0, 0, 0);
    } else {
        report("Framebuffer: UNAVAILABLE (serial output remains active)");
    }

    if (dcml12_model_init(&model, dcml12_dnm1_model,
                          dcml12_dnm1_model_size) != DCML12_MODEL_OK) {
        report("DNM1 validation: FAIL");
        report("DC-ML-12 ACCEPTANCE: FAIL");
        return 1;
    }
    report("DNM1 validation: PASS");
    {
        char actual_sha256[65];
        dcml12_sha256_hex(dcml12_dnm1_model, dcml12_dnm1_model_size, actual_sha256);
        if (strcmp(actual_sha256, EXPECTED_MODEL_SHA256) != 0) {
            report("DNM1 SHA-256: FAIL");
            report("DC-ML-12 ACCEPTANCE: FAIL");
            return 10;
        }
        (void)snprintf(display_line, sizeof(display_line), "DNM1 SHA-256: %.64s", actual_sha256);
        report(display_line);
    }
    (void)snprintf(display_line, sizeof(display_line),
                   "DNM1 architecture: MLP_RELU_F32 6/32/5");
    report(display_line);

    for (env_index = 0u; env_index < DEMO_ENVS; ++env_index) {
        nav_status = dcml12_nav_init(&environments[env_index],
                                     obstacle_storage[env_index],
                                     sizeof(obstacle_storage[env_index]),
                                     DEMO_WIDTH, DEMO_MAX_STEPS,
                                     DEMO_SEED + env_index,
                                     DEMO_OBSTACLE_THRESHOLD);
        if (nav_status != DCML12_NAV_OK) {
            report("Environment initialization: FAIL");
            report("DC-ML-12 ACCEPTANCE: FAIL");
            return 2;
        }
    }

    if (dcml12_nav_observation(&environments[0], observation) != DCML12_NAV_OK ||
        dcml12_model_predict(&model, observation, &action, logits) != DCML12_MODEL_OK) {
        report("Neural inference: FAILED");
        report("DC-ML-12 ACCEPTANCE: FAIL");
        return 3;
    }
    report("Neural inference: ACTIVE");
    report("Evaluation environments: 32");

    evaluation_start = timer_ns_gettime64();
    for (step = 0u; step < DEMO_MAX_STEPS && completed < DEMO_ENVS; ++step) {
        for (env_index = 0u; env_index < DEMO_ENVS; ++env_index) {
            dcml12_nav_state *env = &environments[env_index];
            if (env->done != 0u) {
                continue;
            }
            if (dcml12_nav_observation(env, observation) != DCML12_NAV_OK ||
                dcml12_model_predict(&model, observation, &action, logits) != DCML12_MODEL_OK) {
                report("TEST_FAIL: observation or neural inference");
                report("DC-ML-12 ACCEPTANCE: FAIL");
                return 4;
            }
            ++inference_calls;
            nav_status = dcml12_nav_step(env, action, &reward_centi);
            if (nav_status != DCML12_NAV_OK) {
                report("TEST_FAIL: navigation transition");
                report("DC-ML-12 ACCEPTANCE: FAIL");
                return 5;
            }
            ++environment_steps;
            episode_rewards[env_index] += reward_centi;
            if (env->done != 0u) {
                ++completed;
                total_reward_centi += episode_rewards[env_index];
                total_episode_steps += (uint64_t)env->steps;
                if (env->success != 0u) {
                    ++successes;
                } else {
                    ++failures;
                }
            }
        }
    }
    evaluation_elapsed = timer_ns_gettime64() - evaluation_start;

    (void)snprintf(display_line, sizeof(display_line),
                   "Completed episodes: %u", (unsigned)completed);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Successful episodes: %u", (unsigned)successes);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Failed episodes: %u", (unsigned)failures);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Success percentage: %u.%03u%%",
                   (unsigned)((successes * 100000u) / DEMO_ENVS) / 1000u,
                   (unsigned)((successes * 100000u) / DEMO_ENVS) % 1000u);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Total reward centi: %lld",
                   (long long)total_reward_centi);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Mean reward centi: %lld",
                   (long long)(total_reward_centi / (int64_t)DEMO_ENVS));
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Mean reward: %s%llu.%02llu",
                   total_reward_centi < 0 ? "-" : "",
                   (unsigned long long)((total_reward_centi < 0 ? -total_reward_centi : total_reward_centi) /
                                        ((int64_t)DEMO_ENVS * 100)),
                   (unsigned long long)(((total_reward_centi < 0 ? -total_reward_centi : total_reward_centi) /
                                         DEMO_ENVS) % 100));
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Mean episode length: %llu steps",
                   (unsigned long long)(completed ? total_episode_steps / completed : 0u));
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Evaluation duration: %llu us",
                   (unsigned long long)(evaluation_elapsed / 1000u));
    report(display_line);

    if (successes < DEMO_MIN_SUCCESS || completed != DEMO_ENVS ||
        failures + successes != DEMO_ENVS) {
        report("TEST_FAIL: policy acceptance threshold or episode completion");
        report("DC-ML-12 ACCEPTANCE: FAIL");
        return 6;
    }

    for (step = 0u; step < BENCH_ITERATIONS; ++step) {
        uint64_t start = timer_ns_gettime64();
        if (dcml12_nav_observation(&environments[0], observation) != DCML12_NAV_OK ||
            dcml12_model_predict(&model, observation, &action, logits) != DCML12_MODEL_OK) {
            report("TEST_FAIL: inference benchmark");
            report("DC-ML-12 ACCEPTANCE: FAIL");
            return 7;
        }
        inference_samples_ns[step] = timer_ns_gettime64() - start;
    }
    report_latency("Inference", inference_samples_ns);

    step_benchmark_environment = environments[0];
    for (step = 0u; step < BENCH_ITERATIONS; ++step) {
        if (step_benchmark_environment.done != 0u &&
            dcml12_nav_reset(&step_benchmark_environment) != DCML12_NAV_OK) {
            report("TEST_FAIL: environment-step benchmark reset");
            report("DC-ML-12 ACCEPTANCE: FAIL");
            return 8;
        }
        step_start = timer_ns_gettime64();
        if (dcml12_nav_step(&step_benchmark_environment, 4u,
                            &reward_centi) != DCML12_NAV_OK) {
            report("TEST_FAIL: environment-step benchmark");
            report("DC-ML-12 ACCEPTANCE: FAIL");
            return 11;
        }
        step_samples_ns[step] = timer_ns_gettime64() - step_start;
    }
    report_latency("Environment step", step_samples_ns);

    (void)snprintf(display_line, sizeof(display_line),
                   "Static buffers: %u bytes",
                   (unsigned)(sizeof(environments) + sizeof(obstacle_storage) +
                              sizeof(episode_rewards) + sizeof(inference_samples_ns) +
                              sizeof(step_samples_ns) + sizeof(sorted_samples_us) +
                              sizeof(display_line)));
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Inference workspace: %u bytes",
                   (unsigned)(sizeof(observation) + sizeof(logits) +
                              DCML12_MODEL_HIDDEN * sizeof(float)));
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Inference calls: %llu",
                   (unsigned long long)inference_calls);
    report(display_line);
    (void)snprintf(display_line, sizeof(display_line),
                   "Environment transitions: %llu",
                   (unsigned long long)environment_steps);
    report(display_line);
    if (serial_failed) {
        (void)fprintf(stderr, "DC-ML-12-R6.2: SCIF output failed during execution\n");
        return 12;
    }
    report("DC-ML-12 ACCEPTANCE: PASS");
    if (dbgio_flush() != 0) {
        (void)fprintf(stderr, "DC-ML-12-R6.2: final SCIF flush failed\n");
        return 13;
    }
    return 0;
}
