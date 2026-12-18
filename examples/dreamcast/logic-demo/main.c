/*
 * DC-ML-11 Dreamcast LUT3 demonstration.
 * Embedded DCM1 bytes are identical to model/demo.dcm1 (SHA-256 in README).
 * The generated header embeds the exact DCM1 file selected for this build.
 */
#include <kos.h>
#include <dc/biosfont.h>
#include <dc/video.h>
#include <arch/timer.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "dc/ml/logic_dcm1.h"

#ifndef DEMO_MAX_GATES
#define DEMO_MAX_GATES 256u
#endif
#ifndef DEMO_MAX_INPUTS
#define DEMO_MAX_INPUTS 3u
#endif
#ifndef DEMO_MAX_OUTPUTS
#define DEMO_MAX_OUTPUTS 32u
#endif
#ifndef DEMO_MAX_WORKSPACE
#define DEMO_MAX_WORKSPACE 256u
#endif
#ifndef DEMO_MAX_MODEL_BYTES
#define DEMO_MAX_MODEL_BYTES 4096u
#endif
#define BENCH_ITERATIONS 1000u

#if DEMO_MAX_WORKSPACE < DEMO_MAX_GATES
#error "DEMO_MAX_WORKSPACE must be at least DEMO_MAX_GATES"
#endif

#include "model/demo_dcm1.h"

static dc_logic_gate gates[DEMO_MAX_GATES];
static uint32_t outputs[DEMO_MAX_OUTPUTS];
static uint8_t workspace[DEMO_MAX_WORKSPACE];
static dc_logic_model model;
static uint8_t bad_dcm1[sizeof(demo_dcm1)];
static char display_line[96];
static int video_row = 8;

static void report(const char *line) {
    dbgio_printf("%s\n", line);
    bfont_draw_str(vram_s + (video_row * 640), 640, 1, line);
    video_row += BFONT_HEIGHT;
}

int main(int argc, char **argv) {
    uint8_t input[DEMO_MAX_INPUTS], result[2];
    uint32_t a, b, c, pass = 0u;
    uint64_t elapsed, start;
    dc_logic_status status;
    (void)argc;
    (void)argv;

    vid_set_mode(DM_640x480, PM_RGB565);
    vid_clear(0, 0, 0);
    (void)dbgio_dev_select("fs_dcload");
    report("DC-ML-11 / SH-4 LUT3 runtime");
    report("Loading embedded DCM1 v1 model...");

    if (sizeof(demo_dcm1) > DEMO_MAX_MODEL_BYTES) {
        report("TEST_FAIL: model exceeds configured byte limit");
        dbgio_flush();
        return 1;
    }

    status = dc_logic_dcm1_read(demo_dcm1, sizeof(demo_dcm1),
                                gates, DEMO_MAX_GATES, outputs,
                                DEMO_MAX_OUTPUTS, &model);
    if (status != DC_LOGIC_OK || model.gate_count != 2u ||
        model.output_count != 2u || model.output_count > DEMO_MAX_OUTPUTS ||
        model.input_count != 3u || model.input_count > DEMO_MAX_INPUTS) {
        report("TEST_FAIL: DCM1 load or bounds validation");
        dbgio_flush();
        return 1;
    }

    memcpy(bad_dcm1, demo_dcm1, sizeof(bad_dcm1));
    bad_dcm1[24] ^= 0x01u;
    {
        dc_logic_model rejected;
        if (dc_logic_dcm1_read(bad_dcm1, sizeof(bad_dcm1), gates, DEMO_MAX_GATES,
                               outputs, DEMO_MAX_OUTPUTS, &rejected) == DC_LOGIC_OK) {
            report("TEST_FAIL: malformed CRC accepted");
            dbgio_flush();
            return 2;
        }
    }
    report("PASS: malformed CRC rejected");

    for (a = 0u; a < 2u; ++a) {
        for (b = 0u; b < 2u; ++b) {
            for (c = 0u; c < 2u; ++c) {
                input[0] = (uint8_t)a;
                input[1] = (uint8_t)b;
                input[2] = (uint8_t)c;
                status = dc_logic_model_eval(&model, input, 3u, result, 2u,
                                             workspace, sizeof(workspace));
                if (status != DC_LOGIC_OK ||
                    result[0] != (uint8_t)(a & b) ||
                    result[1] != (uint8_t)(a ^ b))
                    goto fail;
                ++pass;
                (void)snprintf(display_line, sizeof(display_line), "%u%u%u -> %u,%u",
                               (unsigned)a, (unsigned)b, (unsigned)c,
                               (unsigned)result[0], (unsigned)result[1]);
                report(display_line);
            }
        }
    }

    start = timer_ms_gettime64();
    for (a = 0u; a < BENCH_ITERATIONS; ++a) {
        for (b = 0u; b < 8u; ++b) {
            input[0] = (uint8_t)(b & 1u);
            input[1] = (uint8_t)((b >> 1u) & 1u);
            input[2] = (uint8_t)((b >> 2u) & 1u);
            if (dc_logic_model_eval(&model, input, 3u, result, 2u,
                                    workspace, sizeof(workspace)) != DC_LOGIC_OK)
                goto fail;
        }
    }
    elapsed = timer_ms_gettime64() - start;
    (void)snprintf(display_line, sizeof(display_line), "PASS: %lu vectors; %u gates; %llu ms",
                   (unsigned long)pass, (unsigned)model.gate_count,
                   (unsigned long long)elapsed);
    report(display_line);
    report("TEST_PASS: DCM1, 2 gates, 2 outputs");
    dbgio_flush();
    return 0;

fail:
    report("TEST_FAIL: inference mismatch or runtime error");
    dbgio_flush();
    return 3;
}
