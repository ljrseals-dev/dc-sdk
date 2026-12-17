#include "dc/ml/logic_dcm1.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t read_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int main(int argc, char **argv)
{
    FILE *file;
    long file_length;
    uint8_t *blob;
    dc_logic_gate *gates;
    uint32_t *outputs;
    uint8_t *workspace;
    dc_logic_model model;
    uint32_t gate_count, output_count;
    char line[32];
    if (argc != 2) return 2;
    file = fopen(argv[1], "rb");
    if (!file) return 3;
    if (fseek(file, 0, SEEK_END) != 0 || (file_length = ftell(file)) < 32 ||
        fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 4;
    }
    blob = (uint8_t *)malloc((size_t)file_length);
    if (!blob || fread(blob, 1, (size_t)file_length, file) != (size_t)file_length) {
        free(blob);
        fclose(file);
        return 5;
    }
    fclose(file);
    gate_count = read_u32(blob + 12);
    output_count = read_u32(blob + 16);
    gates = (dc_logic_gate *)calloc(gate_count ? gate_count : 1u, sizeof(*gates));
    outputs = (uint32_t *)calloc(output_count ? output_count : 1u, sizeof(*outputs));
    workspace = (uint8_t *)calloc(gate_count ? gate_count : 1u, sizeof(*workspace));
    if (!gates || !outputs || !workspace) {
        free(blob); free(gates); free(outputs); free(workspace);
        return 6;
    }
    if (dc_logic_dcm1_read(blob, (size_t)file_length, gates, gate_count,
                           outputs, output_count, &model) != DC_LOGIC_OK) {
        free(blob); free(gates); free(outputs); free(workspace);
        return 7;
    }
    while (fgets(line, sizeof(line), stdin) != NULL) {
        uint8_t input[3] = {0, 0, 0};
        uint8_t result[32];
        size_t i, count = 0;
        for (i = 0; line[i] != '\0'; ++i) {
            if (line[i] == '0' || line[i] == '1') {
                if (count >= model.input_count) {
                    free(blob); free(gates); free(outputs); free(workspace);
                    return 8;
                }
                input[count++] = (uint8_t)(line[i] - '0');
            } else if (line[i] != '\n' && line[i] != '\r' && line[i] != ' ' && line[i] != '\t') {
                free(blob); free(gates); free(outputs); free(workspace);
                return 9;
            }
        }
        if (count != model.input_count ||
            dc_logic_model_eval(&model, input, model.input_count, result,
                                model.output_count, workspace, gate_count) != DC_LOGIC_OK) {
            free(blob); free(gates); free(outputs); free(workspace);
            return 10;
        }
        for (i = 0; i < model.output_count; ++i) putchar(result[i] ? '1' : '0');
        putchar('\n');
    }
    free(blob); free(gates); free(outputs); free(workspace);
    return 0;
}
