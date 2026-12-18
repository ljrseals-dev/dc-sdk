#include "dc/ml/dcml12_model.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    uint8_t bytes[DCML12_MODEL_MAX_BYTES];
    size_t size;
    FILE *file;
    dcml12_model model;
    float input[DCML12_MODEL_INPUTS] = {0.2f, 0.3f, 0.7f, 0.8f, 0.5f, 0.5f};
    float logits[DCML12_MODEL_ACTIONS];
    uint32_t action;
    if (argc != 2) return 2;
    file = fopen(argv[1], "rb");
    if (file == NULL) return 3;
    size = fread(bytes, 1u, sizeof(bytes), file);
    if (ferror(file) || fgetc(file) != EOF) {
        (void)fclose(file);
        return 4;
    }
    (void)fclose(file);
    if (dcml12_model_init(&model, bytes, size) != DCML12_MODEL_OK) return 5;
    if (dcml12_model_predict(&model, input, &action, logits) != DCML12_MODEL_OK) return 6;
    (void)printf("%u %.8f %.8f %.8f %.8f %.8f\n", (unsigned)action,
                 logits[0], logits[1], logits[2], logits[3], logits[4]);
    return 0;
}
