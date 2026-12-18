#ifndef DC_ML_DCML12_MODEL_H
#define DC_ML_DCML12_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DCML12_MODEL_INPUTS 6u
#define DCML12_MODEL_HIDDEN 32u
#define DCML12_MODEL_ACTIONS 5u
#define DCML12_MODEL_HEADER_BYTES 32u
#define DCML12_MODEL_MAX_BYTES 4096u

typedef enum dcml12_model_status {
    DCML12_MODEL_OK = 0,
    DCML12_MODEL_INVALID_ARGUMENT = 1,
    DCML12_MODEL_INVALID_FORMAT = 2,
    DCML12_MODEL_INVALID_DIMENSIONS = 3,
    DCML12_MODEL_BUFFER_TOO_LARGE = 4,
    DCML12_MODEL_INTEGRITY_ERROR = 5,
    DCML12_MODEL_NONFINITE_VALUE = 6
} dcml12_model_status;

typedef struct dcml12_model {
    const uint8_t *payload;
    size_t payload_size;
} dcml12_model;

/* Zero-copy model view; caller retains the input bytes for the model lifetime. */
dcml12_model_status dcml12_model_init(dcml12_model *model,
                                      const uint8_t *bytes,
                                      size_t byte_count);
dcml12_model_status dcml12_model_predict(const dcml12_model *model,
                                         const float input[DCML12_MODEL_INPUTS],
                                         uint32_t *action,
                                         float logits[DCML12_MODEL_ACTIONS]);

#ifdef __cplusplus
}
#endif
#endif
