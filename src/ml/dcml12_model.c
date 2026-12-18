#include "dc/ml/dcml12_model.h"

#include <math.h>
#include <string.h>

#define DNM1_VERSION 1u
#define DNM1_ARCH_MLP_RELU 1u
#define DNM1_QUANT_FLOAT32 0u
#define DNM1_PAYLOAD_FLOATS (DCML12_MODEL_INPUTS * DCML12_MODEL_HIDDEN + DCML12_MODEL_HIDDEN + DCML12_MODEL_HIDDEN * DCML12_MODEL_ACTIONS + DCML12_MODEL_ACTIONS)
#define DNM1_PAYLOAD_BYTES (DNM1_PAYLOAD_FLOATS * 4u)

static uint16_t read_u16_le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p)
{
    uint32_t bits = read_u32_le(p);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t dnm1_crc32(const uint8_t *data, size_t size)
{
    uint32_t crc = UINT32_C(0xffffffff);
    size_t i;
    unsigned bit;
    for (i = 0u; i < size; ++i) {
        crc ^= data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0u);
        }
    }
    return crc ^ UINT32_C(0xffffffff);
}

dcml12_model_status dcml12_model_init(dcml12_model *model,
                                      const uint8_t *bytes,
                                      size_t byte_count)
{
    size_t i;
    if (model == NULL || bytes == NULL) {
        return DCML12_MODEL_INVALID_ARGUMENT;
    }
    model->payload = NULL;
    model->payload_size = 0u;
    if (byte_count > DCML12_MODEL_MAX_BYTES) {
        return DCML12_MODEL_BUFFER_TOO_LARGE;
    }
    if (byte_count < DCML12_MODEL_HEADER_BYTES) {
        return DCML12_MODEL_INVALID_FORMAT;
    }
    if (bytes[0] != 'D' || bytes[1] != 'N' || bytes[2] != 'M' || bytes[3] != '1' ||
        read_u16_le(bytes + 4u) != DNM1_VERSION ||
        read_u16_le(bytes + 6u) != DNM1_ARCH_MLP_RELU) {
        return DCML12_MODEL_INVALID_FORMAT;
    }
    if (read_u16_le(bytes + 8u) != DCML12_MODEL_INPUTS ||
        read_u16_le(bytes + 10u) != DCML12_MODEL_HIDDEN ||
        read_u16_le(bytes + 12u) != DCML12_MODEL_ACTIONS ||
        read_u16_le(bytes + 14u) != DNM1_QUANT_FLOAT32) {
        return DCML12_MODEL_INVALID_DIMENSIONS;
    }
    if (read_u32_le(bytes + 16u) != DNM1_PAYLOAD_BYTES ||
        byte_count != DCML12_MODEL_HEADER_BYTES + DNM1_PAYLOAD_BYTES ||
        read_u32_le(bytes + 24u) != 0u || read_u32_le(bytes + 28u) != 0u) {
        return DCML12_MODEL_INVALID_FORMAT;
    }
    if (dnm1_crc32(bytes + DCML12_MODEL_HEADER_BYTES, DNM1_PAYLOAD_BYTES) !=
        read_u32_le(bytes + 20u)) {
        return DCML12_MODEL_INTEGRITY_ERROR;
    }
    for (i = 0u; i < DNM1_PAYLOAD_FLOATS; ++i) {
        if (!isfinite(read_f32_le(bytes + DCML12_MODEL_HEADER_BYTES + i * 4u))) {
            return DCML12_MODEL_NONFINITE_VALUE;
        }
    }
    model->payload = bytes + DCML12_MODEL_HEADER_BYTES;
    model->payload_size = DNM1_PAYLOAD_BYTES;
    return DCML12_MODEL_OK;
}

dcml12_model_status dcml12_model_predict(const dcml12_model *model,
                                         const float input[DCML12_MODEL_INPUTS],
                                         uint32_t *action,
                                         float logits_out[DCML12_MODEL_ACTIONS])
{
    float hidden[DCML12_MODEL_HIDDEN];
    float logits[DCML12_MODEL_ACTIONS];
    const uint8_t *payload;
    const size_t w1_offset = 0u;
    const size_t b1_offset = DCML12_MODEL_INPUTS * DCML12_MODEL_HIDDEN * 4u;
    const size_t wa_offset = b1_offset + DCML12_MODEL_HIDDEN * 4u;
    const size_t ba_offset = wa_offset + DCML12_MODEL_HIDDEN * DCML12_MODEL_ACTIONS * 4u;
    uint32_t i, j, k, best;
    if (model == NULL || input == NULL || action == NULL ||
        model->payload == NULL || model->payload_size != DNM1_PAYLOAD_BYTES) {
        return DCML12_MODEL_INVALID_ARGUMENT;
    }
    for (i = 0u; i < DCML12_MODEL_INPUTS; ++i) {
        if (!isfinite(input[i])) {
            return DCML12_MODEL_NONFINITE_VALUE;
        }
    }
    payload = model->payload;
    for (j = 0u; j < DCML12_MODEL_HIDDEN; ++j) {
        float sum = read_f32_le(payload + b1_offset + (size_t)j * 4u);
        for (i = 0u; i < DCML12_MODEL_INPUTS; ++i) {
            size_t index = (size_t)i * DCML12_MODEL_HIDDEN + j;
            sum += input[i] * read_f32_le(payload + w1_offset + index * 4u);
        }
        hidden[j] = sum > 0.0f ? sum : 0.0f;
    }
    for (k = 0u; k < DCML12_MODEL_ACTIONS; ++k) {
        float sum = read_f32_le(payload + ba_offset + (size_t)k * 4u);
        for (j = 0u; j < DCML12_MODEL_HIDDEN; ++j) {
            size_t index = (size_t)j * DCML12_MODEL_ACTIONS + k;
            sum += hidden[j] * read_f32_le(payload + wa_offset + index * 4u);
        }
        logits[k] = sum;
    }
    best = 0u;
    for (k = 1u; k < DCML12_MODEL_ACTIONS; ++k) {
        if (logits[k] > logits[best]) {
            best = k;
        }
    }
    *action = best;
    if (logits_out != NULL) {
        for (k = 0u; k < DCML12_MODEL_ACTIONS; ++k) {
            logits_out[k] = logits[k];
        }
    }
    return DCML12_MODEL_OK;
}
