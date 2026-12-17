#include "dc/ml/logic_dcm1.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define HEADER_SIZE 32u
#define GATE_SIZE 13u
#define MAX_BLOB (HEADER_SIZE + GATE_SIZE + 32u * 4u)

static void put16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}
static void put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static uint32_t crc32(const uint8_t *p, size_t n) {
    uint32_t c = UINT32_C(0xffffffff);
    size_t i; unsigned bit;
    for (i = 0; i < n; ++i) {
        c ^= p[i];
        for (bit = 0; bit < 8; ++bit)
            c = (c >> 1) ^ ((c & 1u) ? UINT32_C(0xedb88320) : 0u);
    }
    return c ^ UINT32_C(0xffffffff);
}
static void seal(uint8_t *blob, size_t payload_size) {
    put32(blob + 20, (uint32_t)payload_size);
    put32(blob + 24, crc32(blob + HEADER_SIZE, payload_size));
}
static size_t make_blob(uint8_t *blob, uint32_t gates, uint32_t outputs) {
    size_t payload = (size_t)gates * GATE_SIZE + (size_t)outputs * 4u;
    size_t off = HEADER_SIZE, i;
    memset(blob, 0, HEADER_SIZE + payload);
    memcpy(blob, "DCM1", 4);
    put16(blob + 4, 1u); put16(blob + 6, 1u);
    put32(blob + 8, 3u); put32(blob + 12, gates); put32(blob + 16, outputs);
    for (i = 0; i < gates; ++i, off += GATE_SIZE) {
        blob[off] = 0x88u;
        put32(blob + off + 1u, 0u);
        put32(blob + off + 5u, 1u);
        put32(blob + off + 9u, 2u);
    }
    for (i = 0; i < outputs; ++i, off += 4u)
        put32(blob + off, 3u);
    seal(blob, payload);
    return HEADER_SIZE + payload;
}
static dc_logic_status read_blob(const uint8_t *blob, size_t bytes,
                                 dc_logic_gate *gates, size_t gate_capacity,
                                 uint32_t *outputs, size_t output_capacity,
                                 dc_logic_model *model) {
    return dc_logic_dcm1_read(blob, bytes, gates, gate_capacity,
                              outputs, output_capacity, model);
}

int main(void) {
    uint8_t blob[MAX_BLOB], mutated[MAX_BLOB];
    dc_logic_gate gates[2];
    uint32_t outputs[32];
    uint8_t input[3] = {1u, 1u, 0u}, result[32], workspace[2];
    dc_logic_model model;
    size_t bytes;

    bytes = make_blob(blob, 1u, 1u);
    assert(read_blob(blob, HEADER_SIZE - 1u, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);

    memcpy(mutated, blob, bytes); put16(mutated + 4, 2u);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);
    memcpy(mutated, blob, bytes); put16(mutated + 6, 2u);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);
    memcpy(mutated, blob, bytes); put32(mutated + 28, 1u);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);
    memcpy(mutated, blob, bytes); mutated[24] ^= 1u;
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);

    memcpy(mutated, blob, bytes); put32(mutated + 20, 0xfffffff0u);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);
    memcpy(mutated, blob, bytes); put32(mutated + 12, UINT32_MAX);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);
    assert(read_blob(blob, bytes, gates, 0u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_ARGUMENT);

    /* A gate may reference only primary inputs or earlier gates. */
    memcpy(mutated, blob, bytes); put32(mutated + HEADER_SIZE + 1u, 3u);
    seal(mutated, bytes - HEADER_SIZE);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_TOPOLOGY);

    /* Gate zero pointing at gate one is a forward reference (cycle candidate). */
    bytes = make_blob(blob, 2u, 1u);
    memcpy(mutated, blob, bytes); put32(mutated + HEADER_SIZE + 1u, 4u);
    seal(mutated, bytes - HEADER_SIZE);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_TOPOLOGY);

    bytes = make_blob(blob, 1u, 1u);
    memcpy(mutated, blob, bytes); put32(mutated + HEADER_SIZE + GATE_SIZE, 4u);
    seal(mutated, bytes - HEADER_SIZE);
    assert(read_blob(mutated, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_INVALID_TOPOLOGY);

    /* Maximum legal output dimension is accepted and all references are checked. */
    bytes = make_blob(blob, 1u, 32u);
    assert(read_blob(blob, bytes, gates, 2u, outputs, 32u,
                     &model) == DC_LOGIC_OK);
    assert(model.input_count == 3u && model.gate_count == 1u &&
           model.output_count == 32u);
    assert(dc_logic_model_eval(&model, input, 3u, result, 32u,
                               workspace, 0u) == DC_LOGIC_WORKSPACE_TOO_SMALL);
    assert(dc_logic_model_eval(&model, input, 3u, result, 32u,
                               workspace, sizeof(workspace)) == DC_LOGIC_OK);
    assert(result[0] == 1u);

    /* Exercise the checked-in Dreamcast artifact through the same C11 reader. */
    {
        FILE *sample = fopen("../../examples/dreamcast/logic-demo/model/demo.dcm1", "rb");
        uint8_t sample_bytes[128], sample_input[3], sample_result[2], sample_workspace[2];
        dc_logic_gate sample_gates[2];
        uint32_t sample_outputs[2];
        dc_logic_model sample_model;
        size_t sample_size, i;
        unsigned x, y, z;
        assert(sample != NULL);
        sample_size = fread(sample_bytes, 1u, sizeof(sample_bytes), sample);
        assert(!ferror(sample));
        assert(fclose(sample) == 0);
        assert(sample_size == 66u);
        assert(read_blob(sample_bytes, sample_size, sample_gates, 2u,
                         sample_outputs, 2u, &sample_model) == DC_LOGIC_OK);
        assert(sample_model.input_count == 3u && sample_model.gate_count == 2u &&
               sample_model.output_count == 2u);
        for (i = 0u; i < 8u; ++i) {
            x = (unsigned)(i & 1u);
            y = (unsigned)((i >> 1u) & 1u);
            z = (unsigned)((i >> 2u) & 1u);
            sample_input[0] = (uint8_t)x;
            sample_input[1] = (uint8_t)y;
            sample_input[2] = (uint8_t)z;
            assert(dc_logic_model_eval(&sample_model, sample_input, 3u,
                                       sample_result, 2u, sample_workspace,
                                       sizeof(sample_workspace)) == DC_LOGIC_OK);
            assert(sample_result[0] == (uint8_t)(x & y));
            assert(sample_result[1] == (uint8_t)((x & y) ^ z));
        }
    }

    puts("DC-ML DCM1 tests passed (truncation; header; CRC; sizes; topology; outputs; workspace; bounds)");
    return 0;
}
