#ifndef DCML12_SHA256_H
#define DCML12_SHA256_H
#include <stddef.h>
#include <stdint.h>
void dcml12_sha256(const uint8_t *data, size_t size, uint8_t digest[32]);
void dcml12_sha256_hex(const uint8_t *data, size_t size, char output[65]);
#endif
