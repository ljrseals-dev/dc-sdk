# DC-ML-09 quantized inference primitives

## Compatibility boundary

The existing FP32 transformer and DCM1 behavior remain unchanged. These primitives do not define a DCM1 binary format and do not claim that the model loader can consume quantized artifacts. A future artifact revision must be versioned independently, preserve DCM1 v1 byte-for-byte, and carry explicit tensor dtype, dimensions, quantization metadata, offsets, lengths, checksums, and provenance.

## Implemented kernels and conversions

### Grouped INT8 matrix-vector

`int8_matvec` computes signed INT8 matrix-vector products with per-output-row/per-input-group FP32 scales. It supports symmetric and asymmetric signed zero points, uses int64 accumulation with a worst-case preflight bound, validates dimensions and scale metadata, and allocates no memory.

### Packed INT4 matrix-vector

`pack_int4` and `unpack_int4` use signed two's-complement nibbles in the range [-8, 7]. The first element occupies the low nibble. For odd element counts, the unused high nibble is written as zero. The packer validates every input value before modifying the destination.

`int4_matvec` executes a row-major packed INT4 matrix-vector product with symmetric per-row/per-input-group FP32 scales. It validates shape multiplication, packed byte capacity, scale count, and finite positive scales. It performs no dynamic allocation. This is a primitive, not an integrated transformer weight backend.

### IEEE binary16 conversion

`float_to_fp16` and `fp16_to_float` convert IEEE-754 binary32 and binary16 bit patterns without relying on target-native half types. Encoding uses round-to-nearest, ties-to-even; signed zero, subnormals, infinities, and NaNs are handled. This does not yet add FP16 model storage or a FP16 transformer execution path.

### FP16 KV cache execution\n\n`KVCache` now supports selectable FP32 or FP16 storage. FP16 mode stores keys and values as binary16 payloads, converts on write, and converts back to FP32 for attention score/value accumulation. The transformer weight path remains FP32; this change compresses only the persistent KV payload. The default cache remains FP32 for compatibility. Quantized INT8/INT4 KV storage is not implemented.\n\n### Decoder memory planning

`estimate_decoder_memory` uses checked size arithmetic to estimate the existing decoder parameter layout, weight payload bytes for FP32/FP16/INT8/INT4, grouped FP32 quantization-scale metadata for INT8/INT4, FP32/FP16 KV cache storage, and a conservative forward-pass scratch-vector allowance. INT4 payload accounting includes odd-element padding.

This is a planning estimate, not an enforced runtime budget. It excludes container headers, alignment, allocator overhead, tokenizer memory, program code, KallistiOS/system memory, and any target-specific workspace not represented by the current portable forward implementation. KV cache estimates are intentionally limited to FP32/FP16 because quantized KV storage is not implemented.

## Numerical definitions

For INT8, each row/group partial is accumulated as `sum((q_weight - zero_point) * q_input)` and scaled by `input_scale * weight_scale[row, group]`. Symmetric mode uses zero point zero.

For INT4, each row/group partial is `sum(q_int4 * input_float)` and is multiplied by its positive group scale.

## Tests authored

- `tests/ml/test_quantized.cpp`: INT8 arithmetic/rejection cases, INT4 packing and matvec, FP16 normal/subnormal/edge-case conversions.
- `tests/ml/test_memory.cpp`: FP32/FP16/INT8/INT4 payload sizing, scale metadata, KV cache sizing, total accounting, and invalid-option rejection.
- `tests/ml/Makefile`: both test executables are included in `all` and `test`.

The test source is written. It has not been executed in this environment. The repository CI result must be checked before claiming success.

## Explicitly not complete

- DCM1 versioned quantized parser/writer and backward-compatible dispatch.
- Streaming checkpoint/safetensors converter.
- Tokenizer and real checkpoint integration.
- FP16 model storage and FP16 transformer execution.
- INT4 tensor artifact loading and transformer projection integration.
- Quantized KV cache and sliding-window semantics.
- Runtime memory budget enforcement.
- SH-4-specific kernel tuning, benchmarks, emulator and physical hardware tests.
- End-to-end autoregressive generation and FP32 parity acceptance.

No performance, accuracy, target-compatibility, or complete-runtime claims are made by these primitives.
