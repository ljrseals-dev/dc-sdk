# DC-ML-09 quantization design and implementation boundary

## Compatibility rule

DC-ML-09 does not redefine DCM1 v1. The existing FP32 artifact remains readable by the existing loader. Quantized weights require a separately versioned artifact identifier/version and an explicit quantization metadata section. A loader must dispatch by version and reject unknown versions; it must never reinterpret an FP32 tensor as quantized based only on a model configuration field.

## Proposed quantized tensor metadata

Each tensor record carries: canonical tensor name, rank, dimensions, storage dtype, quantization kind, group size, scale dtype, scale count, zero-point dtype/count, data offset, data length, alignment, and checksum coverage. All integers are little-endian. Tensor payloads are aligned to 16 bytes in the proposed container. Offsets and lengths are validated using checked addition before any read. Tensor ranges must be disjoint and must lie entirely inside the declared payload region.

The container header must include architecture metadata, tokenizer digest, source checkpoint digest, converter identity/version, quantization configuration digest, manifest digest, and a digest covering the complete tensor payload. SHA-256 provides integrity detection, not publisher authenticity. Authenticity requires a separately trusted signature mechanism.

## INT8 kernel now present

`include/dc/ml/quantized.hpp` and `src/ml/quantized.cpp` provide a portable C++17 grouped signed-INT8 matrix-vector primitive. Activations are signed INT8 with a positive scalar scale. Weight scales and optional asymmetric zero points are per output-row/per input-column group. Accumulation uses int64 with a preflight worst-case bound; dequantization is group-wise into FP32 output. The primitive allocates no memory.

This is an isolated operator boundary. It is not yet wired into `TransformerModel`, model artifact loading, embedding lookup, attention, SwiGLU, or the language-model head. It is not evidence of SH-4 speedup.

## Quantization semantics

For row r and group g, the kernel computes:

`sum_i ((q_weight[r,i] - zero[r,g]) * q_input[i]) * input_scale * weight_scale[r,g]`

Symmetric quantization uses zero point zero. Asymmetric quantization requires an explicit signed INT8 zero point for every row/group. Scales must be finite and strictly positive. The final group may be shorter than the declared group size.

## Current limits

- FP16 storage/conversion: not implemented.
- INT4 packing/unpacking: not implemented.
- Streaming checkpoint converter: not implemented.
- Quantized artifact parser/writer: not implemented.
- Quantized KV cache: not implemented.
- SH-4 optimized kernel: not implemented.
- End-to-end quantized transformer: not implemented.
- Numeric parity thresholds: must be established from measured reference comparisons, not assumed.

## Tests

`tests/ml/test_quantized.cpp` covers symmetric and asymmetric grouped arithmetic, partial final groups, dimension mismatch, invalid scale, and missing asymmetric zero-point metadata. It must be added to the ML test Makefile and executed on host and under sanitizers before its result can be marked verified.
