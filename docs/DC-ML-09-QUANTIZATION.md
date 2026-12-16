# DC-ML-09 quantization design and implementation boundary

## Compatibility rule

DC-ML-09 must not redefine DCM1 v1. Existing FP32 artifacts and their loader semantics remain unchanged. Quantized weights require a separately versioned artifact identifier/version and explicit quantization metadata. A loader must dispatch by version and reject unknown versions; it must never reinterpret FP32 tensor bytes as quantized based only on a model configuration field.

## Proposed quantized tensor metadata

Each tensor record carries: canonical tensor name, rank, dimensions, storage dtype, quantization kind, group size, scale dtype, scale count, zero-point dtype/count, data offset, data length, alignment, and checksum coverage. All integer fields are little-endian. Proposed tensor payload alignment is 16 bytes. Offsets and lengths must be validated with checked arithmetic before any read. Tensor ranges must be disjoint and wholly inside the declared payload region.

The container header must include architecture metadata, tokenizer digest, source checkpoint digest, converter identity/version, quantization configuration digest, manifest digest, and a digest covering the complete tensor payload. SHA-256 detects corruption; it does not prove publisher authenticity. Authenticity requires a separately trusted signature mechanism.

This is a proposed schema boundary, not a finalized binary format. Do not write artifacts until the DCM1 v1 parser/writer and DC-ML-08 conversion contracts have been reconciled.

## Implemented portable INT8 primitive

`include/dc/ml/quantized.hpp` and `src/ml/quantized.cpp` provide a portable C++17 grouped signed-INT8 matrix-vector primitive. Activations use signed INT8 with one positive scalar scale. Weight scales and optional asymmetric zero points are per output row and input-column group. Accumulation uses int64 with a preflight worst-case bound. Dequantization occurs group-by-group into FP32 output. The primitive allocates no memory.

This primitive is not yet wired into `TransformerModel`, artifact loading, embeddings, attention projections, SwiGLU, or the language-model head. It does not establish SH-4 speedup.

## Quantization equation

For output row r and group g:

`partial(r,g) = sum_i ((q_weight[r,i] - zero[r,g]) * q_input[i])`

`output[r] = sum_g(partial(r,g) * input_scale * weight_scale[r,g])`

Symmetric quantization uses zero point zero. Asymmetric quantization requires one signed INT8 zero point for every row/group. Scales must be finite and strictly positive. The final group may be shorter than the configured group size.

## Host tests

`tests/ml/test_quantized.cpp` covers symmetric and asymmetric arithmetic, partial final groups, dimension mismatch, invalid scale, and missing asymmetric zero-point metadata. `tests/ml/Makefile` now builds and runs this test as `test_quantized`.

The tests have been authored but have not yet been executed. Exact test output is therefore pending CI or a local supported build.

## Remaining work

- Versioned artifact parser/writer and DCM1 compatibility tests: not implemented.
- Streaming checkpoint quantizer: not implemented.
- FP16 conversion/storage: not implemented.
- INT4 packing/unpacking: not implemented.
- Quantized KV cache: not implemented.
- SH-4 optimized kernel and benchmarks: not implemented.
- End-to-end quantized transformer: not implemented.
- Numerical parity thresholds: establish from measured FP32 comparisons; do not assume tolerances.
