# DC-ML-09 implementation status

## Provenance

- Repository: `ljrseals-dev/dc-sdk`.
- Base: `main` at `e9bb770d1597b7e5276272e01354a36d7b60066c`.
- Follow-up branch: `feat/dc-ml-09-int4-fp16-memory-primitives`.
- Follow-up PR: #19, draft, open, not merged.
- Main remains untouched by this follow-up. No force-push, history rewrite, branch deletion, or merge.

## Implemented on this branch

- Grouped signed INT8 matrix-vector primitive with symmetric/asymmetric grouped weight scales.
- Signed two's-complement INT4 low-nibble-first pack/unpack and allocation-free grouped INT4 matrix-vector execution.
- IEEE-754 binary32/binary16 conversion with ties-to-even rounding and subnormal, signed-zero, infinity, and NaN handling.
- Selectable FP32/FP16 KV cache storage integrated into transformer forward execution. FP16 mode stores key/value cache entries as binary16 and converts them to FP32 for attention accumulation; FP32 remains the default.
- Checked decoder memory estimate for FP32/FP16/INT8/INT4 weight payloads, grouped scales, FP32/FP16 KV cache, and scratch allowance.
- Tests added for INT4 range/round-trip/matvec, FP16 conversion edge cases, memory sizing, and FP16 KV cache forward path.
- Makefile links the FP16 conversion implementation into model tests.

## Compatibility and limitations

- Existing FP32 transformer weights and default FP32 KV behavior are preserved.
- FP16 KV is an actual execution path; FP16 model weights are not.
- The memory estimator is a planning estimate, not an allocator-enforced runtime budget.
- INT8/INT4 kernels are primitives and are not yet connected to transformer tensor storage/projections.
- The quantized DCM1 artifact format and DC-ML-08 converter/tokenizer/checkpoint contract are not present on the inspected main ancestry. No replacement wire format is invented here.

## Validation

- GitHub Actions run `49758811725` compiled the initial test binaries and passed reference/model tests, then failed in the INT4 test because its fixture contained values outside [-8, 7]. The fixture was corrected.
- Run `49759394067` failed at compilation because the FP16 cache accessor declaration contained a literal escaped newline. Corrected in commit `2930cb18aedc2b25e3f414c3f470f4a9873fa20e`.
- Run `49759511811` compiled all four ML test binaries; reference and transformer model tests passed, including FP16-vs-FP32 KV cache execution. The INT4 test then exposed an incorrect expected-value calculation in its fixture. The expected values were corrected to 27.25 and -27.25 in commit `58dcc987a86c5fd93e29caf979454166cad1a025`.
- A fresh workflow run for the corrected INT4 expectation is pending; no full passing result is claimed yet.
- `make -C tests/ml test` was not run locally.
- ASan/UBSan, KallistiOS/SH-4 build, ELF validation, emulator, physical Dreamcast, benchmarks, and numerical parity measurements: `NOT RUN`.

## Remaining DC-ML-09 gates

- Versioned DCM1 quantized parser/writer and backward-compatible dispatch.
- Streaming checkpoint converter, real checkpoint provenance, and concrete tokenizer integration.
- FP16 model-weight storage/execution and INT4 artifact/model loading.
- Integrate quantized weights into embeddings, Q/K/V, attention output, SwiGLU, final norm, and vocabulary projection.
- Quantized KV cache, runtime-enforced memory budget, and sliding-window semantics.
- SH-4-specific tuning, target validation, benchmarks, and end-to-end quantized autoregressive generation.

Status: `PARTIAL`. FP16 KV execution is now integrated, but the complete quantized transformer runtime is not.
