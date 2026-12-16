# DC-ML-09 implementation status

## Provenance

- Repository: `ljrseals-dev/dc-sdk`.
- Current base: `main` at `e9bb770d1597b7e5276272e01354a36d7b60066c`.
- Prior PR #18 is reported by GitHub as merged at that SHA. Its live state was verified as `closed`, `merged=true`; it is not an open draft.
- Current feature branch: `feat/dc-ml-09-int4-fp16-memory-primitives`, created from the recorded main SHA.
- Main was not directly modified by this follow-up. No force-push, history rewrite, branch deletion, or merge was performed for this follow-up.

## Implemented on this follow-up branch

- Retained the merged grouped INT8 matrix-vector primitive.
- Added signed two's-complement INT4 low-nibble-first packing and unpacking.
- Added odd-count padding semantics: unused high nibble in the final byte is zero.
- Added allocation-free grouped INT4 matrix-vector execution with per-row/per-group scales.
- Added IEEE-754 binary32/binary16 conversion with round-to-nearest, ties-to-even, including subnormal, infinity, NaN, and signed-zero handling.
- Expanded `tests/ml/test_quantized.cpp` with INT4 packing, INT4 matrix-vector, and FP16 edge-case coverage.
- Updated quantization documentation to distinguish implemented primitives from runtime/artifact integration.

## DC-ML-08 reconciliation

The branch `feat/dc-ml-08-streaming-real-checkpoint` currently resolves to the same base SHA recorded above. The branch inspection did not reveal a separate DC-ML-08 implementation. Main's model remains FP32-only, and no DCM1 converter/parser or concrete tokenizer contract was found in the current main tree. Therefore those integration prerequisites remain `NOT VERIFIED / NOT PRESENT ON MAIN`; this branch does not invent replacement formats or APIs.

## Validation

- GitHub source and branch metadata inspection: completed.
- `make -C tests/ml test`: `NOT RUN`.
- ASan/UBSan: `NOT RUN`.
- CI: pending pull request checks; no run IDs are claimed here.
- KallistiOS/SH-4 compile, ELF validation, emulator, and physical Dreamcast: `NOT RUN`.
- Benchmarks and FP32 parity: `NOT RUN`.

## Remaining DC-ML-09 gates

- Versioned quantized artifact format and DCM1 compatibility tests.
- Streaming checkpoint converter and real checkpoint provenance.
- FP16/INT4 artifact storage/loading.
- Quantized weights integrated into embeddings, Q/K/V, attention output, SwiGLU, final norm, and vocabulary projection.
- Quantized KV cache, memory budget enforcement, and sliding-window behavior.
- SH-4 optimization and end-to-end quantized generation.

Status: `PARTIAL`. The new INT4 and FP16 primitives extend the implementation foundation; they do not make the Dreamcast transformer quantized or deployment-ready.
