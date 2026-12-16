# DC-ML-09 implementation status

## Provenance

- Repository: `ljrseals-dev/dc-sdk`.
- Base: `main` at `e9bb770d1597b7e5276272e01354a36d7b60066c`.
- Prior PR #18 is reported by GitHub as merged at that SHA; live PR metadata was checked and showed `closed`, `merged=true`.
- Follow-up branch: `feat/dc-ml-09-int4-fp16-memory-primitives`.
- Follow-up PR: #19, draft, open, not merged.
- Latest recorded branch head before the memory-planning additions: `eadfbb7e447fc85672cf250f826b99480cac7d0f`; the branch has since advanced with memory estimator and documentation commits.
- Main was not directly modified by this follow-up. No force-push, history rewrite, branch deletion, or merge was performed for this follow-up.

## Implemented on this follow-up branch

- Retained the merged grouped INT8 matrix-vector primitive.
- Added signed two's-complement INT4 low-nibble-first packing and unpacking.
- Defined odd-count padding: unused high nibble in the final byte is zero.
- Added allocation-free grouped INT4 matrix-vector execution with per-row/per-group FP32 scales.
- Added IEEE-754 binary32/binary16 conversion with round-to-nearest, ties-to-even, including subnormal, infinity, NaN, and signed-zero handling.
- Added checked decoder memory planning for FP32/FP16/INT8/INT4 weight payloads, quantization scale metadata, FP32/FP16 KV cache storage, and a conservative scratch-vector allowance.
- Expanded `tests/ml/test_quantized.cpp` and added `tests/ml/test_memory.cpp`; both are integrated into `tests/ml/Makefile`.
- Updated quantization documentation to distinguish implemented primitives and planning estimates from artifact/runtime integration.

## DC-ML-08 reconciliation

The branch `feat/dc-ml-08-streaming-real-checkpoint` resolves to the original base SHA `09a45e0ca404f0d4e7cef67156cebe924693f7d8`. The inspected main tree has no separate DC-ML-08 converter/parser or concrete tokenizer contract. Main's transformer remains FP32-only. Therefore those prerequisites remain `NOT VERIFIED / NOT PRESENT ON MAIN`; this branch does not invent replacement formats or APIs.

## Validation

- GitHub source, branch, PR and comparison inspection: completed.
- `make -C tests/ml test`: `NOT RUN` locally.
- PR #19 workflow runs and commit statuses: none visible at the last query; re-check current head.
- ASan/UBSan: `NOT RUN`.
- KallistiOS/SH-4 compile, ELF validation, emulator, and physical Dreamcast: `NOT RUN`.
- Benchmarks and FP32 parity: `NOT RUN`.

## Remaining DC-ML-09 gates

- Versioned quantized artifact format and DCM1 compatibility tests.
- Streaming checkpoint converter and real checkpoint provenance.
- FP16 model storage/execution and INT4 artifact storage/loading.
- Quantized weights integrated into embeddings, Q/K/V, attention output, SwiGLU, final norm, and vocabulary projection.
- Quantized KV cache, runtime-enforced memory budgets, and sliding-window behavior.
- SH-4 optimization and end-to-end quantized generation.

Status: `PARTIAL`. The INT4 and FP16 primitives plus memory estimator extend the implementation foundation; they do not make the Dreamcast transformer quantized or deployment-ready.
