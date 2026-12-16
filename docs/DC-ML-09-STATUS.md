# DC-ML-09 implementation status

## Repository and branch provenance

- Repository: `ljrseals-dev/dc-sdk`.
- Base branch: `main`.
- Base SHA: `09a45e0ca404f0d4e7cef67156cebe924693f7d8`.
- Feature branch: `feat/dc-ml-09-quantized-dreamcast-runtime`.
- Feature branch was created directly from the recorded base SHA.
- Latest comparison: feature branch is 8 commits ahead and 0 behind main (see PR #18 for the current head SHA).
- Pull request: #18, draft, target `main`, intentionally unmerged.
- No changes to `main`, force-pushes, history rewrites, branch deletions, or merges.

## Repository discovery

- Main contains a portable FP32 transformer at `include/dc/ml/model.hpp` and `src/ml/model.cpp`.
- Model weights and KV cache are FP32 vectors. `TransformerModel` currently rejects non-FP32 execution.
- The ML test Makefile builds the existing reference/model tests; DC-ML-09 extends it with a separate quantized primitive test target.
- The requested DC-ML-07 status document and DCM1 format document were not found at the inspected paths on main.
- DC-ML-08 branch `feat/dc-ml-08-streaming-real-checkpoint` exists. Selected model sources still expose FP32 vectors and FP32 KV cache. The expected status and converter paths were not found at the paths queried. Full DC-ML-08 acceptance is therefore `NOT VERIFIED` on this main-based ancestry.
- PR #17 metadata shows its base was `feat/dc-ml-05-zero-allocation-workspace`, not main. Its body records that real trained checkpoint conversion, concrete tokenizer integration, real logits parity, and Dreamcast deployment were not completed.

## Implemented in DC-ML-09

- Added `include/dc/ml/quantized.hpp`: portable C++17 `Int8MatrixView` and `int8_matvec` API.
- Added `src/ml/quantized.cpp`: grouped signed-INT8 matrix-vector kernel with per-output-row/per-group scales, symmetric and asymmetric zero points, int64 accumulation, scale/shape/metadata checks, checked matrix-size multiplication, and no dynamic allocation.
- Added `tests/ml/test_quantized.cpp`: synthetic tests for symmetric/asymmetric arithmetic, partial final groups, dimension mismatch, invalid scale, and missing zero points.
- Updated `tests/ml/Makefile` to build and run `test_quantized`.
- Added `docs/DC-ML-09-QUANTIZATION.md` describing the proposed versioned artifact metadata boundary and current operator semantics.
- Opened draft PR #18 to obtain an integration checkpoint and CI visibility. The PR is not merged.

## Not implemented / blocked

- Quantized DCM1 container parser/writer and backward-compatible version dispatch: `NOT IMPLEMENTED`.
- Streaming safetensors/checkpoint quantizer: `NOT IMPLEMENTED`.
- FP16 conversion/storage: `NOT IMPLEMENTED`.
- INT4 packing/unpacking and execution: `NOT IMPLEMENTED`.
- Quantized model weight storage/loading: `NOT IMPLEMENTED`.
- Integration into embeddings, Q/K/V, attention output, SwiGLU, final norm, and vocabulary projection: `NOT IMPLEMENTED`.
- Quantized KV cache and sliding-window semantics: `NOT IMPLEMENTED`.
- Memory budget calculation/enforcement: `NOT IMPLEMENTED`.
- SH-4-specific implementation and benchmarks: `NOT IMPLEMENTED`.
- End-to-end quantized autoregressive inference: `NOT IMPLEMENTED`.
- FP32 numerical parity and acceptance thresholds: `NOT RUN`.

The standalone INT8 kernel is an implementation foundation only; it is not evidence that the transformer runtime loads or executes quantized models.

## Integration dependency

Do not invent a replacement DCM1 specification, tokenizer contract, or loader API. Reconcile the authoritative DC-ML-08 converter, DCM1 parser/format, tokenizer, and inference-workspace contracts before integrating quantized tensor loading and generation. The existing FP32 model and DCM1 behavior must remain unchanged.

## Validation

- GitHub source inspection and branch comparison: completed.
- Exact host command `make -C tests/ml clean`: `NOT RUN`.
- Exact host command `make -C tests/ml test`: `NOT RUN`.
- ASan/UBSan command: `NOT RUN`.
- CI workflow run IDs: none visible at the time of this update; PR #18 checks must be inspected again.
- KallistiOS build, SH-4 ELF validation, emulator, and physical Dreamcast: `NOT RUN`.
- Benchmarks: `NOT RUN`.
- No numerical accuracy or performance claims are made.

## Current status

`PARTIAL` — a portable grouped INT8 matrix-vector primitive and synthetic test target have been added on a protected feature branch. All artifact, converter, model integration, KV-cache, memory, target, and end-to-end acceptance gates remain open.
