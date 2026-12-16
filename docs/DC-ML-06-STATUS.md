# DC-ML-06 implementation status

## Provenance and Git state

- Repository: `ljrseals-dev/dc-sdk`.
- `main` at final live inspection: `7eaac50d1902dca60bb0b62606f8548683deeee0`. It changed during the session; this implementation did not update or merge `main`.
- PR #13 (DC-ML-04) was closed and merged into its stacked base branch before DC-ML-06 work. Its head remains `3236d680003863bfcde307387b5e40899e1bea53`.
- PR #14 (DC-ML-05) was later observed closed/merged by the repository owner into its stacked base. Its head was `1ea64e3cf63d707578a339e3e22d8510d96d0379`.
- DC-ML-06 branch: `feat/dc-ml-06-real-checkpoint-runtime`.
- DC-ML-06 original base branch: `feat/dc-ml-05-zero-allocation-workspace`, based on exact PR #14 head `1ea64e3cf63d707578a339e3e22d8510d96d0379`.
- PR #15 was created as a draft, then later observed closed/merged by the repository owner into the DC-ML-05 branch at merge commit `5da7db97843563ca743d8d4b32507981aaa0c80d`; this implementation did not invoke a merge.
- DC-ML-06 source branch head: `22c2f9cda76b962835b555e7167704fb21c31704` (includes the test include correction).
- No main update, merge, force-push, branch deletion, or destructive operation was performed.

## Implemented in this branch

- Added explicit validation of declared architecture, normalization, position encoding, activation, and weight precision enum values in `ModelConfig::valid`; retained the five-layer minimum and no artificial upper layer-count limit.
- Added architecture validation tests for five-layer and 32-layer configurations, GQA/MHA, invalid head dimensions, invalid layer count/vocabulary, unsupported activation/architecture, incompatible attention dimensions, and capability discovery.
- Added a host-side safetensors-to-DCM1 converter for the documented tied-weight Llama decoder subset. It reads F32/F16/BF16 tensors without PyTorch or pickle deserialization, supports single-file and indexed-shard safetensors, maps names, validates exact tensor sets/shapes, converts to FP32, verifies tied embeddings, and emits a DCM1 payload SHA-256 plus a provenance/conversion report.
- Added converter input bounds, output-size preflight, duplicate JSON-key rejection, path traversal/symlink checks for shard files, finite-value checks, and output/source collision and overwrite rejection.
- Added offline synthetic converter tests and a CI step to run them.
- Added `AetherionRuntime`, an application-facing facade for verified DCM1 loading, injected tokenizer validation, prefill, bounded greedy token generation, stop/reset, decode, memory reporting, and explicit error codes. The facade is tested with the existing synthetic DCM1 fixture.

## Verification state

- Existing DC-ML-05 host reference CI: run `49736245761` — SUCCESS.
- Existing DC-ML-05 ASan/UBSan CI: run `49736245646` — SUCCESS.
- DC-ML-06 host reference, benchmark, and converter CI: run `49737339549` — SUCCESS on commit `22c2f9cda76b962835b555e7167704fb21c31704`.
- DC-ML-06 ASan/UBSan CI: run `49737339860` — SUCCESS on the same commit.
- An earlier PR run on `f99e146566dbe8bba4b285fd7b17bfc70de2e746` failed because of an extra quote in the new test include; corrected on `22c2f9cda76b962835b555e7167704fb21c31704` and both push workflows passed.
- Local host build and test: NOT RUN.
- Real trained checkpoint conversion/loading: NOT RUN; no trained checkpoint was supplied for this task.
- Real tokenizer implementation and reference-token comparison: NOT IMPLEMENTED / NOT RUN; `ITokenizer` remains application-supplied.
- Full reference logits/output parity against an identified trained checkpoint: NOT RUN.
- KallistiOS/SH-4 build, linker map, emulator, physical Dreamcast, and SH-4 benchmarks: NOT RUN.

## Compatibility and resource boundaries

The converter supports only the declared unquantized Llama safetensors subset: RMSNorm, ordinary RoPE without scaling, SiLU/SwiGLU, no attention/MLP biases, tied embeddings, and FP32/F16/BF16 source tensors converted to FP32. Unsupported model families, tensor variants, dtypes, and metadata are rejected. This is not general GGUF support, not arbitrary PyTorch checkpoint support, and not proof that any particular model repository revision matches the adapter until a real checkpoint is converted and compared.

No quantized execution path is implemented. INT8/INT4/FP16 runtime kernels are not claimed. The portable transformer execution backend remains FP32 RMSNorm/RoPE/SwiGLU decoder-only. The Aetherion facade reports measured workspace bytes separately from estimated model-weight bytes; tokenizer memory remains unknown.

The converter SHA-256 is an integrity check, not a publisher signature. Authenticity still requires a trusted signed distribution manifest. No network fetch or model code execution is performed by the converter or Dreamcast runtime.

## Current correction PR\n\n- The follow-up branch `fix/dc-ml-06-aetherion-test-include` is based on the DC-ML-05 branch after the repository-owner merge of PR #15. It carries the compile correction so the merged DC-ML-06 source tree has the same test include as the passing CI head.\n- The follow-up pull request must remain Draft and unmerged.\n\n## Next acceptance gates

1. Pass DC-ML-06 host, converter, and sanitizer CI on the exact PR head.
2. Convert an identified real supported checkpoint and record its immutable source revision and source hashes.
3. Load that artifact through the C++ adapter and compare logits/generated tokens against the same model and tokenizer in a trusted reference implementation.
4. Integrate and validate a real tokenizer implementation.
5. Measure actual loaded model bytes, tokenizer bytes, runtime reserve, and memory high-water under KallistiOS.
6. Run SH-4 compile, assembly inspection, emulator/console tests, and target benchmarks before making Dreamcast performance claims.

No production-readiness or real-model compatibility claim is made.
