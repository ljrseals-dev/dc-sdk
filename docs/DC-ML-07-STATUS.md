# DC-ML-07 implementation status

## Branch and provenance

- Repository: `ljrseals-dev/dc-sdk`.
- Base branch: `feat/dc-ml-05-zero-allocation-workspace` at the verified DC-ML-06 follow-up merge commit `a130cbe7bc6a745b15dcf840565d55e7ca185348`.
- New branch: `feat/dc-ml-07-real-checkpoint-validation`.
- The repository `main` was observed at `7eaac50d1902dca60bb0b62606f8548683deeee0`; it is a divergent line and is not the DC-ML-06 stacked implementation base. No changes were made to `main`.
- No branch was force-pushed or deleted. No merge was performed.

## Implemented in this branch

- The existing converter now reparses each emitted DCM1 artifact after writing it.
- The round-trip verifier checks DCM1 magic/version/header, architecture, dimensions, numerical metadata, tensor count, manifest completeness, UTF-8 tensor names, tensor dtype/shape/byte lengths, alignment, bounded ranges, non-overlap, and payload SHA-256.
- The conversion report now records the config SHA-256, converter version and SHA-256, conversion parameters, and explicit round-trip status.
- Added converter tests for provenance fields and rejection of a payload modified after serialization.
- Fixed the reference workflow path filter so converter changes also trigger CI on pull requests, not only pushes.

## Real checkpoint selection and blockers

Preferred target remains the official `meta-llama/Llama-3.2-1B-Instruct` repository. Its Hugging Face model page identifies it as gated: files can be listed, but model contents require accepted access. No access token or locally supplied checkpoint was available in this run, so no weights were downloaded and no immutable source revision or source-file hashes can honestly be recorded yet.

The publicly visible official repository inventory lists a 2.47 GB `model.safetensors` file and a 9.09 MB `tokenizer.json`. Its visible configuration declares 16 layers, hidden size 2048, vocabulary 128256, 32 query heads, 8 KV heads, intermediate size 8192, head dimension 64, and Llama-3 RoPE scaling. The current DC-ML-06 converter explicitly rejects non-empty `rope_scaling`; therefore the official checkpoint is not yet converter-compatible even if access is granted.

The current converter also caps an individual source file at 2 GiB and defaults to a 512 MiB DCM1 output ceiling. The listed official safetensors file exceeds the source-file cap. The converter expands F16/BF16 weights to FP32 and materializes tied output weights, so its output size is larger still. This must be redesigned and measured before attempting this checkpoint; merely increasing the cap would not make it suitable for Dreamcast RAM.

The existing Dreamcast reference documentation describes 16 MiB main RAM. The 1B-class checkpoint is therefore not a plausible unquantized Dreamcast deployment target. Host-only reference validation and Dreamcast deployment feasibility must remain separate acceptance gates.

## Not implemented / not run

- Real checkpoint download, immutable revision pin, and source hashes: NOT RUN (gated access unavailable).
- Llama-3 RoPE scaling in DCM1/runtime: NOT IMPLEMENTED; current converter rejects it explicitly.
- Concrete Llama tokenizer and tokenizer asset parser: NOT IMPLEMENTED.
- Reference logits/token parity on trained weights: NOT RUN.
- Real DCM1 artifact: NOT CREATED.
- End-to-end real-model inference: NOT RUN.
- Host tests and sanitizers for this branch: NOT VERIFIED; no workflow run IDs were returned for the current head.
- KallistiOS/SH-4 build, emulator, and physical Dreamcast: NOT RUN.
- No real-model benchmark or hardware-performance claim is made.

## Next acceptance gates

1. Obtain authorized access to the exact official checkpoint revision or an owner-supplied local copy, then pin its commit and hash every source file.
2. Extend the model metadata and transformer RoPE implementation for the exact Llama-3 scaling semantics, with independent operator-level parity tests.
3. Implement and test the actual Llama tokenizer format, including its pre-tokenization and special-token behavior, against a trusted reference.
4. Rework large-checkpoint inspection/conversion to avoid unbounded whole-file and whole-model allocations; verify DCM1 round-trip without requiring a second multi-gigabyte copy.
5. Run reference logits and greedy-token comparisons on the real checkpoint before claiming compatibility.
6. Measure full-model memory; do not claim Dreamcast feasibility for the 1B model. A smaller supported trained checkpoint or tested quantized execution path is a separate requirement.
