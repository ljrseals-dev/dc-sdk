# DC-ML-05 implementation status

## Provenance

- DC-ML-04 PR #13 head: `3236d680003863bfcde307387b5e40899e1bea53`.
- PR #13 was already closed and merged into its stacked base branch when DC-ML-05 reconnaissance ran. It was not merged or rewritten by this work.
- Feature branch: `feat/dc-ml-05-zero-allocation-workspace`.
- Initial implementation commits: `b99af1654d1fac29f42fbd3a7d3111f229046e51`, `1a2a9a1693f445223ec32746f8acfc79d228e473`, `53644767d9bf66f61309f835de84cc19b4edcf79`, `db7adb5083aaa43f66bccf755a236d12798118c9`.
- Draft PR #14; no merge or main-branch changes.

## Workspace implementation

The workspace now owns a per-session KV cache, hidden-state buffers, normalized activations, Q/K/V, attention scores/output, projection buffers, SwiGLU gate/up/hidden buffers, down-projection scratch and logits. KV cache storage is one contiguous allocation per layer, split into token-major K and V regions. These vectors are sized during workspace initialization. `TransformerModel::forward_into` writes into the provided scratch and logits buffers; `InferenceWorkspace::forward_token` exposes the reusable path. The original allocating `forward` reference implementation remains independent and is used for numerical parity tests.

Generation reserves its returned token vector before entering the generation loop. Application sampling and token-stream callbacks are outside the allocation guarantee; `GenerationOptions::token_callback` exposes generated tokens without coupling the runtime to Aetherion. The allocation test instruments global C++ allocation operators and measures repeated steady-state `forward_token` calls after warmup. Per-layer KV data is now one contiguous allocation with token-major K and V regions, reducing initialization allocations while preserving the append-only cache layout. It does not claim that all setup, result reservation, callbacks, model loading, or application code is allocation-free.

## Cache and numerical behavior

The existing per-layer, token-major key/value arrays are retained. Writes append at the current position and no cache compaction/copy is performed. The same projection order, double-precision accumulation in linear/attention dot products, RMSNorm, RoPE, softmax, GQA grouping, SwiGLU and residual ordering are retained. Prefill remains sequential and continues to be compared with ordered single-token reference execution.

## Memory accounting

Workspace allocated bytes include actual cache, scratch and logits capacities. Active bytes include the live KV prefix, scratch capacity and logits storage; peak bytes track the maximum observed active count. The estimator uses checked add/multiply operations and separately reports weights, KV cache, activation/scratch/logits, workspace, tokenizer, caller-supplied runtime-overhead estimate and required/total bytes. Required bytes include the supplied runtime-overhead estimate. The workspace reports allocated, active, peak and available bytes. It does not include KOS, executable/static data, stack, allocator metadata/fragmentation, video/audio or unrelated application allocations.

## Model evidence categories

- Synthetic test model: small deterministic zero-weight fixture used by host tests/benchmark.
- Converted trained checkpoint: NOT RUN / NOT PROVIDED.
- Host-tested model: synthetic fixture only; CI evidence is tied to the exact tested commit.
- Emulator-tested model: NOT RUN.
- Physical Dreamcast-tested model: NOT RUN.

No claim is made that an unmodified Llama 3.2 1B checkpoint fits or runs on Dreamcast.

## Benchmarks

Run `make -C tests/ml benchmark` with the same compiler and flags to print model configuration, compiler, backend, model setup time, workspace initialization, sequential prompt prefill, repeated token forward timing, KV reset timing, generation timing and workspace memory. Latest host run 49736245761 reported: synthetic setup 0.081377 ms; workspace init 0.101661 ms; 8-token prefill 0.197306 ms; 128 token forwards 4.94787 ms (0.0386553 ms/token, 25,869.7 tokens/s); 1,000 cache resets 0.007314 ms; 64-token generation 2.26562 ms; workspace allocated 331,648 bytes, active 49,408 bytes, peak 85,888 bytes. These are one-run GitHub-host measurements on a synthetic zero-weight 5-layer model, not model-quality results or Dreamcast performance. The benchmark uses a synthetic zero-weight model. Checkpoint loading is explicitly NOT RUN because no serialized trained checkpoint is included. Host numbers are not SH-4 measurements.

## SH-4 investigation

The upstream `gameblabla/llama2c_Dreamcast` README documents a KallistiOS llama2.c port using a 262K-parameter TinyStories model, notes 16 MB of Dreamcast memory, and reports use of SH-4 FMAC/FSSRA with only modest qualitative benefit. It contrasts the 262K model with a 15M-parameter TinyStories variant, demonstrating that model size materially affects throughput. These are upstream observations, not DC-ML benchmarks.

The SH-4 backend remains unoptimized. The next evidence gates are: identify the exact SH-4 compiler/toolchain and flags; compile with KallistiOS; retain linker map and section sizes; inspect generated SH-4 assembly for candidate kernels; benchmark portable and candidate kernels on the target; compare outputs against portable C++17. FSSRA/FMAC use, alignment, cache effects, and KOS allocation behavior are NOT independently measured here. KallistiOS build, linker map, emulator and physical hardware tests are NOT RUN.

## CI evidence

- DC-ML-04 base host run: 49733124113 — SUCCESS.
- DC-ML-04 base ASan/UBSan run: 49733124123 — SUCCESS.
- DC-ML-05 host reference run 49736245761 — SUCCESS on commit `bd2b8193a2afd1c038a7b4b51bfe2f131c1ffb73`; strict C++17 build, all five test binaries and benchmark target completed.
- DC-ML-05 ASan/UBSan run 49736245646 — pending at this documentation update; previous run 49735804564 passed on code commit `1734c12adf1f4511bd569bbcb7ef15e56cbe5e22`.
- Local build: NOT RUN.
- KallistiOS/SH-4, emulator, physical hardware: NOT RUN.
