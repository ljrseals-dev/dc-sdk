# DC-ML-04 implementation status

## Base and scope

- Base PR: #12 (`feat/dc-ml-03-checkpoint-runtime`)
- Base SHA: `adb36f7ec8decc9b9aabe949e683da0b5e6881e8`
- Feature branch: `feat/dc-ml-04-checkpoint-prefill-generation`
- Runtime target: portable C++17; SH-4/KallistiOS remains a separate verification gate.

## Implemented in this draft

- Strict FP32 Llama state-dict adapter over the generic DCM1 parser.
- Exact expected tensor-name set, exact dimensions, byte lengths, and FP32-only decode.
- Explicit tied embedding/output equality check; the existing model API stores the output projection separately.
- Synthetic serialized reduced architecture fixture and negative tests for missing, extra, shape, dtype, and untied tensors.
- Sequential prompt prefill through the existing single-token transformer path.
- Incremental generation with greedy default, caller sampler hook, EOS, context bound, and explicit result metadata.
- Workspace owns reusable KV cache and reserved logits storage; cache compatibility checks all model configuration fields.
- Checked FP32 memory estimator with tokenizer byte input and a portable backend capability boundary.

## Deliberate limitations

- The synthetic checkpoint is a reduced test architecture, not trained model weights.
- No real Llama 3.2 checkpoint has been converted or loaded; compatibility is not claimed.
- The model's current `forward` implementation still creates intermediate `std::vector` temporaries per token. The workspace reuses KV storage and logits capacity, but does not yet own every attention/FFN scratch allocation. Full no-per-token-allocation workspace acceptance remains open.
- Memory activation figures are analytical estimates, not measured peak heap usage. The runtime total excludes stack, allocator overhead/fragmentation, executable/static data, KallistiOS, video/audio and other system allocations.
- Sampling is an application-provided callback; no stochastic sampler is supplied. Greedy remains deterministic reference behavior.
- SH-4/KallistiOS build, linker map, emulator, physical Dreamcast, and hardware benchmarks are NOT RUN unless a corresponding CI/hardware record is attached.

## Verification policy

Only GitHub Actions results attached to the draft PR count as CI evidence. Host CI does not substitute for Dreamcast measurements. This branch must remain separate and unmerged pending review.
