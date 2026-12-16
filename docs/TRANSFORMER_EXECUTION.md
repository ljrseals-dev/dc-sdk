# DC-ML executable transformer milestone

## Scope

This milestone adds a portable C++17, single-token-at-a-time decoder-only
transformer runner. It executes the five-or-more-layer architecture configured
by `ModelConfig` and keeps a persistent per-layer key/value cache between
calls to `TransformerModel::forward`.

## Execution path

1. Read the selected token embedding.
2. For every decoder block, apply pre-attention RMSNorm.
3. Project Q/K/V, apply RoPE, append K/V to the layer cache, and run causal
   grouped-query attention over the cached prefix.
4. Apply the attention output projection and residual connection.
5. Apply feed-forward RMSNorm, gate/up projections, SwiGLU, down projection,
   and the second residual connection.
6. Apply final RMSNorm and vocabulary projection to produce logits.
7. Select the next token with deterministic greedy selection, or pass logits
   to an application-provided sampler.

## Weight contract

The caller supplies FP32 weights in row-major output-by-input projection
layout. Embeddings are token-major. All tensors are size-checked and checked
for finite values at model construction. The DCM1 container parser and a strict FP32 Llama-name adapter are separate from execution. The adapter rejects missing/unexpected tensors, shape and dtype mismatches, and untied embedding/output weights. It has only synthetic reduced-checkpoint coverage; real Llama 3.2 compatibility is not claimed. Tokenizer implementation and network downloading remain outside the inference core.

## Cache contract

A cache is created from the model configuration, retains one key and value
buffer per transformer layer, and advances only after a successful forward
pass. The caller must feed one token per call in sequence. Call `reset()`
before starting a new sequence. Context overflow and vocabulary violations
are rejected.

## Workspace and memory API

`InferenceWorkspace` reports allocated, active, peak and available bytes. `estimate_memory` separately reports model weights, KV cache, activation/scratch/logits, workspace, tokenizer bytes, caller-supplied runtime-overhead estimate and required/total bytes using checked arithmetic. These are capacity estimates and do not include KOS, executable/static data, stack, allocator metadata/fragmentation, video/audio or unrelated application allocations.

## Current limits

- Decoder-only FP32 with RMSNorm, RoPE, SwiGLU and GQA.
- Prompt prefill uses ordered workspace-aware `forward_into` calls; its logits are tested against the independent allocating `forward` reference path.
- Incremental generation uses greedy decoding by default, with an application-provided sampler callback, EOS termination and context-window limits.
- `InferenceWorkspace` owns KV cache, hidden activations, normalization scratch, Q/K/V, attention scores/output, projections, SwiGLU buffers and logits. `forward_into` and `InferenceWorkspace::forward_token` reuse these buffers without heap allocations after initialization. The allocation-count test covers steady-state token execution; application sampler/token-stream callbacks and pre-loop generation-result reservation are outside that guarantee. `GenerationOptions::token_callback` provides an optional token-stream hook without coupling the core to Aetherion.
- The allocating `forward` reference path remains independent so workspace prefill can be compared numerically against the original allocation-based execution semantics.
- Per-layer KV storage is one contiguous allocation split into token-major K and V regions; reset rewinds the logical length without reallocating or clearing unused cache contents.
- No tokenizer implementation, quantized execution, SH-4 assembly backend, KallistiOS integration, or physical-console acceptance.
- The portable implementation prioritizes clear reference semantics over
  Dreamcast performance. Large Llama 3.2 1B checkpoints are not expected to fit
  the Dreamcast memory budget unchanged; a separately trained/converted small
  checkpoint and memory-aware loader are required.
