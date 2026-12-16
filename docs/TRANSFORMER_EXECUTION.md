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

## Current limits

- Decoder-only FP32 with RMSNorm, RoPE, SwiGLU and GQA.
- Prompt prefill is implemented as ordered calls to the reference single-token forward path; its final logits are tested against sequential execution.
- Incremental generation uses greedy decoding by default, with an application-provided sampler callback, EOS termination and context-window limits.
- The workspace owns reusable KV cache and reserved logits capacity. The current model forward path still allocates per-layer activation/attention/FFN temporaries per token; full scratch-buffer reuse remains incomplete.
- No tokenizer implementation, quantized execution, SH-4 assembly backend, KallistiOS integration, or physical-console acceptance.
- The portable implementation prioritizes clear reference semantics over
  Dreamcast performance. Large Llama 3.2 1B checkpoints are not expected to fit
  the Dreamcast memory budget unchanged; a separately trained/converted small
  checkpoint and memory-aware loader are required.
