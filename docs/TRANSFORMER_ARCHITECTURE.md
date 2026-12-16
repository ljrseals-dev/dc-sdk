# DC-ML transformer architecture (initial foundation)

DC-ML is a native C++17 inference foundation for the Dreamcast SDK. The portable
reference operators are intentionally separate from any SH-4 assembly backend.
The application-facing configuration does not expose Llama-specific class names.

## Initial executable capability declaration

| Family | Registry entry | Operational |
|---|---|---:|
| Decoder-only transformer | Yes | Reference operators only; full model runner pending |
| Encoder-only | Yes | No |
| Encoder-decoder | Yes | No |
| Mixture of Experts | Yes | No |
| Hybrid transformer/state-space | Yes | No |

Unsupported families are explicitly reported as unavailable.

## Reference configuration

The default engineering configuration is five layers, hidden size 64, vocabulary
512, context 128, eight query heads, four KV heads, head dimension 8, and
feed-forward size 128. It uses GQA, RMSNorm, RoPE, and SwiGLU. This is a
synthetic architecture configuration, not a trained checkpoint.

## Reuse and provenance

The Llama 3.2 architecture reference supplies the decoder-only architectural
semantics: pre-norm residual blocks, RMSNorm, RoPE, GQA, and gated SiLU/SwiGLU
feed-forward projections. Its Python/PyTorch implementation is a host-side
reference, not a Dreamcast runtime dependency. Its MIT license and notices must
be retained when copying source.

The Dreamcast llama2.c port demonstrates KallistiOS-oriented C inference,
bounded-memory checkpoint handling, and optional SH-4 math/memory kernels.
Its current model path is llama2.c-specific and is not itself a model-agnostic
loader. Its MIT license and notices must be retained for any reused source.

No third-party implementation source has been copied into this initial
foundation. No model weights are included.

## Current limitations

The initial commit provides checked configuration/tensor primitives, portable
matmul, RMSNorm, softmax, RoPE, SwiGLU and a causal GQA attention primitive.
A complete block/model runner, KV-cache owner, DCM1 container, converter,
quantized kernels, KOS application adapter, and SH-4 backend remain future work.
