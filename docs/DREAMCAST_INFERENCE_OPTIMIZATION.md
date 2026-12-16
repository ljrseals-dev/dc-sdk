# Dreamcast inference optimization boundary

The inspected `gameblabla/llama2c_Dreamcast` README describes a
KallistiOS-based llama2.c port using TinyStories models, including a 262K
parameter configuration. It reports 16 MB of console memory and states that
the 15M-parameter TinyStories variant is dramatically slower than the 262K
variant. It also identifies SH-4 FMAC/FSSRA use and describes the measured
benefit qualitatively as small but noticeable.

These are upstream project observations, not measurements of DC-ML. The
reference is model-specific and uses its own `model.bin` / `tok.bin` files;
DC-ML does not copy that checkpoint format or claim compatibility.

## Current engineering decisions

- Keep portable C++17 operators as the numerical reference.
- Keep SH-4 code behind a future backend interface; no SH-4 assembly has been
  added in this milestone.
- Keep model files external to the executable and impose a caller-side
  maximum file size before reading into memory.
- Treat the Dreamcast memory budget as a hard system constraint: account for
  model weights, KV cache, activations/workspace, stack, heap fragmentation,
  video/audio/system allocations, and loader overhead.
- Start hardware experiments with an independently trained tiny decoder and
  a short context. The existing five-layer synthetic test configuration is
  not a trained or proven Dreamcast-compatible checkpoint.

## DC-ML-05 workspace and host benchmark status

DC-ML-05 now uses one contiguous KV allocation per layer, with append-only token-major K and V regions, and preallocates transformer scratch during workspace initialization. The host benchmark is a synthetic zero-weight model only; its measurements do not predict SH-4 throughput. The host CI benchmark is not a Dreamcast hardware benchmark.

## Measurement gates before optimization

1. Establish a KallistiOS/SH-4 toolchain build and record compiler version,
   flags, linker map, ELF size, and static RAM sections.
2. Measure cold model load, peak heap, model bytes, KV-cache bytes, and
   workspace high-water mark on the target.
3. Benchmark matrix-vector, RMSNorm, RoPE, softmax, SwiGLU, and attention
   independently on SH-4 with fixed inputs and correctness comparisons.
4. Only then consider FMAC/FSSRA, alignment, cache blocking, or hand-written
   assembly. Each optimized kernel must pass numerical parity tests against
   the portable reference.

Host timing is not evidence of SH-4 performance. KOS build, emulator,
Dreamcast hardware, and SH-4 benchmarks remain NOT RUN for DC-ML-03.
