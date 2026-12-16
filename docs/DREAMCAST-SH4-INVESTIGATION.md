# Dreamcast SH-4 inference investigation — DC-ML-05

## Evidence inspected

1. The upstream `gameblabla/llama2c_Dreamcast` README describes a KallistiOS port of llama2.c using TinyStories, including a 262K-parameter model. It states the console has 16 MB of memory, reports use of FMAC/FSSRA and other SH-4-specific optimizations, and describes their benefit qualitatively as small but noticeable. It also reports a large throughput difference between its 262K and 15M parameter variants. Source: https://github.com/gameblabla/llama2c_Dreamcast
2. The `Kochise/dreamcast-docs` repository contains SH-4 CPU documentation and related manuals under `CPU/DOCS/SH4/`, including SH-4 technical reference material and application notes. Repository: https://github.com/Kochise/dreamcast-docs
3. The current DC-ML runtime uses portable C++17 FP32 operations. No SH-4 assembly or KallistiOS allocator-specific code is part of this change.

## Engineering conclusions

- Treat 16 MB as a whole-console constraint, not as memory available to the model. Video/audio buffers, KOS, executable/static data, stack, loader, heap fragmentation and application state compete for it.
- Do not infer DC-ML performance from the upstream TinyStories project. Its architecture, weights, implementation and test setup differ.
- Do not enable FMAC/FSSRA or change floating-point accumulation order without target measurements and numerical parity tests.
- Keep the portable C++17 implementation as the reference backend.
- KV storage remains per-layer, token-major contiguous arrays; each layer appends K and V at the current context position. The layout avoids per-token cache allocation and compaction, but its SH-4 cache behavior is not yet measured.

## Required target experiment

Record KallistiOS revision, SH-4 compiler/binutils versions, optimization flags, linker map, ELF section sizes, static RAM, model bytes, KV bytes, workspace bytes, heap high-water mark, stack high-water mark and KOS/application reserve. Benchmark model loading, prefill, token forward, generation, cache reset and individual kernels. Record clock/timer method, warmup count, repetitions, median and spread. Compare output tensors/logits against the portable implementation.

## Status

- KallistiOS build: NOT RUN.
- SH-4 assembly inspection: NOT RUN.
- Linker map/static RAM analysis: NOT RUN.
- Emulator: NOT RUN.
- Physical Dreamcast: NOT RUN.
- SH-4 benchmark: NOT RUN.
