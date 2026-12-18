# DC-ML-12 C11 navigation and parity

## Portable C11 API

Header: `include/dc/ml/dcml12_nav.h`
Implementation: `src/ml/dcml12_nav.c`

The backend:
- Requires caller-owned obstacle storage and performs no heap allocation.
- Supports world widths 4–64, explicit maximum episode steps, a seeded xorshift32 PRNG, and a caller-supplied obstacle threshold.
- Provides initialization, validation, action stepping, batch stepping, reset, and six-value structured observations.
- Uses explicit status codes and validates dimensions, coordinates, buffer capacity, obstacle map, and terminal flags.
- Uses integer reward cents internally: -1 per step, +5 per Manhattan-distance unit of progress, +100 on objective collection, and -10 on timeout.

## DNV1 state serialization

The wire format is little-endian and contains a fixed 64-byte header followed by exactly width*width obstacle bytes. The header contains magic/version, dimensions, seed and PRNG state, obstacle threshold, reset count, positions, steps, terminal flags, payload length, and CRC32.

CRC32 covers header bytes 0–59 and the complete obstacle payload. The CRC field itself is excluded. Deserialization rejects unsupported versions, nonzero reserved fields, inconsistent lengths, out-of-range dimensions/coordinates, insufficient caller buffers, and CRC mismatches. It never allocates memory.

The host C test covers deterministic initialization, batch stepping, reset, observation generation, serialization round-trip, insufficient buffers, and both header/payload corruption.

## Python/C transition parity boundary

`tests/dcml12/test_python_c_parity.py` compiles a small C trace executable and compares it against Python `NavigationBatch` with:
- the same seed and width/max-step configuration,
- an identical explicit initial position and objective,
- an obstacle-free map,
- an identical action sequence.

Position, step count, and done state must match exactly. C reward cents and Python float32 rewards are compared with a one-cent tolerance.

Python and C now use the same xorshift32 state transition, row-major obstacle generation, modulo-based coordinate selection, seed normalization, bounded goal selection, and reset seed progression. The parity test compares the initial positions, objective, PRNG state, obstacle map, every transition, and the post-reset state for the same seed and configuration. The current executable fixture covers one environment; cross-language multi-environment batch initialization and multi-agent placement parity remain outstanding.

## Verification

The Python CI matrix compiles/runs the C11 tests and parity harness, and separately builds/runs the C test with AddressSanitizer and UndefinedBehaviorSanitizer. Dreamcast SH-4 cross-compilation of this backend remains NOT RUN.
