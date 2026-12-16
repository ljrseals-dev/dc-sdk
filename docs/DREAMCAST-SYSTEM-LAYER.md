# Dreamcast system-layer contracts

## Purpose

This increment adds a portable C++17 contract layer above the existing engine-facing platform facade. It defines the shape and validation rules for clock, video, audio, and input services without pulling KallistiOS headers into shared code.

The new interfaces are contracts only. They do not claim that a Dreamcast driver, AICA playback path, PVR renderer, Maple input driver, or PC implementation exists yet.

## Current layering

- Shared system contracts (platform/system.hpp): stable value types, validation helpers, and abstract service interfaces.
- Existing platform facade (platform/platform.hpp): engine-facing lifecycle, framebuffer, input, and audio boundary.
- Dreamcast backend: future KOS adapters. SH-4/PVR/Maple/AICA details stay behind this boundary.
- Host backend: future desktop adapters. Host facilities must not leak into Dreamcast builds.
- Zero: independent x86-64 project; not a Dreamcast backend and not linked into this layer.

## Contract rules

- C++17 only; no KOS or desktop headers in the shared header.
- Video frames carry an explicit pixel format, dimensions, and stride. Reject null pixels, zero dimensions, or a stride narrower than the frame.
- Audio uses signed 16-bit interleaved PCM. This first contract accepts mono and stereo only. Validate sample rate, channel count, buffer size, and sample pointer before submission.
- Audio submission must consume or copy samples before returning; callers may reuse the buffer afterward.
- The clock is monotonic in microseconds. Wall-clock time must not be substituted for frame timing.
- Input polling returns a timestamped snapshot. The shared layer does not assign undocumented bit meanings to controller buttons.
- Initialization and shutdown remain explicit. Backends must make shutdown safe after partial initialization.

## Validation

The standalone host contract test uses fake services. It checks C++17 interface conformance and portable value validators; it does not emulate a Dreamcast or validate KOS APIs.

Run locally:

    c++ -std=c++17 -Wall -Wextra -Werror -pedantic -I. tests/platform-system-contracts.cpp -o /tmp/dc-sdk-platform-contracts
    /tmp/dc-sdk-platform-contracts

## Next implementation gates

1. Implement KOS adapters only after checking the pinned KallistiOS headers and Kochise/dreamcast-docs hardware references for each API and register contract.
2. Add PVR frame submission with documented VRAM ownership, alignment, pixel format, and synchronization.
3. Add Maple polling with explicit controller discovery and button/axis normalization.
4. Add AICA audio transport with bounded buffers, producer/consumer ownership, and underrun reporting.
5. Add a host backend implementing the same contracts without entering the SH-4 build.
6. Add hardware-specific tests and keep host, KOS compile, emulator, and physical-console evidence separate.

No SH-4 compile, emulator run, or physical-console test is claimed by this contract-only increment.
