# DC-ML-11 Dreamcast logic demo

Standalone KallistiOS SH-4 application. It embeds the exact DCM1 v1 model in `model/demo.dcm1`, validates it with the production C11 reader, rejects a corrupted-CRC copy, evaluates all eight three-input combinations, and reports a repeated-inference timing sample through the KOS debug console and video framebuffer.

## Build

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
. "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

Expected output is `logic-demo.elf`. This compiles for SH-4 only when `kos-cc` and the KallistiOS SH-4 toolchain are configured. A host compiler is not a substitute.

## Model and memory

- DCM1 SHA-256: `7924f073ccec7b2496e9d8b3bb6aed71192e7143252dcb3bbcc0187586ce6fd2`.
- Model: 3 primary inputs, 1 LUT3 gate, 1 output, 49 serialized bytes.
- Gate record storage: `256 * sizeof(dc_logic_gate)`; compiler padding applies.
- Output storage: `32 * sizeof(uint32_t)` (128 bytes).
- Scalar workspace: 256 bytes.
- Input/output scratch: 4 bytes.
- These are static application allocations, not total Dreamcast RAM, stack, ELF/BSS, or KOS overhead. Obtain final section sizes from the SH-4 linker map and measure runtime stack/heap separately before claiming a complete memory budget.

The embedded bytes and checked-in `model/demo.dcm1` are the same 49-byte artifact. Inference performs no heap allocation.

## Run and acceptance

Run the ELF using a configured dcload boot path or package it into boot media using the repository's KOS workflow. Capture debug output. Expected truth table is AND: only input `111` produces output `1`. The program prints `TEST_PASS` only after all eight combinations pass and malformed CRC rejection succeeds.

Emulator and physical console execution are separate acceptance gates. Record emulator name/version, command, boot log and screenshot. For physical acceptance record console revision, boot media, dcload transport, cable/adapter and full serial log.

## Verification status

Host CI can run portable C11 tests. SH-4 compilation requires a runner with the pinned KallistiOS checkout and configured toolchain. Emulator and physical execution require their own environments; neither is implied by a successful ELF build.
