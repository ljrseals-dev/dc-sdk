# DC-ML-11 Dreamcast logic demo

Standalone KallistiOS SH-4 application. It embeds the exact DCM1 v1 fixture in `model/demo.dcm1`, validates it with the production C11 reader, rejects a corrupted-CRC copy, evaluates all eight three-input combinations, and reports a repeated-inference timing sample through the KOS debug console and video framebuffer.

The two-gate model computes output 0 = A AND B and output 1 = A XOR B. The KOS build generates a C header directly from the DCM1 file. The SH-4 CI job downloads the exact multi-output model produced by Python training, verifies its SHA-256 against the package manifest, replaces the fixture, generates the header, and compiles those exact model bytes into the target ELF. It exercises an intermediate-gate reference and multiple model outputs. This is a deterministic runtime fixture, not a claim that this particular checked-in model was produced by the trainer. The packaging utility accepts the exact DCM1 bytes emitted by the Python training/export pipeline.

## Build

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
. "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

Expected output is `logic-demo.elf`. This compiles for SH-4 only when `kos-cc` and the KallistiOS SH-4 toolchain are configured. A host compiler is not a substitute.

## Model and memory

- DCM1 SHA-256: `439e8834b78cb42ad299e70b9b6488becc052016b7ed9255db8b345dc50c2ac0`.
- Model: 3 primary inputs, 2 LUT3 gates, 2 outputs, 66 serialized bytes.
- Gate record storage: `256 * sizeof(dc_logic_gate)`; compiler padding applies.
- Output storage: `32 * sizeof(uint32_t)` (128 bytes).
- Scalar workspace: 256 bytes.
- Additional static scratch: 66-byte CRC-corruption buffer and 96-byte display-format buffer.
- Automatic input/output scratch: 5 bytes, plus scalar locals and compiler-generated call-frame storage.
- These are source-level capacities, not measured total Dreamcast RAM, peak stack, ELF/BSS, or KOS overhead. Obtain final section sizes from the SH-4 linker map and measure runtime stack/heap separately before claiming a complete memory budget.

The embedded bytes and checked-in `model/demo.dcm1` are the same 66-byte artifact. Inference performs no heap allocation.

## Run and acceptance

Run the ELF using a configured dcload boot path or package it into boot media using the repository's KOS workflow. Capture debug output. Expected outputs for each input are `(A AND B, A XOR B)`. The program prints `TEST_PASS` only after all eight combinations pass and malformed CRC rejection succeeds.

Emulator and physical console execution are separate acceptance gates. Record emulator name/version, command, boot log and screenshot. For physical acceptance record console revision, boot media, dcload transport, cable/adapter and full serial log.

## Verification status

Host CI can run portable C11 tests. SH-4 compilation requires a runner with the pinned KallistiOS checkout and configured toolchain. Emulator and physical execution require their own environments; neither is implied by a successful ELF build.
