# DC-ML-11 Dreamcast logic demo

Standalone KallistiOS SH-4 application. It embeds the exact DCM1 v1 fixture in `model/demo.dcm1`, validates it with the production C11 reader, rejects a corrupted-CRC copy, evaluates all eight three-input combinations, and reports a repeated-inference timing sample through the KOS debug console and video framebuffer.

The checked-in two-gate fixture computes output 0 = A AND B and output 1 = A XOR B; gate 1 includes gate 0 as an input reference. The KOS build generates a C header directly from the DCM1 file. The SH-4 CI job downloads the exact two-gate/two-output model produced by Python training, verifies its SHA-256 against the package manifest, replaces the fixture, generates the header, and compiles those exact trained model bytes into the target ELF. The CI training gate requires 100% train, validation and holdout accuracy before packaging.

## Build

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
# Once per KOS checkout: create and edit the local environment configuration.
cp "$KOS_BASE/doc/environ.sh.sample" "$KOS_BASE/environ.sh"
# Edit environ.sh so KOS_BASE and KOS_CC_BASE point to your actual KOS/toolchain paths.
. "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

Expected output is `logic-demo.elf`. This compiles for SH-4 only when `kos-cc` and the KallistiOS SH-4 toolchain are configured. A host compiler is not a substitute.

## Model and memory

- DCM1 SHA-256: `439e8834b78cb42ad299e70b9b6488becc052016b7ed9255db8b345dc50c2ac0`.
- Model: 3 primary inputs, 2 LUT3 gates, 2 outputs, 66 serialized bytes.
- Configurable compile-time bounds: `DEMO_MAX_GATES` (default 256), `DEMO_MAX_INPUTS` (3), `DEMO_MAX_OUTPUTS` (32), `DEMO_MAX_WORKSPACE` (256 bytes), and `DEMO_MAX_MODEL_BYTES` (4096). Workspace must be at least the gate capacity.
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
