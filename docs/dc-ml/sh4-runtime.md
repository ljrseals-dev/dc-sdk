# DC-ML SH-4 runtime

The runtime remains strict C11 and shares `logic_model.c` and `logic_dcm1.c` between host and Dreamcast. The logic demo uses only the SH-4 CPU; it does not call AICA audio APIs or require an ARM7/AICA toolchain. DCM1 v1 is little-endian and decoded byte-by-byte; the reader does not cast serialized bytes to aligned structures. Inference uses caller-owned gate/output arrays and caller-owned scalar workspace. No allocation or recursion occurs in scalar inference.

## Dreamcast demo bounds

The DC-ML-11 demo uses a 256-gate static capacity, 32 output slots, and a 256-byte scalar workspace. Its checked-in fixture is 66 bytes, with three primary inputs, two LUT3 gates and two outputs. Gate 1 includes a reference to gate 0. The target CI job replaces this fixture with the byte-identical, Python-trained two-gate/two-output DCM1 artifact before generating the embedded header and compiling the SH-4 ELF. Static storage includes the model fixture, 256 gate records, 32 output references, 256-byte inference workspace, 66-byte CRC-corruption buffer and 96-byte display buffer. Automatic input/output scratch is five bytes, in addition to scalar locals and compiler-generated call frames. The C structure's padded size, ELF sections, peak stack, KOS allocations, and total RAM footprint must be measured from the target linker map/runtime; no total-RAM claim is made without those measurements.

## Build

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
cp "$KOS_BASE/doc/environ.sh.sample" "$KOS_BASE/environ.sh" # once; edit KOS_BASE/KOS_CC_BASE paths
. "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

The pinned KallistiOS gitlink (`b98aac9e9c4feccf896642d0986ff2d0e9e3d13a`) defaults to the `dc-chain` stable profile: SH GCC 13.2.0, SH binutils 2.43, and Newlib 4.3.0. The target workflow enforces GCC 13.2.0, records executable SHA-256 hashes and target triplet, and captures compiler flags, ELF/map, section sizes and compiler-generated `.su` stack reports. The local environment did not contain these tools, so availability is NOT RUN. Never silently fall back to host GCC.

## Acceptance levels

- Host C11: portable runtime and DCM1 tests.
- Python/C parity: exact Python-exported bytes consumed by native C.
- SH-4 cross-compilation: successful KallistiOS target compile/link and recorded ELF/map.
- Emulator: actual boot, model validation, all truth-table outputs and malformed-model rejection, with logs/screenshots.
- Physical hardware: same acceptance procedure on a documented Dreamcast; emulator success is not physical acceptance.

## Reproducible SH-4 toolchain bootstrap

On Debian/Ubuntu, install the KallistiOS `dc-chain` prerequisites from the pinned KOS documentation (build-essential, bison, flex, gettext, texinfo, GMP, MPFR, MPC, ISL, zlib, libelf, wget/curl, git and subversion). Then build the pinned stable SH-4 toolchain:

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
export KOS_CC_BASE=/opt/toolchains/dc/sh-elf
JOBS=2 bash toolchain/dc-chain/bootstrap-sh4.sh
```

The script refuses a different KOS gitlink commit and enforces SH GCC 13.2.0 after building. It records the compiler target and SHA-256 hashes of the SH compiler/binutils executables. The upstream dc-chain stable profile also selects binutils 2.43 and Newlib 4.3.0. Toolchain bootstrap was not executed in the inspected environment; treat the script as a reproducible procedure, not evidence that a local toolchain exists.
