# Logic model deployment

Host training is not run on Dreamcast. The C reader `dc_logic_dcm1_read` accepts a bounded byte buffer and caller-owned gate/output arrays, validates DCM1 header, payload size, checksum and topology, then supplies `dc_logic_model` for scalar or packed inference.

## Verification boundaries

- **Host Python:** dataset loading, optimizer semantics, CLI entry points, manifests and model export.
- **Host C11:** C11 model reader and inference tests through `make -C tests/ml -f Makefile.logic clean test`.
- **Python/C parity:** the parity test compiles a native C11 executable, passes it the exact exported DCM1 bytes, evaluates dataset vectors, and compares every output bit.
- **SH-4 compilation:** NOT RUN — SH-4 compiler/KallistiOS toolchain unavailable in the inspected environment.
- **Emulator:** NOT RUN.
- **Physical Dreamcast:** NOT RUN.

Host tests and Python/C parity are not evidence of SH-4 compilation, emulator execution, or physical hardware behavior. SH-4 acceptance requires the actual KallistiOS toolchain and target compiler; emulator and hardware acceptance require their own recorded commands and outputs.
