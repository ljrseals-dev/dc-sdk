# Zero host onboarding

This guide builds and tests the independent x86-64 `zero/` submodule. It does not configure or build the Dreamcast SH-4 toolchain.

## 1. Initialize the pinned submodule

From the root of `dc-sdk`:

```bash
git submodule update --init --recursive
git submodule status -- zero
```

The expected Zero commit is `a7d18fef23e3c8e4db5b352ccb2bdfcaa6c291a3`. If the status line begins with `-` the submodule is not initialized; if it begins with `+` it is checked out at a different commit. Do not silently update the pin.

## 2. Host requirements

Required for a native build:

- x86-64 Linux host (recommended baseline)
- GNU Make
- NASM
- GNU binutils providing `ld` and `objcopy`
- Git

Optional, depending on the task:

- QEMU `qemu-system-x86_64` and working KVM access for the runtime verification suite
- Python 3 and Pillow for the QEMU verification suite
- `grub-mkrescue`, `xorriso`, and `mtools` for ISO creation

The runtime uses x86-64-specific facilities. The Zero repository README documents AVX2, FMA, and F16C requirements for the full model-backed workload. A successful assembly/link does not prove that the host can run every workload.

### AlmaLinux / Rocky Linux

Package names vary by enabled repositories and release. A typical starting point is:

```bash
sudo dnf install git make nasm binutils python3 python3-pip
```

Install QEMU, Pillow, and ISO tools from the repositories available on your host as needed. Do not run the build itself with `sudo`.

### Debian / Ubuntu

```bash
sudo apt update
sudo apt install git make nasm binutils python3 python3-pil
```

For QEMU and ISO creation, install the host packages `qemu-system-x86`, `grub-pc-bin`, `xorriso`, and `mtools` as needed.

### Windows

Use a Linux environment such as WSL2 for the documented GNU Make, NASM, binutils, and QEMU workflow. Native Windows toolchain behavior is not verified by this guide.

## 3. Check prerequisites

```bash
toolchain/zero-host/check.sh
```

The check validates the pinned submodule and required build tools. It does not install packages, download model weights, launch QEMU, or modify system configuration.

## 4. Build the Zero kernel

```bash
make zero-build
```

Equivalent direct command:

```bash
make -C zero
```

The Zero Makefile builds its ELF under `zero/build/`. Use its own `make check` target to inspect the artifact:

```bash
make -C zero check
```

## 5. Optional bootable ISO

Install `grub-mkrescue`, `xorriso`, and `mtools`, then run:

```bash
make zero-iso
```

This invokes Zero's `make iso` target. It creates an ISO without bundling the model file. The separate `iso-full` target is intentionally not invoked by the SDK wrapper.

## 6. Optional QEMU/KVM verification

The Zero repository's `make test` target invokes `scripts/verify_qemu.py`. That suite requires QEMU/KVM, Python 3, Pillow, and a host capable of running the kernel's x86-64 instructions.

Check the host first:

```bash
toolchain/zero-host/check.sh --test
```

Then explicitly run:

```bash
make zero-test
```

The suite creates timestamped evidence under `zero/runs/`. Preserve the serial log and screenshots with the test report. If KVM is unavailable, do not relabel a build or syntax check as a runtime pass.

## 7. ZCC compiler frontend (separate draft)

The Zero Compiler (ZCC) frontend is currently proposed in [Zero PR #1](https://github.com/ljrseals-dev/Zero/pull/1), which is still Draft and not merged into the pinned Zero `main` revision. Consequently, ZCC is **not** part of this SDK pin yet.

The PR describes ZCC as an offline host-side `.zero` to UASM frontend, with compiler unit tests and a smoke example. It separately marks execution of generated UASM through the in-kernel micro-assembler as NOT RUN. Once that PR is merged and reviewed, update the Zero submodule gitlink deliberately and then document the newly available compiler commands from the merged Makefile. Do not run guessed ZCC commands against this older pin.

## 8. Model-backed workloads

The Zero project README describes a separately downloaded model/weight file and an NVDIMM-based QEMU configuration. Model weights are not required to assemble and link the kernel, are not downloaded by this SDK, and are not included in the submodule. Follow the Zero repository's own current instructions for the exact model artifact, integrity checks, CPU requirements, and QEMU arguments.

Do not run model downloads or model-backed workloads automatically during `dc-sdk` setup.

## 9. Isolation

Run Zero as an unprivileged user, preferably inside a disposable VM. Do not expose host disks, sensitive directories, SSH agents, credentials, or unnecessary devices to the guest. Avoid running build or test commands with `sudo`.

## Verification record

Record separately:

- Zero submodule commit
- NASM, GNU ld, objcopy, and QEMU versions
- `make -C zero` result
- `make -C zero test` result, if run
- QEMU evidence directory and test artifacts
- Whether model weights were present
- ZCC PR/commit used, if separately checked out

Zero host results do not count as Dreamcast SH-4 build or hardware verification.
