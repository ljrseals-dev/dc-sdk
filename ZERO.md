# Zero host integration

`zero/` is the separately pinned `ljrseals-dev/Zero` repository. It is an x86-64 NASM operating-system/runtime project with its own build system and QEMU workflow.

It is **not** a Dreamcast application, SH-4 backend, KallistiOS component, or replacement kernel for this SDK. Its compiler/runtime experiments may be useful as independent host-side research, but no x86-64 binary is linked into a Dreamcast ELF.

## Pin and provenance

The `zero` submodule is pinned to:

`a7d18fef23e3c8e4db5b352ccb2bdfcaa6c291a3`

This is the Zero `main` revision selected for the SDK integration. Update the pin only as an intentional dependency change. After changing it, regenerate `SUBMODULES.lock` and review the exact diff.

## ZCC compiler status

The Zero Compiler (ZCC) frontend is being developed separately in [Zero PR #1](https://github.com/ljrseals-dev/Zero/pull/1). That pull request is currently Draft and has not been merged into Zero `main`. Therefore, the SDK's pinned Zero submodule does **not** yet promise that ZCC is present. Do not point the SDK submodule at an unmerged feature branch to make the onboarding instructions appear complete.

ZCC is described in its PR as a host-side `.zero` to UASM compiler frontend. Its unit/smoke checks are separate from proving that emitted UASM runs through Zero's in-kernel `src/uasm.asm` runtime.

## Host onboarding

See [toolchain/zero-host/README.md](toolchain/zero-host/README.md) for dependencies, build commands, optional ISO creation, QEMU requirements, and test-artifact guidance.

## Safety boundary

Build and test Zero as an ordinary unprivileged user inside a disposable host or VM. Do not grant it host devices, privileged mounts, or access to sensitive host directories. QEMU/KVM execution is separate from the Dreamcast build and must be explicitly requested.
