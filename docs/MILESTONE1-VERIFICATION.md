# Milestone 1 — Verified Unified Build

## Scope

Milestone 1 introduces a submodule manifest, fail-hard setup checks, a C++17
platform boundary, a minimal KOS compatibility scaffold, and explicit build
and CDI targets.

## Gate status

| Criterion | Command | Status |
|---|---|---|
| Submodule pins | `./scripts/gen-submodule-lock.sh` | **BLOCKED**: current `.gitmodules` declares five submodules but the main tree contains gitlinks only for `engine` and `zero`. |
| KOS environment | `./setup.sh` | **NOT RUN**; blocked until the KOS gitlink is restored and a host toolchain is available. |
| Native KOS hello | setup step | **NOT RUN**. |
| C++17 engine scaffold | `make engine-compat` | **NOT RUN**; requires KOS/SH-4 compiler. |
| C++20-to-C++17 boundary | `platform/platform.hpp` | Source uses C++17 language features; compiler verification **NOT RUN**. |
| CDI packaging | `make cdi` | **NOT RUN**; requires a built ELF and `mkdcdisc`. |
| Zero E2E | Separate `ljrseals-dev/Zero` work | **OUT OF SCOPE** for the Dreamcast SH-4 build. The proposed flat-binary/QEMU test is not included because a raw NASM binary is not, by itself, a bootable x86 disk image. |

## Known implementation limits

- Dreamcast `present()` currently submits an empty PVR scene; framebuffer
  upload/rendering is not implemented.
- AICA audio output is not implemented; `audio_write()` returns false.
- The platform interface is a boundary scaffold, not proof that either full
  engine repository compiles for SH-4.
- No CDI has been generated or booted in an emulator or on physical hardware.

## Submodule discrepancy

The current main tree's `.gitmodules` declares `kos`,
`engine`, `docs/game-engine-docs`, `docs/dreamcast-docs`, and `zero`.
The committed tree has gitlinks for `engine` and `zero` only. The lock
generator records missing gitlinks and exits non-zero rather than inventing
pinned SHAs. Restore the missing gitlinks before treating setup as complete.

## Evidence collection

On a configured host, capture exact output:

```bash
./scripts/gen-submodule-lock.sh 2>&1 | tee docs/m1-submodules.log
./setup.sh 2>&1 | tee docs/m1-setup.log
make engine-compat 2>&1 | tee docs/m1-engine-compat.log
make cdi 2>&1 | tee docs/m1-cdi.log
```

Do not mark a gate passed without its log, tool versions, and resulting
artifact. Emulator and physical-console results must be recorded separately.

## Preserved boundaries

- `zero/` remains a separate x86-64 project and is not compiled for SH-4.
- `redesigned-fiesta` is not modified.
- Engine source submodules and Blender provenance assets are not modified.
- No changes are made directly to `main`.

Copyright © 2027 Lewis James Seals Jr.
