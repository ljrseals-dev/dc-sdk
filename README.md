# dc-sdk

Unified Sega Dreamcast homebrew SDK that brings together the KallistiOS platform, shared engine interfaces, examples, technical documentation, and reproducible development workflows.

## Repository map

| Path | Role |
|---|---|
| `kos/` | KallistiOS Dreamcast OS, HAL, and SH-4 toolchain submodule |
| `engine/` | Unrealistic Engine / C++17 engine foundation |
| `docs/` | Engine architecture and Dreamcast hardware documentation |
| `platform/` | Shared platform contract and platform-specific backend scaffolds |
| `examples/` | Dreamcast examples and engine compatibility target |
| `toolchain/` | Host setup and toolchain onboarding |
| `zero/` | Independent x86-64 NASM operating-system/runtime project; not Dreamcast code |

## Dreamcast development

The Dreamcast build targets the Hitachi SH-4 CPU through KallistiOS. The platform layer keeps KOS headers behind the Dreamcast backend; shared engine-facing interfaces remain C++17-compatible.

The KallistiOS submodule is pinned to an immutable upstream commit. Initialize only that dependency for Dreamcast work:

```bash
git submodule update --init --recursive -- kos
git -C kos rev-parse HEAD
```

Configure the KOS environment from its sample before building (the SH-4 toolchain must already be installed):

```bash
cp kos/doc/environ.sh.sample kos/environ.sh
# Edit KOS_BASE, KOS_CC_BASE, and DC_ARM_BASE for the installed paths.
source kos/environ.sh
make -C kos
make hardware-smoke KOS_BASE="$PWD/kos"
```

The current repository still has missing gitlinks for the separate engine and documentation submodules. The all-submodule `./setup.sh` workflow therefore remains blocked until those independent entries are repaired; this KOS-only path avoids changing them.

Build the pinned KallistiOS PC-side deployment clients (Ethernet and serial) locally with `make dc-tools`. Deployment targets build these clients automatically. See [dc-tool build and loader requirements](toolchain/dcload/README.md).\n\nCDI packaging is a separate step and requires the configured disc tool:

```bash
make verify-tools
make cdi
```

A generated CDI is a packaging artifact, not proof of emulator or physical-console execution. Record those results separately.

## Zero host development (separate x86-64 environment)

Zero is included as a separately pinned submodule for native x86-64 host development, assembly, and QEMU-based experimentation. It does **not** compile for the Dreamcast SH-4 target and is not a KOS replacement.

Start here: [Zero host onboarding](toolchain/zero-host/README.md).

Quick path on a supported Linux x86-64 host:

```bash
git submodule update --init --recursive
toolchain/zero-host/check.sh
make zero-build
```

The Zero build and test targets are opt-in. They are not prerequisites for `make` or `make cdi`.

## Platform separation

- Dreamcast: SH-4 + KallistiOS + PowerVR / Maple / AICA integration.
- PC: host-side development and reference tooling.
- Zero: independent x86-64 NASM kernel/runtime and its own QEMU test workflow.

Do not mix x86-64 objects, NASM output, or QEMU runtime artifacts into the SH-4 build.

## Verification policy

Builds, emulator runs, and hardware tests are distinct gates. A command that has not been run must be reported as **NOT RUN**. No successful host build implies a successful Dreamcast deployment.

## License

This wrapper is MIT licensed. Each submodule retains its own license and notices. See the relevant repository and `LICENSE` files.
