# dc-sdk

Unified Sega Dreamcast homebrew SDK that brings together:

| Directory   | Source                                      | Role |
|-------------|---------------------------------------------|------|
| `kos/`      | KallistiOS/KallistiOS                       | Dreamcast OS / HAL / toolchain integration |
| `engine/`   | ljrseals-dev/game-engine-files              | **Unrealistic Engine** (header-only C++17) – the starting point for **Realistic Engine** on Dreamcast |
| `docs/`     | game-engine-docs + Kochise/dreamcast-docs   | Engine architecture docs + bare-metal Dreamcast hardware docs |
| `zero/`     | ljrseals-dev/Zero                           | Real submodule (x86-64 NASM + LLM). See `ZERO.md` – **not** Dreamcast code |
| `toolchain/`| notes                                       | DreamSDK R4 (Windows) or dc-chain (Linux/macOS) |
| `examples/` | local                                       | Dreamcast samples built with `kos-cc` |

## Goals

Supports **both**:
- (a) Bootable CDI of examples / SDK demos
- (b) Full development environment for Dreamcast games

The intended evolution path is:

```
Unrealistic Engine (CPU software renderer)
        ↓
   Realistic Engine
        ↓
  KallistiOS + PowerVR / Maple / AICA
```

## One-command setup

```bash
./setup.sh
```

## Building

```bash
# After DreamSDK Shell or `source kos/environ.sh`
make
make cdi          # if mkdcdisc / DreamSDK tools present
```

## Realistic Engine work

The `engine/` submodule is Unrealistic Engine.  
All future Dreamcast-specific ports, PowerVR backends, Maple input, AICA audio, and CDI packaging belong in:

- `engine/` (or a future `realistic/` overlay)
- `examples/`
- patches against KOS

Zero remains a separate, fully functional x86 reference that can inspire runtime / code-generation ideas but does not currently participate in the SH-4 build.

## License

- KallistiOS: its own MIT-style licence
- engine/ & zero/: MIT (see their LICENSE files)
- This wrapper: MIT
