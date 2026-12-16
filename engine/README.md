# engine/ → Unrealistic Engine → Realistic Engine

This directory is a git submodule pointing at:

https://github.com/ljrseals-dev/game-engine-files

(also published as ljrseals-dev/Unrealistic-Engine)

## Current state (verified)

- Header-only C++17
- Procedural animation (squash/stretch, Verlet, boids, two-bone IK)
- Full ACES + bloom + colour-grading pipeline
- Software (CPU) renderer only – **no GPU backend, no native window**
- Deterministic headless host + editor prototype (v0.4)

## Target for this SDK: Realistic Engine

“Realistic Engine” is the name we are using for the Dreamcast-targeted evolution of Unrealistic Engine. Work items that belong here:

1. SH-4 / KallistiOS port of the core runtime
2. PowerVR (PVR) render backend replacing the software Canvas
3. Maple bus input (controllers, VMU, keyboard, mouse)
4. AICA audio backend (or TinySoundFont → AICA)
5. CDI / 1ST_READ.BIN packaging integration with the top-level Makefile
6. Memory and performance constraints of the Dreamcast (16 MB RAM, 8 MB VRAM, etc.)

Until those pieces exist, you can still develop and unit-test Unrealistic Engine logic on the host and keep the Dreamcast-specific code behind `#ifdef KOS` / feature flags.

See also:
- `../docs/game-engine-docs` for the broader modular engine documentation
- `../docs/dreamcast-docs` for bare-metal hardware reference
