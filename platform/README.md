# Platform boundary

`platform/platform.hpp` is a C++17-compatible interface shared by engine
code and platform-specific implementations. KOS headers stay inside
`dc_backend.cpp`; the PC backend is a host-side null implementation.

## Milestone 1 limitations

- The Dreamcast backend initializes/shuts down PVR and polls the first Maple
  controller.
- `present()` currently synchronizes an empty PVR scene. It does **not** render
  the supplied framebuffer.
- `audio_write()` returns false. AICA streaming is not implemented.
- The PC backend is a null backend, not a windowed renderer or audio device.
- A successful interface compile does not prove the complete engine builds
  under the SH-4 toolchain.

These are explicit integration stubs, not claims of a finished renderer or
audio backend. Hardware verification remains pending.
