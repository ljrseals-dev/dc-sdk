# DC-ML-12-R2 architecture

DC-ML-12 is a separate neural-agent package under `tools/dcml12`. It does not import, rename, or modify the Boolean LUT3 trainer in `tools/logic`.

## Current implementation boundary

- Headless integer-grid navigation with independent per-environment state, seeded initialization, batched actions, obstacles, rewards, termination, reset, and JSON-compatible state snapshots.
- Structured six-value observations for navigation.
- Independent global (64x64), regional (128x128), and foveal (256x256) three-channel occupancy/agent/goal views.
- NumPy categorical actor and scalar critic, manual backpropagation, Adam, gradient clipping, PPO clipped surrogate, entropy bonus, value loss, and GAE.
- CPU CLI and safe JSON checkpoint serialization; no pickle loading.
- Unit tests and CI matrix for Python 3.10–3.12.

## Explicitly not complete

Multi-agent environment dynamics, shared-vs-independent policy experiments, a portable C11 simulation backend, executable Python/C parity, a neural DCM1 architecture, and SH-4 neural inference deployment are not implemented by this initial vertical slice. Existing DCM1 v1 architecture 1 is the Boolean LUT3 format; it cannot represent the floating-point actor-critic network. No neural model is exported as DCM1 and no format compatibility is claimed.

CUDA is optional and NOT RUN. Emulator and physical Dreamcast acceptance are NOT RUN.
