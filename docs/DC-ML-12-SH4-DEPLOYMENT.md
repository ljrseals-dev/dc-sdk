# DC-ML-12 SH-4 deployment status

The portable C11 navigation backend is host-tested and uses caller-owned obstacle storage, bounded dimensions, explicit status codes, batch stepping, CRC32-protected serialization, and no heap allocation.

DNM1 v1 is a separate 6-32-5 float32 actor format. Its zero-copy C11 loader validates magic/version, architecture, dimensions, size, CRC, and finite tensors; inference uses bounded stack workspace and no heap allocation. The PPO critic and optimizer are not exported. DNM1 does not modify the existing DCM1 v1 Boolean LUT3 format.

A separate KOS application source exists at `examples/dreamcast/dcml12-neural-demo`. It embeds a generated DNM1 actor and runs the C11 navigation simulator over a deterministic 32-environment evaluation set. A host closed-loop runner is in CI: the trained DNM1 actor achieved 31/32 successes in the C11 navigation runtime on the same deterministic evaluation seeds as Python. The Dreamcast application has not yet been cross-compiled.

SH-4 cross-compilation, target ELF inspection, model placement verification, emulator execution, and physical Dreamcast acceptance remain NOT RUN. PR #24's KallistiOS/toolchain build verification is in progress; it does not yet establish DC-ML-12 deployment.
