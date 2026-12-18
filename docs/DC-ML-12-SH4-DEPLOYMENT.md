# DC-ML-12 SH-4 deployment status

The portable C11 navigation backend is host-tested and uses caller-owned obstacle storage, bounded dimensions, explicit status codes, batch stepping, CRC32-protected serialization, and no heap allocation.

A separately versioned DNM1 v1 neural inference format is implemented for the fixed 6-32-5 float32 actor. Its zero-copy C11 loader validates dimensions, size, CRC, and finite tensors; inference uses bounded stack workspace and no heap allocation. The PPO critic and optimizer are not exported. DNM1 does not modify the existing DCM1 v1 Boolean LUT3 format.

Neither the navigation backend nor DNM1 inference is integrated into the existing Dreamcast application. SH-4 cross-compilation, target ELF inspection, model placement, emulator execution, and physical Dreamcast acceptance are NOT RUN. PR #24's separate KallistiOS build correction is under verification and does not establish DC-ML-12 deployment.
