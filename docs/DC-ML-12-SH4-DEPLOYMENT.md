# DC-ML-12 SH-4 deployment status

The portable C11 navigation backend is host-tested and uses caller-owned obstacle storage, bounded dimensions, explicit status codes, batch stepping, CRC-protected serialization, and no heap allocation. It is not yet integrated into the Dreamcast application.

The current DCM1 v1 architecture 1 reader is a Boolean LUT3 DAG reader. It cannot represent the NumPy actor-critic network. The DC-ML-12 PPO policy is not exported to DCM1, and no neural C11 inference loader or Dreamcast application integration is claimed.

SH-4 cross-compilation of the DC-ML-12 C11 backend, target ELF inspection, emulator execution, and physical Dreamcast acceptance are NOT RUN. PR #24's separate KallistiOS build correction is under verification; it is not evidence of DC-ML-12 deployment.
