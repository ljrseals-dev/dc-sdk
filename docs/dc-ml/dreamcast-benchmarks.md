# Dreamcast LUT3 benchmark protocol

The logic demo runs 1,000 repetitions of the eight three-input vectors through a two-gate, two-output DAG and measures elapsed milliseconds using KallistiOS `timer_ms_gettime64()`. This is a 64-bit millisecond interval, not a cycle counter. It includes loop and runtime-call overhead. Repeat at least 10 boots and report minimum, median and maximum before publishing a benchmark.

Record console/emulator identity, KOS revision, SH-4 compiler version and flags, model SHA-256, gate count, model bytes, workspace bytes, iteration count, elapsed milliseconds and derived vectors/second. Keep emulator and physical Dreamcast measurements separate. The current two-gate model is a smoke benchmark, not a representative large-network performance result.

No SH-4, emulator, or physical benchmark is claimed until logs from that environment are attached. Host timings must be labeled host-only.
