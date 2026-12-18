# DC-ML-12 Dreamcast neural navigation demo

This is a separate KallistiOS application. It does not replace the existing LUT3 logic demo.

The program:
1. Loads an embedded DNM1 v1 6-32-5 actor through the bounded C11 loader.
2. Initializes 32 deterministic C11 navigation environments using seed 100042 and the same xorshift32 initialization as the Python evaluator.
3. Runs the actor until each episode terminates.
4. Reports the success count and performs a short inference timing loop.

The acceptance threshold is 30 successful episodes out of 32. The model is expected to be generated from the trained JSON checkpoint; do not substitute an untrained fixture when evaluating policy performance.

## Build inputs

From the repository root, after installing/configuring the pinned KallistiOS SH-4 toolchain:

```sh
python tools/dcml12/train.py --config tools/dcml12/configs/default.json --seed 42
python -m tools.dcml12.export.dnm1 checkpoints/latest.json examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1
make -C examples/dreamcast/dcml12-neural-demo KOS_BASE="$KOS_BASE"
```

The Makefile generates `model/navigation_dnm1.h` from the DNM1 binary and compiles the C11 simulator and inference loader into the ELF. The embedded model is 1,588 bytes for DNM1 v1.

## Current verification boundary

The C11 simulator and DNM1 loader have host CI coverage, including a closed-loop run of the trained actor that achieved 31/32 successes. This KOS application source has been written but SH-4 compilation, ELF inspection, emulator execution, and physical Dreamcast acceptance are not yet verified.
