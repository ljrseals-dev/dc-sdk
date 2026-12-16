# zero/ – ljrseals-dev/Zero (real submodule)

This directory is intended to hold:

https://github.com/ljrseals-dev/Zero

## What Zero actually is (verified)

- 115 160 bytes of pure handwritten **x86-64 NASM**
- Boots a 2.5 B parameter LLM on bare-metal CPU (NVDIMM weight mapping)
- Generates and runs playable x86-64 assembly games at runtime
- Self-heals Ring-0 #PF / #UD faults in ~0.3 s
- **0 lines of C, 0 gcc calls, 0 GB disk**

It has **no** SH-4, Dreamcast, PowerVR, Maple, or KallistiOS code.

## Role inside dc-sdk

Zero is included so the full set of the author’s public repositories is present and the skeleton is complete.  
It does **not** currently replace or sit under KallistiOS.

### Possible future directions (your choice)

1. **Reference only** – leave it as a submodule for the offline LLM / code-generation ideas.
2. **Port / rewrite** – turn the micro-assembler + sandbox concepts into an SH-4 / KOS-friendly runtime (this would be a new project).
3. **Replace KOS** – only if you explicitly decide Zero becomes a Dreamcast kernel. That decision changes the entire top-level Makefile and toolchain.

Until you choose one of the above, the rest of the SDK (KOS + Unrealistic Engine → Realistic Engine path) builds independently.
