# Logic model deployment

Host training is not run on Dreamcast. Python produces a DCM1 v1 artifact; the package step copies those exact bytes and emits a manifest. The target C11 reader validates the model on startup and uses caller-owned gate/output arrays and scalar workspace. The application performs no heap allocation during inference.

## Python export and package

```sh
python tools/logic/train.py \
  --dataset datasets/logic/examples/and_xor_multi.json \
  --epochs 100 --batch-size 32 --seed 42 --hidden-gates 0 \
  --output build/dc-ml-11-trained.dcm1
python -m tools.logic.validate --model build/dc-ml-11-trained.dcm1
python -m tools.logic.package build/dc-ml-11-trained.dcm1 \
  --dataset datasets/logic/examples/and_xor_multi.json \
  --output build/dc-ml-11-trained-package
cmp build/dc-ml-11-trained.dcm1 build/dc-ml-11-trained-package/model.dcm1
```

The manifest records model and dataset SHA-256, model byte length, DCM1 compatibility, dimensions, gate count, scalar workspace requirement and build identity. Packaging does not retrain or rewrite the model. CI requires 100% training, validation and holdout accuracy for this deterministic two-output deployment fixture.

## KallistiOS SH-4 build

The repository pins KallistiOS gitlink `b98aac9e9c4feccf896642d0986ff2d0e9e3d13a`. Its default `dc-chain` stable profile specifies SH GCC 13.2.0, SH binutils 2.43 and Newlib 4.3.0. Configure `environ.sh` from `doc/environ.sh.sample` and point `KOS_BASE`, `KOS_CC_BASE` and related paths at that exact KOS/toolchain installation.

```sh
git submodule update --init --recursive -- kos
export KOS_BASE="$PWD/kos"
cp "$KOS_BASE/doc/environ.sh.sample" "$KOS_BASE/environ.sh" # once; edit paths
. "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

The KOS CI job downloads the exact Python-trained package, verifies its SHA-256 against the manifest, replaces the checked-in demo fixture, generates a C header from the DCM1 bytes, and cross-compiles the app. It enforces GCC 13.2.0 and records toolchain executable hashes, target triplet, ELF, linker map, section sizes, disassembly and compiler-generated stack-usage reports. The job runs only on a configured self-hosted runner with repository variable `KOS_TOOLCHAIN_READY=true` and a matching `KOS_BASE` path. A skipped job is NOT RUN, not a pass.

## Memory and runtime

The demo reserves 256 gate records, 32 output references and a 256-byte scalar workspace. Static scratch includes the 66-byte fixture CRC-corruption buffer and 96-byte display buffer. The trained model may differ in serialized size; its manifest reports the actual size and gate count. The linker map and `.su` reports are required to measure target code/data/BSS and compiler-reported stack usage. KOS runtime allocations and peak stack still require target measurement. Do not infer total Dreamcast RAM usage from source-level capacities.

The demo checks all eight three-input vectors for outputs `A AND B` and `A XOR B`, rejects a corrupted CRC, and reports elapsed time from `timer_ms_gettime64()`. This is a smoke benchmark, not a performance characterization of large networks.

## Verification boundaries

- **Host Python:** trainer, dataset, model validation, deployment packaging and embedding utility.
- **Host C11:** strict C11 model/reader tests and the checked-in DCM1 fixture.
- **ASan / UBSan:** full applicable C11 ML tests.
- **Python/C parity:** exact exported bytes consumed by native C and output bits compared.
- **SH-4 cross-compilation:** requires the conditional KOS runner; report the actual ELF/map and toolchain hashes.
- **Emulator:** NOT RUN until a real emulator boot, model load, truth-table output, malformed-model rejection and repeated-run evidence are captured.
- **Physical Dreamcast:** NOT RUN until the same procedure is performed on a documented physical console.

Host tests, cross-compilation, emulator execution and physical hardware acceptance are separate claims. Never infer one from another.
