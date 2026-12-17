# tools/logic

Run from the repository root:

```sh
python3 tools/logic/train.py --help
python3 -m tools.logic.train --help
```

The trainer uses only the Python standard library. It trains a fixed, seeded LUT3 DAG with mini-batch coordinate descent over the eight truth-table bits of each gate. Every batch evaluates candidate bit flips against the samples in that batch. This is a local discrete optimizer, not gradient descent and not a global topology search.

The CLI creates disjoint training, validation, and final holdout partitions. Validation controls early stopping and best-checkpoint selection. The selected validation checkpoint is restored before the holdout partition is evaluated. The JSON sidecar records actual partition metrics, topology, hashes, duration, seed, epoch count, and checkpoint selection. The holdout partition is not used for optimization or checkpoint selection.

DCM1 v1 remains limited to 1..3 primary inputs and the existing wire layout. The native parity test records the C compiler version from `cc --version`. Direct-script and module invocation are both supported.

## Dreamcast packaging

Validate the exported model before deployment:

```sh
python3 -m tools.logic.validate --model models/logic/xor.dcm1
python3 -m tools.logic.package models/logic/xor.dcm1 --dataset datasets/logic/examples/xor.json --output build/dc-ml-deploy
```

The package contains the exact DCM1 bytes and a JSON manifest with model/dataset SHA-256, byte size, DCM1 compatibility, dimensions and gate count. Packaging does not retrain, rewrite, or reinterpret the model. The Dreamcast reader validates the artifact again on load.

The `embed` module converts a validated DCM1 file into a deterministic C byte-array header:

```sh
python -m tools.logic.embed build/dc-ml-deploy/model.dcm1 --output build/dc-ml-deploy/model_dcm1.h
```

It preserves the input bytes exactly; it does not retrain or transform the model.
