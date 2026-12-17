# DC-ML-10-R3 logic training

Run from the repository root:

```sh
python3 tools/logic/train.py --dataset datasets/logic/examples/xor.json --epochs 100 --batch-size 32 --seed 42 --output models/logic/xor.dcm1
python3 -m tools.logic.train --help
```

The trainer uses only the Python standard library. A seeded LUT3 directed acyclic graph is optimized by mini-batch coordinate descent. Each gate truth-table coordinate is tested against the current batch, and an accepted change is applied before evaluating the next coordinate. Epoch and batch counters therefore represent actual processed samples and updates.

For single-stage primary-input topologies, a deterministic input projection is selected using training samples only: the optimizer chooses the smallest conflict-free primary-input projection, falling back to all available inputs when no smaller projection can represent the training rows consistently. Hidden-gate topologies remain bounded and seeded. Validation is reserved for checkpoint selection and early stopping; it does not select the input projection. Holdout samples are not accessed until after the best validation checkpoint is restored.

The optimizer is a local discrete search over LUT3 truth-table bits. It is not gradient descent, does not claim global optimality, and does not search unrestricted network topologies. Multiple outputs are represented by separate output gate records and may share earlier gate references when a hidden-gate topology is configured.

The CLI creates disjoint training, validation, and final holdout partitions. The default CLI fractions are 12.5% validation and 12.5% holdout, leaving the remaining samples for training. The JSON sidecar reports requested/executed epochs, batch size, seed, optimizer, dataset/model SHA-256, topology, training/validation/holdout metrics, duration, Python version, and checkpoint information.

DCM1 v1 supports 1..3 primary inputs. Host Python tests, host C11 tests, Python/C parity, SH-4 compilation, emulator execution, and physical Dreamcast execution are separate verification claims and must be reported independently.

## DC-ML-11 deployment training fixture

The deployment CI trains a deterministic two-output model from `datasets/logic/examples/and_xor_multi.json`:

```sh
python tools/logic/train.py \
  --dataset datasets/logic/examples/and_xor_multi.json \
  --epochs 100 --batch-size 32 --seed 42 --hidden-gates 0 \
  --output build/dc-ml-11-trained.dcm1
python -m tools.logic.validate --model build/dc-ml-11-trained.dcm1
python -m tools.logic.package build/dc-ml-11-trained.dcm1 \
  --dataset datasets/logic/examples/and_xor_multi.json \
  --output build/dc-ml-11-trained-package
```

The CI acceptance step requires two output gates and 100% training, validation, and holdout vector accuracy before uploading the package. It verifies that the package model SHA-256 matches the trainer sidecar and that the package bytes are identical to the trainer's DCM1 output. The KOS target job downloads that artifact, verifies its hash, replaces the demo fixture, generates the C byte-array header, and compiles those exact bytes into the SH-4 executable. No retraining or model rewrite occurs in the C application.
