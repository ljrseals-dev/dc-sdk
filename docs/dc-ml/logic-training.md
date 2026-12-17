# DC-ML-10-R3 logic training

Run from the repository root:

```sh
python3 tools/logic/train.py --dataset datasets/logic/examples/xor.json --epochs 100 --batch-size 32 --seed 42 --output models/logic/xor.dcm1
python3 -m tools.logic.train --help
```

The trainer uses only the Python standard library. A seeded fixed-topology LUT3 directed acyclic graph is optimized by mini-batch coordinate descent. For each gate and batch, each of the eight truth-table bits is tested in its flipped state against every sample in that batch. Epoch and batch counters therefore represent actual processed samples and updates.

The optimizer is a local discrete search over LUT3 truth-table bits. It is not gradient descent, does not claim global optimality, and does not search unrestricted network topologies. The topology is seeded and bounded; gate references may point to primary inputs or earlier gates.

The CLI creates disjoint training, validation, and final holdout partitions. Validation loss is used for early stopping and best-checkpoint selection. The best validation checkpoint is restored before final holdout metrics are calculated. Holdout rows are not used in training, early stopping, checkpoint selection, or topology construction. The manifest reports requested/executed epochs, batch size, seed, optimizer, dataset/model SHA-256, topology, training/validation/holdout metrics, duration, Python version, and checkpoint information.

DCM1 v1 supports 1..3 primary inputs. Host Python tests, host C11 tests, Python/C parity, SH-4 compilation, emulator execution, and physical Dreamcast execution are separate verification claims and must be reported independently.
