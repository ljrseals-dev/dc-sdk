# DC-ML-12 training

Install NumPy, then run from the repository root:

```sh
python tools/dcml12/train.py --help
python tools/dcml12/train.py --config tools/dcml12/configs/default.json
python tools/dcml12/train.py --environments 256
python tools/dcml12/train.py --steps 100000
python tools/dcml12/train.py --seed 42
python tools/dcml12/train.py --backend cpu
python tools/dcml12/train.py --evaluate --resume checkpoints/latest.json
```

The default configuration is a short CPU smoke run. The trainer collects vectorized rollouts, calculates GAE, and applies clipped PPO updates to a NumPy actor-critic. The implementation computes policy and value gradients explicitly, clips the global gradient norm, and applies Adam updates.

Checkpoints are JSON (`DCML12-JSON-CHECKPOINT-1`) containing finite numeric arrays and metadata. They are written through a temporary file and atomic replace. No Python pickle or object deserialization is used. A checkpoint is accepted only when its format, tensor names, shapes, dimensions, and finite values validate.

Training loss alone is not evidence of learning. Compare the deterministic baseline and post-training task evaluation in the command's JSON report. Performance improvement must be demonstrated by repeatable task metrics on the same evaluation seed before it is claimed.
