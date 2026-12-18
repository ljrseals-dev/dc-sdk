# DC-ML-12 benchmarks

Run:

```sh
python tools/dcml12/benchmarks/benchmark.py --batches 1,16,64,256,1024 --iterations 100
```

The harness measures simulation stepping, compact observation extraction, policy inference, and PPO rollout-plus-optimization throughput separately. It records the CPU identifier, OS, Python version, NumPy version, peak RSS as reported by the host platform, seed, and batch sizes. Values are measured at runtime; they are not portable performance guarantees.

## Latest CI smoke benchmark evidence

GitHub Actions run `50207574591`, Python 3.12.16 / NumPy 2.5.5, Linux 7.0.0-1020-azure x86_64 runner, 10 iterations, rollout horizon 8. These are short smoke measurements, not statistically stabilized benchmark claims.

| Environments | Simulation env-steps/s | PPO transitions/s |
|---:|---:|---:|
| 1 | 16,807 | 7,320 |
| 16 | 222,757 | 49,989 |
| 64 | 602,905 | 99,591 |
| 256 | 792,828 | 113,036 |
| 1024 | 773,164 | 87,008 |

Observation batches/s at the same batch sizes: 86,125 / 76,065 / 120,431 / 97,145 / 51,408.

Policy batches/s: 19,282 / 5,473 / 2,493 / 663 / 165.

Peak RSS was 61,260 platform units (`ru_maxrss`, KiB on this Linux runner). Re-run with higher iteration counts on a controlled host before using these numbers for capacity planning.

CUDA is NOT RUN.
