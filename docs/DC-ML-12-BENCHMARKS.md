# DC-ML-12 benchmarks

Run:

```sh
python tools/dcml12/benchmarks/benchmark.py --batches 1,16,64,256,1024 --iterations 100
```

The harness measures simulation stepping, compact observation extraction, policy inference, and PPO rollout-plus-optimization throughput separately. It records the CPU identifier, OS, Python version, NumPy version, peak RSS as reported by the host platform, seed, and batch sizes. Values are measured at runtime; they are not portable performance guarantees.

## CI smoke benchmark evidence

GitHub Actions run `50205517088`, Python 3.12.16 / NumPy 2.5.5, Linux x86_64 Azure runner, 10 iterations, rollout horizon 8. These are short smoke measurements, not statistically stabilized benchmark claims.

| Environments | Simulation env-steps/s | PPO transitions/s |
|---:|---:|---:|
| 1 | 14,091 | 5,741 |
| 16 | 172,261 | 44,801 |
| 64 | 459,312 | 76,515 |
| 256 | 588,540 | 86,311 |
| 1024 | 571,894 | 69,260 |

The run reported peak RSS of 62,404 platform units (Linux `ru_maxrss`, KiB). Policy inference and observation throughput are also present in the raw workflow logs. Re-run with higher iteration counts on a controlled host before using these numbers for capacity planning.

CUDA is NOT RUN.
