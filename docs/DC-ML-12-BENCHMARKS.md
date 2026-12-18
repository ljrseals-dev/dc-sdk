# DC-ML-12 benchmarks

Run:

```sh
python tools/dcml12/benchmarks/benchmark.py --batches 1,16,64,256,1024 --iterations 100
```

The harness measures simulation stepping, compact observation extraction, and policy inference separately, and records the CPU identifier, OS, Python version, NumPy version, peak RSS as reported by the host platform, seed, and batch sizes. Values are measured at runtime and are not checked into documentation as fabricated constants.

PPO optimization throughput is NOT MEASURED by this microbenchmark. CUDA is NOT RUN.
