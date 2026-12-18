#!/usr/bin/env python3
"""Reproducible host throughput benchmark; emits measured JSON, never estimates."""
import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.dcml12.simulation import NavigationBatch
from tools.dcml12.agents import ActorCritic
from tools.dcml12.training import PPOTrainer


def timed(fn, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    elapsed = time.perf_counter() - start
    return {"seconds": elapsed, "operations": repeats,
            "operations_per_second": repeats / elapsed if elapsed else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", default="1,16,64,256,1024")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rollout-horizon", type=int, default=8)
    args = parser.parse_args()
    if args.iterations < 1 or args.rollout_horizon < 1:
        parser.error("--iterations and --rollout-horizon must be positive")
    results = []
    for count in [int(v) for v in args.batches.split(",")]:
        if count < 1:
            parser.error("batch sizes must be positive")
        env = NavigationBatch(count, args.seed)
        policy = ActorCritic(seed=args.seed)
        rng = np.random.default_rng(args.seed)
        action = np.zeros(count, dtype=np.int64)
        simulation = timed(lambda: env.step(action), args.iterations)
        perception = timed(env.observations, args.iterations)
        obs = env.observations()
        inference = timed(lambda: policy.act(obs, rng), args.iterations)
        env.reset()
        train_policy = ActorCritic(seed=args.seed)
        trainer = PPOTrainer(train_policy, np.random.default_rng(args.seed + 1),
                             epochs=1, minibatch_size=max(32, count * args.rollout_horizon))

        def train_once():
            batch = trainer.collect(env, args.rollout_horizon)
            trainer.update(batch["observations"], batch["actions"], batch["old_log_probs"],
                           batch["advantages"], batch["returns"])

        training = timed(train_once, args.iterations)
        transitions_per_second = (
            count * args.rollout_horizon * args.iterations / training["seconds"]
            if training["seconds"] else None
        )
        results.append({
            "environments": count,
            "simulation_steps_per_second": simulation["operations_per_second"] * count,
            "batch_steps_per_second": simulation["operations_per_second"],
            "observation_batches_per_second": perception["operations_per_second"],
            "policy_batches_per_second": inference["operations_per_second"],
            "ppo_training_transitions_per_second": transitions_per_second,
            "simulation_seconds": simulation["seconds"],
            "perception_seconds": perception["seconds"],
            "inference_seconds": inference["seconds"],
            "ppo_training_seconds": training["seconds"],
        })
    try:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, ValueError):
        peak_rss = None
    print(json.dumps({
        "benchmark": "DC-ML-12-R2",
        "seed": args.seed,
        "iterations": args.iterations,
        "rollout_horizon": args.rollout_horizon,
        "cpu": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pid": os.getpid(),
        "peak_rss_platform_units": peak_rss,
        "results": results,
        "cuda": "NOT RUN"
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
