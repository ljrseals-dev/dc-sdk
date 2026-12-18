#!/usr/bin/env python3
"""Train/evaluate DC-ML-12 neural navigation policies using CPU NumPy PPO."""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("DC-ML-12 requires NumPy; install numpy before running train.py") from exc

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.dcml12.simulation import NavigationBatch
    from tools.dcml12.agents import ActorCritic
    from tools.dcml12.training import PPOTrainer
else:
    from .simulation import NavigationBatch
    from .agents import ActorCritic
    from .training import PPOTrainer


def _config(path):
    raw = Path(path).read_text(encoding="utf-8")
    if len(raw) > 1024 * 1024:
        raise ValueError("configuration exceeds 1 MiB")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("configuration must be a JSON object")
    return value


def _checkpoint(policy, path, metadata):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "DCML12-JSON-CHECKPOINT-1",
               "policy": policy.state_dict(), "metadata": metadata}
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    os.replace(temporary, target)


def _restore(policy, path):
    target = Path(path)
    raw = target.read_text(encoding="utf-8")
    if len(raw) > 64 * 1024 * 1024:
        raise ValueError("checkpoint exceeds 64 MiB")
    payload = json.loads(raw)
    if payload.get("format") != "DCML12-JSON-CHECKPOINT-1":
        raise ValueError("unsupported checkpoint format")
    policy.load_state_dict(payload["policy"])
    return payload.get("metadata", {})


def _evaluate(policy, config, seed, episodes=32):
    env = NavigationBatch(episodes, seed, config["world_width"],
                          config["max_episode_steps"], config["obstacle_density"])
    observations = env.observations()
    rng = np.random.default_rng(seed)
    for _ in range(config["max_episode_steps"]):
        actions, _, _ = policy.act(observations, rng, deterministic=True)
        observations, _, dones, _ = env.step(actions)
        if np.all(dones):
            break
    return {
        "episodes": episodes,
        "successes": int(np.sum(env.episode_return > 0.0)),
        "success_rate": float(np.mean(env.episode_return > 0.0)),
        "mean_return": float(np.mean(env.episode_return)),
        "mean_steps": float(np.mean(env.steps)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="tools/dcml12/configs/default.json")
    parser.add_argument("--environments", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--backend", choices=("cpu",), default=None)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    try:
        cfg = _config(args.config)
        for name, value in (("environments", args.environments), ("total_steps", args.steps),
                            ("seed", args.seed), ("backend", args.backend)):
            if value is not None:
                cfg[name] = value
        required = ("seed", "backend", "environments", "world_width", "max_episode_steps",
                    "obstacle_density", "total_steps", "rollout_horizon", "hidden_size",
                    "ppo_epochs", "minibatch_size", "learning_rate", "gamma",
                    "gae_lambda", "clip_ratio", "entropy_coef", "value_coef", "checkpoint")
        missing = [key for key in required if key not in cfg]
        if missing:
            raise ValueError("missing configuration keys: " + ", ".join(missing))
        if cfg["backend"] != "cpu":
            raise ValueError("only the NumPy CPU backend is implemented; CUDA is NOT RUN")
        if any(type(cfg[k]) is not int or cfg[k] < 1 for k in
               ("environments", "world_width", "max_episode_steps", "total_steps",
                "rollout_horizon", "hidden_size", "ppo_epochs", "minibatch_size")):
            raise ValueError("integer configuration values must be positive")
        seed = int(cfg["seed"])
        if seed < 0:
            raise ValueError("seed must be non-negative")
        policy = ActorCritic(6, 5, cfg["hidden_size"], seed)
        metadata = {}
        if args.resume:
            metadata = _restore(policy, args.resume)
        baseline = _evaluate(policy, cfg, seed + 100000)
        started = time.perf_counter()
        update_metrics = []
        if not args.evaluate:
            env = NavigationBatch(cfg["environments"], seed, cfg["world_width"],
                                  cfg["max_episode_steps"], cfg["obstacle_density"])
            trainer = PPOTrainer(
                policy, np.random.default_rng(seed ^ 0xDC12),
                gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
                clip_ratio=cfg["clip_ratio"], entropy_coef=cfg["entropy_coef"],
                value_coef=cfg["value_coef"], learning_rate=cfg["learning_rate"],
                epochs=cfg["ppo_epochs"], minibatch_size=cfg["minibatch_size"])
            transitions = 0
            updates = 0
            while transitions < cfg["total_steps"]:
                horizon = min(cfg["rollout_horizon"],
                              max(1, math.ceil((cfg["total_steps"] - transitions) / cfg["environments"])))
                rollout = trainer.collect(env, horizon)
                update_metrics.append(trainer.update(
                    rollout["observations"], rollout["actions"], rollout["old_log_probs"],
                    rollout["advantages"], rollout["returns"]))
                transitions += horizon * cfg["environments"]
                updates += 1
            metadata = {"seed": seed, "transitions": transitions, "updates": updates,
                        "last_update": update_metrics[-1] if update_metrics else {}}
            _checkpoint(policy, cfg["checkpoint"], metadata)
        trained = _evaluate(policy, cfg, seed + 100000)
        report = {
            "milestone": "DC-ML-12-R2",
            "backend": "NumPy CPU",
            "seed": seed,
            "environments": cfg["environments"],
            "requested_transitions": cfg["total_steps"],
            "training_seconds": round(time.perf_counter() - started, 6),
            "baseline": baseline,
            "evaluation": trained,
            "updates": len(update_metrics),
            "last_update": update_metrics[-1] if update_metrics else metadata.get("last_update", {}),
            "checkpoint": args.resume or (None if args.evaluate else cfg["checkpoint"]),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cuda": "NOT RUN",
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print("dcml12 train.py: error: " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
