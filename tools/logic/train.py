#!/usr/bin/env python3
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    root = str(Path(__file__).resolve().parents[2])
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, root)
    from tools.logic.dataset import load_dataset
    from tools.logic.optimizer import fit
    from tools.logic.export import encode
else:
    from .dataset import load_dataset
    from .optimizer import fit
    from .export import encode


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a multi-gate Boolean LUT3 DAG and export DCM1")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="output DCM1 file path")
    parser.add_argument("--validation-fraction", type=float, default=0.125)
    parser.add_argument("--holdout-fraction", type=float, default=0.125)
    parser.add_argument("--hidden-gates", type=int, default=0)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args(argv)
    if (args.epochs < 1 or args.batch_size < 1 or args.seed < 0
            or not 0.0 < args.validation_fraction < 1.0
            or not 0.0 < args.holdout_fraction < 1.0
            or args.validation_fraction + args.holdout_fraction >= 1.0
            or args.hidden_gates < 0 or args.patience < 1):
        parser.error("invalid epochs, batch size, seed, partition fractions, hidden gates or patience")

    started = time.perf_counter()
    try:
        dataset_path = Path(args.dataset)
        raw_dataset = dataset_path.read_bytes()
        dataset = load_dataset(dataset_path)
        model, history = fit(
            dataset, seed=args.seed,
            validation_fraction=args.validation_fraction,
            holdout_fraction=args.holdout_fraction,
            epochs=args.epochs, batch_size=args.batch_size,
            hidden_gates=args.hidden_gates, patience=args.patience,
        )
        model_bytes = encode(model)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(model_bytes)
        duration = time.perf_counter() - started
        final = history[-1]["final"]
        manifest = {
            "script_version": "DC-ML-10-R3",
            "git_commit": None,
            "dataset_sha256": hashlib.sha256(raw_dataset).hexdigest(),
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "seed": args.seed,
            "epochs_requested": args.epochs,
            "epochs_executed": len(history),
            "batch_size": args.batch_size,
            "optimizer": "seeded-mini-batch-LUT3-coordinate-descent",
            "hidden_gates": args.hidden_gates,
            "topology": {
                "inputs": model.input_count,
                "gates": len(model.gates),
                "outputs": len(model.outputs),
                "gate_inputs": [list(g.inputs) for g in model.gates],
                "output_references": list(model.outputs),
            },
            "partition_sizes": final["partition_sizes"],
            "partition_fractions": {
                "validation": args.validation_fraction,
                "holdout": args.holdout_fraction,
            },
            "training_metrics": final["train"],
            "validation_metrics": final["validation"],
            "holdout_metrics": final["holdout"],
            "checkpoint": {
                "best_epoch": final["best_epoch"],
                "best_validation_loss": final["best_validation_loss"],
                "restored_before_holdout": final["checkpoint_restored"],
            },
            "training_duration_seconds": round(duration, 6),
            "python_version": platform.python_version(),
            "dependencies": "stdlib",
            "optimizer_limitations": (
                "Local LUT3 truth-table coordinate descent on a fixed seeded topology; "
                "not gradient descent and not a global topology optimizer."
            ),
        }
        manifest_path = output.with_suffix(output.suffix + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps({
            "model": str(output),
            "epochs_executed": len(history),
            "training": final["train"],
            "validation": final["validation"],
            "holdout": final["holdout"],
            "best_epoch": final["best_epoch"],
            "manifest": str(manifest_path),
        }, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"train.py: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
