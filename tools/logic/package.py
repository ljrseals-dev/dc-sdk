"""Create a verifiable, byte-preserving DCM1 deployment package."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .export import decode


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="trained DCM1 v1 model")
    parser.add_argument("--dataset", type=Path, help="source dataset used for training")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        model_bytes = args.model.read_bytes()
        model = decode(model_bytes)
        dataset_bytes = args.dataset.read_bytes() if args.dataset else None
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        model_name = "model.dcm1"
        (out / model_name).write_bytes(model_bytes)
        manifest = {
            "format": "DC-ML deployment manifest",
            "manifest_version": 1,
            "compatibility": {"format": "DCM1", "version": 1, "architecture": "LUT3"},
            "model": {
                "file": model_name,
                "sha256": sha256(model_bytes),
                "bytes": len(model_bytes),
                "input_count": model.input_count,
                "gate_count": len(model.gates),
                "output_count": len(model.outputs),
                "scalar_workspace_bytes": len(model.gates),
            },
            "dataset": {
                "file": args.dataset.name if args.dataset else None,
                "sha256": sha256(dataset_bytes) if dataset_bytes is not None else None,
                "bytes": len(dataset_bytes) if dataset_bytes is not None else None,
            },
            "build_identity": os.environ.get("GITHUB_SHA", "local-unidentified"),
            "deployment_policy": {
                "retrain": False,
                "rewrite_model": False,
                "validate_on_target_load": True,
            },
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print("PASS DCM1 deployment package")
        print("model_sha256=" + manifest["model"]["sha256"])
        print("model_bytes=" + str(len(model_bytes)))
        print("gates=" + str(len(model.gates)))
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(2, "package.py: error: " + str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
