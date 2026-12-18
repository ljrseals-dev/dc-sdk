"""DNM1 v1 float32 actor-critic policy export; separate from Boolean DCM1."""
import argparse
import json
import os
import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = b"DNM1"
VERSION = 1
ARCH_MLP_RELU = 1
QUANT_FLOAT32 = 0
HEADER = struct.Struct("<4sHHHHHHIIII")
EXPECTED = {"w1": (6, 32), "b1": (32,), "wa": (32, 5), "ba": (5,)}


def encode_policy(policy_state):
    if policy_state.get("observation_size") != 6 or policy_state.get("action_count") != 5:
        raise ValueError("DNM1 v1 requires 6 inputs and 5 actions")
    hidden = policy_state.get("hidden_size")
    if type(hidden) is not int or hidden != 32:
        raise ValueError("DNM1 v1 currently supports hidden_size=32")
    params = policy_state.get("params")
    if not isinstance(params, dict):
        raise ValueError("missing policy parameters")
    arrays = []
    for name, shape in EXPECTED.items():
        value = np.asarray(params.get(name), dtype=np.float32)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError("invalid or non-finite tensor: " + name)
        arrays.append(np.asarray(value, dtype="<f4", order="C").tobytes(order="C"))
    payload = b"".join(arrays)
    crc = zlib.crc32(payload) & 0xffffffff
    header = HEADER.pack(MAGIC, VERSION, ARCH_MLP_RELU, 6, 32, 5,
                         QUANT_FLOAT32, len(payload), crc, 0, 0)
    return header + payload


def export_checkpoint(checkpoint_path, output_path):
    source = Path(checkpoint_path)
    raw = source.read_text(encoding="utf-8")
    if len(raw) > 64 * 1024 * 1024:
        raise ValueError("checkpoint exceeds 64 MiB")
    checkpoint = json.loads(raw)
    if checkpoint.get("format") != "DCML12-JSON-CHECKPOINT-1":
        raise ValueError("unsupported checkpoint format")
    model = encode_policy(checkpoint["policy"])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(model)
    os.replace(temporary, target)
    return {"path": str(target), "bytes": len(model), "sha256": __import__("hashlib").sha256(model).hexdigest(),
            "format": "DNM1", "version": VERSION, "architecture": "MLP_RELU_F32"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    result = export_checkpoint(args.checkpoint, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
