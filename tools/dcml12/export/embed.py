"""Embed a validated DNM1 v1 model as a C byte array."""
import argparse
import hashlib
import re
import struct
import zlib
from pathlib import Path

HEADER = struct.Struct("<4sHHHHHHIIII")


def embed(model_path, output_path, symbol="dcml12_dnm1_model"):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", symbol):
        raise ValueError("symbol must be a valid C identifier")
    data = Path(model_path).read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("truncated DNM1 header")
    magic, version, arch, inputs, hidden, actions, quant, payload_size, crc, flags, reserved = HEADER.unpack_from(data)
    if (magic, version, arch, inputs, hidden, actions, quant, flags, reserved) != (
        b"DNM1", 1, 1, 6, 32, 5, 0, 0, 0
    ):
        raise ValueError("unsupported DNM1 metadata")
    payload = data[HEADER.size:]
    if payload_size != len(payload) or len(data) != HEADER.size + 1556:
        raise ValueError("invalid DNM1 payload length")
    if (zlib.crc32(payload) & 0xffffffff) != crc:
        raise ValueError("DNM1 CRC mismatch")
    digest = hashlib.sha256(data).hexdigest()
    lines = [
        "/* Generated from DNM1 v1. Do not edit by hand. */",
        "#include <stddef.h>",
        "#include <stdint.h>",
        f"const uint8_t {symbol}[] = {{",
    ]
    for start in range(0, len(data), 12):
        chunk = data[start:start + 12]
        lines.append("    " + ", ".join(f"0x{value:02x}" for value in chunk) + ",")
    lines.extend([
        "};",
        f"const size_t {symbol}_size = sizeof({symbol});",
        f'const char {symbol}_sha256[] = "{digest}";',
        "",
    ])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return {"bytes": len(data), "sha256": digest, "output": str(target)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbol", default="dcml12_dnm1_model")
    args = parser.parse_args(argv)
    import json
    print(json.dumps(embed(args.model, args.output, args.symbol), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
