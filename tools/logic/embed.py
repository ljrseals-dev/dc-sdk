"""Generate a C byte-array header from a validated DCM1 artifact."""
import argparse
from pathlib import Path

from .export import decode


def render(data):
    decode(data)
    values = [f"0x{value:02x}" for value in data]
    rows = [", ".join(values[i:i + 12]) for i in range(0, len(values), 12)]
    body = ",\n    ".join(rows)
    return (
        "#ifndef DC_ML_DEMO_DCM1_H\n"
        "#define DC_ML_DEMO_DCM1_H\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "static const uint8_t demo_dcm1[] = {\n    "
        + body
        + "\n};\n"
        "#define DEMO_DCM1_BYTES (sizeof(demo_dcm1))\n"
        "#endif\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = args.model.read_bytes()
        generated = render(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(generated, encoding="ascii")
        print(f"PASS embedded {len(data)} validated DCM1 bytes -> {args.output}")
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(2, f"embed.py: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
