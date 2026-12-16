"""Build reproducibility metadata for Dreamcast deployment artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(elf: Path, destination: Path, *, transport: str,
                   result: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    elf = elf.resolve()
    if not elf.is_file():
        raise FileNotFoundError(f"ELF not found: {elf}")
    record: dict[str, Any] = {
        "elf": elf.name,
        "elf_path": str(elf),
        "size": elf.stat().st_size,
        "sha256": sha256_file(elf),
        "transport": transport,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "result": result,
        "hardware": metadata or {},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return record
