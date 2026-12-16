#!/usr/bin/env python3
"""Deploy an SH-4 ELF and require exactly one explicit console verdict."""
from __future__ import annotations
import argparse, json, re, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from deploy.dc_transport import TransportError, make_transport
from deploy.manifest import write_manifest
DEFAULT_CONFIG = ROOT / "deploy" / "dc_config.json"
DEFAULT_ARTIFACTS = ROOT / "build" / "artifacts"
TOOL_METADATA = ROOT / "build" / "dcload" / "tool-revisions.json"
RESULT_MARKER = re.compile(r"TEST_(?:PASS|FAIL)")

def validate_sh4_elf(path: Path) -> None:
    path = path.expanduser().resolve()
    if not path.is_file(): raise ValueError(f"ELF does not exist or is not a file: {path}")
    with path.open("rb") as stream: header = stream.read(20)
    if len(header) < 20 or header[:4] != b"\x7fELF": raise ValueError(f"invalid ELF header: {path}")
    if header[4] != 1: raise ValueError("requires a 32-bit ELF (ELFCLASS32)")
    if header[5] not in (1, 2): raise ValueError("ELF has an unsupported byte order")
    order = "little" if header[5] == 1 else "big"
    kind, machine = int.from_bytes(header[16:18], order), int.from_bytes(header[18:20], order)
    if kind != 2: raise ValueError(f"ELF is not an executable (e_type={kind})")
    if machine != 42: raise ValueError(f"ELF machine is not SH (EM_SH=42, found {machine})")

def load_config(path: Path) -> dict:
    try: value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc: raise ValueError(f"cannot read deployment config {path}: {exc}") from exc
    if not isinstance(value, dict): raise ValueError("deployment config must be a JSON object")
    if value.get("transport", "ip") not in ("ip", "serial"): raise ValueError("config transport must be 'ip' or 'serial'")
    for key in ("console_ip", "serial_port", "console_revision", "adapter", "host_interface"):
        if key in value and not isinstance(value[key], str): raise ValueError(f"config {key} must be a string")
    baud = value.get("serial_baud", 57600)
    if isinstance(baud, bool) or not isinstance(baud, int) or baud <= 0: raise ValueError("config serial_baud must be a positive integer")
    timeout = value.get("timeout_seconds")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0):
        raise ValueError("config timeout_seconds must be a positive integer or null")
    return value

def parse_console_result(output: str) -> tuple[str, str]:
    candidates = [line.strip() for line in output.splitlines() if RESULT_MARKER.search(line)]
    if len(candidates) != 1:
        raise ValueError("console must emit exactly one complete TEST_PASS: ... or TEST_FAIL: ... line; "
                         f"found {len(candidates)} candidate lines")
    match = re.fullmatch(r"TEST_(PASS|FAIL): (.+)", candidates[0])
    if match is None: raise ValueError(f"malformed console result line: {candidates[0]!r}")
    return match.group(1), candidates[0]

def repository_revision() -> str:
    try: return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=5).strip() or "unknown"
    except (OSError, subprocess.SubprocessError): return "unknown"

def tool_revision(transport: str) -> str:
    try:
        record = json.loads(TOOL_METADATA.read_text(encoding="utf-8"))
        return str(record.get("dcload-ip" if transport == "ip" else "dcload-serial", "unknown"))
    except (OSError, json.JSONDecodeError, AttributeError): return "unknown"

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG); p.add_argument("--transport", choices=("ip", "serial"))
    p.add_argument("--elf", type=Path, required=True); p.add_argument("--ip", dest="console_ip")
    p.add_argument("--port", dest="serial_port"); p.add_argument("--baud", type=int, dest="serial_baud")
    p.add_argument("--timeout", type=int, dest="timeout_seconds"); p.add_argument("--manifest", type=Path); p.add_argument("--log", type=Path)
    p.add_argument("--console-revision"); p.add_argument("--adapter"); p.add_argument("--host-interface")
    return p

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = args.manifest or DEFAULT_ARTIFACTS / "deployment-manifest.json"
    log = args.log or DEFAULT_ARTIFACTS / "console-output.log"
    kind, output, verdict = "unknown", "", "DEPLOY_FAILED"
    config_record, hardware = {}, {}
    source_rev, tool_rev = repository_revision(), "unknown"
    try:
        validate_sh4_elf(args.elf)
        config = load_config(args.config)
        kind = args.transport or config.get("transport", "ip")
        ip = args.console_ip if args.console_ip is not None else config.get("console_ip", "")
        port = args.serial_port if args.serial_port is not None else config.get("serial_port", "")
        baud = args.serial_baud if args.serial_baud is not None else config.get("serial_baud", 57600)
        timeout = args.timeout_seconds if args.timeout_seconds is not None else config.get("timeout_seconds")
        config_record = {"address_or_device": ip if kind == "ip" else port,
                         "serial_baud": baud if kind == "serial" else None,
                         "timeout_seconds": timeout, "config_file": str(args.config)}
        hardware = {k:v for k,v in {
            "console_revision": args.console_revision if args.console_revision is not None else config.get("console_revision", ""),
            "adapter": args.adapter if args.adapter is not None else config.get("adapter", ""),
            "host_interface": args.host_interface if args.host_interface is not None else config.get("host_interface", "")
        }.items() if v}
        tool_rev = tool_revision(kind)
        transfer = make_transport(kind, console_ip=ip, port=port, baud=baud, timeout_seconds=timeout).deploy(args.elf)
        output = transfer.output
        try: status, line = parse_console_result(output)
        except ValueError as exc:
            verdict = "NO_VALID_CONSOLE_RESULT"; output += f"\n[runner] {exc}\n"; raise RuntimeError(str(exc)) from exc
        verdict = "TEST_" + status
        output += f"\n[runner] transport=PASS console_result={line}\n"
        if status != "PASS": raise RuntimeError(f"Dreamcast test reported {line}")
        write_manifest(args.elf, manifest, transport=kind, result=verdict, metadata=hardware,
                       configuration=config_record, console_output=output, source_revision=source_rev, tool_revision=tool_rev)
        return 0
    except (OSError, ValueError, TransportError, RuntimeError) as exc:
        output += f"\n[runner] ERROR: {exc}\n"; print(f"deployment/test failed: {exc}", file=sys.stderr)
        try:
            if args.elf.is_file():
                write_manifest(args.elf, manifest, transport=kind, result=verdict, metadata=hardware,
                               configuration=config_record, console_output=output, source_revision=source_rev, tool_revision=tool_rev)
        except (OSError, ValueError) as manifest_error: output += f"\n[runner] manifest error: {manifest_error}\n"
    finally:
        try: log.parent.mkdir(parents=True, exist_ok=True); log.write_text(output, encoding="utf-8")
        except OSError as log_error: print(f"could not write deployment log {log}: {log_error}", file=sys.stderr); return 2
    return 1

if __name__ == "__main__": raise SystemExit(main())
