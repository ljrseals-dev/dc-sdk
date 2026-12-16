#!/usr/bin/env python3
"""Deploy an ELF and require an explicit console TEST_PASS/TEST_FAIL result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.dc_transport import TransportError, make_transport
from deploy.manifest import write_manifest

DEFAULT_CONFIG = ROOT / "deploy" / "dc_config.json"
DEFAULT_ARTIFACTS = ROOT / "build" / "artifacts"
RESULT_LINE = re.compile(r"^TEST_(PASS|FAIL)(?::[ \t].*)?$", re.MULTILINE)


def load_config(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read deployment config {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("deployment config must be a JSON object")
    if value.get("transport", "ip") not in ("ip", "serial"):
        raise ValueError("config transport must be 'ip' or 'serial'")
    for key in ("console_ip", "serial_port", "console_revision", "adapter", "host_interface"):
        if key in value and not isinstance(value[key], str):
            raise ValueError(f"config {key} must be a string")
    baud = value.get("serial_baud", 1500000)
    if isinstance(baud, bool) or not isinstance(baud, int) or baud <= 0:
        raise ValueError("config serial_baud must be a positive integer")
    timeout = value.get("timeout_seconds")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0):
        raise ValueError("config timeout_seconds must be a positive integer or null")
    return value


def parse_console_result(output: str) -> tuple[str, str]:
    marker_lines = [
        line.strip() for line in output.splitlines()
        if "TEST_PASS" in line or "TEST_FAIL" in line
    ]
    if len(marker_lines) != 1:
        raise ValueError(
            "console must emit exactly one complete TEST_PASS or TEST_FAIL line; "
            f"found {len(marker_lines)} candidate lines"
        )
    match = re.fullmatch(r"TEST_(PASS|FAIL)(?::.*)?", marker_lines[0])
    if match is None:
        raise ValueError(f"malformed console result line: {marker_lines[0]!r}")
    return match.group(1), marker_lines[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--transport", choices=("ip", "serial"))
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--ip", dest="console_ip")
    parser.add_argument("--port", dest="serial_port")
    parser.add_argument("--baud", type=int, dest="serial_baud")
    parser.add_argument("--timeout", type=int, dest="timeout_seconds")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--console-revision")
    parser.add_argument("--adapter")
    parser.add_argument("--host-interface")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    artifacts = DEFAULT_ARTIFACTS
    manifest_path = args.manifest or artifacts / "deployment-manifest.json"
    log_path = args.log or artifacts / "console-output.log"
    transport_kind = "unknown"
    output = ""
    final_result = "DEPLOY_FAILED"
    try:
        config = load_config(args.config)
        # CLI values take precedence, including serial port/baud.
        transport_kind = args.transport or config.get("transport", "ip")
        ip = args.console_ip if args.console_ip is not None else config.get("console_ip", "")
        port = args.serial_port if args.serial_port is not None else config.get("serial_port", "")
        baud = args.serial_baud if args.serial_baud is not None else config.get("serial_baud", 1500000)
        timeout = args.timeout_seconds if args.timeout_seconds is not None else config.get("timeout_seconds")
        transport = make_transport(transport_kind, console_ip=ip, port=port,
                                  baud=baud, timeout_seconds=timeout)
        transfer = transport.deploy(args.elf)
        output = transfer.output
        # A successful dc-tool exit proves only that the transfer/launch command
        # completed. The console protocol is the independent test verdict.
        try:
            status, result_line = parse_console_result(output)
        except ValueError as exc:
            final_result = "NO_VALID_CONSOLE_RESULT"
            output += f"\n[runner] {exc}\n"
            raise RuntimeError(str(exc)) from exc
        final_result = "TEST_" + status
        output += f"\n[runner] transport=PASS console_result={result_line}\n"
        if status != "PASS":
            raise RuntimeError(f"Dreamcast test reported {result_line}")
        metadata = {
            "console_revision": args.console_revision if args.console_revision is not None else config.get("console_revision", ""),
            "adapter": args.adapter if args.adapter is not None else config.get("adapter", ""),
            "host_interface": args.host_interface if args.host_interface is not None else config.get("host_interface", ""),
            "address_or_device": ip if transport_kind == "ip" else port,
            "serial_baud": baud if transport_kind == "serial" else None,
        }
        write_manifest(args.elf, manifest_path, transport=transport_kind,
                       result=final_result, metadata=metadata)
        return 0
    except (OSError, ValueError, TransportError, RuntimeError) as exc:
        output += f"\n[runner] ERROR: {exc}\n"
        print(f"deployment/test failed: {exc}", file=sys.stderr)
        try:
            if args.elf.is_file():
                metadata = {
                    "console_revision": args.console_revision or "",
                    "adapter": args.adapter or "",
                    "host_interface": args.host_interface or "",
                    "address_or_device": (args.console_ip or "") if transport_kind == "ip" else (args.serial_port or ""),
                }
                write_manifest(args.elf, manifest_path, transport=transport_kind,
                               result=final_result, metadata=metadata)
        except OSError as manifest_error:
            output += f"\n[runner] manifest error: {manifest_error}\n"
    finally:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(output, encoding="utf-8")
        except OSError as log_error:
            print(f"could not write deployment log {log_path}: {log_error}", file=sys.stderr)
            return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
