#!/usr/bin/env python3
"""Explicit dcload-ip and dcload-serial process adapters.

These adapters report transfer/launch completion only. The test runner separately
requires an explicit TEST_PASS/TEST_FAIL line from the console program.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Sequence


class TransportError(RuntimeError):
    """A transport could not launch the ELF or complete its dc-tool command."""


@dataclass(frozen=True)
class TransportResult:
    command: tuple[str, ...]
    returncode: int
    output: str


class DcLoadTransport:
    timeout_seconds: int = 120

    def __init__(self, executable: str, timeout_seconds: int | None = None) -> None:
        self.executable = executable
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout must be positive")
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else self.timeout_seconds

    def command(self, elf: Path) -> Sequence[str]:
        raise NotImplementedError

    def deploy(self, elf: Path) -> TransportResult:
        elf = elf.expanduser().resolve()
        if not elf.is_file():
            raise TransportError(f"ELF does not exist or is not a file: {elf}")
        executable = shutil.which(self.executable)
        if executable is None:
            raise TransportError(f"required transport tool not found: {self.executable}")
        command = tuple(self.command(elf))
        command = (executable, *command[1:])
        try:
            completed = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            raise TransportError(
                f"{self.executable} timed out after {self.timeout_seconds}s\n{output}"
            ) from exc
        except OSError as exc:
            raise TransportError(f"could not execute {self.executable}: {exc}") from exc
        result = TransportResult(command, completed.returncode, completed.stdout or "")
        if completed.returncode != 0:
            raise TransportError(
                f"{self.executable} exited with status {completed.returncode}\n{result.output}"
            )
        return result


class DcLoadIP(DcLoadTransport):
    timeout_seconds = 120

    def __init__(self, console_ip: str, timeout_seconds: int | None = None) -> None:
        if not console_ip.strip():
            raise ValueError("console IP must not be empty")
        self.console_ip = console_ip
        super().__init__("dc-tool-ip", timeout_seconds)

    def command(self, elf: Path) -> Sequence[str]:
        return (self.executable, "-t", self.console_ip, "-x", str(elf))


class DcLoadSerial(DcLoadTransport):
    timeout_seconds = 300

    def __init__(self, port: str, baud: int = 1500000,
                 timeout_seconds: int | None = None) -> None:
        if not port.strip():
            raise ValueError("serial device must not be empty")
        if baud <= 0:
            raise ValueError("serial baud must be positive")
        self.port, self.baud = port, baud
        super().__init__("dc-tool-ser", timeout_seconds)

    def command(self, elf: Path) -> Sequence[str]:
        return (self.executable, "-t", self.port, "-b", str(self.baud), "-x", str(elf))


def make_transport(kind: str, *, console_ip: str = "", port: str = "",
                   baud: int = 1500000, timeout_seconds: int | None = None) -> DcLoadTransport:
    if kind == "ip":
        return DcLoadIP(console_ip, timeout_seconds)
    if kind == "serial":
        return DcLoadSerial(port, baud, timeout_seconds)
    raise ValueError(f"unsupported transport {kind!r}; choose 'ip' or 'serial'")
