"""Strict parser for captured DC-ML-12-R6.1 SCIF and emulator evidence."""
import argparse
import json
import re
from pathlib import Path

EXPECTED = "13f4516ea350fb8bdba290fd867f286d61ca0a62441f33753b8a07f7295a0b8d"
REQUIRED = (
    "DC-ML-12-R6.1", "KallistiOS initialized: PASS",
    "SH-4 application initialized: PASS", "SCIF serial output: PASS",
    "DNM1 validation: PASS", f"DNM1 SHA-256: {EXPECTED}",
    "Neural inference: ACTIVE", "Evaluation environments: 32",
    "Completed episodes: 32", "DC-ML-12 ACCEPTANCE: PASS",
)
PREFIXES = (
    "KallistiOS initialized: ", "SH-4 application initialized: ",
    "SCIF serial output: ", "DNM1 validation: ", "DNM1 SHA-256: ",
    "Neural inference: ", "Evaluation environments: ",
    "DC-ML-12 ACCEPTANCE: ",
)
CRASH = re.compile(
    r"segmentation fault|illegal instruction|emulator crash|fatal error|"
    r"assertion failed|sigsegv|unhandled exception", re.I
)

def parse(serial_path, emulator_path, exit_code):
    result = {
        "milestone": "DC-ML-12-R6.1", "serial_present": False,
        "scif_initialized": False, "model_valid": False,
        "model_sha256_verified": False, "neural_inference_active": False,
        "completed_episodes": 0, "successful_episodes": 0,
        "emulator_crashed": False, "acceptance": "NOT RUN",
    }
    errors = []
    serial = Path(serial_path)
    emulator = Path(emulator_path)
    if not serial.is_file() or serial.stat().st_size == 0:
        return result, ["missing or empty serial log"]
    lines = serial.read_text(encoding="utf-8", errors="strict").splitlines()
    result["serial_present"] = True
    for marker in REQUIRED:
        if lines.count(marker) != 1:
            errors.append(f"required marker must occur exactly once: {marker!r}")
    for prefix in PREFIXES:
        values = [line for line in lines if line.startswith(prefix)]
        allowed = [line for line in REQUIRED if line.startswith(prefix)]
        if len(values) != len(allowed) or any(line not in allowed for line in values):
            errors.append(f"contradictory or duplicate marker: {prefix!r}")
    result["scif_initialized"] = lines.count("SCIF serial output: PASS") == 1
    result["model_valid"] = lines.count("DNM1 validation: PASS") == 1
    result["model_sha256_verified"] = lines.count(f"DNM1 SHA-256: {EXPECTED}") == 1
    result["neural_inference_active"] = lines.count("Neural inference: ACTIVE") == 1

    def integer(prefix):
        values = [line for line in lines if line.startswith(prefix)]
        if len(values) != 1:
            errors.append(f"expected exactly one {prefix.strip()} field")
            return None
        match = re.fullmatch(re.escape(prefix) + r"([0-9]+)", values[0])
        if not match:
            errors.append(f"malformed integer field: {values[0]!r}")
            return None
        return int(match.group(1))

    completed = integer("Completed episodes: ")
    successes = integer("Successful episodes: ")
    failures = integer("Failed episodes: ")
    if completed is not None:
        result["completed_episodes"] = completed
    if successes is not None:
        result["successful_episodes"] = successes
    if completed != 32:
        errors.append("completed episode count must equal 32")
    if successes is None or successes < 30:
        errors.append("successful episode count must be at least 30")
    if None not in (completed, successes, failures) and completed != successes + failures:
        errors.append("success and failure counts do not sum to completed episodes")

    for prefix in (
        "Evaluation duration: ", "Inference latency mean: ",
        "Environment step latency mean: ",
    ):
        values = [line for line in lines if line.startswith(prefix)]
        if len(values) != 1 or not re.fullmatch(re.escape(prefix) + r"[0-9]+ us", values[0]):
            errors.append(f"missing, duplicate, or malformed metric: {prefix.strip()}")

    if not emulator.is_file() or emulator.stat().st_size == 0:
        errors.append("missing or empty emulator log")
    else:
        emulator_text = emulator.read_text(encoding="utf-8", errors="replace")
        result["emulator_crashed"] = bool(CRASH.search(emulator_text))
        if result["emulator_crashed"]:
            errors.append("emulator crash signature detected")

    complete = all(lines.count(marker) == 1 for marker in REQUIRED)
    if exit_code not in (0, 124):
        errors.append(f"emulator exit code {exit_code} is not accepted")
    if exit_code == 124 and not complete:
        errors.append("timeout occurred before complete application acceptance output")
    result["acceptance"] = "PASSED" if not errors else "FAILED"
    return result, errors

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--emulator-log", required=True)
    parser.add_argument("--exit-code", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result, errors = parse(args.serial, args.emulator_log, args.exit_code)
    result["errors"] = errors
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["acceptance"] == "PASSED" else 1

if __name__ == "__main__":
    raise SystemExit(main())
