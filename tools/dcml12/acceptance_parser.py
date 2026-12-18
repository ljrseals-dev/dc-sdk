"""Strict DC-ML-12-R6.2 validation of captured emulator and deployment evidence."""
import argparse
import json
import re
from pathlib import Path

MILESTONE = "DC-ML-12-R6.2"
EXPECTED_MODEL_SHA256 = "13f4516ea350fb8bdba290fd867f286d61ca0a62441f33753b8a07f7295a0b8d"
EXPECTED_FLYCAST_SHA256 = "5b9f8a636a6acb8446bc78fe96650d8cb8233ac9f8ce69665dab3f39a1cbaae1"
EXACT_MARKERS = (
    MILESTONE, "KallistiOS initialized: PASS",
    "SH-4 application initialized: PASS", "SCIF serial output: PASS",
    "DNM1 validation: PASS", f"DNM1 SHA-256: {EXPECTED_MODEL_SHA256}",
    "Neural inference: ACTIVE", "Evaluation environments: 32",
    "DC-ML-12 ACCEPTANCE: PASS",
)
INTEGER_FIELDS = {
    "Completed episodes": r"[0-9]+", "Successful episodes": r"[0-9]+",
    "Failed episodes": r"[0-9]+", "Total reward centi": r"-?[0-9]+",
    "Mean reward centi": r"-?[0-9]+", "Mean episode length": r"[0-9]+ steps",
    "Inference calls": r"[0-9]+", "Environment transitions": r"[0-9]+",
    "Evaluation duration": r"[0-9]+ us",
    "Inference latency mean": r"[0-9]+ us",
    "Inference latency median": r"[0-9]+ us",
    "Inference latency min/max": r"[0-9]+/[0-9]+ us",
    "Inference latency stddev": r"[0-9]+ us",
    "Environment step latency mean": r"[0-9]+ us",
    "Environment step latency median": r"[0-9]+ us",
    "Environment step latency min/max": r"[0-9]+/[0-9]+ us",
    "Environment step latency stddev": r"[0-9]+ us",
}
CRASH = re.compile(
    r"segmentation fault|illegal instruction|emulator crash|fatal error|"
    r"assertion failed|sigsegv|unhandled exception|core dumped", re.I
)


def _read_text(path, label, errors):
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        errors.append(f"missing or empty {label}")
        return None
    try:
        return target.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeError) as exc:
        errors.append(f"cannot read {label}: {exc}")
        return None


def _one(lines, prefix, pattern, errors):
    found = [line[len(prefix):] for line in lines if line.startswith(prefix)]
    if len(found) != 1 or re.fullmatch(pattern, found[0] if found else "") is None:
        errors.append(f"missing, duplicate, or malformed field: {prefix.rstrip()}")
        return None
    return found[0]


def parse(serial_path, emulator_path, exit_code, screenshot_path,
          elf_path, flycast_version_path, flycast_sha256_path, model_sha256_path):
    result = {
        "milestone": MILESTONE, "serial_present": False,
        "scif_initialized": False, "model_valid": False,
        "model_sha256_verified": False, "neural_inference_active": False,
        "completed_episodes": 0, "successful_episodes": 0,
        "failed_episodes": 0, "emulator_crashed": False,
        "flycast_version_verified": False, "flycast_sha256_verified": False,
        "screenshot_verified": False, "elf_verified": False,
        "acceptance": "NOT RUN",
    }
    errors = []
    serial_text = _read_text(serial_path, "serial log", errors)
    emulator_text = _read_text(emulator_path, "emulator log", errors)
    if serial_text is None:
        result["errors"] = errors
        return result, errors
    lines = serial_text.splitlines()
    result["serial_present"] = True

    for marker in EXACT_MARKERS:
        if lines.count(marker) != 1:
            errors.append(f"required marker must occur exactly once: {marker!r}")
    for prefix in (
        "DC-ML-12-R6.", "KallistiOS initialized: ", "SH-4 application initialized: ",
        "SCIF serial output: ", "DNM1 validation: ", "DNM1 SHA-256: ",
        "Neural inference: ", "Evaluation environments: ", "DC-ML-12 ACCEPTANCE: ",
    ):
        actual = [line for line in lines if line.startswith(prefix)]
        allowed = [line for line in EXACT_MARKERS if line.startswith(prefix)]
        if len(actual) != len(allowed) or any(line not in allowed for line in actual):
            errors.append(f"contradictory, unexpected, or duplicate marker: {prefix!r}")

    result["scif_initialized"] = lines.count("SCIF serial output: PASS") == 1
    result["model_valid"] = lines.count("DNM1 validation: PASS") == 1
    result["model_sha256_verified"] = lines.count(
        f"DNM1 SHA-256: {EXPECTED_MODEL_SHA256}"
    ) == 1
    result["neural_inference_active"] = lines.count("Neural inference: ACTIVE") == 1

    values = {}
    for name, pattern in INTEGER_FIELDS.items():
        value = _one(lines, name + ": ", pattern, errors)
        if value is not None:
            values[name] = value
    percentage = _one(lines, "Success percentage: ", r"[0-9]+(?:\.[0-9]{1,3})?%", errors)
    if percentage is not None:
        result["success_percentage"] = float(percentage[:-1])

    def integer(name):
        try:
            return int(values[name].split()[0])
        except (KeyError, ValueError, IndexError):
            return None

    completed, successes, failures = (
        integer("Completed episodes"), integer("Successful episodes"),
        integer("Failed episodes")
    )
    result["completed_episodes"] = completed or 0
    result["successful_episodes"] = successes or 0
    result["failed_episodes"] = failures or 0
    if completed != 32:
        errors.append("completed episode count must equal 32")
    if successes is None or successes < 30:
        errors.append("successful episode count must be at least 30")
    if None not in (completed, successes, failures) and completed != successes + failures:
        errors.append("success and failure counts do not sum to completed episodes")

    calls, transitions = integer("Inference calls"), integer("Environment transitions")
    if calls is None or calls <= 0:
        errors.append("inference calls must be positive")
    if transitions is None or transitions <= 0:
        errors.append("environment transitions must be positive")
    if calls is not None and transitions is not None and calls != transitions:
        errors.append("inference calls and environment transitions must match")
    mean_length = integer("Mean episode length")
    if mean_length is None or mean_length <= 0:
        errors.append("mean episode length must be positive")

    for stem in ("Inference latency", "Environment step latency"):
        try:
            low, high = (int(x) for x in values[stem + " min/max"].split()[0].split("/"))
            median = int(values[stem + " median"].split()[0])
            if low > median or median > high:
                errors.append(f"{stem} min/median/max ordering is invalid")
        except (KeyError, ValueError, IndexError):
            pass
    for name in ("Evaluation duration", "Inference latency mean",
                 "Environment step latency mean"):
        if name in values and int(values[name].split()[0]) <= 0:
            errors.append(f"{name} must be positive")

    if emulator_text is not None:
        result["emulator_crashed"] = bool(CRASH.search(emulator_text))
        if result["emulator_crashed"]:
            errors.append("emulator crash signature detected")

    screenshot = Path(screenshot_path)
    if screenshot.is_file() and screenshot.stat().st_size >= 8:
        result["screenshot_verified"] = screenshot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        if not result["screenshot_verified"]:
            errors.append("screenshot is not a valid PNG")
    else:
        errors.append("missing or empty emulator screenshot")

    elf = Path(elf_path)
    if elf.is_file() and elf.stat().st_size >= 20:
        result["elf_verified"] = elf.read_bytes()[:4] == b"\x7fELF"
        if not result["elf_verified"]:
            errors.append("neural application is not an ELF file")
    else:
        errors.append("missing or empty neural ELF")

    version_text = _read_text(flycast_version_path, "Flycast version evidence", errors)
    if version_text is not None:
        result["flycast_version_verified"] = version_text.strip() == "Flycast v2.7"
        if not result["flycast_version_verified"]:
            errors.append("Flycast version evidence is not exactly v2.7")

    flycast_hash = _read_text(flycast_sha256_path, "Flycast checksum evidence", errors)
    if flycast_hash is not None:
        fields = flycast_hash.strip().split()
        result["flycast_sha256_verified"] = len(fields) >= 2 and fields[0] == EXPECTED_FLYCAST_SHA256
        if not result["flycast_sha256_verified"]:
            errors.append("Flycast AppImage SHA-256 does not match pinned v2.7 binary")

    model_hash = _read_text(model_sha256_path, "model checksum evidence", errors)
    if model_hash is not None:
        fields = model_hash.strip().split()
        if not fields or fields[0] != EXPECTED_MODEL_SHA256:
            errors.append("deployment model SHA-256 does not match trained DNM1 model")

    complete = all(lines.count(marker) == 1 for marker in EXACT_MARKERS)
    if exit_code not in (0, 124):
        errors.append(f"emulator exit code {exit_code} is not accepted")
    if exit_code == 124 and not complete:
        errors.append("timeout occurred before complete application acceptance output")
    if exit_code == 0 and not complete:
        errors.append("emulator exited without complete application acceptance output")

    result["acceptance"] = "PASSED" if not errors else "FAILED"
    result["errors"] = errors
    return result, errors


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--serial", required=True)
    cli.add_argument("--emulator-log", required=True)
    cli.add_argument("--exit-code", required=True, type=int)
    cli.add_argument("--screenshot", required=True)
    cli.add_argument("--elf", required=True)
    cli.add_argument("--flycast-version-file", required=True)
    cli.add_argument("--flycast-sha256-file", required=True)
    cli.add_argument("--model-sha256-file", required=True)
    cli.add_argument("--output", required=True)
    args = cli.parse_args()
    result, errors = parse(
        args.serial, args.emulator_log, args.exit_code, args.screenshot,
        args.elf, args.flycast_version_file, args.flycast_sha256_file,
        args.model_sha256_file,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["acceptance"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
