import json

MAX_BYTES = 16 * 1024 * 1024


def load_dataset(path):
    with open(path, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("dataset exceeds 16 MiB")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON") from exc
    if not isinstance(obj, dict) or obj.get("format") != "DC-ML-LOGIC-DATASET-1":
        raise ValueError("unsupported dataset format")
    input_width = obj.get("input_width")
    output_width = obj.get("output_width")
    if (type(input_width) is not int or not 1 <= input_width <= 3
            or type(output_width) is not int or not 1 <= output_width <= 32):
        raise ValueError("width outside supported limits")

    metadata = obj.get("metadata", {})
    if (not isinstance(metadata, dict)
            or any(not isinstance(key, str)
                   or not isinstance(value, (str, int, float, bool))
                   for key, value in metadata.items())):
        raise ValueError("metadata must contain scalar values")

    provenance = obj.get("provenance")
    if (not isinstance(provenance, dict)
            or provenance.get("kind") not in ("synthetic", "external")
            or not isinstance(provenance.get("generator"), str)
            or not provenance["generator"]):
        raise ValueError("provenance must identify synthetic or external origin")
    if provenance["kind"] == "synthetic" and provenance.get("external_source") is not None:
        raise ValueError("synthetic datasets cannot claim an external source")
    if provenance["kind"] == "external" and not isinstance(provenance.get("external_source"), str):
        raise ValueError("external datasets must name their source")

    samples = obj.get("samples")
    if not isinstance(samples, list) or not samples or len(samples) > 1000000:
        raise ValueError("samples must be non-empty and bounded")
    clean = []
    seen_inputs = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict) or "input" not in sample or "output" not in sample:
            raise ValueError(f"sample {index}: missing input/output")
        inputs, outputs = sample["input"], sample["output"]
        if (not isinstance(inputs, list) or len(inputs) != input_width
                or any(type(value) is not int or value not in (0, 1) for value in inputs)):
            raise ValueError(f"sample {index}: invalid input")
        if (not isinstance(outputs, list) or len(outputs) != output_width
                or any(type(value) is not int or value not in (0, 1) for value in outputs)):
            raise ValueError(f"sample {index}: invalid output")
        if "label" in sample and not isinstance(sample["label"], (str, int, float, bool)):
            raise ValueError(f"sample {index}: invalid label")
        key = tuple(inputs)
        if key in seen_inputs:
            raise ValueError(f"sample {index}: duplicate input vector")
        seen_inputs.add(key)
        clean.append((key, tuple(outputs)))

    validation = obj.get("validation")
    if (not isinstance(validation, dict)
            or not isinstance(validation.get("method"), str)
            or type(validation.get("exhaustive")) is not bool
            or type(validation.get("unique_input_vectors")) is not bool
            or type(validation.get("sample_count")) is not int):
        raise ValueError("validation must declare method, exhaustive, uniqueness and sample_count")
    if validation["sample_count"] != len(clean):
        raise ValueError("validation sample_count does not match samples")
    if validation["unique_input_vectors"] and len(seen_inputs) != len(clean):
        raise ValueError("dataset input vectors are not unique")
    if validation["exhaustive"]:
        expected = {
            tuple((value >> bit) & 1 for bit in range(input_width))
            for value in range(1 << input_width)
        }
        if seen_inputs != expected:
            raise ValueError("exhaustive dataset does not cover the complete input truth table")

    return {
        "input_width": input_width,
        "output_width": output_width,
        "samples": clean,
        "metadata": metadata,
        "provenance": provenance,
        "validation": validation,
    }
