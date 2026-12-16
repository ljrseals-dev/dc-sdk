#!/usr/bin/env python3
"""
Convert a Hugging Face Llama safetensors checkpoint to the passive DCM1 FP32
container consumed by dc::ml::load_llama32_dcm1.

No pickle/PyTorch deserialization, dynamic code, network access, or model hooks.
Supports unquantized F32/F16/BF16 safetensors, including indexed shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, Tuple

HEADER_SIZE = 136
MAX_HEADER = 64 * 1024 * 1024
MAX_SOURCE_FILE = 2 * 1024 * 1024 * 1024
ARCH_DECODER_ONLY = 1
DTYPE_FP32 = 1
CONVERTER_VERSION = "0.2.0"


def fail(message: str) -> None:
    raise ValueError(message)


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > MAX_HEADER:
        fail(f"metadata file exceeds {MAX_HEADER} bytes: {path.name}")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_json_object)
    if not isinstance(value, dict):
        fail(f"expected JSON object: {path.name}")
    return value


def parse_safetensors(path: Path) -> Dict[str, Tuple[str, Tuple[int, ...], bytes]]:
    size = path.stat().st_size
    if size < 8:
        fail(f"truncated safetensors file: {path}")
    if size > MAX_SOURCE_FILE:
        fail(f"safetensors source exceeds {MAX_SOURCE_FILE} bytes: {path}")
    with path.open("rb") as stream:
        prefix = stream.read(8)
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size == 0 or header_size > MAX_HEADER or header_size > size - 8:
            fail(f"invalid safetensors header length: {path}")
        header_raw = stream.read(header_size)
        header = json.loads(header_raw.decode("utf-8"), object_pairs_hook=unique_json_object)
        if not isinstance(header, dict):
            fail("safetensors header must be an object")
        data_start = 8 + header_size
        data_size = size - data_start
        tensors = {}
        ranges = []
        for name, item in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(name, str) or not name or not isinstance(item, dict):
                fail("malformed safetensors tensor entry")
            dtype = item.get("dtype")
            shape = item.get("shape")
            offsets = item.get("data_offsets")
            if dtype not in ("F32", "F16", "BF16"):
                fail(f"unsupported safetensors dtype for {name}: {dtype}")
            if not isinstance(shape, list) or not shape or len(shape) > 8:
                fail(f"invalid tensor rank: {name}")
            count = 1
            for dim in shape:
                if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                    fail(f"invalid tensor dimension: {name}")
                count *= dim
                if count > (1 << 63) - 1:
                    fail(f"tensor element count overflow: {name}")
            width = 4 if dtype == "F32" else 2
            if count > ((1 << 63) - 1) // width:
                fail(f"tensor byte count overflow: {name}")
            if (not isinstance(offsets, list) or len(offsets) != 2 or
                    any(not isinstance(x, int) or isinstance(x, bool) for x in offsets)):
                fail(f"invalid tensor offsets: {name}")
            start, end = offsets
            if start < 0 or end < start or end > data_size or end - start != count * width:
                fail(f"tensor byte range mismatch: {name}")
            ranges.append((start, end, name))
            stream.seek(data_start + start)
            payload = stream.read(end - start)
            if len(payload) != end - start:
                fail(f"truncated tensor data: {name}")
            tensors[name] = (dtype, tuple(shape), payload)
        ranges.sort()
        previous_end = 0
        for start, end, name in ranges:
            if start < previous_end:
                fail(f"overlapping safetensors data range: {name}")
            previous_end = end
        return tensors


def discover_tensors(source: Path) -> Tuple[dict, dict, list]:
    if source.is_dir():
        config_path = source / "config.json"
        index_path = source / "model.safetensors.index.json"
        single_path = source / "model.safetensors"
    else:
        single_path = source
        config_path = source.parent / "config.json"
        index_path = source.parent / "model.safetensors.index.json"
    config = read_json(config_path)
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            fail("safetensors index has no valid weight_map")
        if any(not isinstance(x, str) for x in weight_map.values()):
            fail("invalid shard filename in index")
        shard_names = sorted(set(weight_map.values()))
        if any(Path(x).name != x for x in shard_names):
            fail("unsafe shard filename in index")
        tensors = {}
        for shard in shard_names:
            shard_path = config_path.parent / shard
            if shard_path.resolve().parent != config_path.parent.resolve():
                fail("shard path escapes checkpoint directory")
            for name, value in parse_safetensors(shard_path).items():
                if name in tensors:
                    fail(f"duplicate tensor across shards: {name}")
                if weight_map.get(name) != shard:
                    fail(f"index/shard disagreement for tensor: {name}")
                tensors[name] = value
        if set(weight_map) != set(tensors):
            fail("index references missing tensors or omits shard tensors")
        source_files = [config_path, index_path] + [config_path.parent / x for x in shard_names]
        if sum(path.stat().st_size for path in source_files) > MAX_SOURCE_FILE:
            fail(f"checkpoint source set exceeds {MAX_SOURCE_FILE} bytes")
    else:
        if not single_path.is_file():
            fail("expected model.safetensors or model.safetensors.index.json")
        tensors = parse_safetensors(single_path)
        source_files = [config_path, single_path]
    return config, tensors, source_files


def source_name(name: str) -> str:
    if name.startswith("model."):
        name = name[len("model."):]
    fixed = {
        "embed_tokens.weight": "embed_tokens.weight",
        "norm.weight": "norm.weight",
        "lm_head.weight": "lm_head.weight",
    }
    if name in fixed:
        return fixed[name]
    prefix = "layers."
    if not name.startswith(prefix):
        fail(f"unexpected checkpoint tensor: {name}")
    tail = name[len(prefix):]
    parts = tail.split(".", 1)
    if len(parts) != 2 or not parts[0].isdigit():
        fail(f"unexpected layer tensor name: {name}")
    layer, suffix = parts
    mapping = {
        "input_layernorm.weight": "input_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
        "self_attn.q_proj.weight": "attn.q_proj.weight",
        "self_attn.k_proj.weight": "attn.k_proj.weight",
        "self_attn.v_proj.weight": "attn.v_proj.weight",
        "self_attn.o_proj.weight": "attn.o_proj.weight",
        "mlp.gate_proj.weight": "mlp.gate_proj.weight",
        "mlp.up_proj.weight": "mlp.up_proj.weight",
        "mlp.down_proj.weight": "mlp.down_proj.weight",
    }
    if suffix not in mapping:
        fail(f"unsupported Llama tensor variant: {name}")
    return f"layers.{layer}.{mapping[suffix]}"


def f32_payload(dtype: str, shape: Tuple[int, ...], raw: bytes, name: str) -> bytes:
    count = math.prod(shape)
    out = bytearray(count * 4)
    if dtype == "F32":
        for offset in range(0, len(raw), 4):
            value = struct.unpack_from("<f", raw, offset)[0]
            if not math.isfinite(value):
                fail(f"non-finite weight: {name}")
            struct.pack_into("<f", out, offset, value)
    else:
        for i in range(count):
            bits = struct.unpack_from("<H", raw, i * 2)[0]
            if dtype == "F16":
                value = struct.unpack("<e", raw[i * 2:i * 2 + 2])[0]
            else:
                value = struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            if not math.isfinite(value):
                fail(f"non-finite weight: {name}")
            struct.pack_into("<f", out, i * 4, value)
    return bytes(out)


def align16(value: int) -> int:
    if value > (1 << 63) - 16:
        fail("container offset overflow")
    return (value + 15) & ~15


def expected_shapes(config: dict) -> Tuple[dict, dict]:
    if config.get("model_type") != "llama":
        fail("only model_type=llama is supported")
    if config.get("hidden_act", "silu") not in ("silu", "swish"):
        fail("only SiLU/SwiGLU activation is supported")
    if config.get("tie_word_embeddings") is not True:
        fail("only explicitly tied embedding/output checkpoints are supported")
    if config.get("attention_bias", False) or config.get("mlp_bias", False):
        fail("attention/MLP bias variants are unsupported")
    if config.get("rope_scaling") not in (None, {}):
        fail("RoPE scaling variants are unsupported")
    layers = config.get("num_hidden_layers")
    hidden = config.get("hidden_size")
    vocab = config.get("vocab_size")
    context = config.get("max_position_embeddings")
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads", heads)
    ff = config.get("intermediate_size")
    if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0
           for x in (layers, hidden, vocab, context, heads, kv_heads, ff)):
        fail("missing or invalid Llama architecture dimensions")
    if layers < 5 or layers > (65535 - 3) // 9 or hidden % heads or heads % kv_heads:
        fail("unsupported layer count or head dimensions")
    head_dim = hidden // heads
    if config.get("head_dim", head_dim) != head_dim:
        fail("explicit head_dim conflicts with hidden_size / num_attention_heads")
    if config.get("sliding_window") not in (None, 0):
        fail("sliding-window attention is unsupported")
    if head_dim % 2:
        fail("RoPE requires an even head dimension")
    eps = config.get("rms_norm_eps")
    theta = config.get("rope_theta", 10000.0)
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        fail("invalid rms_norm_eps")
    if not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0:
        fail("invalid rope_theta")
    kv_width = kv_heads * head_dim
    shapes = {
        "embed_tokens.weight": (vocab, hidden),
        "lm_head.weight": (vocab, hidden),
        "norm.weight": (hidden,),
    }
    for i in range(layers):
        p = f"layers.{i}."
        shapes[p + "input_layernorm.weight"] = (hidden,)
        shapes[p + "attn.q_proj.weight"] = (hidden, hidden)
        shapes[p + "attn.k_proj.weight"] = (kv_width, hidden)
        shapes[p + "attn.v_proj.weight"] = (kv_width, hidden)
        shapes[p + "attn.o_proj.weight"] = (hidden, hidden)
        shapes[p + "post_attention_layernorm.weight"] = (hidden,)
        shapes[p + "mlp.gate_proj.weight"] = (ff, hidden)
        shapes[p + "mlp.up_proj.weight"] = (ff, hidden)
        shapes[p + "mlp.down_proj.weight"] = (hidden, ff)
    metadata = (layers, hidden, vocab, context, heads, kv_heads, ff, float(eps), float(theta))
    return shapes, metadata


def verify_dcm1_round_trip(data: bytes, shapes: dict, metadata: tuple) -> None:
    """Re-parse the emitted DCM1 header/manifest and verify all ranges and hashes."""
    if len(data) < HEADER_SIZE or data[:4] != b"DCM1":
        fail("DCM1 round-trip verification: invalid or truncated header")
    version, header_size = struct.unpack_from("<HH", data, 4)
    if version != 1 or header_size != HEADER_SIZE:
        fail("DCM1 round-trip verification: unsupported header")
    architecture, count = struct.unpack_from("<II", data, 8)
    manifest_offset, manifest_length = struct.unpack_from("<QQ", data, 16)
    payload_offset, payload_length = struct.unpack_from("<QQ", data, 32)
    if architecture != ARCH_DECODER_ONLY or count != len(shapes):
        fail("DCM1 round-trip verification: architecture/tensor count mismatch")
    if (manifest_offset != HEADER_SIZE or manifest_offset + manifest_length > payload_offset or
            payload_offset % 16 or payload_offset + payload_length != len(data)):
        fail("DCM1 round-trip verification: invalid section bounds")
    digest = hashlib.sha256(data[payload_offset:]).digest()
    if digest != data[48:80]:
        fail("DCM1 round-trip verification: payload SHA-256 mismatch")
    layers, hidden, vocab, context, heads, kv_heads, ff, eps, theta = metadata
    got = struct.unpack_from("<II", data, 80) + struct.unpack_from("<IIII", data, 88)
    tail = struct.unpack_from("<III", data, 104)
    got_eps, got_theta = struct.unpack_from("<ff", data, 120)
    if got != (layers, hidden, vocab, context, heads, kv_heads) or tail != (ff, 1, 1):
        fail("DCM1 round-trip verification: model metadata mismatch")
    if struct.pack("<f", got_eps) != struct.pack("<f", eps) or struct.pack("<f", got_theta) != struct.pack("<f", theta):
        fail("DCM1 round-trip verification: numeric metadata mismatch")
    p = manifest_offset
    end = manifest_offset + manifest_length
    seen = set()
    ranges = []
    for _ in range(count):
        if p > end or end - p < 4:
            fail("DCM1 round-trip verification: truncated tensor record")
        name_len, dtype, rank = struct.unpack_from("<HBB", data, p)
        p += 4
        if not name_len or not rank or rank > 8 or end - p < rank * 4 + 16 + name_len:
            fail("DCM1 round-trip verification: invalid tensor record")
        dims = struct.unpack_from("<" + "I" * rank, data, p)
        p += rank * 4
        offset, length = struct.unpack_from("<QQ", data, p)
        p += 16
        try:
            name = data[p:p + name_len].decode("utf-8")
        except UnicodeDecodeError:
            fail("DCM1 round-trip verification: invalid tensor name encoding")
        p += name_len
        if name in seen or name not in shapes or tuple(dims) != tuple(shapes[name]):
            fail("DCM1 round-trip verification: duplicate, unexpected, or mismatched tensor")
        expected_length = math.prod(dims) * 4
        if dtype != DTYPE_FP32 or length != expected_length or offset % 16 or offset > payload_length or length > payload_length - offset:
            fail("DCM1 round-trip verification: tensor dtype, length, or range mismatch")
        seen.add(name)
        ranges.append((offset, offset + length))
    if p != end or seen != set(shapes):
        fail("DCM1 round-trip verification: incomplete tensor manifest")
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            fail("DCM1 round-trip verification: overlapping tensor payloads")


def convert(source: Path, output: Path, source_id: str, max_bytes: int) -> dict:
    if not source_id or not source_id.strip():
        fail("source_id must identify the exact source model and revision")
    config, source_tensors, source_files = discover_tensors(source)
    output_resolved = output.resolve()
    if output_resolved in {path.resolve() for path in source_files}:
        fail("output path must not overwrite a source checkpoint file")
    report_path = output.with_suffix(output.suffix + ".report.json")
    if output.exists() or report_path.exists():
        fail("output or conversion report already exists; choose a new path")
    shapes, meta = expected_shapes(config)
    mapped = {}
    for original, value in source_tensors.items():
        name = source_name(original)
        if name in mapped:
            fail(f"duplicate mapped tensor name: {name}")
        mapped[name] = value
    # Safetensors commonly omits the duplicate lm_head tensor for tied weights.
    tied_materialized = False
    if "lm_head.weight" not in mapped and config.get("tie_word_embeddings") is True:
        if "embed_tokens.weight" not in mapped:
            fail("missing tied embedding tensor")
        mapped["lm_head.weight"] = mapped["embed_tokens.weight"]
        tied_materialized = True
    if set(mapped) != set(shapes):
        missing = sorted(set(shapes) - set(mapped))
        extra = sorted(set(mapped) - set(shapes))
        fail(f"tensor set mismatch; missing={missing[:8]} extra={extra[:8]}")
    estimated_payload = 0
    for name, shape in shapes.items():
        dtype, actual_shape, raw = mapped[name]
        if actual_shape != shape:
            fail(f"shape mismatch for {name}: got {actual_shape}, expected {shape}")
        tensor_bytes = math.prod(shape) * 4
        estimated_payload = align16(estimated_payload) + tensor_bytes
        if estimated_payload > max_bytes:
            fail(f"converted payload exceeds configured limit ({max_bytes} bytes)")
    names = sorted(shapes)
    if len(names) > 65535:
        fail("DCM1 tensor count exceeds the parser limit")
    manifest_size = sum(4 + len(shape) * 4 + 16 + len(name.encode("utf-8"))
                        for name, shape in shapes.items())
    estimated_file_size = align16(HEADER_SIZE + manifest_size) + estimated_payload
    if estimated_file_size > max_bytes:
        fail(f"converted artifact exceeds configured limit ({max_bytes} bytes)")
    if any(dim > 0xFFFFFFFF for shape in shapes.values() for dim in shape):
        fail("tensor dimension exceeds DCM1 uint32 range")
    manifest = bytearray()
    payload = bytearray()
    embedding_copy = None
    for name in names:
        dtype, shape, raw = mapped[name]
        data = f32_payload(dtype, shape, raw, name)
        if name == "embed_tokens.weight":
            embedding_copy = data
        elif name == "lm_head.weight" and data != embedding_copy:
            fail("tied embedding and output tensors are not identical")
        encoded = name.encode("utf-8")
        if not encoded or len(encoded) > 65535:
            fail(f"invalid tensor name length: {name}")
        while len(payload) % 16:
            payload.append(0)
        offset = len(payload)
        payload.extend(data)
        dims = shapes[name]
        if len(dims) > 8:
            fail(f"unsupported tensor rank: {name}")
        manifest.extend(struct.pack("<HBB", len(encoded), DTYPE_FP32, len(dims)))
        manifest.extend(struct.pack("<" + "I" * len(dims), *dims))
        manifest.extend(struct.pack("<QQ", offset, len(data)))
        manifest.extend(encoded)
    payload_offset = align16(HEADER_SIZE + len(manifest))
    file_bytes = bytearray(payload_offset + len(payload))
    file_bytes[:4] = b"DCM1"
    struct.pack_into("<HHIIQQ", file_bytes, 4, 1, HEADER_SIZE, ARCH_DECODER_ONLY,
                     len(names), HEADER_SIZE, len(manifest))
    struct.pack_into("<QQ", file_bytes, 32, payload_offset, len(payload))
    file_bytes[80:88] = struct.pack("<II", meta[0], meta[1])
    file_bytes[88:104] = struct.pack("<IIII", meta[2], meta[3], meta[4], meta[5])
    struct.pack_into("<III", file_bytes, 104, meta[6], 1, 1)
    struct.pack_into("<ff", file_bytes, 120, meta[7], meta[8])
    file_bytes[HEADER_SIZE:HEADER_SIZE + len(manifest)] = manifest
    file_bytes[payload_offset:] = payload
    file_bytes[48:80] = hashlib.sha256(payload).digest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(file_bytes)
    verify_dcm1_round_trip(output.read_bytes(), shapes, meta)
    source_hashes = {}
    for path in source_files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        source_hashes[path.name] = digest.hexdigest()
    report = {
        "format": "DCM1",
        "format_version": 1,
        "source_id": source_id,
        "source_model_type": config["model_type"],
        "source_files_sha256": source_hashes,
        "config_sha256": next(hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files if path.name == "config.json"),
        "converter_version": CONVERTER_VERSION,
        "converter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "conversion_parameters": {
            "max_output_bytes": max_bytes,
            "output_dtype": "FP32",
            "source_dtype_policy": ["F32", "F16", "BF16"],
            "quantization": "none",
            "verify_dcm1_round_trip": True,
        },
        "round_trip_verification": "PASS",
        "artifact": str(output),
        "artifact_size_bytes": len(file_bytes),
        "artifact_sha256": hashlib.sha256(file_bytes).hexdigest(),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "architecture": {
            "layers": meta[0], "hidden_size": meta[1], "vocab_size": meta[2],
            "context_length": meta[3], "attention_heads": meta[4],
            "key_value_heads": meta[5], "head_dim": meta[1] // meta[4],
            "feed_forward_size": meta[6], "normalization": "RMSNorm",
            "position_encoding": "RoPE", "rope_theta": meta[8],
            "norm_epsilon": meta[7], "activation": "SwiGLU",
            "weight_precision": "FP32", "tied_embeddings": True,
        },
        "tensor_count": len(names),
        "source_dtypes": sorted({value[0] for value in source_tensors.values()}),
        "tied_output_materialized_from_embedding": tied_materialized,
        "quantization": "none",
        "conversion": "F32/F16/BF16 -> FP32; no quantization",
        "validation": "shape, tensor-set, finite-value, tied-weight, offsets and SHA-256 checks",
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="model directory or a single .safetensors file")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-id", required=True,
                        help="exact upstream model ID/revision or local provenance label")
    parser.add_argument("--max-output-bytes", type=int, default=512 * 1024 * 1024)
    args = parser.parse_args()
    if args.max_output_bytes <= 0 or args.max_output_bytes > MAX_SOURCE_FILE:
        parser.error("--max-output-bytes must be between 1 and 2 GiB")
    try:
        report = convert(args.source, args.output, args.source_id, args.max_output_bytes)
    except (OSError, ValueError, KeyError, struct.error, json.JSONDecodeError) as exc:
        print(f"conversion rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
