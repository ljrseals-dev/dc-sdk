#!/usr/bin/env python3
"""Offline tests for the safe Hugging Face safetensors -> DCM1 converter."""
import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2] / "tools/dcml/convert_hf_llama_safetensors.py"
SPEC = importlib.util.spec_from_file_location("dcml_converter", MODULE)
CONVERTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONVERTER)


def fixture_tensors():
    layers, hidden, vocab, heads, kv_heads, ff = 5, 4, 3, 2, 1, 4
    tensors = {
        "model.embed_tokens.weight": ((vocab, hidden), [0.25] * (vocab * hidden)),
        "lm_head.weight": ((vocab, hidden), [0.25] * (vocab * hidden)),
        "model.norm.weight": ((hidden,), [1.0] * hidden),
    }
    kv_width = kv_heads * (hidden // heads)
    for layer in range(layers):
        p = f"model.layers.{layer}."
        entries = {
            "input_layernorm.weight": ((hidden,), hidden),
            "self_attn.q_proj.weight": ((hidden, hidden), hidden * hidden),
            "self_attn.k_proj.weight": ((kv_width, hidden), kv_width * hidden),
            "self_attn.v_proj.weight": ((kv_width, hidden), kv_width * hidden),
            "self_attn.o_proj.weight": ((hidden, hidden), hidden * hidden),
            "post_attention_layernorm.weight": ((hidden,), hidden),
            "mlp.gate_proj.weight": ((ff, hidden), ff * hidden),
            "mlp.up_proj.weight": ((ff, hidden), ff * hidden),
            "mlp.down_proj.weight": ((hidden, ff), hidden * ff),
        }
        for suffix, (shape, count) in entries.items():
            tensors[p + suffix] = (shape, [0.0] * count)
    return tensors


def write_safetensors(path, tensors):
    header = {}
    payload = bytearray()
    for name, (shape, values) in tensors.items():
        raw = struct.pack("<" + "f" * len(values), *values)
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config = {
            "model_type": "llama", "hidden_act": "silu",
            "tie_word_embeddings": True, "num_hidden_layers": 5,
            "hidden_size": 4, "vocab_size": 3, "max_position_embeddings": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": 4, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        }
        (self.root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        write_safetensors(self.root / "model.safetensors", fixture_tensors())

    def tearDown(self):
        self.tmp.cleanup()

    def test_conversion_emits_valid_dcm1(self):
        output = self.root / "tiny.dcm1"
        report = CONVERTER.convert(self.root, output, "unit-test/fixture@abc123", 1024 * 1024)
        data = output.read_bytes()
        self.assertEqual(data[:4], b"DCM1")
        version, header_size = struct.unpack_from("<HH", data, 4)
        self.assertEqual((version, header_size), (1, 136))
        architecture, count = struct.unpack_from("<II", data, 8)
        manifest_offset, manifest_length = struct.unpack_from("<QQ", data, 16)
        payload_offset, payload_length = struct.unpack_from("<QQ", data, 32)
        self.assertEqual(architecture, 1)
        self.assertEqual(count, 48)
        self.assertEqual(manifest_offset, 136)
        self.assertEqual(payload_offset % 16, 0)
        payload = data[payload_offset:payload_offset + payload_length]
        self.assertEqual(hashlib.sha256(payload).digest(), data[48:80])
        self.assertEqual(report["source_id"], "unit-test/fixture@abc123")
        self.assertEqual(report["converter_version"], CONVERTER.CONVERTER_VERSION)
        self.assertEqual(report["config_sha256"], hashlib.sha256((self.root / "config.json").read_bytes()).hexdigest())
        self.assertEqual(len(report["converter_sha256"]), 64)
        self.assertEqual(report["round_trip_verification"], "PASS")
        self.assertTrue(report["conversion_parameters"]["verify_dcm1_round_trip"])
        self.assertTrue(report["tied_output_materialized_from_embedding"] is False)
        self.assertTrue(output.with_suffix(".dcm1.report.json").is_file())
        self.assertLessEqual(manifest_offset + manifest_length, payload_offset)

    def test_round_trip_verifier_rejects_corrupt_payload(self):
        output = self.root / "roundtrip.dcm1"
        CONVERTER.convert(self.root, output, "unit-test/fixture@abc123", 1024 * 1024)
        data = bytearray(output.read_bytes())
        shapes, metadata = CONVERTER.expected_shapes(json.loads((self.root / "config.json").read_text(encoding="utf-8")))
        CONVERTER.verify_dcm1_round_trip(bytes(data), shapes, metadata)
        payload_offset = struct.unpack_from("<Q", data, 32)[0]
        data[payload_offset] ^= 0x01
        with self.assertRaises(ValueError):
            CONVERTER.verify_dcm1_round_trip(bytes(data), shapes, metadata)

    def test_materializes_omitted_tied_output(self):
        tensors = fixture_tensors()
        del tensors["lm_head.weight"]
        write_safetensors(self.root / "model.safetensors", tensors)
        report = CONVERTER.convert(self.root, self.root / "tied.dcm1", "fixture", 1024 * 1024)
        self.assertTrue(report["tied_output_materialized_from_embedding"])

    def test_rejects_untied_output(self):
        tensors = fixture_tensors()
        shape, values = tensors["lm_head.weight"]
        tensors["lm_head.weight"] = (shape, [0.5] + values[1:])
        write_safetensors(self.root / "model.safetensors", tensors)
        with self.assertRaises(ValueError):
            CONVERTER.convert(self.root, self.root / "untied.dcm1", "fixture", 1024 * 1024)

    def test_preflights_output_size_limit(self):
        output = self.root / "too-large.dcm1"
        with self.assertRaises(ValueError):
            CONVERTER.convert(self.root, output, "fixture", 1)
        self.assertFalse(output.exists())

    def test_rejects_unsupported_activation(self):
        path = self.root / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["hidden_act"] = "gelu"
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaises(ValueError):
            CONVERTER.convert(self.root, self.root / "bad.dcm1", "fixture", 1024 * 1024)

    def test_rejects_shape_mismatch(self):
        tensors = fixture_tensors()
        tensors["model.norm.weight"] = ((5,), [1.0] * 5)
        write_safetensors(self.root / "model.safetensors", tensors)
        with self.assertRaises(ValueError):
            CONVERTER.convert(self.root, self.root / "bad.dcm1", "fixture", 1024 * 1024)

    def test_rejects_pickle_style_input(self):
        with self.assertRaises(ValueError):
            CONVERTER.parse_safetensors(self.root / "config.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
