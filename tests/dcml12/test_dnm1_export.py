import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
from tools.dcml12.agents import ActorCritic
from tools.dcml12.export.dnm1 import encode_policy, export_checkpoint
from tools.dcml12.export.embed import embed


class DNM1ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("cc")
        if compiler is None:
            raise unittest.SkipTest("C11 compiler unavailable")
        cls.temp = tempfile.TemporaryDirectory()
        cls.runner = Path(cls.temp.name) / "dnm1-runner"
        cls.sanitized_runner = Path(cls.temp.name) / "dnm1-runner-sanitized"
        sources = [
            "-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-pedantic", "-I", str(ROOT / "include"),
            str(ROOT / "tests/dcml12/dnm1_runner.c"),
            str(ROOT / "src/ml/dcml12_model.c"), "-lm",
        ]
        for output, sanitizer_flags in (
            (cls.runner, []),
            (cls.sanitized_runner, ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
        ):
            built = subprocess.run([compiler, *sources, *sanitizer_flags, "-o", str(output)],
                                   cwd=ROOT, capture_output=True, text=True)
            if built.returncode != 0:
                raise RuntimeError(built.stdout + built.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def _policy_state(self):
        policy = ActorCritic(seed=7)
        state = policy.state_dict()
        for name in ("w1", "b1", "wa", "ba"):
            state["params"][name] = np.zeros_like(np.asarray(state["params"][name])).tolist()
        state["params"]["ba"] = [0.0, 0.0, 0.0, 1.0, 0.0]
        return state

    def test_export_and_actual_c_loader_inference(self):
        policy_state = self._policy_state()
        encoded = encode_policy(policy_state)
        self.assertEqual(encoded[:4], b"DNM1")
        self.assertEqual(len(encoded), 1588)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            model_path = Path(directory) / "policy.dnm1"
            checkpoint.write_text(json.dumps({
                "format": "DCML12-JSON-CHECKPOINT-1",
                "policy": policy_state,
                "metadata": {"seed": 7},
            }))
            result = export_checkpoint(checkpoint, model_path)
            self.assertEqual(result["format"], "DNM1")
            self.assertEqual(model_path.read_bytes(), encoded)
            for runner in (self.runner, self.sanitized_runner):
                run = subprocess.run([str(runner), str(model_path)],
                                     cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                action = int(run.stdout.split()[0])
                self.assertEqual(action, 3)

    def test_corrupt_payload_rejected_by_c_loader(self):
        policy_state = self._policy_state()
        encoded = bytearray(encode_policy(policy_state))
        encoded[-1] ^= 0x01
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "bad.dnm1"
            model_path.write_bytes(encoded)
            for runner in (self.runner, self.sanitized_runner):
                run = subprocess.run([str(runner), str(model_path)],
                                     cwd=ROOT, capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
