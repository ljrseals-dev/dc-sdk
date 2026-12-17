import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class LogicCliTests(unittest.TestCase):
    def test_requested_xor_artifact_and_tool_commands(self):
        model_path = ROOT / "models/logic/xor.dcm1"
        manifest_path = ROOT / "models/logic/xor.dcm1.manifest.json"
        command = [
            sys.executable, str(ROOT / "tools/logic/train.py"),
            "--dataset", "datasets/logic/examples/xor.json",
            "--epochs", "100", "--batch-size", "32", "--seed", "42",
            "--output", "models/logic/xor.dcm1",
        ]
        try:
            trained = subprocess.run(
                command, cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            self.assertTrue(model_path.is_file())
            self.assertTrue(manifest_path.is_file())
            for module in ("validate", "inspect", "benchmark"):
                args = [
                    sys.executable, "-m", "tools.logic." + module,
                    "--model", "models/logic/xor.dcm1",
                ]
                if module == "benchmark":
                    args.extend(["--iterations", "5"])
                result = subprocess.run(
                    args, cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        finally:
            model_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)

    def test_direct_and_module_invocations_are_equivalent(self):
        dataset = ROOT / "datasets/logic/examples/xor.json"
        with tempfile.TemporaryDirectory(prefix="dcml10-cli-") as temporary:
            temp = Path(temporary)
            direct_model = temp / "direct.dcm1"
            module_model = temp / "module.dcm1"
            common = [
                "--dataset", str(dataset), "--epochs", "100",
                "--batch-size", "32", "--seed", "42",
            ]
            direct = subprocess.run(
                [sys.executable, str(ROOT / "tools/logic/train.py"),
                 *common, "--output", str(direct_model)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(direct.returncode, 0, direct.stdout + direct.stderr)
            module = subprocess.run(
                [sys.executable, "-m", "tools.logic.train",
                 *common, "--output", str(module_model)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(module.returncode, 0, module.stdout + module.stderr)
            self.assertEqual(direct_model.read_bytes(), module_model.read_bytes())
            direct_result = json.loads(direct.stdout)
            module_result = json.loads(module.stdout)
            for key in ("epochs_executed", "training", "validation", "holdout", "best_epoch"):
                self.assertEqual(direct_result[key], module_result[key])

            validate = subprocess.run(
                [sys.executable, "-m", "tools.logic.validate",
                 "--model", str(module_model)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(validate.returncode, 0, validate.stdout + validate.stderr)

            inspect = subprocess.run(
                [sys.executable, "-m", "tools.logic.inspect",
                 "--model", str(module_model)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(inspect.returncode, 0, inspect.stdout + inspect.stderr)
            self.assertEqual(json.loads(inspect.stdout)["inputs"], 3)

            benchmark = subprocess.run(
                [sys.executable, "-m", "tools.logic.benchmark",
                 "--model", str(module_model), "--iterations", "5"],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(benchmark.returncode, 0, benchmark.stdout + benchmark.stderr)
            self.assertIn("host_python_inferences=5", benchmark.stdout)


if __name__ == "__main__":
    unittest.main()
