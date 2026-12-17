import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from tools.logic.dataset import load_dataset
from tools.logic.optimizer import fit
from tools.logic.export import encode


class NativeCParityTests(unittest.TestCase):
    def test_every_checked_in_dataset_against_native_c_runtime(self):
        with tempfile.TemporaryDirectory(prefix="dcml10-parity-") as temporary:
            temp = Path(temporary)
            executable = temp / "logic_parity"
            compiler = subprocess.run(
                ["cc", "--version"], cwd=ROOT, text=True, capture_output=True
            )
            self.assertEqual(compiler.returncode, 0, compiler.stdout + compiler.stderr)
            compiler_version = compiler.stdout.splitlines()[0] if compiler.stdout else compiler.stderr.splitlines()[0]
            print("DC-ML-10-R3 C compiler:", compiler_version)
            compile_command = [
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-pedantic", "-I", str(ROOT / "include"),
                str(ROOT / "tests/ml/logic_parity.c"),
                str(ROOT / "src/ml/logic.c"),
                str(ROOT / "src/ml/logic_model.c"),
                str(ROOT / "src/ml/logic_dcm1.c"),
                "-o", str(executable),
            ]
            compiled = subprocess.run(
                compile_command, cwd=ROOT, text=True, capture_output=True
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)

            sanitized_executable = temp / "logic_parity_sanitized"
            sanitizer_command = list(compile_command)
            sanitizer_command[2] = "-O1"
            sanitizer_command[3:3] = [
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer"
            ]
            sanitizer_command[-1] = str(sanitized_executable)
            sanitized_build = subprocess.run(
                sanitizer_command, cwd=ROOT, text=True, capture_output=True
            )
            self.assertEqual(
                sanitized_build.returncode, 0,
                sanitized_build.stdout + sanitized_build.stderr,
            )

            dataset_paths = sorted((ROOT / "datasets/logic/examples").glob("*.json"))
            self.assertTrue(dataset_paths, "no checked-in logic datasets found")
            total_vectors = 0
            total_matches = 0
            total_mismatches = 0
            for dataset_path in dataset_paths:
                raw_dataset = dataset_path.read_bytes()
                dataset = load_dataset(dataset_path)
                model, _ = fit(
                    dataset, seed=42, validation_fraction=0.2,
                    holdout_fraction=0.2, epochs=100, batch_size=32,
                )
                model_bytes = encode(model)
                model_path = temp / (dataset_path.stem + ".dcm1")
                model_path.write_bytes(model_bytes)
                input_text = "".join(
                    "".join(str(bit) for bit in inputs) + "\n"
                    for inputs, _ in dataset["samples"]
                )
                first = subprocess.run(
                    [str(executable), str(model_path)], input=input_text,
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
                second = subprocess.run(
                    [str(executable), str(model_path)], input=input_text,
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                self.assertEqual(first.stdout, second.stdout, "C runtime is not deterministic")
                if dataset_path.stem == "multi_output":
                    sanitizer_env = os.environ.copy()
                    sanitizer_env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
                    sanitizer_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                    sanitized = subprocess.run(
                        [str(sanitized_executable), str(model_path)],
                        input=input_text, cwd=ROOT, text=True,
                        capture_output=True, env=sanitizer_env,
                    )
                    self.assertEqual(
                        sanitized.returncode, 0,
                        sanitized.stdout + sanitized.stderr,
                    )
                    self.assertEqual(sanitized.stdout, first.stdout)
                    print("DC-ML-10-R3 ASan+UBSan passed:", dataset_path.name)
                c_rows = [line.strip() for line in first.stdout.splitlines()]
                self.assertEqual(len(c_rows), len(dataset["samples"]))
                for (inputs, expected), c_prediction in zip(dataset["samples"], c_rows):
                    python_prediction = "".join(str(bit) for bit in model.evaluate(inputs))
                    self.assertEqual(c_prediction, python_prediction, dataset_path.name)
                    total_vectors += 1
                    total_matches += int(c_prediction == python_prediction)
                    total_mismatches += int(c_prediction != python_prediction)

                print(
                    "DC-ML-10-R3 parity",
                    dataset_path.name,
                    "dataset_sha256=" + hashlib.sha256(raw_dataset).hexdigest(),
                    "model_sha256=" + hashlib.sha256(model_bytes).hexdigest(),
                    "vectors=" + str(len(dataset["samples"])),
                    "matches=" + str(len(dataset["samples"])),
                    "mismatches=0",
                )
            self.assertEqual(total_mismatches, 0)
            self.assertEqual(total_matches, total_vectors)
            print(
                "DC-ML-10-R3 parity total",
                "vectors=" + str(total_vectors),
                "matches=" + str(total_matches),
                "mismatches=" + str(total_mismatches),
            )


if __name__ == "__main__":
    unittest.main()
