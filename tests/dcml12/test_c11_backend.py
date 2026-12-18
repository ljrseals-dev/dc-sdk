import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class C11BackendTests(unittest.TestCase):
    def test_portable_c11_navigation(self):
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("C11 compiler unavailable")
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "test-nav"
            command = [
                compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-pedantic", "-I", str(ROOT / "include"),
                str(ROOT / "tests/dcml12/test_c11_backend.c"),
                str(ROOT / "src/ml/dcml12_nav.c"),
                "-o", str(executable),
            ]
            built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            ran = subprocess.run([str(executable)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertIn("C11 navigation tests passed", ran.stdout)


if __name__ == "__main__":
    unittest.main()
