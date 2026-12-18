"""Contract tests for the DC-ML-12 build entry point."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "dcml12-build.sh"


class BuildOrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        scripts = self.workspace / "scripts"
        scripts.mkdir()
        self.script = scripts / "dcml12-build.sh"
        shutil.copy2(SCRIPT, self.script)
        self.script.chmod(0o755)

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, *args):
        return subprocess.run(
            [str(self.script), *args], cwd=self.workspace, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )

    def test_bash_syntax(self):
        result = subprocess.run(["bash", "-n", str(SCRIPT)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 0)

    def test_help(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--full", result.stdout)
        self.assertIn("--offline", result.stdout)

    def test_unknown_option_rejected(self):
        result = self.run_script("--not-a-real-option")
        self.assertEqual(result.returncode, 2)

    def test_offline_dependency_install_is_refused(self):
        result = self.run_script("--offline", "--install-dependencies")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("offline", result.stdout.lower())

    def test_build_actions_are_documented(self):
        result = self.run_script("--help")
        for option in (
            "--check-dependencies", "--bootstrap-toolchain", "--build-kos",
            "--build-original", "--build-neural", "--test", "--sanitize",
            "--evaluate", "--emulate", "--package",
        ):
            self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
