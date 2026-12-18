import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
from tools.dcml12.simulation import NavigationBatch


class PythonCParityTests(unittest.TestCase):
    def test_transition_kernel_matches_c11(self):
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("C11 compiler unavailable")
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "nav-trace"
            command = [
                compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-pedantic", "-I", str(ROOT / "include"),
                str(ROOT / "tests/dcml12/nav_trace.c"),
                str(ROOT / "src/ml/dcml12_nav.c"), "-o", str(executable),
            ]
            built = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            actions = [3, 3, 1, 3, 1]
            c_run = subprocess.run(
                [str(executable), "1", "1", "4", "3", *map(str, actions)],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(c_run.returncode, 0, c_run.stdout + c_run.stderr)
            c_rows = [tuple(int(v) for v in row.split(","))
                      for row in c_run.stdout.strip().splitlines()]

            env = NavigationBatch(1, seed=42, width=8, max_steps=24,
                                  obstacle_density=0.0)
            env.x[0], env.y[0] = 1, 1
            env.goal_x[0], env.goal_y[0] = 4, 3
            env.obstacles[0].fill(False)
            env.steps[0], env.done[0], env.success[0] = 0, False, False
            py_rows = []
            for action in actions:
                _, reward, done, _ = env.step(np.array([action], dtype=np.int64))
                py_rows.append((int(env.x[0]), int(env.y[0]), int(env.steps[0]),
                                int(env.done[0]), int(round(float(reward[0]) * 100))))
                if done[0]:
                    break
            self.assertEqual(len(c_rows), len(py_rows))
            for c_row, py_row in zip(c_rows, py_rows):
                self.assertEqual(c_row[:4], py_row[:4])
                self.assertAlmostEqual(c_row[4], py_row[4], delta=1)


if __name__ == "__main__":
    unittest.main()
