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


def obstacle_bits(array):
    return "".join(str(int(value)) for value in array.reshape(-1))


class PythonCParityTests(unittest.TestCase):
    def test_initialization_reset_and_transition_kernel_match_c11(self):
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
            c_lines = c_run.stdout.strip().splitlines()

            env = NavigationBatch(1, seed=42, width=8, max_steps=24,
                                  obstacle_density=0.1)
            initial = c_lines[0].split(",")
            self.assertEqual(initial[0], "I")
            py_initial = (
                int(env.x[0]), int(env.y[0]), int(env.goal_x[0]), int(env.goal_y[0]),
                int(env.rng_states[0]), int(env.reset_counts[0]),
                obstacle_bits(env.obstacles[0]))
            c_initial = tuple(map(int, initial[1:7])) + (initial[7],)
            self.assertEqual(c_initial, py_initial)

            env.x[0], env.y[0] = 1, 1
            env.goal_x[0], env.goal_y[0] = 4, 3
            env.obstacles[0].fill(False)
            env.steps[0], env.done[0], env.success[0] = 0, False, False
            c_transitions = [tuple(int(v) for v in row.split(",")[1:])
                             for row in c_lines[1:-1] if row.startswith("T,")]
            py_transitions = []
            for action in actions:
                _, reward, done, _ = env.step(np.array([action], dtype=np.int64))
                py_transitions.append((int(env.x[0]), int(env.y[0]), int(env.steps[0]),
                                       int(env.done[0]), int(round(float(reward[0]) * 100))))
                if done[0]:
                    break
            self.assertEqual(c_transitions, py_transitions)

            env.reset()
            reset = c_lines[-1].split(",")
            self.assertEqual(reset[0], "R")
            py_reset = (
                int(env.x[0]), int(env.y[0]), int(env.goal_x[0]), int(env.goal_y[0]),
                int(env.rng_states[0]), int(env.reset_counts[0]),
                obstacle_bits(env.obstacles[0]))
            c_reset = tuple(map(int, reset[1:7])) + (reset[7],)
            self.assertEqual(c_reset, py_reset)


if __name__ == "__main__":
    unittest.main()
