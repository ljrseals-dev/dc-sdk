import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.dcml12.simulation import NavigationBatch, MultiAgentNavigationBatch
from tools.dcml12.perception import global_view, regional_view, foveal_view
from tools.dcml12.agents import ActorCritic, PolicySet
from tools.dcml12.training.ppo import generalized_advantage_estimate


class SimulationTests(unittest.TestCase):
    def test_seeded_replay(self):
        a = NavigationBatch(16, 42)
        b = NavigationBatch(16, 42)
        rng = np.random.default_rng(7)
        for _ in range(20):
            actions = rng.integers(0, 5, size=16)
            xa, ra, da, _ = a.step(actions)
            xb, rb, db, _ = b.step(actions)
            np.testing.assert_array_equal(xa, xb)
            np.testing.assert_array_equal(ra, rb)
            np.testing.assert_array_equal(da, db)

    def test_batch_sizes_and_environment_independence(self):
        for count in (1, 16, 64, 256, 1024):
            env = NavigationBatch(count, 100 + count)
            self.assertEqual(env.observations().shape, (count, 6))
            before = int(env.x[1]) if count > 1 else None
            if count > 1:
                env.x[0] = (env.x[0] + 1) % env.width
                self.assertEqual(int(env.x[1]), before)

    def test_state_round_trip(self):
        a = NavigationBatch(4, 9)
        a.step(np.array([0, 1, 2, 3]))
        state = a.state_dict()
        b = NavigationBatch(4, 9)
        b.load_state_dict(state)
        np.testing.assert_array_equal(a.observations(), b.observations())
        actions = np.array([4, 3, 2, 1])
        aa = a.step(actions)
        bb = b.step(actions)
        np.testing.assert_array_equal(aa[0], bb[0])
        np.testing.assert_array_equal(aa[1], bb[1])


class PerceptionTests(unittest.TestCase):
    def setUp(self):
        self.env = NavigationBatch(1, 5)

    def test_resolution_shapes_and_normalization(self):
        self.assertEqual(global_view(self.env, 0).shape, (3, 64, 64))
        self.assertEqual(regional_view(self.env, 0).shape, (3, 128, 128))
        self.assertEqual(foveal_view(self.env, 0).shape, (3, 256, 256))
        for image in (global_view(self.env, 0), regional_view(self.env, 0), foveal_view(self.env, 0)):
            self.assertTrue(np.all(np.isfinite(image)))
            self.assertGreaterEqual(float(image.min()), 0.0)
            self.assertLessEqual(float(image.max()), 1.0)


    def test_crop_boundary_zero_padding(self):
        self.env.x[0], self.env.y[0] = 0, 0
        self.env.obstacles[0].fill(False)
        self.env.obstacles[0, 0, 0] = True
        global_image = global_view(self.env, 0)
        regional = regional_view(self.env, 0, resolution=5, radius=5)
        foveal = foveal_view(self.env, 0, center=(0, 0), resolution=5, radius=2)
        self.assertEqual(float(global_image[0, 0, 0]), 1.0)
        self.assertEqual(float(regional[0, 0, 0]), 0.0)
        self.assertEqual(float(regional[0, 2, 2]), 1.0)
        self.assertEqual(float(regional[1, 2, 2]), 1.0)
        self.assertEqual(float(foveal[0, 0, 0]), 0.0)
        self.assertEqual(float(foveal[0, 2, 2]), 1.0)
        self.assertEqual(float(foveal[1, 2, 2]), 1.0)

    def test_invalid_crop(self):
        with self.assertRaises(ValueError):
            foveal_view(self.env, 0, center=(99, 99))


class PPOTests(unittest.TestCase):
    def test_real_gradient_and_parameter_update(self):
        policy = ActorCritic(seed=3)
        rng = np.random.default_rng(4)
        obs = rng.normal(size=(64, 6))
        actions, logp, values = policy.act(obs, rng)
        before = {k: v.copy() for k, v in policy.params.items()}
        metrics = policy.update(obs, actions, logp, rng.normal(size=64),
                                values + rng.normal(size=64), learning_rate=1e-3)
        self.assertGreater(metrics["gradient_norm"], 0.0)
        self.assertGreater(policy.last_gradient_norm, 0.0)
        self.assertTrue(any(np.any(before[k] != policy.params[k]) for k in before))


    def test_ppo_clipped_surrogate_uses_clip_bound(self):
        policy = ActorCritic(seed=19)
        rng = np.random.default_rng(20)
        obs = rng.normal(size=(32, 6))
        actions, logp, values = policy.act(obs, rng)
        advantages = rng.normal(size=32)
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = np.full(32, 2.0)
        expected = -float(np.mean(np.minimum(
            ratio * normalized, np.clip(ratio, 0.8, 1.2) * normalized)))
        metrics = policy.update(
            obs, actions, logp - np.log(2.0), advantages, values,
            clip_ratio=0.2, entropy_coef=0.0, value_coef=0.0,
            learning_rate=0.0)
        self.assertAlmostEqual(metrics["policy_loss"], expected, places=10)

    def test_gae_terminal_mask(self):
        rewards = np.array([[1.0], [1.0]])
        values = np.zeros_like(rewards)
        dones = np.array([[False], [True]])
        adv, returns = generalized_advantage_estimate(
            rewards, values, dones, np.array([99.0]), gamma=1.0, gae_lambda=1.0)
        np.testing.assert_allclose(adv[:, 0], [2.0, 1.0])
        np.testing.assert_allclose(returns, adv)

    def test_safe_checkpoint_round_trip(self):
        a = ActorCritic(seed=12)
        b = ActorCritic(seed=13)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            payload = {"format": "DCML12-JSON-CHECKPOINT-1", "policy": a.state_dict(),
                       "metadata": {"seed": 12}}
            path.write_text(json.dumps(payload))
            b.load_state_dict(json.loads(path.read_text())["policy"])
            for key in a.params:
                np.testing.assert_array_equal(a.params[key], b.params[key])


class CLITests(unittest.TestCase):
    def test_help(self):
        result = subprocess.run([sys.executable, "tools/dcml12/train.py", "--help"],
                                cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--environments", result.stdout)
        self.assertIn("--resume", result.stdout)


if __name__ == "__main__":
    unittest.main()
