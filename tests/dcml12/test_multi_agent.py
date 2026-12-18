import unittest
import numpy as np

from tools.dcml12.simulation import MultiAgentNavigationBatch
from tools.dcml12.agents import PolicySet
from tools.dcml12.training import MultiAgentPPOTrainer


class MultiAgentRuntimeTests(unittest.TestCase):
    def test_cooperative_batch_and_state_restore(self):
        first = MultiAgentNavigationBatch(4, agents=3, seed=91, width=8,
                                          max_steps=16, obstacle_density=0.0,
                                          mode="cooperative")
        obs = first.observations()
        self.assertEqual(obs.shape, (4, 3, 6))
        _, rewards, done, info = first.step(np.full((4, 3), 4, dtype=np.int64))
        self.assertEqual(rewards.shape, (4, 3))
        self.assertEqual(done.shape, (4,))
        self.assertEqual(info["agent_returns"].shape, (4, 3))
        state = first.state_dict()
        second = MultiAgentNavigationBatch(4, agents=3, seed=91, width=8,
                                           max_steps=16, obstacle_density=0.0,
                                           mode="cooperative")
        second.load_state_dict(state)
        np.testing.assert_array_equal(first.observations(), second.observations())

    def test_competitive_reward_mode_and_independent_policy_state(self):
        env = MultiAgentNavigationBatch(2, agents=2, seed=17, width=8,
                                        mode="competitive", obstacle_density=0.0)
        _, rewards, _, _ = env.step(np.full((2, 2), 4, dtype=np.int64))
        self.assertEqual(rewards.shape, (2, 2))
        policies = PolicySet(2, seed=17, shared=False)
        self.assertIsNot(policies.policies[0], policies.policies[1])
        shared = PolicySet(2, seed=17, shared=True)
        self.assertEqual(len(shared.policies), 1)

    def test_multi_agent_ppo_shared_and_independent_updates(self):
        for shared in (True, False):
            env = MultiAgentNavigationBatch(4, agents=2, seed=29, width=8,
                                            max_steps=24, obstacle_density=0.0,
                                            mode="cooperative")
            policies = PolicySet(2, seed=29, shared=shared)
            trainer = MultiAgentPPOTrainer(
                policies, np.random.default_rng(31), epochs=1, minibatch_size=16)
            rollout = trainer.collect(env, horizon=8, reward_mode="cooperative")
            metrics = trainer.update(rollout)
            self.assertGreater(metrics["gradient_norm"], 0.0)
            self.assertEqual(metrics["policy_mode"], "shared" if shared else "independent")


if __name__ == "__main__":
    unittest.main()
