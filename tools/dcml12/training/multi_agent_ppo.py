"""Multi-agent rollout collection and PPO optimization for shared/independent policies."""
import numpy as np
from .ppo import PPOTrainer, generalized_advantage_estimate


class MultiAgentPPOTrainer:
    def __init__(self, policy_set, rng, gamma=0.99, gae_lambda=0.95,
                 clip_ratio=0.2, entropy_coef=0.01, value_coef=0.5,
                 learning_rate=3e-4, epochs=4, minibatch_size=256):
        self.policy_set = policy_set
        self.rng = rng
        policy_count = 1 if policy_set.shared else policy_set.agents
        self.trainers = []
        for index in range(policy_count):
            policy = policy_set.policies[index]
            trainer_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
            self.trainers.append(PPOTrainer(
                policy, trainer_rng, gamma=gamma, gae_lambda=gae_lambda,
                clip_ratio=clip_ratio, entropy_coef=entropy_coef,
                value_coef=value_coef, learning_rate=learning_rate,
                epochs=epochs, minibatch_size=minibatch_size))

    def collect(self, env, horizon, reward_mode="individual", team_ids=None):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be positive")
        if reward_mode not in ("individual", "cooperative"):
            raise ValueError("reward_mode must be individual or cooperative")
        observations = env.observations()
        obs_rows, action_rows, logp_rows = [], [], []
        reward_rows, value_rows, done_rows = [], [], []
        for _ in range(horizon):
            agent_obs = np.transpose(observations, (1, 0, 2))
            actions, logp, values = self.policy_set.act(agent_obs, self.rng)
            next_obs, rewards, dones, _ = env.step(actions.T)
            if reward_mode == "cooperative":
                rewards = self.policy_set.team_rewards(
                    rewards, team_ids=team_ids, mode="cooperative")
            obs_rows.append(agent_obs.copy())
            action_rows.append(actions.copy())
            logp_rows.append(logp.copy())
            reward_rows.append(rewards.T.copy())
            value_rows.append(values.copy())
            done_rows.append(np.broadcast_to(dones, (self.policy_set.agents, len(dones))).copy())
            if np.any(dones):
                next_obs = env.reset(dones)
            observations = next_obs

        agent_count = self.policy_set.agents
        env_count = env.environments
        last_values = np.zeros((agent_count, env_count), dtype=np.float64)
        for agent in range(agent_count):
            policy = self.policy_set.policies[0] if self.policy_set.shared else self.policy_set.policies[agent]
            _, _, _, _, values = policy._forward(observations[:, agent, :])
            last_values[agent] = values

        rewards = np.asarray(reward_rows, dtype=np.float64)  # [T, A, E]
        values = np.asarray(value_rows, dtype=np.float64)
        dones = np.asarray(done_rows, dtype=np.bool_)
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        for agent in range(agent_count):
            advantages[:, agent], returns[:, agent] = generalized_advantage_estimate(
                rewards[:, agent], values[:, agent], dones[:, agent], last_values[agent],
                gamma=self.trainers[0].gamma, gae_lambda=self.trainers[0].gae_lambda)

        observations_array = np.asarray(obs_rows, dtype=np.float32)  # [T, A, E, F]
        actions_array = np.asarray(action_rows, dtype=np.int64)     # [T, A, E]
        logp_array = np.asarray(logp_rows, dtype=np.float64)
        return {
            "observations": observations_array.transpose(1, 0, 2, 3).reshape(agent_count, -1, observations_array.shape[-1]),
            "actions": actions_array.transpose(1, 0, 2).reshape(agent_count, -1),
            "old_log_probs": logp_array.transpose(1, 0, 2).reshape(agent_count, -1),
            "advantages": advantages.transpose(1, 0, 2).reshape(agent_count, -1),
            "returns": returns.transpose(1, 0, 2).reshape(agent_count, -1),
            "rewards": rewards,
            "dones": dones,
        }

    def update(self, rollout):
        if self.policy_set.shared:
            result = self.trainers[0].update(
                rollout["observations"].reshape(-1, rollout["observations"].shape[-1]),
                rollout["actions"].reshape(-1),
                rollout["old_log_probs"].reshape(-1),
                rollout["advantages"].reshape(-1),
                rollout["returns"].reshape(-1))
            result["policy_mode"] = "shared"
            return result
        metrics = []
        for agent, trainer in enumerate(self.trainers):
            metrics.append(trainer.update(
                rollout["observations"][agent], rollout["actions"][agent],
                rollout["old_log_probs"][agent], rollout["advantages"][agent],
                rollout["returns"][agent]))
        result = {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}
        result["policy_mode"] = "independent"
        return result
