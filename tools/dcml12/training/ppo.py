"""Rollout collection, generalized advantage estimation and clipped PPO."""
import numpy as np


def generalized_advantage_estimate(rewards, values, dones, last_values,
                                   gamma=0.99, gae_lambda=0.95):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.bool_)
    last_values = np.asarray(last_values, dtype=np.float64)
    if rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("rollout arrays must have identical [time, env] shapes")
    if rewards.ndim != 2 or last_values.shape != (rewards.shape[1],):
        raise ValueError("invalid rollout dimensions")
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=np.float64)
    next_values = last_values
    for t in range(rewards.shape[0] - 1, -1, -1):
        alive = 1.0 - dones[t].astype(np.float64)
        delta = rewards[t] + gamma * next_values * alive - values[t]
        carry = delta + gamma * gae_lambda * alive * carry
        advantages[t] = carry
        next_values = values[t]
    return advantages, advantages + values


class PPOTrainer:
    def __init__(self, policy, rng, gamma=0.99, gae_lambda=0.95,
                 clip_ratio=0.2, entropy_coef=0.01, value_coef=0.5,
                 learning_rate=3e-4, epochs=4, minibatch_size=256):
        self.policy, self.rng = policy, rng
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clip_ratio, self.entropy_coef = clip_ratio, entropy_coef
        self.value_coef, self.learning_rate = value_coef, learning_rate
        self.epochs, self.minibatch_size = int(epochs), int(minibatch_size)
        if self.epochs < 1 or self.minibatch_size < 1:
            raise ValueError("PPO epochs and minibatch size must be positive")

    def update(self, observations, actions, old_log_probs, advantages, returns):
        n = len(observations)
        metrics = []
        for _ in range(self.epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, self.minibatch_size):
                ids = order[start:start + self.minibatch_size]
                metrics.append(self.policy.update(
                    observations[ids], actions[ids], old_log_probs[ids],
                    advantages[ids], returns[ids], clip_ratio=self.clip_ratio,
                    entropy_coef=self.entropy_coef, value_coef=self.value_coef,
                    learning_rate=self.learning_rate,
                ))
        if not metrics:
            raise ValueError("empty PPO rollout")
        return {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}

    def collect(self, env, horizon):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be positive")
        obs_rows, action_rows, logp_rows = [], [], []
        reward_rows, value_rows, done_rows = [], [], []
        observations = env.observations()
        for _ in range(horizon):
            actions, logp, values = self.policy.act(observations, self.rng)
            next_obs, rewards, dones, _ = env.step(actions)
            obs_rows.append(observations.copy())
            action_rows.append(actions.copy())
            logp_rows.append(logp.copy())
            reward_rows.append(rewards.copy())
            value_rows.append(values.copy())
            done_rows.append(dones.copy())
            if np.any(dones):
                next_obs = env.reset(dones)
            observations = next_obs
        _, _, _, _, last_values = self.policy._forward(observations)
        rewards = np.asarray(reward_rows, dtype=np.float64)
        values = np.asarray(value_rows, dtype=np.float64)
        dones = np.asarray(done_rows, dtype=np.bool_)
        advantages, returns = generalized_advantage_estimate(
            rewards, values, dones, last_values,
            gamma=self.gamma, gae_lambda=self.gae_lambda,
        )
        return {
            "observations": np.concatenate(obs_rows),
            "actions": np.concatenate(action_rows),
            "old_log_probs": np.concatenate(logp_rows),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "rewards": rewards,
            "dones": dones,
        }
