"""Shared and independent policy dispatch for batched multi-agent observations."""
import numpy as np
from .policy import ActorCritic


class PolicySet:
    def __init__(self, agents, observation_size=6, action_count=5,
                 hidden_size=32, seed=42, shared=False):
        if type(agents) is not int or agents < 2:
            raise ValueError("agents must be at least two")
        self.agents, self.shared = agents, bool(shared)
        if self.shared:
            self.policies = [ActorCritic(observation_size, action_count, hidden_size, seed)]
        else:
            self.policies = [ActorCritic(observation_size, action_count, hidden_size, seed + i)
                             for i in range(agents)]

    def act(self, observations, rng, deterministic=False):
        observations = np.asarray(observations, dtype=np.float32)
        if observations.ndim != 3 or observations.shape[0] != self.agents:
            raise ValueError("observations must have shape [agents, batch, features]")
        actions, log_probs, values = [], [], []
        for agent in range(self.agents):
            policy = self.policies[0] if self.shared else self.policies[agent]
            a, lp, v = policy.act(observations[agent], rng, deterministic)
            actions.append(a)
            log_probs.append(lp)
            values.append(v)
        return np.stack(actions), np.stack(log_probs), np.stack(values)

    def team_rewards(self, individual_rewards, team_ids=None, mode="individual"):
        rewards = np.asarray(individual_rewards, dtype=np.float32)
        if rewards.ndim != 2 or rewards.shape[1] != self.agents:
            raise ValueError("rewards must have shape [batch, agents]")
        if mode == "individual":
            return rewards.copy()
        if mode != "cooperative":
            raise ValueError("mode must be individual or cooperative")
        if team_ids is None:
            return np.broadcast_to(rewards.mean(axis=1, keepdims=True), rewards.shape).copy()
        teams = np.asarray(team_ids)
        if teams.shape != (self.agents,):
            raise ValueError("team_ids must have one entry per agent")
        out = np.empty_like(rewards)
        for team in np.unique(teams):
            ids = np.flatnonzero(teams == team)
            out[:, ids] = rewards[:, ids].mean(axis=1, keepdims=True)
        return out
