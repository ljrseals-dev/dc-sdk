"""Multi-agent navigation with shared maps and cooperative/competitive outcomes."""
import numpy as np
from .env import NavigationBatch


class MultiAgentNavigationBatch:
    def __init__(self, environments=1, agents=2, seed=42, width=16,
                 max_steps=128, obstacle_density=0.04, mode="cooperative"):
        if type(agents) is not int or agents < 2 or agents > 16:
            raise ValueError("agents must be in [2, 16]")
        if mode not in ("cooperative", "competitive"):
            raise ValueError("mode must be cooperative or competitive")
        self.base = NavigationBatch(environments, seed, width, max_steps, obstacle_density)
        self.environments, self.agents = environments, agents
        self.mode = mode
        self.rngs = [np.random.Generator(np.random.PCG64(seed + 100003 * i))
                     for i in range(environments)]
        self.x = np.zeros((environments, agents), dtype=np.int32)
        self.y = np.zeros((environments, agents), dtype=np.int32)
        self.agent_returns = np.zeros((environments, agents), dtype=np.float32)
        self._place_agents(np.ones(environments, dtype=np.bool_))

    @property
    def done(self):
        return self.base.done

    def _place_agents(self, mask):
        for e in np.flatnonzero(mask):
            rng = self.rngs[int(e)]
            for a in range(self.agents):
                while True:
                    x, y = rng.integers(0, self.base.width, size=2)
                    if not self.base.obstacles[e, y, x]:
                        self.x[e, a], self.y[e, a] = x, y
                        break
            self.agent_returns[e] = 0.0

    def observations(self):
        scale = float(max(1, self.base.width - 1))
        gx = self.base.goal_x[:, None]
        gy = self.base.goal_y[:, None]
        return np.stack((
            self.x / scale, self.y / scale,
            np.broadcast_to(gx / scale, self.x.shape),
            np.broadcast_to(gy / scale, self.y.shape),
            (gx - self.x) / scale, (gy - self.y) / scale,
        ), axis=2).astype(np.float32, copy=False)

    def reset(self, mask=None):
        if mask is None:
            mask = np.ones(self.environments, dtype=np.bool_)
        else:
            mask = np.asarray(mask, dtype=np.bool_)
            if mask.shape != (self.environments,):
                raise ValueError("reset mask has wrong shape")
        self.base.reset(mask)
        self._place_agents(mask)
        return self.observations()

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.environments, self.agents) or not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("actions must have shape [environments, agents]")
        if np.any(actions < 0) or np.any(actions >= NavigationBatch.ACTIONS):
            raise ValueError("action outside [0, 4]")
        rewards = np.zeros((self.environments, self.agents), dtype=np.float32)
        dx = np.array([0, 0, -1, 1, 0], dtype=np.int32)[actions]
        dy = np.array([-1, 1, 0, 0, 0], dtype=np.int32)[actions]
        for e in range(self.environments):
            if self.base.done[e]:
                continue
            old = np.abs(self.base.goal_x[e] - self.x[e]) + np.abs(self.base.goal_y[e] - self.y[e])
            nx = np.clip(self.x[e] + dx[e], 0, self.base.width - 1)
            ny = np.clip(self.y[e] + dy[e], 0, self.base.width - 1)
            for a in range(self.agents):
                if not self.base.obstacles[e, ny[a], nx[a]]:
                    self.x[e, a], self.y[e, a] = nx[a], ny[a]
            new = np.abs(self.base.goal_x[e] - self.x[e]) + np.abs(self.base.goal_y[e] - self.y[e])
            rewards[e] = -0.01 + 0.05 * (old - new)
            self.base.steps[e] += 1
            winners = np.flatnonzero(new == 0)
            if len(winners):
                self.base.done[e] = True
                if self.mode == "cooperative":
                    rewards[e] += 1.0
                else:
                    rewards[e, winners[0]] += 1.0
                    rewards[e, np.arange(self.agents) != winners[0]] -= 1.0
            elif self.base.steps[e] >= self.base.max_steps:
                self.base.done[e] = True
                rewards[e] -= 0.1
        self.agent_returns += rewards
        self.base.episode_return += rewards.sum(axis=1)
        return self.observations(), rewards, self.base.done.copy(), {
            "agent_returns": self.agent_returns.copy(),
            "steps": self.base.steps.copy(),
            "mode": self.mode,
        }

    def state_dict(self):
        return {"base": self.base.state_dict(), "agents": self.agents, "mode": self.mode,
                "x": self.x.tolist(), "y": self.y.tolist(),
                "agent_returns": self.agent_returns.tolist(),
                "rng_states": [r.bit_generator.state for r in self.rngs]}

    def load_state_dict(self, state):
        if state.get("agents") != self.agents or state.get("mode") != self.mode:
            raise ValueError("multi-agent checkpoint configuration mismatch")
        self.base.load_state_dict(state["base"])
        for name, target in (("x", self.x), ("y", self.y), ("agent_returns", self.agent_returns)):
            value = np.asarray(state[name], dtype=target.dtype)
            if value.shape != target.shape:
                raise ValueError("invalid multi-agent state shape: " + name)
            if name != "agent_returns" and (np.any(value < 0) or np.any(value >= self.base.width)):
                raise ValueError("multi-agent position outside world")
            setattr(self, name, value.copy())
        if len(state["rng_states"]) != self.environments:
            raise ValueError("invalid multi-agent PRNG state count")
        for rng, rng_state in zip(self.rngs, state["rng_states"]):
            rng.bit_generator.state = rng_state
