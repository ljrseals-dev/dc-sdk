"""Deterministic, headless batched grid-navigation environments."""
from __future__ import annotations

import copy
import numpy as np


class NavigationBatch:
    """Independent seeded environments with integer state and vectorized stepping.

    Actions: 0 north, 1 south, 2 west, 3 east, 4 stay.
    Rewards: -0.01 per live step, +1.0 on objective collection, -0.1 on timeout.
    """

    ACTIONS = 5

    def __init__(self, count=1, seed=42, width=16, max_steps=128, obstacle_density=0.08):
        if type(count) is not int or count < 1:
            raise ValueError("count must be a positive integer")
        if type(seed) is not int or seed < 0 or seed > 0xFFFFFFFF:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(width) is not int or width < 4:
            raise ValueError("width must be an integer >= 4")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be positive")
        if not 0.0 <= float(obstacle_density) < 0.4:
            raise ValueError("obstacle_density must be in [0, 0.4)")
        self.count, self.seed, self.width, self.max_steps = count, seed, width, max_steps
        self.obstacle_density = float(obstacle_density)
        self.base_seeds = np.array([((seed + i) & 0xFFFFFFFF) or 0x6D2B79F5
                                    for i in range(count)], dtype=np.uint32)
        self.reset_counts = np.zeros(count, dtype=np.uint32)
        self.rng_states = self.base_seeds.copy()
        self.x = np.zeros(count, dtype=np.int32)
        self.y = np.zeros(count, dtype=np.int32)
        self.goal_x = np.zeros(count, dtype=np.int32)
        self.goal_y = np.zeros(count, dtype=np.int32)
        self.steps = np.zeros(count, dtype=np.int32)
        self.done = np.zeros(count, dtype=np.bool_)
        self.success = np.zeros(count, dtype=np.bool_)
        self.episode_return = np.zeros(count, dtype=np.float32)
        self.obstacles = np.zeros((count, width, width), dtype=np.bool_)
        for i in range(count):
            self._reset_one(i)

    def _next_u32(self, i):
        value = int(self.rng_states[i])
        if value == 0:
            value = 0x6D2B79F5
        value = (value ^ ((value << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF
        value ^= value >> 17
        value = (value ^ ((value << 5) & 0xFFFFFFFF)) & 0xFFFFFFFF
        self.rng_states[i] = value
        return value

    def _randbelow(self, i, limit):
        return self._next_u32(i) % limit

    def _reset_one(self, i):
        seed = (int(self.base_seeds[i]) + int(self.reset_counts[i])) & 0xFFFFFFFF
        if seed == 0:
            seed = 0x6D2B79F5
        self.rng_states[i] = seed
        threshold = int(self.obstacle_density * 4294967296.0)
        for y in range(self.width):
            for x in range(self.width):
                self.obstacles[i, y, x] = self._next_u32(i) < threshold
        self.x[i] = self._randbelow(i, self.width)
        self.y[i] = self._randbelow(i, self.width)
        self.obstacles[i, self.y[i], self.x[i]] = False
        attempts = 0
        limit = self.width * self.width * 4
        while attempts < limit:
            gx = self._randbelow(i, self.width)
            gy = self._randbelow(i, self.width)
            attempts += 1
            if (gx != self.x[i] or gy != self.y[i]) and not self.obstacles[i, gy, gx]:
                break
        if attempts == limit and ((gx == self.x[i] and gy == self.y[i]) or self.obstacles[i, gy, gx]):
            found = False
            for gy in range(self.width):
                for gx in range(self.width):
                    if not self.obstacles[i, gy, gx] and (gx != self.x[i] or gy != self.y[i]):
                        found = True
                        break
                if found:
                    break
            if not found:
                raise ValueError("obstacle map has no reachable objective cell")
        self.goal_x[i], self.goal_y[i] = gx, gy
        self.steps[i] = 0
        self.done[i] = False
        self.success[i] = False
        self.episode_return[i] = 0.0

    def reset(self, mask=None):
        if mask is None:
            indices = range(self.count)
        else:
            mask = np.asarray(mask, dtype=np.bool_)
            if mask.shape != (self.count,):
                raise ValueError("reset mask has wrong shape")
            indices = np.flatnonzero(mask)
        for i in indices:
            i = int(i)
            self.reset_counts[i] = (int(self.reset_counts[i]) + 1) & 0xFFFFFFFF
            self._reset_one(i)
        return self.observations()

    def observations(self):
        scale = float(max(1, self.width - 1))
        return np.column_stack((
            self.x / scale, self.y / scale,
            self.goal_x / scale, self.goal_y / scale,
            (self.goal_x - self.x) / scale,
            (self.goal_y - self.y) / scale,
        )).astype(np.float32, copy=False)

    def step(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (self.count,) or not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("actions must be an integer vector with one action per environment")
        if np.any(actions < 0) or np.any(actions >= self.ACTIONS):
            raise ValueError("action outside [0, 4]")
        rewards = np.zeros(self.count, dtype=np.float32)
        active = ~self.done
        old_distance = np.abs(self.goal_x - self.x) + np.abs(self.goal_y - self.y)
        dx = np.array([0, 0, -1, 1, 0], dtype=np.int32)[actions]
        dy = np.array([-1, 1, 0, 0, 0], dtype=np.int32)[actions]
        nx = np.clip(self.x + dx, 0, self.width - 1)
        ny = np.clip(self.y + dy, 0, self.width - 1)
        ids = np.flatnonzero(active)
        for i in ids:
            if not self.obstacles[i, ny[i], nx[i]]:
                self.x[i], self.y[i] = nx[i], ny[i]
            new_distance = abs(int(self.goal_x[i]) - int(self.x[i])) + abs(int(self.goal_y[i]) - int(self.y[i]))
            rewards[i] = -0.01 + 0.05 * float(old_distance[i] - new_distance)
            self.steps[i] += 1
            if self.x[i] == self.goal_x[i] and self.y[i] == self.goal_y[i]:
                rewards[i] += 1.0
                self.success[i] = True
                self.done[i] = True
            elif self.steps[i] >= self.max_steps:
                rewards[i] -= 0.1
                self.done[i] = True
        self.episode_return += rewards
        return self.observations(), rewards, self.done.copy(), {
            "steps": self.steps.copy(),
            "episode_return": self.episode_return.copy(),
        }

    def state_dict(self):
        return {
            "count": self.count, "seed": self.seed, "width": self.width,
            "max_steps": self.max_steps, "obstacle_density": self.obstacle_density,
            "x": self.x.tolist(), "y": self.y.tolist(),
            "goal_x": self.goal_x.tolist(), "goal_y": self.goal_y.tolist(),
            "steps": self.steps.tolist(), "done": self.done.astype(int).tolist(),
            "success": self.success.astype(int).tolist(), "episode_return": self.episode_return.tolist(),
            "obstacles": self.obstacles.astype(int).tolist(),
            "base_seeds": self.base_seeds.tolist(),
            "reset_counts": self.reset_counts.tolist(),
            "rng_states": self.rng_states.tolist(),
        }

    def load_state_dict(self, state):
        if state.get("count") != self.count or state.get("width") != self.width:
            raise ValueError("simulator checkpoint dimensions do not match")
        for name, dtype in (("x", np.int32), ("y", np.int32),
                            ("goal_x", np.int32), ("goal_y", np.int32),
                            ("steps", np.int32), ("done", np.bool_), ("success", np.bool_),
                            ("episode_return", np.float32)):
            value = np.asarray(state[name], dtype=dtype)
            if value.shape != (self.count,):
                raise ValueError("invalid simulator state shape: " + name)
            setattr(self, name, value.copy())
        obstacles = np.asarray(state["obstacles"], dtype=np.bool_)
        if obstacles.shape != (self.count, self.width, self.width):
            raise ValueError("invalid obstacle state shape")
        if np.any(self.x < 0) or np.any(self.x >= self.width) or np.any(self.y < 0) or np.any(self.y >= self.width):
            raise ValueError("agent position outside world bounds")
        self.obstacles = obstacles.copy()
        for name in ("base_seeds", "reset_counts", "rng_states"):
            value = np.asarray(state[name], dtype=np.uint32)
            if value.shape != (self.count,):
                raise ValueError("invalid PRNG state shape: " + name)
            setattr(self, name, value.copy())
