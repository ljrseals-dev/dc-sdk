"""NumPy actor-critic policy with categorical actions and PPO gradient updates."""
import numpy as np


class ActorCritic:
    def __init__(self, observation_size=6, action_count=5, hidden_size=32, seed=42):
        self.observation_size = int(observation_size)
        self.action_count = int(action_count)
        self.hidden_size = int(hidden_size)
        if min(self.observation_size, self.action_count, self.hidden_size) < 1:
            raise ValueError("network dimensions must be positive")
        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0, np.sqrt(2 / self.observation_size),
                            (self.observation_size, self.hidden_size)).astype(np.float64),
            "b1": np.zeros(self.hidden_size, dtype=np.float64),
            "wa": rng.normal(0, 0.01, (self.hidden_size, self.action_count)).astype(np.float64),
            "ba": np.zeros(self.action_count, dtype=np.float64),
            "wv": rng.normal(0, 0.01, (self.hidden_size, 1)).astype(np.float64),
            "bv": np.zeros(1, dtype=np.float64),
        }
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_step = 0
        self.last_gradient_norm = 0.0

    def _forward(self, observations):
        x = np.asarray(observations, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.observation_size or not np.all(np.isfinite(x)):
            raise ValueError("invalid observation matrix")
        z = x @ self.params["w1"] + self.params["b1"]
        h = np.maximum(z, 0.0)
        logits = h @ self.params["wa"] + self.params["ba"]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        values = (h @ self.params["wv"] + self.params["bv"]).reshape(-1)
        return x, z, h, probs, values

    def act(self, observations, rng, deterministic=False):
        _, _, _, probs, values = self._forward(observations)
        if deterministic:
            actions = np.argmax(probs, axis=1)
        else:
            actions = np.array([rng.choice(self.action_count, p=p) for p in probs], dtype=np.int64)
        log_probs = np.log(np.maximum(probs[np.arange(len(actions)), actions], 1e-12))
        return actions, log_probs, values

    def evaluate(self, observations, actions):
        _, _, _, probs, values = self._forward(observations)
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (len(probs),) or np.any(actions < 0) or np.any(actions >= self.action_count):
            raise ValueError("invalid action vector")
        logp = np.log(np.maximum(probs[np.arange(len(actions)), actions], 1e-12))
        entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)
        return logp, entropy, values

    def update(self, observations, actions, old_log_probs, advantages, returns,
               clip_ratio=0.2, entropy_coef=0.01, value_coef=0.5,
               learning_rate=3e-4, max_grad_norm=0.5):
        x, z, h, probs, values = self._forward(observations)
        actions = np.asarray(actions, dtype=np.int64)
        old_log_probs = np.asarray(old_log_probs, dtype=np.float64)
        advantages = np.asarray(advantages, dtype=np.float64)
        returns = np.asarray(returns, dtype=np.float64)
        n = len(x)
        if any(a.shape != (n,) for a in (actions, old_log_probs, advantages, returns)) or n == 0:
            raise ValueError("PPO batch arrays have inconsistent shapes")
        if not 0.0 < clip_ratio < 1.0:
            raise ValueError("clip_ratio must be in (0, 1)")
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        chosen = probs[np.arange(n), actions]
        logp = np.log(np.maximum(chosen, 1e-12))
        ratio = np.exp(np.clip(logp - old_log_probs, -20, 20))
        surrogate = ratio * advantages
        clipped = np.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
        active = ((advantages >= 0) & (ratio <= 1.0 + clip_ratio)) | ((advantages < 0) & (ratio >= 1.0 - clip_ratio))
        dlogits = probs.copy()
        dlogits[np.arange(n), actions] -= 1.0
        dlogits *= (-advantages * ratio * active)[:, None] / n
        log_all = np.log(np.maximum(probs, 1e-12))
        ent = -np.sum(probs * log_all, axis=1)
        dlogits += entropy_coef * probs * (log_all + ent[:, None]) / n
        dvalue = (value_coef * (values - returns) / n)[:, None]
        grads = {
            "wa": h.T @ dlogits,
            "ba": np.sum(dlogits, axis=0),
            "wv": h.T @ dvalue,
            "bv": np.sum(dvalue, axis=0),
        }
        dh = dlogits @ self.params["wa"].T + dvalue @ self.params["wv"].T
        dz = dh * (z > 0.0)
        grads["w1"] = x.T @ dz
        grads["b1"] = np.sum(dz, axis=0)
        norm = float(np.sqrt(sum(np.sum(g * g) for g in grads.values())))
        self.last_gradient_norm = norm
        if not np.isfinite(norm):
            raise FloatingPointError("non-finite PPO gradient")
        if norm > max_grad_norm:
            scale = max_grad_norm / (norm + 1e-12)
            grads = {k: g * scale for k, g in grads.items()}
        self.adam_step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            self.adam_m[key] = beta1 * self.adam_m[key] + (1 - beta1) * grad
            self.adam_v[key] = beta2 * self.adam_v[key] + (1 - beta2) * (grad * grad)
            mhat = self.adam_m[key] / (1 - beta1 ** self.adam_step)
            vhat = self.adam_v[key] / (1 - beta2 ** self.adam_step)
            self.params[key] -= learning_rate * mhat / (np.sqrt(vhat) + eps)
        policy_loss = -float(np.mean(np.minimum(surrogate, clipped)))
        value_loss = 0.5 * float(np.mean((values - returns) ** 2))
        entropy = float(np.mean(ent))
        return {"policy_loss": policy_loss, "value_loss": value_loss,
                "entropy": entropy, "gradient_norm": norm,
                "approx_kl": float(np.mean(old_log_probs - logp))}

    def state_dict(self):
        return {
            "observation_size": self.observation_size,
            "action_count": self.action_count,
            "hidden_size": self.hidden_size,
            "params": {k: v.tolist() for k, v in self.params.items()},
            "adam_m": {k: v.tolist() for k, v in self.adam_m.items()},
            "adam_v": {k: v.tolist() for k, v in self.adam_v.items()},
            "adam_step": self.adam_step,
        }

    def load_state_dict(self, state):
        for key, expected in (("observation_size", self.observation_size),
                              ("action_count", self.action_count),
                              ("hidden_size", self.hidden_size)):
            if state.get(key) != expected:
                raise ValueError("checkpoint network dimensions do not match")
        for group, target in (("params", self.params), ("adam_m", self.adam_m), ("adam_v", self.adam_v)):
            values = state.get(group)
            if not isinstance(values, dict) or set(values) != set(target):
                raise ValueError("invalid checkpoint tensor set")
            for name, current in target.items():
                value = np.asarray(values[name], dtype=np.float64)
                if value.shape != current.shape or not np.all(np.isfinite(value)):
                    raise ValueError("invalid checkpoint tensor: " + name)
                target[name] = value.copy()
        step = state.get("adam_step")
        if type(step) is not int or step < 0:
            raise ValueError("invalid optimizer step")
        self.adam_step = step
