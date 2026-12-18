"""Multi-resolution perception plus compact structured navigation features."""
import numpy as np


def _grid(env, index, resolution, center_x, center_y, radius):
    if not 0 <= index < env.count:
        raise IndexError("environment index outside batch")
    if type(resolution) is not int or resolution < 1 or resolution > 512:
        raise ValueError("resolution must be in [1, 512]")
    if radius <= 0:
        raise ValueError("radius must be positive")
    axis = np.linspace(-radius, radius, resolution, dtype=np.float32)
    wx = np.rint(center_x + axis).astype(np.int32)
    wy = np.rint(center_y + axis).astype(np.int32)
    valid_x = (wx >= 0) & (wx < env.width)
    valid_y = (wy >= 0) & (wy < env.width)
    wx = np.clip(wx, 0, env.width - 1)
    wy = np.clip(wy, 0, env.width - 1)
    out = np.zeros((3, resolution, resolution), dtype=np.float32)
    occ = env.obstacles[index][np.ix_(wy, wx)].astype(np.float32)
    valid = valid_y[:, None] & valid_x[None, :]
    out[0] = occ * valid.astype(np.float32)
    if valid_y.any() and valid_x.any():
        agent_x, agent_y = int(env.x[index]), int(env.y[index])
        goal_x, goal_y = int(env.goal_x[index]), int(env.goal_y[index])
        ax = int(np.argmin(np.abs(wx - agent_x)))
        ay = int(np.argmin(np.abs(wy - agent_y)))
        gx = int(np.argmin(np.abs(wx - goal_x)))
        gy = int(np.argmin(np.abs(wy - goal_y)))
        if valid_x[ax] and valid_y[ay]:
            out[1, ay, ax] = 1.0
        if valid_x[gx] and valid_y[gy]:
            out[2, gy, gx] = 1.0
    return out


def global_view(env, index, resolution=64):
    """Whole-world occupancy, agent and objective channels."""
    return _grid(env, index, resolution, (env.width - 1) / 2,
                 (env.width - 1) / 2, (env.width - 1) / 2)


def regional_view(env, index, resolution=128, radius=5):
    """Tactical crop centered on the agent."""
    return _grid(env, index, resolution, int(env.x[index]),
                 int(env.y[index]), float(radius))


def foveal_view(env, index, center=None, resolution=256, radius=2):
    """Fine crop; center is an optional integer (x, y) world coordinate."""
    if center is None:
        cx, cy = int(env.x[index]), int(env.y[index])
    else:
        if len(center) != 2 or any(type(v) is not int for v in center):
            raise ValueError("center must be an integer (x, y) pair")
        cx, cy = center
    if not (0 <= cx < env.width and 0 <= cy < env.width):
        raise ValueError("foveal center outside world bounds")
    return _grid(env, index, resolution, cx, cy, float(radius))


def structured_view(env):
    """Compact six-feature state, preferred for simple navigation policies."""
    return env.observations().copy()
