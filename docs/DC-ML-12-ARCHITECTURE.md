# DC-ML-12 multi-agent status

The R2 vertical slice now includes a shared-map multi-agent navigation environment and policy dispatch:

- Multiple agents act independently in each environment and retain separate positions and returns.
- Cooperative mode awards a team reward when any agent reaches the objective.
- Competitive mode rewards the first agent reaching the objective and penalizes the other agents.
- `PolicySet` supports one shared actor-critic or distinct actor-critics per agent.
- Team reward aggregation supports individual rewards or mean-reduced cooperative rewards.
- State snapshots include agent positions, per-agent returns, base environment state, and independent random-generator states.

The multi-agent environment and policy dispatch have unit tests. Full PPO rollout/update integration over multi-agent trajectories, arbitrary team assignments, and per-agent learning statistics are still incomplete; do not claim multi-agent PPO training is complete.
