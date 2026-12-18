# DC-ML-12 multi-agent status

The R2 vertical slice includes a shared-map multi-agent navigation environment and policy training:

- Multiple agents act independently in each environment and retain separate positions and returns.
- Cooperative mode awards a team reward when any agent reaches the objective.
- Competitive mode rewards the first agent reaching the objective and penalizes the other agents.
- `PolicySet` supports one shared actor-critic or distinct actor-critics per agent.
- Team reward aggregation supports individual rewards or mean-reduced cooperative rewards, including explicit team IDs.
- `MultiAgentPPOTrainer` collects multi-agent rollouts, computes per-agent GAE, and applies real PPO updates to either a shared policy or independent policies.
- State snapshots include agent positions, per-agent returns, base environment state, and independent random-generator states.

The shared and independent training paths are covered by tests that require nonzero gradients and policy updates. The default `train.py` CLI remains the single-agent navigation entry point; multi-agent training is exposed through the Python API.
