import gymnasium as gym

gym.register(
    id="CustomBenchmarkIsaac-v0",
    entry_point="env.environment.isaac.isaac_rl_env:IsaacRLEnv",
    disable_env_checker=True,
    order_enforce=False,
    kwargs={"env_cfg_entry_point": "env.environment.isaac.isaac_rl_env:IsaacRLEnvCfg"},
)
