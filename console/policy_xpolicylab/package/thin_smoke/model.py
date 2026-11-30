"""Native XPolicyLab ``Model`` adapter for the model-free smoke Agent."""

from __future__ import annotations

from typing import Any, Mapping

try:
    from XPolicyLab.model_template import ModelTemplate
except ModuleNotFoundError:  # pragma: no cover - local package validation fallback
    class ModelTemplate:  # type: ignore[no-redef]
        pass

from .agent import ThinAgent


def _hold_action(observation: Mapping[str, Any]) -> dict[str, list[float]]:
    """Convert the latest RoboDojo joint state into a valid no-op action."""

    state = observation.get("state") or {}
    action: dict[str, list[float]] = {}
    for key, value in state.items():
        if not str(key).endswith(("arm_joint_state", "ee_joint_state")):
            continue
        tolist = getattr(value, "tolist", None)
        values = tolist() if callable(tolist) else value
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"state field {key!r} must be a sequence")
        action[str(key)] = [float(item) for item in values]
    if not action:
        raise ValueError("observation state has no RoboDojo joint fields")
    return action


class Model(ModelTemplate):
    """Keep the original XPolicyLab Model contract unchanged."""

    def __init__(self, model_cfg: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        self.config = dict(model_cfg or {})
        self.agent = ThinAgent(self.config)
        self._observation: dict[str, Any] | None = None

    def reset(self) -> dict[str, Any]:
        self._observation = None
        return self.agent.reset().to_dict()

    def update_obs(self, obs: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(obs, dict):
            raise TypeError("obs must be a dict")
        self._observation = obs
        return self.agent.update_obs(obs).to_dict()

    def get_action(self) -> list[dict[str, Any]]:
        signal = self.agent.get_action()
        if signal.status == "wait":
            return [{"pyrualean": "wait"}]
        if signal.status == "done":
            return []
        if signal.status != "action_ready":
            raise ValueError(f"unsupported Agent signal: {signal.status!r}")
        if self._observation is None:
            raise RuntimeError("get_action called before update_obs")
        action = signal.payload.get("action")
        if action is None:
            action = _hold_action(self._observation)
        if not isinstance(action, dict):
            raise TypeError("Agent action payload must be an object")
        return [action]

    def on_trial_end(self, result: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.agent.trial_end(result).to_dict()

    def update_obs_batch(self, obs_list: Any) -> Any:
        raise NotImplementedError("the smoke policy supports one RoboDojo environment")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("the smoke policy supports one RoboDojo environment")
