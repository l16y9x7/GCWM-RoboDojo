"""The smallest Agent contract used by the XPolicyLab smoke policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AgentSignal:
    """A deterministic internal result that the XPolicyLab adapter maps."""

    status: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "payload": dict(self.payload)}


class ThinAgent:
    """A model-free Agent used only for interface validation."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def reset(self) -> AgentSignal:
        return AgentSignal("reset_ack", {"agent": "thin"})

    def update_obs(self, observation: Mapping[str, Any]) -> AgentSignal:
        if not isinstance(observation, Mapping):
            raise TypeError("observation must be a mapping")
        return AgentSignal(
            "observation_received",
            {"agent": "thin", "observation_keys": sorted(str(k) for k in observation)},
        )

    def get_action(self) -> AgentSignal:
        return AgentSignal(
            "action_ready",
            {"agent": "thin", "marker": "xpolicylab_smoke", "action": None},
        )

    def trial_end(self, result: Mapping[str, Any] | None = None) -> AgentSignal:
        return AgentSignal(
            "trial_end_ack",
            {"agent": "thin", "result_seen": result is not None},
        )
