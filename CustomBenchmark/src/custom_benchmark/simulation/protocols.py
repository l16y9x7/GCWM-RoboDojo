"""Policy/worker boundary, importable without Isaac or a policy implementation."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class PolicyResponse:
    kind: Literal["actions", "wait", "done"]
    actions: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.kind not in {"actions", "wait", "done"}:
            raise ValueError("Unknown policy response kind")
        if self.kind != "actions" and self.actions:
            raise ValueError("Control responses cannot contain joint actions")
        if self.kind == "actions" and not self.actions:
            raise ValueError("An action response must contain at least one action")


class PolicyAdapter(Protocol):
    def prepare_case(self, metadata: dict[str, Any]) -> Any: ...
    def reset(self) -> Any: ...
    def update_obs(self, observation: dict[str, Any]) -> Any: ...
    def get_action(self) -> PolicyResponse: ...
    def on_trial_end(self, result: dict[str, Any]) -> Any: ...
    def close(self) -> Any: ...
