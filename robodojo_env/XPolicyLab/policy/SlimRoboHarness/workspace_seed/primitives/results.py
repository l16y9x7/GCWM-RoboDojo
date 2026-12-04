"""Typed results returned by embodied primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Result:
    """Primitive outcome, separating action execution from verified success.

    ``ok`` remains a conservative success flag for existing callers. A completed
    command whose physical outcome is unknown has ``action_ok=True`` and
    ``status='needs_verification'``, while ``ok`` stays false.
    """

    ok: bool
    primitive: str
    evidence: str
    observation: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    action_ok: bool | None = None
    status: str | None = None

    def __post_init__(self) -> None:
        if self.status is None:
            self.status = "passed" if self.ok else "failed"
        if self.status not in {"passed", "failed", "needs_verification"}:
            raise ValueError(f"invalid primitive result status: {self.status!r}")
        if self.needs_verification:
            self.ok = False

    @property
    def needs_verification(self) -> bool:
        return self.status == "needs_verification"

    @property
    def verification_required(self) -> bool:
        return self.needs_verification

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def require(self) -> Result:
        """Require verified success; unknown outcomes do not pass this guard."""

        if self.needs_verification:
            raise RuntimeError(f"{self.primitive} needs verification: {self.evidence}")
        if not self.ok:
            raise RuntimeError(f"{self.primitive} failed: {self.error or self.evidence}")
        return self
