"""Typed results returned by embodied primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Result:
    """Uniform primitive outcome: success flag + machine-checkable evidence."""

    ok: bool
    primitive: str
    evidence: str
    observation: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def require(self) -> Result:
        """Raise if the primitive failed; otherwise return self."""

        if not self.ok:
            raise RuntimeError(f"{self.primitive} failed: {self.error or self.evidence}")
        return self
