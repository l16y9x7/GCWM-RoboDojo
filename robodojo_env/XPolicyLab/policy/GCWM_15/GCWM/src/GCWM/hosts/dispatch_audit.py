"""Optional, single-episode journal of the native action/observation handshake."""

from __future__ import annotations

import json
from pathlib import Path
from time import time
from uuid import uuid4

import numpy as np


class DispatchRejected(ValueError):
    """A local preflight rejected a command before the client could consume it."""


_KEYS = {f"{side}_{joint}_joint_state": n
         for side in ("left", "right") for joint, n in (("arm", 6), ("ee", 1))}


def _joints(packet, *, command=False):
    """Match the ARX command schema. Feedback may also carry poses or scalar jaw readings."""
    if not isinstance(packet, dict) or (command and packet.keys() != _KEYS.keys()):
        raise ValueError("Expected the two arm and two gripper channels")
    result = {}
    for key, n in _KEYS.items():
        try:
            values = np.asarray(packet.get(key))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed {key}") from exc
        if not command and n == 1 and values.size == 1:
            values = values.reshape(1)
        if (values.shape != (n,) or values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()):
            raise ValueError(f"Invalid {key}, expected {n} finite real values")
        if command and n == 1 and not 0 <= values[0] <= 1:
            raise ValueError(f"Invalid {key}, expected an opening in [0, 1]")
        result[key] = values.astype(float).tolist()
    return result


class DispatchAudit:
    """Called under the Bridge condition, except bind() before the first step of a skill."""

    def __init__(self, directory):
        self.path = Path(directory).resolve() / "dispatch.live.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.episode = uuid4().hex
        self.seq = 0
        self.context = {}
        self.sent = False
        self.pending = False
        self.fault = None

    def bind(self, memory, tool, endpoint):
        self.context = dict(tool=tool, endpoint=endpoint)
        # Copy only decision identifiers; archive() materializes the entire episode.
        decisions = getattr(memory, "_decisions", ())
        if decisions:
            current = decisions[-1]
            self.context.update({key: current[key] for key in (
                "decision_id", "call_index", "cell", "milestone_id", "assignments", "snapshot_id"
            ) if key in current})

    def _write(self, phase, **fields):
        row = dict(episode=self.episode, seq=self.seq, phase=phase, wall_time=time(),
                   **self.context, **fields)
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        except (OSError, ValueError, TypeError) as exc:
            self.fault = f"Dispatch journal unavailable ({type(exc).__name__})"
            raise RuntimeError(self.fault) from exc

    def prepare(self, action, obs, serial):
        self.seq += 1
        self.sent = False
        try:
            state = _joints(obs.get("state") if isinstance(obs, dict) else None)
            command = _joints(action, command=True)
        except ValueError as exc:
            self._write("rejected", reason=str(exc), stage="preflight", dispatched=False)
            raise DispatchRejected(str(exc)) from exc
        self._write("validated", observation=serial, before=state, action=command)
        self.pending = True
        return command

    def dispatched(self):
        self._write("dispatched")
        self.sent = True

    def reject(self, reason):
        self.fault = reason
        self.pending = False
        self._write("rejected", reason=reason, stage="feedback", dispatched=self.sent)

    def feedback(self, obs, serial):
        if self.pending and not self.sent:
            self.reject("Observation arrived before the client consumed the action")
            return
        try:
            state = _joints(obs.get("state") if isinstance(obs, dict) else None)
        except ValueError as exc:
            self.reject(str(exc))
            return
        self._write("feedback" if self.pending else "observation", observation=serial, state=state)
        self.pending = False

    def terminal(self):
        # A terminal reply may replace feedback or cancel a queued action outright.
        self._write("terminal", dispatched=self.sent)
        self.pending = False
