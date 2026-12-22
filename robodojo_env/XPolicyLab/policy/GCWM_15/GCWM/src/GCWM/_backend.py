# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Backend contract, error types and the per-episode call ledger.

A backend is whatever executes a primitive for real
(:class:`GCWM.hosts.robodojo_native.NativeBackend`: ``execute_tool`` / ``solved``).  The
robot classes in this package only ever talk to a backend through this small
contract, so the same policy code runs against a fake backend in tests and
against a live simulator in an evaluation.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from .preview_history import PreviewHistory
from .preview_search import PreviewSearch, PreviewSearchStopped
from .scene_memory import SceneMemory


class Backend(Protocol):
    """Minimal dispatch contract implemented by every backend."""

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        """Run one primitive and return its native result."""

    def solved(self) -> bool:
        """Whether the environment's own success predicate has fired."""

    def artifact(self, name: str, step: int = -1) -> bytes:
        """Return the bytes of a recorded observation artifact."""

    def sim_frames(self, step: int = -1, *, sim_step=None, only_camera=None) -> list[dict[str, Any]]:
        """Return previously shown views with their original frame numbers."""

    def env_steps(self) -> int | None:
        """Total simulator steps executed so far (``None`` if unknown)."""

    def cancel(self) -> None:
        """Interrupt the primitive that is currently executing, if any."""


class ToolError(RuntimeError):
    """A primitive refused the call or failed while running.

    Raised for bad arguments, service failures and out-of-range lookups.
    Measured outcomes (a grasp that did not lift, a servo that stopped short,
    a segmentation with no mask) are *not* errors: they are returned as
    result fields so a policy can branch on them.
    """

    def __init__(self, tool: str, message: str, payload: dict[str, Any] | None = None):
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.message = message
        self.payload = payload or {}


class MotionPaused(BaseException):
    """A failed action stopped further motion in the current Python call."""


class VisualEvidenceRequired(ValueError):
    """A guarded stroke needs evidence before any action is dispatched."""

    def __init__(self, arm: str, step: int, reason: str, *, argument_error: bool = False):
        super().__init__(reason)
        self.arm = arm
        self.step = step
        self.issue = "argument_format" if argument_error else "visual_evidence"


class GraspEvidenceRequired(VisualEvidenceRequired):
    """A precision close was withheld before dispatch."""

    kind = "grasp_evidence_required"
    purpose = "grasp"

    def __init__(self, arm: str, step: int, reason: str, *, argument_error: bool = False):
        self.reason = reason
        if argument_error:
            hint = (f"Reuse the delivered step {step} view if both contacts and their depth are clear. "
                    "Otherwise keep the jaws open and inspect or realign.")
        else:
            hint = (f"Inspect action step {step} (robo.show(camera, step={step}) for full size), then call "
                    "robo.grasp_check with both pad contacts, depth and aligned=True only when clear. "
                    "If a contact is hidden, keep the jaws open and change the view or realign.")
        super().__init__(arm, step, f"{reason}. {hint}", argument_error=argument_error)


class ContactEvidenceRequired(VisualEvidenceRequired):
    """The current contact must be visible before release or insertion."""

    kind = "contact_evidence_required"

    def __init__(self, arm: str, purpose: str, step: int, reason: str, *,
                 argument_error: bool = False, flat_allowed: bool = False,
                 withdrawal_mm: tuple[float, float] | None = None):
        self.reason = reason
        self.purpose = purpose if withdrawal_mm is None else None
        if withdrawal_mm is not None:
            measured, minimum = withdrawal_mm
            super().__init__(arm, step, (
                f"{arm} retreat at step {step} measured {measured:.2f} mm along the original finger axis. "
                f"Clearance requires >{minimum:.2f} mm. Only if unloaded and the route is clear, "
                "continue straight back with path='line', gripper=robo.KEEP and unchanged wrist orientation. "
                "Verify separation before opening."
            ))
            return
        flat = flat_allowed and purpose == "release"
        option = ", flat_support=True" if flat else ""
        hint = (f"Keep the grip. Check cam_head and cam_{arm}_wrist first. "
                f"Call robo.contact_check('{arm}', '{purpose}', step={step}, "
                f"camera=cam, edges=marks{option}). Use one camera or map each mark to its camera. ")
        if flat:
            hint += "For flat placement, mark two support edges including the far edge using current views."
        else:
            hint += ("Only for a hidden precision contact, use an empty, unassigned hand "
                     "as an observer. Never turn a load for a camera view.")
        super().__init__(arm, step, f"{reason}. {hint}", argument_error=argument_error)


# These pauses request an observation. They do not establish a motion failure.
EVIDENCE_PAUSES = (GraspEvidenceRequired.kind, ContactEvidenceRequired.kind, "insert_observation")


class EpisodeFinished(BaseException):  # noqa: N818 - deliberate BaseException
    """The episode is over; the policy should return.

    This derives from ``BaseException`` (like ``KeyboardInterrupt``) so that a
    policy's ``except Exception`` blocks do not swallow it.  ``reason`` is one
    of ``"terminated"`` (task success), ``"truncated"`` (simulator step
    budget), ``"timeout"`` (host wall-clock budget) or ``"cancelled"``.
    """

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def unwrap(result: Any, tool: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Split a backend result into ``(primitive_payload, state_envelope)``.

    The result of every state-changing tool comes in an observation
    envelope (``step``, ``state``, ``terminated``, ``log.result`` ...).  The
    primitive's own return value lives at ``log.result``.  Read-only tools
    return their payload directly, in which case the envelope is ``None``.
    """

    payload = getattr(result, "result", result)
    if not isinstance(payload, dict):
        raise ToolError(tool, f"backend returned {type(payload).__name__}, not a dict")
    log = payload.get("log")
    if isinstance(log, dict) and "state" in payload:
        inner = log.get("result")
        if not isinstance(inner, dict):
            inner = {"value": inner}
        return inner, payload
    return payload, None


def raise_for_error(tool: str, payload: dict[str, Any]) -> None:
    """Raise :class:`ToolError` when a payload carries a backend error."""

    error = payload.get("error")
    if error:
        raise ToolError(tool, str(error), payload)


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


@dataclass
class CallRecord:
    """One ``robo.<tool>(...)`` call as seen by the library."""

    index: int
    tool: str
    kwargs: dict[str, Any]
    started_at: float
    elapsed_s: float
    ok: bool
    stateful: bool
    env_steps: int | None = None
    error: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    # Only repeated, identical state reads share an index. Keep these fields
    # outside summary, which is also consumed by the controller and model.
    count: int = 1
    first_elapsed_s: float | None = None
    last_started_at: float | None = None
    last_elapsed_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        if self.count == 1:
            for key in ("count", "first_elapsed_s", "last_started_at", "last_elapsed_s"):
                del record[key]
        record["kwargs"] = {k: _jsonable(v) for k, v in self.kwargs.items()}
        record["summary"] = {k: _jsonable(v) for k, v in self.summary.items()}
        return record


@dataclass(frozen=True)
class GraspChange:
    """A jaw warning and the closure step of each affected hand."""

    reason: str
    starts: dict[str, int]


def motion_failure(record: CallRecord) -> str | None:
    """Describe a failed command using its measured outcome."""
    if error := getattr(record, "error", None):
        return str(error)
    summary = record.summary
    outcomes = {"": summary, **(summary.get("arms") or {})}
    for arm, outcome in outcomes.items():
        if outcome.get("ik_error") or outcome.get("blocked") or any(
            outcome.get(key) is False for key in ("reached", "feasible", "success")
        ):
            reason = outcome.get("ik_error") or outcome.get("reason")
            if not reason:
                reason = "blocked" if outcome.get("blocked") else "command did not reach its target"
            return f"{arm}: {reason}" if arm else str(reason)
    return None


class Ledger:
    """Dense journal. Identical reads may share one row, never an action or measurement ID."""

    def __init__(
        self, live_hook: Callable[[str, CallRecord, dict[str, Any]], None] | None = None
    ) -> None:
        self._records: list[CallRecord] = []
        self._repeated_reads = 0
        self._last_snapshot: tuple | None = None
        self._snapshot: tuple | None = None
        self._deferred_start: CallRecord | None = None
        self._read_update: CallRecord | None = None
        self._live_hook = live_hook
        self.audit = None
        self._context: dict[str, Any] = {}
        self.cell_endpoint: int | None = None
        self.pinch_reviews: dict[str, int] = {}  # advisory, scoped to one Python call
        self.endpoint_views: list[str] = []
        self.motion_pause: dict[str, Any] | None = None
        self.drop_interrupted = False
        self.contact_guide: tuple | None = None
        self.preview_search: PreviewSearch | None = None
        self.preview_history = PreviewHistory()
        self.memory = SceneMemory()
        self.preview_plan: Callable[[], dict] = dict
        self._preview_focus: dict[tuple[int | None, str, str], tuple[str, str]] = {}
        self.preview_starts: dict = {}
        self._preview_notice: tuple[int | None, str, str] | None = None
        self._blocked_scope: tuple[int | None, str, str] | None = None
        self._blocked_cells = 0
        self._check_motion: Callable[[CallRecord], str | GraspChange | None] | None = None
        self.bind_action: Callable | None = None

    @property
    def total_calls(self) -> int:
        """Primitive count including all reads, distinct from the number of journal rows."""
        return len(self._records) + self._repeated_reads

    @property
    def current_cell(self) -> int | None:
        return self._context.get("cell")

    def set_context(
        self, *, check_motion: Callable[[CallRecord], str | GraspChange | None] | None = None,
        bind_action: Callable | None = None, **context: Any,
    ) -> None:
        """Attach runtime context (for example the current Python cell)."""
        self._flush_reads()
        self._context = {key: value for key, value in context.items() if value is not None}
        self.memory.begin_cell()
        self.cell_endpoint = None
        self.pinch_reviews.clear()
        self.endpoint_views.clear()
        self.preview_search = PreviewSearch(lite_mode=self.memory.lite_mode) if self.current_cell is not None else None
        self._preview_notice = None
        self.motion_pause = None
        self.drop_interrupted = False
        self.contact_guide = None
        self._check_motion = check_motion
        self.bind_action = bind_action if self.current_cell is not None else None

    @staticmethod
    def _plan_scope(plan: dict) -> tuple[int | None, str, str]:
        mid = plan.get("milestone_id")
        target, hint = plan.get("milestone_target"), plan.get("milestone_hint")
        return (mid if type(mid) is int else None, target if isinstance(target, str) else "",
                hint if isinstance(hint, str) else "")

    def set_preview_focus(self, target: str, purpose: str) -> None:
        if any(not isinstance(v, str) or not v.strip() for v in (target, purpose)):
            raise ValueError("supply a target and an operation purpose")
        target = self.memory.focus_label(target.strip())
        self._preview_focus[self._plan_scope(self.preview_plan())] = (target, purpose.strip())

    def _current_preview_scope(self, scope=None, *, pickup=None) -> tuple[int | None, str, str]:
        if scope is None:
            scope = self._plan_scope(self.preview_plan())
        if scope in self._preview_focus:
            target, purpose = self._preview_focus[scope]
            return scope[0], target, purpose
        # No automatic goal change. An explicitly different pickup must not
        # trigger a diagnosis or write a failure against the selected goal.
        if pickup and (name := self.memory.alternative_pickup(scope[0], pickup)):
            return None, name, "pickup"
        # The plan names an outcome, not necessarily a single object. Use its
        # own labels verbatim until the actor identifies a more specific goal.
        return scope

    def note_preview_checks(self, tool, since, results):
        """Pair validated inputs with final outcomes, never with a preceding probe."""
        if self.preview_search is None or not self.memory.lite_mode:
            return
        from .preview_diagnosis import collect

        args = next((r.kwargs for r in self._records[since:] if r.tool == tool), None)
        if args is not None:
            self.preview_search.diagnostics.extend(collect(tool, args, results))

    def record_previews(self, results, routes, *, starts, skill) -> None:
        check_pickup = not skill and self.memory.catalog
        plan = self._plan_scope(self.preview_plan())
        if not results and self.preview_search is not None:
            self.preview_search.note_scope(self._current_preview_scope(plan), results)
        for result, route in zip(results, routes, strict=False):
            oid = self.memory.pickup_subject(route) if check_pickup else None
            scope = self._current_preview_scope(plan, pickup=oid)
            mid, target, purpose = scope
            if self.preview_search is not None:
                self.preview_search.note_scope(scope, [result])
            repeated = self.preview_history.record(
                [result], [route], cell=self.current_cell, target=target, purpose=purpose,
                skill=skill, milestone_id=mid, starts=starts,
                owner_ids=self.memory.owners, physical_epoch=self.memory.physical_epoch,
            )
            if repeated and (mid is not None or target):
                self._preview_notice = scope
        if check_pickup:
            self.memory.pickup_options(plan[0], routes, focus=self._current_preview_scope(plan))

    def finish_previews(self, *, eligible: bool) -> dict | None:
        """Request one diagnosis per streak of three blocked, motionless Python calls."""
        search = self.preview_search
        scope = search.scope if eligible and search and search.only_blocked else None
        if scope and ((scope[0] is None and not scope[1]) or scope != self._current_preview_scope()):
            scope = None
        if scope != self._blocked_scope:
            self._blocked_scope, self._blocked_cells = scope, 0
        if scope is None:
            return None
        self._blocked_cells += 1
        if self._blocked_cells == 3:
            mid, target, purpose = scope
            return dict(milestone_id=mid, target=target, purpose=purpose, blocked_cells=self._blocked_cells)
        return None

    def preview_feedback(self, *, stopped: bool) -> list[dict]:
        scope = self._preview_notice
        if scope is None and stopped:
            scope = (self.preview_search and self.preview_search.scope)
            scope = scope or self._current_preview_scope()
        if scope is None:
            return []
        mid, target, purpose = scope
        if mid is None and not target:
            return []
        return self.preview_history.summary(target=target, purpose=purpose, milestone_id=mid, limit=3)

    def recall_previews(self, target=None, purpose=None) -> list[dict]:
        if target is not None:
            return self.preview_history.summary(target=self.memory.focus_label(target), purpose=purpose)
        mid, focus_target, focus_purpose = self._current_preview_scope()
        if not focus_target and mid is None:
            return []
        return self.preview_history.summary(target=focus_target, purpose=purpose or focus_purpose, milestone_id=mid)

    def review_previews(self, plan: dict, *, allow_unassigned: bool = False) -> list[dict]:
        scope = self._plan_scope(plan)
        mid, target, purpose = scope
        if scope in self._preview_focus and (mid is not None or allow_unassigned):
            target, purpose = self._preview_focus[scope]
            focused = self.preview_history.summary(target, purpose, milestone_id=mid, limit=3)
            same_object = self.preview_history.summary(target, milestone_id=mid, limit=4)
            return (focused + [row for row in same_object if row["purpose"] != purpose])[:4]
        if mid is None:
            return []
        return self.preview_history.summary(target, purpose, milestone_id=mid, limit=4)

    def observe_preview_starts(self, starts: dict) -> None:
        """Use only a measured current endpoint, never a historical state read."""
        if self._records:
            record = self._records[-1]
            if record.stateful or (record.tool == "view_env_state" and record.kwargs.get("step") == -1):
                self.preview_starts = starts

    def pause_motion(
        self, action: str, reason: str, step: int | None = None, *, evidence_arm: str | None = None,
        evidence_issue: str = "visual_evidence", evidence_kind: str = "grasp_evidence_required",
        evidence_purpose: str | None = None,
    ) -> None:
        if self.current_cell is not None and self.motion_pause is None:
            self.motion_pause = {"action": action, "reason": reason, "step": step}
            if evidence_arm is not None:
                self.motion_pause.update(kind=evidence_kind, arm=evidence_arm, issue=evidence_issue)
                if evidence_issue == "visual_evidence" and evidence_purpose:
                    self.memory.evidence_attempt(evidence_arm, evidence_purpose, step, reason)

    def _emit(self, phase: str, record: CallRecord) -> None:
        if self._live_hook is None:
            return
        try:
            self._live_hook(phase, record, dict(self._context))
        except Exception:
            # Telemetry must never change primitive behaviour.
            pass

    def _recorded_view(self, record: CallRecord) -> bool:
        return (self.memory.lite_mode and self.current_cell is not None
                and self._context.get("tool") == "python"
                and record.tool == "view_env_state" and not record.stateful
                and len(record.kwargs) == 1 and type(record.kwargs.get("step")) is int)

    def mark_snapshot(self, record: CallRecord, envelope: dict[str, Any]) -> None:
        """Compare actual recorded endpoints, never just repeated requests for step=-1."""
        if (not self._recorded_view(record) or type(envelope.get("step")) is not int
                or envelope["step"] < 0 or not isinstance(envelope.get("state"), dict)):
            return
        try:
            # Plain recorded values only. Never compare arbitrary arrays, or
            # retain the backend's mutable state by reference.
            frame = json.dumps((envelope, record.summary), allow_nan=False, separators=(",", ":"))
        except Exception:
            return  # Non-serializable telemetry is kept as a separate record.
        # A first latest-state read can itself set memory.step at commit.
        live_step = envelope["step"] if record.kwargs["step"] == -1 else self.memory.step
        self._snapshot = (self.memory.physical_epoch, live_step, frame)

    def _publish_reads(self) -> None:
        # The live reader uses the latest event per index. Emit cumulative
        # checkpoints, not fictitious extra calls or a new protocol phase.
        if self._read_update is not None:
            self._emit("end", self._read_update)
            self._read_update = None

    def _flush_reads(self) -> None:
        self._publish_reads()
        if self._deferred_start is not None:
            self._emit("start", self._deferred_start)
            self._deferred_start = None
        self._last_snapshot = self._snapshot = None

    def _merge_read(self, record: CallRecord) -> bool:
        stamp = self._snapshot if record.ok and not record.error and not record.env_steps else None
        self._snapshot = None
        if self._deferred_start is not None:
            if (stamp is not None and stamp == self._last_snapshot
                    and record is self._records[-1] and self._deferred_start.index == record.index):
                # No memory commit for the discarded tentative row. Its index
                # belongs to the next distinct call, including a measurement.
                self._deferred_start = None
                self._records.pop()
                first = self._records[-1]
                if first.count == 1:
                    first.first_elapsed_s = first.elapsed_s
                first.count += 1
                first.elapsed_s += record.elapsed_s
                first.last_started_at = record.started_at
                first.last_elapsed_s = record.elapsed_s
                self._repeated_reads += 1
                self._read_update = first
                if first.count & (first.count - 1) == 0 or first.count % 1024 == 0:
                    self._publish_reads()
                return True
            self._flush_reads()  # Changed frame or error gets its own start and end.
        self._last_snapshot = stamp
        return False

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[CallRecord]:
        return iter(self._records)

    @property
    def records(self) -> list[CallRecord]:
        return list(self._records)

    def require_motion_allowed(self) -> None:
        if self.preview_search and self.preview_search.stopped:
            raise PreviewSearchStopped()
        if self.motion_pause is not None:
            raise MotionPaused()
        self.memory.require_plan()

    def open(self, tool: str, kwargs: dict[str, Any], *, stateful: bool, milestones=None) -> CallRecord:
        self.memory.check_call(tool, kwargs, stateful=stateful)
        if stateful:
            self.require_motion_allowed()
            self.preview_starts = {}
        elif self.preview_search and self.preview_search.stopped and (
            tool == "hold" or (tool == "scene" and kwargs.get("op") != "scene")
        ):
            raise PreviewSearchStopped()
        record = CallRecord(
            index=len(self._records),
            tool=tool,
            kwargs=dict(kwargs),
            started_at=time.time(),
            elapsed_s=0.0,
            ok=False,
            stateful=stateful,
        )
        continuing = (self._last_snapshot is not None and self._deferred_start is None
                      and self._recorded_view(record) and self._records[-1].kwargs == kwargs)
        if not continuing:
            self._flush_reads()
        self._records.append(record)
        if tool == "locate":
            self.memory.begin_measurement(record)
        if stateful or tool.startswith("preview_"):
            self.memory.decision(record, self.current_cell, self._current_preview_scope(), milestones)
        if continuing:
            self._deferred_start = replace(record, summary={})
        else:
            self._emit("start", record)
        return record

    def projection_changed(self):
        self.preview_history.geometry_changed()
        self._preview_notice = None
        if self.preview_search:
            self.preview_search.geometry_changed()
        self.memory.projected_geometry(self.preview_history.geometry_version)

    def commit(self, record: CallRecord) -> None:
        """Publish the final state of a call to the optional live hook."""
        if self._merge_read(record):
            return
        estimates_changed = record.ok and (
            record.tool == "hold" or (record.tool == "scene" and record.kwargs.get("op") != "scene")
        )
        if estimates_changed or (record.stateful and record.env_steps != 0):
            self.preview_history.geometry_changed()
            self._preview_notice = None
            if self.preview_search:
                self.preview_search.geometry_changed()
        if record.stateful and self.current_cell is not None:
            # An original requested after a move belongs only to that endpoint.
            self.cell_endpoint = record.summary.get("step")
            self.endpoint_views.clear()
            reason = motion_failure(record)
            if self.memory.lite_mode and not record.error:
                # A missed accuracy target is feedback. Keep the physical
                # failure latch for collisions, missing IK and controller stalls.
                outcomes = [record.summary, *(record.summary.get("arms") or {}).values()]
                if not any(o.get("blocked") or o.get("ik_error") or o.get("collision")
                           or o.get("feasible") is False for o in outcomes if o):
                    reason = None
            # A command failure and a change in the opposite jaw can coincide.
            # Preserve the original pause and retain both causes for attribution.
            if self._check_motion is not None:
                issue = self._check_motion(record)
                if isinstance(issue, GraspChange):
                    record.summary["grasp_changes"] = issue.starts
                    issue = issue.reason
                if not self.memory.lite_mode:
                    reason = reason or issue
            if reason:
                self.pause_motion(record.tool, reason, record.summary.get("step"))
        if (record.stateful and self.memory.lite_mode and record.summary.get("grasp_alerts")
                and self._context.get("tool") in ("python", "finish", "give_up")):
            # A final hold or return home can also be interrupted outside a Python cell.
            self.drop_interrupted = True
            if self.motion_pause is None:
                self.motion_pause = dict(action=record.tool, reason=record.summary["reason"],
                                         step=record.summary.get("step"))
        guards = self.memory.projection_key() if record.tool == "locate" else None
        self.memory.commit(record, self.preview_history.geometry_version)
        if guards is not None and (guards != self.memory.projection_key() or record.summary.get("slide_proxy")
                                   or record.summary.get("prior_bounds_changed")):
            self.projection_changed()
        self._emit("end", record)

    def stateful_calls(self) -> int:
        return sum(1 for record in self._records if record.stateful)

    def env_steps(self) -> int:
        return sum(record.env_steps or 0 for record in self._records)

    def write_jsonl(self, path: str | Path) -> None:
        self._flush_reads()
        location = Path(path)
        location.parent.mkdir(parents=True, exist_ok=True)
        with location.open("w", encoding="utf-8") as handle:
            for record in self._records:
                handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


__all__ = [
    "Backend",
    "CallRecord",
    "EpisodeFinished",
    "Ledger",
    "ToolError",
    "raise_for_error",
    "unwrap",
]
