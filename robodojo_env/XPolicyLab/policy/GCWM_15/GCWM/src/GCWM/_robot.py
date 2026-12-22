# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Robot-independent core of a robot class.

The robot class (:class:`GCWM.robodojo_xpl_rgb.RobodojoOfficialColourRobot`, built on
:class:`GCWM.robodojo.RobodojoRobot`) is the only object a policy sees.  Every public
method maps 1:1 onto one tool of the host and returns a frozen dataclass; this
module holds what all of them share: the backend dispatch with the call ledger, the episode guard
(``EpisodeFinished`` once the task predicate fired or the host stopped the
episode), image / world-map / artifact access and the ``show`` request used
by the ``on-demand`` image policy.

Subclasses set the class attributes below and implement
:meth:`_state_from_envelope` (turn the host's observation envelope into their
``State`` dataclass) and :meth:`_summary_dict` (a small dict the tool
feedback shows after every turn).  Public methods are rendered into the model-facing
API reference from their signatures and docstrings, so every attribute or
method that is not meant for the policy must start with an underscore.
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable
from functools import wraps
from typing import Any, ClassVar

from ._backend import (
    Backend, EpisodeFinished, Ledger, MotionPaused, ToolError, VisualEvidenceRequired, raise_for_error, unwrap,
)


def motion_command(method):
    """Keep a rejected motion latched even if the cell catches its validation error."""
    @wraps(method)
    def checked(self, *args, **kwargs):
        preview = kwargs.get("preview", False)
        if not preview:
            self._ledger.require_motion_allowed()
        try:
            result = method(self, *args, **kwargs)
            # Finish skill bookkeeping (including removal of stale support)
            # before yielding control. Do not run the rest of a success path.
            if self._ledger.drop_interrupted:
                raise MotionPaused()
            return result
        except VisualEvidenceRequired as exc:
            previous_pause = self._ledger.motion_pause
            self._ledger.pause_motion(method.__name__, str(exc), exc.step, evidence_arm=exc.arm,
                                      evidence_issue=exc.issue, evidence_kind=exc.kind,
                                      evidence_purpose=getattr(exc, "purpose", None))
            if (previous_pause is None and self._ledger.motion_pause is not None
                    and (recovery := getattr(exc, "recovery", None))):
                self._ledger.motion_pause.update(action_allowed=False, recovery=dict(recovery))
            raise
        except Exception as exc:
            if not preview:
                self._ledger.pause_motion(method.__name__, f"{type(exc).__name__}: {exc}")
            raise

    return checked


class RobotBase:
    """Shared machinery of every robot class (see the module docstring)."""

    #: The robot's name.
    NAME: ClassVar[str] = ""
    #: Camera names accepted by :meth:`image`, :meth:`world_map` and :meth:`show`.
    CAMERAS: ClassVar[tuple[str, ...]] = ()
    #: ``(camera, resolution) -> recorded image artifact name``.
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    #: ``(camera, resolution) -> recorded world-map artifact name`` (``.npz``).
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {}
    #: Artifacts attached to a tool result after a turn that moved the robot
    #: (the ``on-motion`` image policy) and the resolution ``show`` uses.
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = ()
    SHOW_RESOLUTION: ClassVar[str] = "high"
    #: Tools that advance the simulator (recorded as stateful in the ledger).
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = frozenset()
    #: Payload keys copied into the ledger summary of a call.
    SUMMARY_KEYS: ClassVar[tuple[str, ...]] = (
        "terminated",
        "truncated",
        "success",
        "final_dist_m",
        "final_eef_pos",
        "steps_used",
        "found",
        "score",
        "world_xyz",
        "center_xyz",
        "step",
    )
    #: Read-only tool that returns the observation envelope of a recorded step.
    STATE_TOOL: ClassVar[str] = "view_env_state"
    #: Members of this base class that the robot does not have (``"done"`` when
    #: its benchmark reports no success while the episode runs, ``"world_map"``
    #: when it records none).  They are left out of the API reference, and the
    #: robot class makes them raise instead of answering with a constant.
    ABSENT_MEMBERS: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, backend: Backend, *, ledger: Ledger | None = None):
        self._backend = backend
        self._ledger = ledger if ledger is not None else Ledger()
        self._last_state: Any = None
        self._done = False
        self._truncated = False
        self._stop_reason: str | None = None
        self._show_requests: list[tuple[str, str | None, bytes]] = []

    # -- host-facing helpers (not part of the policy API) -------------------

    def _take_show_requests(self) -> list[tuple[str, str | None, bytes]]:
        """Drain explicit views captured at the instant of the show call."""
        requests, self._show_requests = self._show_requests, []
        return requests

    def _reported_success(self) -> bool:
        """Whether the benchmark has reported task success during the episode.

        The hosts ask this instead of ``done``: a robot whose benchmark judges
        only the final scene has no ``done`` at all and answers False here.
        """
        return self._done or bool(self._backend.solved())

    def _stop_episode(self, reason: str) -> None:
        """Stop further primitive calls and signal the current policy computation."""
        self._stop_reason = reason
        try:
            self._backend.cancel()
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass

    # -- to be provided by each robot ---------------------------------------

    def _state_from_envelope(self, envelope: dict[str, Any]) -> Any:
        raise NotImplementedError

    def _summary_dict(self) -> dict[str, Any]:
        """A few numbers describing the current state (host-facing, shown per turn)."""
        raise NotImplementedError

    # -- observation shared by every robot ----------------------------------

    @property
    def task(self) -> str:
        """The task instruction given by the benchmark (authoritative)."""
        return str(getattr(self._current_state(), "task", ""))

    @property
    def done(self) -> bool:
        """True once the benchmark's success predicate has fired (sticky)."""
        return self._reported_success()

    def state(self, step: int = -1) -> Any:
        """Read the recorded proprioceptive state of step ``step`` (``-1`` = latest)."""
        # Allow host diagnostics to inspect the last sample without reopening a
        # finished episode or making a backend call from the actor.
        if (step == -1 and self._truncated and self._stop_reason is None
                and self._ledger.current_cell is None and getattr(self._last_state, "truncated", False)):
            return self._last_state
        payload = self._readonly(self.STATE_TOOL, {"step": int(step)})
        state = self._state_from_envelope(payload)
        if step == -1:
            self._last_state = state
        return state

    def image(self, camera: str, *, resolution: str = "high", step: int = -1) -> Any:
        """Load a recorded camera image as a ``numpy`` uint8 array (H, W, 3), RGB.

        Pixel coordinates are (row, col) with row 0 at the top and col 0 at the
        left; pass the same ``camera`` and ``resolution`` to the back-projection
        helpers.  ``step`` selects the recorded step (``-1`` = latest).
        """
        data = self.artifact(self._image_name(camera, resolution), step=step)
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(img.convert("RGB"))

    def sim_frames(self, step: int = -1, *, sim_step: int | None = None) -> list[dict[str, Any]]:
        """Read the views already sent to the model for primitive step ``step``.

        ``step`` is the primitive step (``-1`` means the latest); ``sim_step``
        selects the original one-based frame number. Numbers may have gaps.
        Only cameras shown for that frame are available. Each result
        includes ``seq``, ``source_step``, ``sim_step``, ``tool`` and RGB numpy
        arrays in its ``images`` mapping.
        """
        reader = getattr(self._backend, "sim_frames", None)
        if not callable(reader):
            raise RuntimeError("this backend does not record simulator frames")
        index = int(sim_step) if sim_step is not None else None
        frames = reader(step=int(step), sim_step=index)
        if index is not None and not frames:
            raise IndexError(f"sim_step {index} unavailable at step={step}. Only frames sent to the model are available.")
        import numpy as np
        from PIL import Image

        decoded = []
        for frame in frames:
            images = {}
            for camera, data in frame["images"].items():
                with Image.open(io.BytesIO(data)) as image:
                    images[camera] = np.asarray(image.convert("RGB"))
            decoded.append({**frame, "images": images})
        return decoded

    def world_map(self, camera: str, *, resolution: str = "high", step: int = -1) -> Any:
        """Load the per-pixel world coordinates of a recorded image.

        Returns a ``numpy`` float array (H, W, 3): ``world_map[row, col]`` is
        the [x, y, z] of the surface seen at that pixel (zeros / non-finite
        where depth is invalid).  Load it to reason about many pixels at once.
        """
        key = (camera, resolution)
        if key not in self.WORLD_MAP_ARTIFACTS:
            raise ValueError(
                f"no world map for camera={camera!r} resolution={resolution!r}; "
                f"available: {sorted(self.WORLD_MAP_ARTIFACTS)}"
            )
        data = self.artifact(self.WORLD_MAP_ARTIFACTS[key], step=step)
        import numpy as np

        loaded = np.load(io.BytesIO(data))
        if isinstance(loaded, np.ndarray):  # a bare .npy array
            return loaded
        with loaded as archive:  # an .npz archive: "array" or its first member
            name = "array" if "array" in archive.files else archive.files[0]
            return np.asarray(archive[name])

    def show(self, camera: str, *, step: int = -1, sim_step: int | None = None) -> None:
        """Attach one original camera PNG to this turn's feedback."""
        index, data = self._shown_camera(camera, step, sim_step)
        source = f"sim_{sim_step:03d}" if sim_step is not None else ("final" if index else "initial")
        label = f"original_step_{index:04d}_{source}_{camera}.png"
        if not any(name == label and png == data for name, _, png in self._show_requests):
            self._show_requests.append((label, camera, data))

    def _shown_camera(self, camera: str, step: int, sim_step: int | None) -> tuple[int, bytes]:
        if camera not in self.CAMERAS:
            raise ValueError(f"camera must be one of {self.CAMERAS}")
        index = getattr(self._backend, "recorded_index", int)(step)
        if sim_step is None:
            return index, self.artifact(self._image_name(camera, "high"), step=index)
        frames = self._backend.sim_frames(index, sim_step=sim_step, only_camera=camera)
        if not frames or camera not in frames[0]["images"]:
            raise ValueError(f"{camera} unavailable at step={index}, sim_step={sim_step}. "
                             "Only camera views already sent to the model are available.")
        return index, frames[0]["images"][camera]

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return the raw bytes of a recorded artifact by name (advanced)."""
        record = self._ledger.open("artifact", {"name": name, "step": step}, stateful=False)
        started = time.perf_counter()
        try:
            data = self._backend.artifact(name, step=int(step))
            record.ok = True
            record.summary = {"bytes": len(data)}
            return data
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.elapsed_s = time.perf_counter() - started
            self._ledger.commit(record)

    # -- internals ----------------------------------------------------------

    @classmethod
    def _image_name(cls, camera: str, resolution: str) -> str:
        key = (camera, resolution)
        if key not in cls.IMAGE_ARTIFACTS:
            raise ValueError(
                f"camera must be one of {cls.CAMERAS} and resolution one of "
                f"{sorted({r for _, r in cls.IMAGE_ARTIFACTS})}"
            )
        return cls.IMAGE_ARTIFACTS[key]

    def _current_state(self) -> Any:
        if self._last_state is None:
            return self.state()
        return self._last_state

    def _guard(self) -> None:
        if self._stop_reason is not None:
            raise EpisodeFinished(self._stop_reason)
        if self._done:
            raise EpisodeFinished("terminated")
        if self._truncated:
            raise EpisodeFinished("truncated")

    def _absorb(self, envelope: dict[str, Any] | None) -> None:
        """Record the latest state and latch the episode flags.

        ``terminated`` / ``truncated`` come from the envelope and from the
        parsed state when it has attributes of those names, so a robot whose
        host names them differently maps them in ``_state_from_envelope``
        instead of overriding this method.
        """
        if envelope is None:
            return
        state = self._state_from_envelope(envelope)
        self._last_state = state
        if envelope.get("terminated") or getattr(state, "terminated", False):
            self._done = True
        if envelope.get("truncated") or getattr(state, "truncated", False):
            self._truncated = True

    def _summary(self, tool: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {key: payload[key] for key in self.SUMMARY_KEYS if key in payload}

    def _motion_summary(self, tool, payload, envelope) -> dict[str, Any]:
        summary = self._summary(tool, payload)
        if envelope is not None and envelope.get("step") is not None:
            summary["step"] = int(envelope["step"])
        return summary

    def _readonly(
        self, tool: str, kwargs: dict[str, Any], *, allow_error_key: str | None = None,
        refine_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        # A read must not restart work after cancellation. The last observation
        # and recorded images remain available to the host for final reporting.
        if self._stop_reason is not None or self._truncated or self._done:
            self._guard()
        record = self._ledger.open(tool, kwargs, stateful=False)
        started = time.perf_counter()
        try:
            payload, envelope = unwrap(self._backend.execute_tool(tool, kwargs), tool)
            if envelope is not None:
                # The state tool returns the observation envelope itself; for a
                # read-only tool that envelope *is* the payload.
                # A historical state or camera lookup must never replace the
                # live endpoint used by the next motion, even after a timeout.
                if tool != self.STATE_TOOL or kwargs.get("step", -1) == -1:
                    self._absorb(envelope)
                payload = envelope
            if allow_error_key is None or allow_error_key not in payload:
                raise_for_error(tool, payload)
            if refine_result is not None:
                # Publish the same verdict to the live hook and the caller.
                refine_result(payload)
            record.ok = True
            record.summary = self._summary(tool, payload)
            if tool == "view_env_state" and envelope is not None:
                self._ledger.mark_snapshot(record, envelope)
            if tool == "scene" and kwargs.get("op") == "protect":
                obstacles = payload.get("obstacles")
                box = obstacles.get(kwargs["name"]) if isinstance(obstacles, dict) else None
                if isinstance(box, dict) and "center" in box and "size" in box:
                    record.summary["registered_box"] = box
            return payload
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.elapsed_s = time.perf_counter() - started
            self._ledger.commit(record)

    def _stateful(
        self,
        tool: str,
        kwargs: dict[str, Any],
        build: Callable[[dict[str, Any]], Any],
        *,
        milestones: dict[str, int] | None = None,
    ) -> Any:
        self._guard()
        bind = self._ledger.bind_action
        if milestones is not None and bind is None:
            raise ValueError("Explicit milestones require an active episode plan.")
        # Resolve the assignment before dispatch. Never forward plan IDs to the simulator.
        try:
            if bind and milestones is not None and getattr(self, "_lite_mode", False):
                # Share only the recorder's validated subset with the scene graph.
                resolved = {}
                check = bind(tool, kwargs, milestones, resolved=resolved)
                milestones = resolved
            else:
                check = bind(tool, kwargs, milestones) if bind else None
        except ValueError as exc:
            self._ledger.pause_motion("milestone_assignment", str(exc))
            raise MotionPaused() from exc
        record = self._ledger.open(tool, kwargs, stateful=True, milestones=milestones)
        steps_before = self._backend.env_steps()
        started = time.perf_counter()
        try:
            if self._ledger.audit and (reason := self._ledger.audit.before_motion(self._ledger, record)):
                # This request did not reach the backend, even without a step counter.
                record.env_steps = 0
                self._ledger.pause_motion(tool, reason)
                raise MotionPaused(reason)
            payload, envelope = unwrap(self._backend.execute_tool(tool, kwargs), tool)
            self._absorb(envelope)
            # Capture this endpoint before later calls can read a different step.
            record.summary = self._motion_summary(tool, payload, envelope)
            if payload.get("interrupted") or payload.get("code") == "tool_cancelled":
                raise EpisodeFinished(self._stop_reason or "cancelled")
            raise_for_error(tool, payload)
            result = build(payload)
            record.ok = True
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.elapsed_s = time.perf_counter() - started
            steps_after = self._backend.env_steps()
            if record.env_steps is None and steps_before is not None and steps_after is not None:
                record.env_steps = max(0, steps_after - steps_before)
            self._ledger.commit(record)
        # Commit first so a failed motion keeps its original pause and measurements.
        if check is not None:
            try:
                check(record, result)
            except Exception as exc:
                # The action already ran. A bookkeeping failure must not suggest a retry.
                record.summary["recording_error"] = type(exc).__name__
                if not self._ledger.memory.lite_mode:
                    self._ledger.pause_motion(tool, "Action returned but progress logging failed. Inspect before continuing.",
                                              record.summary.get("step"))
        return result


__all__ = ["RobotBase", "ToolError"]
