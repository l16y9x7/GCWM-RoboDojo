"""Select RGB evidence from completed action cells, using Bridge receive order."""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._backend import CallRecord

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
PRIMARY_METHODS = ("uniform6", "uniform6x2", "flow6", "multiview12")
METHODS = (
    "off",
    *PRIMARY_METHODS,
    "uniform6_plus_flow1",
    "uniform7",
    "multiview6",
    "uniform12",
)
TRIGGERS = ("after_cell", "on_request", "on_error")


@dataclass(frozen=True)
class ReviewConfig:
    method: str = "off"
    trigger: str = "after_cell"

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"review method must be one of {METHODS}, got {self.method!r}")
        if self.trigger not in TRIGGERS:
            raise ValueError(f"review trigger must be one of {TRIGGERS}, got {self.trigger!r}")

    @classmethod
    def from_settings(cls, method: str = "off", trigger: str = "after_cell") -> ReviewConfig:
        return cls(os.environ.get("ROBODOJO_REVIEW_METHOD", method),
                   os.environ.get("ROBODOJO_REVIEW_TRIGGER", trigger))

    @property
    def enabled(self) -> bool:
        return self.method != "off"

    @property
    def offers_review_last(self) -> bool:
        return self.enabled and self.trigger in ("on_request", "on_error")


def action_error_signals(
    records: list[CallRecord], result: dict[str, Any]
) -> list[dict[str, Any]]:
    """Explain explicit failures in this action cell using its own primitive feedback."""
    signals = []
    for record in records:
        if not record.stateful or record.error == "EpisodeFinished: terminated":
            continue
        summary = record.summary
        if not record.ok:
            reason = "primitive_error"
        elif record.tool in ("move_pose", "move_both") and summary.get("blocked"):
            reason = "blocked"
        elif record.tool in ("move_pose", "move_both") and summary.get("ik_error"):
            reason = "ik_error"
        elif record.tool in ("move_pose", "move_both", "home") and summary.get("reached") is False:
            reason = "not_reached"
        else:
            continue
        signal: dict[str, Any] = {"reason": reason, "tool": record.tool, "call": record.index}
        if (step := summary.get("step")) is not None:
            signal["step"] = step
        if (arm := record.kwargs.get("arm")) is not None:
            signal["arm"] = arm
        if detail := record.error or summary.get(reason) or summary.get("reason"):
            signal["detail"] = detail
        signals.append(signal)
    if exception := result.get("exception"):
        detail = exception.strip().splitlines()[-1] if exception.strip() else exception
        if not any(signal.get("detail") == detail for signal in signals):
            signals.append({"reason": "cell_exception", "detail": detail})
    if result.get("status") == "timeout":
        signals.append({"reason": "timeout"})
    return signals


def uniform(values: list[int], count: int) -> list[int]:
    """Sample actual receive positions including endpoints. Half-way ties go to the earlier one."""
    if count < 1:
        raise ValueError("sample count must be positive")
    if count == 1:
        return values[-1:]
    if len(values) <= count:
        return list(values)
    divisions = count - 1
    return [
        values[(2 * i * (len(values) - 1) + divisions - 1) // (2 * divisions)] for i in range(count)
    ]


def image_bytes(source: Path | bytes) -> bytes:
    return source.read_bytes() if isinstance(source, Path) else source


def motion_scores(frames, camera):
    import cv2
    import numpy as np

    scores = []
    previous = None
    previous_seq = None
    for frame in frames:
        grey = None
        source = frame["images"].get(camera)
        if source is not None:
            try:
                encoded = np.frombuffer(image_bytes(source), dtype=np.uint8)
                bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
            except (OSError, cv2.error):
                bgr = None
            if bgr is not None:
                h, w = bgr.shape[:2]
                grey = cv2.resize(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                    (320, max(1, round(320 * h / w))),
                    interpolation=cv2.INTER_AREA,
                )
        score = None
        if (
            previous is not None
            and grey is not None
            and grey.shape == previous.shape
            and frame["seq"] == previous_seq + 1
        ):
            flow = cv2.calcOpticalFlowFarneback(previous, grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            score = float(np.hypot(flow[..., 0], flow[..., 1]).mean())
        scores.append(score)
        previous, previous_seq = grey, frame["seq"]
    return scores


def ranked_peaks(scores):
    """Rank local motion peaks within one camera; suppress weaker neighbors within two frames."""
    candidates = []
    for i, score in enumerate(scores):
        if score is None or score < 0.1:
            continue
        left = scores[i - 1] if i else None
        right = scores[i + 1] if i + 1 < len(scores) else None
        if (left is None or score > left) and (right is None or score >= right):
            candidates.append(i)
    peaks = []
    for i in sorted(candidates, key=lambda i: (-scores[i], i)):
        if all(abs(i - j) >= 3 for j in peaks):
            peaks.append(i)
    return peaks


@dataclass(frozen=True)
class Pick:
    index: int
    camera: str
    reason: str
    rank: int | None = None


def farthest(anchors, existing):
    return max(
        (i for i in anchors if i not in existing),
        key=lambda i: (min((abs(i - j) for j in existing), default=0), -i),
    )


def second_camera(primary, frames, peaks, scores):
    i = primary.index
    available = [cam for cam in CAMERAS if cam != primary.camera and cam in frames[i]["images"]]
    if not available:
        return None
    nearby = [
        (rank, abs(i - j), cam)
        for cam in available
        for rank, j in enumerate(peaks[cam], 1)
        if abs(i - j) <= 1
    ]
    if nearby:
        rank, _, camera = min(nearby)
        return Pick(i, camera, "other_near_peak", rank)
    if "cam_head" in available:
        return Pick(i, "cam_head", "head_context")

    def percentile(cam):
        score = scores[cam][i]
        valid = [s for s in scores[cam] if s is not None]
        return sum(s <= score for s in valid) / len(valid) if score is not None else 0

    return Pick(i, max(available, key=percentile), "wrist_percentile")


def select(frames, method: str, *, camera: str = "cam_head") -> list[Pick]:
    """The fixed camera argument is also used to reproduce archived, prespecified views."""
    if method not in METHODS or method == "off":
        raise ValueError(f"not a frame selector: {method}")
    if method == "uniform6x2":
        # Keep the baseline's exact head images, even when the wrist data are incomplete.
        paired = []
        for head in select(frames, "uniform6"):
            paired.append(head)
            frame = frames[head.index]
            arm = frame.get("arm")
            preferred = f"cam_{arm}_wrist" if arm in ("left", "right") else None
            if preferred and preferred in frame["images"]:
                paired.append(Pick(head.index, preferred, "action_wrist"))
            else:
                wrist = next((v for v in CAMERAS[1:] if v in frame["images"]), None)
                if wrist:
                    paired.append(Pick(head.index, wrist, "available_wrist"))
        return paired
    multi = method in ("multiview6", "multiview12")
    indices = [
        i
        for i, f in enumerate(frames)
        if (any(v in f["images"] for v in CAMERAS) if multi else camera in f["images"])
    ]
    budget = {"uniform7": 7, "uniform12": 12}.get(method, 6)
    anchors = uniform(indices, budget)
    if method in ("uniform6", "uniform7", "uniform12"):
        return [Pick(i, camera, "uniform") for i in anchors]

    views = CAMERAS if multi else (camera,)
    scores = {v: motion_scores(frames, v) for v in views}
    peaks = {v: ranked_peaks(s) for v, s in scores.items()}
    if method == "uniform6_plus_flow1":
        picks = [Pick(i, camera, "uniform") for i in anchors]
        for rank, i in enumerate(peaks[camera], 1):
            if i not in anchors:
                picks.append(Pick(i, camera, "extra_peak", rank))
                break
        return sorted(picks, key=lambda p: p.index)

    primaries = {}
    for rank in range(max(map(len, peaks.values()), default=0)):
        for v in views:
            if len(primaries) == len(anchors) or rank >= len(peaks[v]):
                continue
            i = peaks[v][rank]
            if all(abs(i - j) >= 3 for j in primaries):
                primaries[i] = Pick(i, v, "peak", rank + 1)
    while len(primaries) < len(anchors):
        i = farthest(anchors, primaries)
        view = next(v for v in views if v in frames[i]["images"])
        primaries[i] = Pick(i, view, "uniform_fill")
    picks = []
    for i in sorted(primaries):
        primary = primaries[i]
        picks.append(primary)
        if method == "multiview12":
            secondary = second_camera(primary, frames, peaks, scores)
            if secondary is not None:
                picks.append(secondary)
    return picks


def label(frame, camera):
    source = frame["source_step"]
    return (
        f"step_{frame['step']:04d}_sim_{frame['sim_step']:03d}_seq_{frame['seq']}"
        f"_source_{source if source is not None else 'unknown'}_{camera}"
    )


@dataclass(frozen=True)
class ActionWindow:
    cell: int
    # (archive step, commanded arm) in execution order.
    steps: tuple[tuple[int, str | None], ...]
    unindexed: int


class ReviewSession:
    """Keep only episode-local primitive IDs. The original pixels stay in the frame archive."""

    def __init__(self, config: ReviewConfig, backend, reader=None):
        self.config = config
        self.backend = backend
        self.reader = reader
        self.history: deque[ActionWindow] = deque(maxlen=3)
        if config.method in ("flow6", "uniform6_plus_flow1", "multiview6", "multiview12"):
            import cv2  # fail before any movement if the policy environment lacks OpenCV

            if not hasattr(cv2, "calcOpticalFlowFarneback"):
                raise RuntimeError("optical flow review needs OpenCV Farneback support")

    def remember(self, cell, records):
        actions = [r for r in records if r.stateful]
        if actions:
            steps = tuple(
                (r.summary["step"], r.kwargs.get("arm"))
                for r in actions
                if r.summary.get("step") is not None
            )
            self.history.append(ActionWindow(cell, steps, len(actions) - len(steps)))

    def render(self, cells: int, *, camera: str = "cam_head"):
        if type(cells) is not int or not 1 <= cells <= 3:
            raise ValueError("cells must be an integer from 1 through 3")
        windows = list(self.history)[-cells:]
        # Native archives expose lazy file references; test/older backends can provide PNG bytes.
        fetch = getattr(self.backend, "sim_frame_refs", None) or getattr(
            self.backend, "sim_frames", None
        )
        frames_by_seq = {}
        absent = []
        for window in windows:
            for step, arm in window.steps:
                try:
                    frames = fetch(step=step) if fetch else []
                except (IndexError, ValueError, OSError, RuntimeError):
                    frames = []
                count = 0
                for f in frames:
                    sources = {
                        v: src
                        for v, src in f["images"].items()
                        if v in CAMERAS and (src.is_file() if isinstance(src, Path) else bool(src))
                    }
                    if sources:
                        frames_by_seq.setdefault(f["seq"], {**f, "images": sources, "arm": arm})
                        count += 1
                if not count:
                    absent.append(step)
        frames = [frames_by_seq[k] for k in sorted(frames_by_seq)]
        picks = select(frames, self.config.method, camera=camera)
        images, details = [], []
        unreadable = []
        for p in picks:
            f = frames[p.index]
            try:
                data = image_bytes(f["images"][p.camera])
            except OSError:
                data = b""
            if not data:
                unreadable.append(label(f, p.camera))
                continue
            images.append(data)
            details.append(
                dict(
                    step=f["step"],
                    sim_step=f["sim_step"],
                    seq=f["seq"],
                    source_step=f["source_step"],
                    camera=p.camera,
                    reason=p.reason,
                    rank=p.rank,
                    name=label(f, p.camera),
                )
            )
        info: dict[str, Any] = dict(cells=[w.cell for w in windows], received=len(frames))
        if unreadable:
            info["unreadable_images"] = unreadable
        if absent:
            info["steps_without_frames"] = absent
        if len(windows) < cells:
            info["available_action_cells"] = len(windows)
        if any(w.unindexed for w in windows):
            info["unindexed_actions"] = sum(w.unindexed for w in windows)
        if self.config.method in ("uniform6x2", "multiview12"):
            times_selected = len({p.index for p in picks})
            if len(images) < 2 * times_selected:
                info["missing_second_view"] = True
        if not images and windows and windows[-1].steps and not windows[-1].unindexed:
            # A recorded final observation is attributable only to its own primitive.
            step, _ = windows[-1].steps[-1]
            for view in CAMERAS if self.config.method.startswith("multiview") else (camera,):
                try:
                    data = self.backend.artifact(f"{view}.png", step=step)
                except (AttributeError, IndexError, ValueError, OSError, RuntimeError, KeyError):
                    continue
                if data:
                    images.append(data)
                    details.append(
                        dict(
                            step=step,
                            camera=view,
                            reason="final_fallback",
                            name=f"step_{step:04d}_final_{view}",
                        )
                    )
                    break
            if images:
                info["final_observation_only"] = True
        if not images:
            info["no_observation"] = True
        if self.reader is not None:
            info["visual_review"] = self.reader.read(frames, picks)
        return info, details, images
