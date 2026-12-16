"""Watch an established grasp during a stroke, including the stationary arm.

Use measured joint closure at every step and a sparse, wrist-fixed comparison
on already returned RGB. Neither signal establishes an object's identity,
pose or release. A positive result pauses for review, never opens a hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..gripper import closure_width_m, joint_gap_mm, measured_joints
from ..lift_review import _outline
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight


@lru_cache(maxsize=1)
def _pinch():
    view = sight.wrist_view([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    rows, cols, _ = view.project([[kin.TCP_OFFSET, y, 0.0] for y in (0, 0.01)])
    yy, xx = np.indices(tuple(size // 2 for size in view.shape))
    return np.hypot(yy - rows[0] / 2, xx - cols[0] / 2), abs(cols[1] - cols[0]) / 0.04


def _frame(obs, arm):
    camera = (obs.get("vision") or {}).get(f"cam_{arm}_wrist")
    rgb = camera.get("color") if isinstance(camera, dict) else None
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.dtype != np.uint8:
        return None
    if rgb.shape[:2] != sight.IMAGE_SHAPE or rgb.shape[-1] < 3:
        return None
    # Copy before dispatch. Some environments overwrite the last observation.
    return rgb[::2, ::2, :3].astype(np.float32)


def _displacement(first, last, width, outline):
    """Estimate relative pixel motion, never metric slip. Abstain on weak evidence."""
    try:
        import cv2
    except ImportError:
        return None
    radius, scale = _pinch()
    gap = width * scale
    if gap < 10:
        return None
    current = _outline(last, radius, gap)
    if current is None:
        return None
    near, far = outline
    core, distal = current
    if (core & near).sum() < 0.7 * max(core.sum(), near.sum()) or min(
        far.sum(), distal.sum()
    ) < 0.7 * max(far.sum(), distal.sum()):
        return None
    # A newly occluded end can look like two moving corners. If there is only
    # lost support and no new foreground, abstain rather than treating it as slip.
    if (distal & ~far).sum() < 0.1 * (far & ~distal).sum():
        return None
    # A large pivot can move the tip outside any local search window.
    if (far & distal).sum() < 0.35 * min(far.sum(), distal.sum()):

        def axis(mask, center):
            return np.mean(np.argwhere(mask), axis=0) - np.mean(np.argwhere(center), axis=0)

        x, y = axis(far, near), axis(distal, core)
        if min(np.linalg.norm(x), np.linalg.norm(y)) > gap:
            return 2 * (y - x)[::-1]

    # A small slide along a slender load can retain nearly the entire outline.
    # Match distinctive corners of that outline, excluding the pinch itself.
    r, search = 10, 16
    valid = (radius > gap + r).astype(np.uint8)
    valid[:r] = valid[-r:] = 0
    valid[:, :r] = valid[:, -r:] = 0
    try:
        corners = cv2.goodFeaturesToTrack(far.astype(np.uint8), 16, 0.04, 8, mask=valid)
        if corners is None:
            return None
        matches = []
        for x, y in corners[:, 0].astype(int):
            patch = np.s_[y - r : y + r + 1, x - r : x + r + 1]
            top, left = max(0, y - r - search), max(0, x - r - search)
            region = last[top : y + r + search + 1, left : x + r + search + 1]
            scores = cv2.matchTemplate(region, first[patch], cv2.TM_CCOEFF_NORMED)
            _, peak, _, (u, v) = cv2.minMaxLoc(scores)
            scores[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3] = 0
            if peak < 0.8 or peak - scores.max() < 0.05:
                continue
            u, v = left + u + r, top + v + r
            dx, dy = u - x, v - y
            if max(abs(dx), abs(dy)) >= search:
                continue
            aligned = (far[patch] == distal[v - r : v + r + 1, u - r : u + r + 1]).mean()
            # A moving background behind a fixed contour is not object motion.
            if aligned >= 0.8 and aligned > (far[patch] == distal[patch]).mean():
                matches.append((dx, dy))
    except cv2.error:
        return None
    if len(matches) >= 2:
        median = np.median(matches, axis=0)
        if (np.linalg.norm(np.subtract(matches, median), axis=1) <= 2).sum() >= max(
            2, 0.75 * len(matches)
        ):
            return 2 * median
    return None


@dataclass
class _Reference:
    gap_mm: float | None
    width: float
    first: np.ndarray | None
    gap_only: bool = False
    elapsed: int = 0
    previous: np.ndarray | None = None
    growing: bool = False
    outline: tuple | None = None
    anchor_step: int = 0

    def sample(self, obs, arm, opening):
        """Two consistent visual samples or a measured closing stop warrants review."""
        self.elapsed += 1
        if self.gap_mm is not None and measured_joints(obs) and 0 <= opening <= 1:
            gap = joint_gap_mm(opening)
            if gap <= 1.0:
                return dict(
                    kind="gap_collapse", initial_gap_mm=round(self.gap_mm, 2), gap_mm=round(gap, 2)
                )
        if self.gap_only or self.elapsed % 4:
            return None
        current = _frame(obs, arm)
        previous, self.previous = self.previous, None
        growing, self.growing = self.growing, False
        if current is None or self.first is None:
            self.first, self.outline = current, None
            self.anchor_step = self.elapsed
            return None
        if self.outline is None:
            radius, scale = _pinch()
            gap = self.width * scale
            if gap < 10:
                return None
            self.outline = _outline(self.first, radius, gap)
            if self.outline is None:
                self.first = current
                self.anchor_step = self.elapsed
                return None
        delta = _displacement(self.first, current, self.width, self.outline)
        if delta is None or (distance := np.linalg.norm(delta)) < 4.0:
            return None
        self.previous = delta
        if previous is None:
            return None
        old = np.linalg.norm(previous)
        if delta @ previous < 0.8 * distance * old:
            return None
        # A gradual slip can already have three consecutive observations
        # when it first crosses the same threshold as a sudden shift.
        self.growing = distance >= old + 2.0
        if distance >= 8.0 and (old >= 8.0 or (growing and self.growing)):
            return dict(
                kind="visual_shift",
                reference_age_steps=self.elapsed - self.anchor_step,
                shift_px=round(float(distance), 1),
                delta_xy_px=delta.round(1).tolist(),
            )
        return None


class RetentionWatch:
    """Episode-local references may span several short, uninterrupted carry calls."""

    def __init__(self, primitives, openings, *, gap_only=()):
        self.primitives = primitives
        obs = getattr(primitives, "_last_obs", None) or {}
        measured = measured_joints(obs)
        old = getattr(primitives, "_carry_references", {})
        self.refs = {}
        self.alerts = {}
        for arm, opening in openings.items():
            width = closure_width_m(opening, measured=measured)
            if width is None or opening >= 0.95:
                continue
            ref = old.get(arm)
            # A visual displacement must not straddle an interval of tip contact.
            jaws = arm in gap_only
            if jaws and not measured:
                continue
            if ref is None or (ref.gap_mm is not None) != measured or ref.gap_only != jaws:
                ref = _Reference(
                    joint_gap_mm(opening) if measured else None,
                    width,
                    None if jaws else _frame(obs, arm),
                    gap_only=jaws,
                )
            self.refs[arm] = ref

    def check(self, openings, step):
        # Commit only on an executed step. In particular a refused open must
        # preserve the previous wrist anchor and any pending first sample.
        if step == 1:
            try:
                self.primitives._carry_references = self.refs
            except AttributeError:
                pass  # A stateless adapter still gets in-call monitoring.
        reasons = []
        for arm, ref in self.refs.items():
            signal = ref.sample(self.primitives._last_obs, arm, openings[arm])
            if signal:
                self.alerts[arm] = dict(step_in_action=step, **signal)
                if signal["kind"] == "gap_collapse":
                    reasons.append(f"{arm} measured jaw gap collapsed to {signal['gap_mm']} mm")
                else:
                    reasons.append(
                        f"{arm} possible slip or pivot: wrist feature shift {signal['shift_px']} px"
                    )
        if reasons:
            for arm in self.alerts:
                self.refs.pop(arm, None)
            return ". ".join(reasons) + ". Check retention and orientation before continuing."
        return None
