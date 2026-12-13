"""Bound read-only route exploration within one agent Python call."""

from collections import Counter
from copy import deepcopy


def preview_passed(result):
    """Older backends only report whether a path is feasible."""
    return result.get("feasible") is True and result.get("predicted_reached", True) is True


class PreviewSearchStopped(BaseException):
    """Hand control back to the actor before dispatching another preview."""


class PreviewSearch:
    MAX_CANDIDATES = 32
    MAX_SECONDS = 45.0
    MAX_SAME_BLOCKER = 12

    def __init__(self):
        self.checked = 0
        self.seconds = 0.0
        self.stopped = None
        self.scope = None
        self.only_blocked = True
        self.blockers = Counter()
        self.layout_blockers = Counter()
        self.last_failure = None
        self.feasible_route = None
        self.feasible_skill = None

    def note_scope(self, scope, results):
        """Only a single identifiable goal with no usable route counts as stalled."""
        if self.scope is not None and self.scope != scope:
            self.only_blocked = False
        self.scope = scope
        if not results or any(preview_passed(row) or type(row.get("feasible")) is not bool for row in results):
            self.only_blocked = False

    def geometry_changed(self):
        """Earlier routes and collisions no longer describe the current pose/scene."""
        self.blockers.clear()
        self.layout_blockers.clear()
        self.last_failure = None
        self.feasible_route = None
        self.feasible_skill = None

    def before(self, count, *, layout=False):
        if self.stopped:
            raise PreviewSearchStopped()
        blockers = self.layout_blockers if layout else self.blockers
        if max(blockers.values(), default=0) >= self.MAX_SAME_BLOCKER:
            reason = "repeated_collision"
        elif self.checked + count > self.MAX_CANDIDATES:
            reason = "candidate_limit"
        elif self.seconds >= self.MAX_SECONDS:
            reason = "preview_time_limit"
        else:
            self.checked += count
            return

        self.stopped = {
            "reason": reason, "candidates_checked": self.checked,
            "preview_seconds": round(self.seconds, 2),
            "blockers": [dict(arm=arm, body=body, obstacle=obstacle, count=n)
                         for (arm, body, obstacle), n in blockers.most_common(3)],
            "next": "Change the blocked approach, contact or hand roles, or inspect the obstruction from another view.",
        }
        if self.last_failure:
            self.stopped["last_failure"] = self.last_failure
        if self.feasible_route is not None:
            self.stopped["feasible_route"] = self.feasible_route
            self.stopped["next"] = (
                "A route passed from the current pose. If it fits the intended contact, use its next segment "
                "and check the result. Otherwise change the approach or inspect the obstruction."
            )
        elif self.feasible_skill:
            self.stopped["feasible_skill"] = self.feasible_skill
            self.stopped["next"] = (
                f"A {self.feasible_skill} preview passed. If it meets the goal, continue with that "
                "skill and its contact checks. Otherwise revise the approach."
            )
        elif self.last_failure and self.last_failure.get("predicted_reached") is False:
            self.stopped["next"] = (
                "Adjust the pose or approach to meet both tolerances, then preview again."
            )
        raise PreviewSearchStopped()

    def count_collisions(self, results, *, layout=False):
        blockers = self.layout_blockers if layout else self.blockers
        for result in results:
            if preview_passed(result):
                continue
            collision = result.get("collision") or {}
            key = tuple(collision.get(k) for k in ("arm", "body", "obstacle"))
            if all(isinstance(v, str) and v for v in key):
                blockers[key] += 1

    def record(self, results, routes, submitted, skill):
        self.count_collisions(results)
        for index, result in enumerate(results):
            if preview_passed(result):
                if skill:
                    self.feasible_skill = skill
                elif self.feasible_route is None:
                    self.feasible_route = deepcopy(routes[index])
                    # Keep the model's mm unit while using validated, serializable poses.
                    for segment, source in zip(self.feasible_route, submitted[index]):
                        for arm in ("left", "right"):
                            if source[arm].get("gap_mm") is not None:
                                segment[arm].pop("opening", None)
                                segment[arm]["gap_mm"] = float(source[arm]["gap_mm"])
                continue
            self.last_failure = {
                k: deepcopy(result[k]) for k in ("failed_segment", "reason", "collision") if k in result
            }
            if result.get("feasible") and result.get("predicted_reached") is False:
                self.last_failure["predicted_reached"] = False
