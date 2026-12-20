"""One advisory return opportunity per explicitly reported Lite setback."""

from __future__ import annotations

from dataclasses import dataclass


def _identity(goal):
    return goal["refs"], goal["target"], goal.get("evidence")


def _centers(memory, nodes):
    # Changing a proxy, polling a camera or losing a view is not a new measurement.
    return {row["entity"]: tuple(row["world_m"]) for row in memory.measured_centers(nodes)}


def _linked_arm(memory, mid, nodes):
    # Only associate a hand through an explicit reference or this goal's own manipulation.
    handled = nodes.intersection(memory._handled.get(mid, ()))
    choices = []
    for arm in ("left", "right"):
        operation = memory._facts.get("operation/" + arm, {})
        if "@" + arm in nodes or operation.get("entity") in handled:
            choices.append(arm)
    return choices[0] if len(choices) == 1 else None


@dataclass
class _Report:
    identity: tuple
    reason: str
    following: int | None = None
    arm: str | None = None
    release: str | None = None
    centers: dict | None = None

    def condition(self):
        if self.arm:
            when = f"before reusing the {self.arm} hand or after its next release"
        else:
            when = f"after milestone {self.following} completes"
        return when + ", or on fresh target geometry"

    def defer(self, memory, mid, goal):
        nodes = memory._nodes(goal["refs"])
        self.following = memory.active_goal
        self.arm = _linked_arm(memory, mid, nodes)
        self.centers = _centers(memory, nodes)
        if self.arm:
            self.release = memory._facts.get("operation/" + self.arm, {}).get("event_id")
        return dict(
            deferred=mid,
            outstanding=goal["target"][:110],
            reported_issue=self.reason,
            return_when=self.condition(),
            next="Compare a correction route now with the next task. Use current observations.",
        )

    def opportunity(self, memory):
        if self.arm:
            arm = self.arm
            if (
                arm in memory._holds
                or "load/" + arm in memory._facts
                or "support/" + arm in memory._facts
            ):
                return
            current = memory._facts.get("operation/" + arm, {})
            if (
                current.get("event_id") != self.release
                and current.get("status") in ("fully_open", "withdrawn")
                and current.get("reported_holding") is not True
            ):
                return f"{arm} hand {current['status'].replace('_', ' ')}"
        elif memory._goals.get(self.following, {}).get("status") == "completed":
            return f"milestone {self.following} completed"
        nodes = memory._nodes(self.identity[0])
        for oid, xyz in _centers(memory, nodes).items():
            if self.centers.get(oid) != xyz:
                return f"new position estimate for {oid}"


class DeferredGoals:
    """Keep advisory state separate from goal status, graph facts and permissions."""

    def __init__(self):
        self._reported = {}

    def report(self, memory, mid, reason):
        goal = memory._goals.get(mid)
        if memory.lite_mode and goal and goal["status"] == "active" and memory.active_goal == mid:
            text = " ".join(str(reason).split())
            self._reported[mid] = _Report(
                _identity(goal), text if len(text) <= 144 else text[:141] + "..."
            )

    def prune(self, goals):
        for mid, item in list(self._reported.items()):
            goal = goals.get(mid)
            if not goal or goal["status"] != "active" or _identity(goal) != item.identity:
                del self._reported[mid]

    def pending(self, mid):
        item = self._reported.get(mid)
        if item and item.following is not None:
            return item.condition()

    def publish(self, memory):
        # Only the final selection in a cell counts. Completing a goal can briefly
        # auto-select a different milestone before the actor picks its next goal.
        notes = memory._notices
        selected = memory.active_goal
        if not selected or not self._reported:
            return
        resumed = self._reported.get(selected)
        if resumed and resumed.following is not None:
            del self._reported[selected]
        for mid, item in list(self._reported.items()):
            if selected == mid:
                continue
            slot = "unfinished" if notes.get("unfinished", {}).get("deferred") == mid else "revisit"
            if "revisit" in notes or len(notes) > 3 or (len(notes) == 3 and slot not in notes):
                continue
            goal = memory._goals[mid]
            if item.following is None:
                notes[slot] = item.defer(memory, mid, goal)
                break
            if trigger := item.opportunity(memory):
                notes[slot] = dict(
                    revisit_once=mid,
                    outstanding=goal["target"][:110],
                    reported_issue=item.reason,
                    trigger=trigger,
                    next="Reassess with fresh evidence. "
                    "Compare correction before the next commitment.",
                )
                del self._reported[mid]
                break
