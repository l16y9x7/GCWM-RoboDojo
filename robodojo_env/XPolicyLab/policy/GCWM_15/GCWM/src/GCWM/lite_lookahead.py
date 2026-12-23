"""Advisory plan context for the actor. No command, arm assignment or world-state writes."""

from __future__ import annotations

from dataclasses import dataclass

from .milestone_status import next_after


@dataclass(frozen=True)
class Goal:
    mid: int
    target: str
    refs: tuple
    evidence: str
    before: int | None

    @classmethod
    def capture(cls, mid, goal):
        refs = tuple(r if isinstance(r, str) else tuple(r) for r in goal.get("refs", ()))
        return cls(mid, goal.get("target", ""), refs, goal.get("evidence", ""), goal.get("before_id"))

    def objects(self):
        return dict.fromkeys(x for r in self.refs for x in ((r,) if isinstance(r, str) else r[::2]))

    def label(self):
        text = " ".join(self.target.split())
        if len(text) > 76:
            text = text[:73] + "..."
        return f"M{self.mid}[{','.join(list(self.objects())[:4])}] {text}"


def window(memory):
    """Read the selected goal and at most two default successors in actual Plan order."""
    goals = getattr(memory, "_goals", None)
    if not goals or not getattr(memory, "lite_mode", False):
        return ()
    mid = memory.active_goal
    remaining = {k: v for k, v in goals.items() if v["status"] != "completed"}
    parents = {k: v["before_id"] for k, v in remaining.items() if "before_id" in v}
    result = []
    while mid in remaining and len(result) < 3:
        result.append(Goal.capture(mid, remaining.pop(mid)))
        mid, _ = next_after(mid, remaining, parents)
    return tuple(result)


def revised(basis, memory):
    goals = getattr(memory, "_goals", {})
    return [g.mid for g in basis if g.mid not in goals or g != Goal.capture(g.mid, goals[g.mid])]


def chain(goals):
    return " → ".join(f"M{g.mid}" for g in goals)


def split_work(memory, *, cell=None):
    """An explicit dual-arm request, never an inference about arm availability."""
    decisions = getattr(memory, "_decisions", None)
    if not decisions:
        return
    last = decisions[-1]
    roles = last.get("assignments") or {}
    source = last.get("cell")
    if source is None or (cell is not None and source != cell):
        return
    if not roles.get("left") or not roles.get("right") or roles["left"] == roles["right"]:
        return
    for mid in roles.values():
        goal = memory._goals.get(mid)
        if (not goal or goal["status"] == "completed"
                or last.get("milestone_refs", {}).get(mid) != goal["refs"]):
            return
    return f"Cell {source} requested left M{roles['left']}, right M{roles['right']}."


def change(before, after, memory, *, cell=None):
    """One hint for the final selection, even if a later operation in the cell failed."""
    if not after or after == before:
        return
    edits = revised(before, memory)
    if len(after) < 2 and not edits:
        return
    now, *later = after
    parts = []
    if edits:
        parts.append("Revised " + ", ".join(f"M{i}" for i in edits) + ". Reassess earlier assumptions.")
    parts.append(f"Focus {now.label() if now.mid in edits else 'M' + str(now.mid)}.")
    if later:
        parts.append("Default, adjustable " + " → ".join(g.label() for g in later) + ".")
    if cell is not None and (roles := split_work(memory, cell=cell)):
        parts.append(roles)
    # Refs can include a common support. They do not imply ownership or readiness.
    for a, b in zip(after, later):
        shared = [oid for oid in a.objects() if oid in b.objects()]
        if shared:
            parts.append(f"M{a.mid}/M{b.mid} share " + ", ".join(shared[:4]) + ".")
    if later and not before:
        parts.append("Which hand, access or support should the current move leave for the next?")
    return " ".join(parts)


def strategy_label(basis, memory):
    """The note was sent alongside code, not derived from its subsequent effects."""
    if not basis:
        return "unverified"
    edits = revised(basis, memory)
    if edits:
        return "unverified, predates revision of " + ", ".join(f"M{i}" for i in edits)
    if basis != window(memory):
        return f"unverified, earlier focus {chain(basis)}"
    return "unverified"

