"""Lite retry notes. Historical geometry is never a target or contact permission."""

from copy import deepcopy
from math import remainder


def recent_attempts(memory, mid=None, *, name=None, stage=None, limit=3, facts=None, version=None):
    """Compact closure receipts, newest first. Unnamed hands are never object evidence."""
    if not memory.lite_mode or limit < 1:
        return []
    register = facts is not None
    facts = memory._facts if facts is None else facts
    oid = memory.lookup(name, part=True) if name else None
    if name is not None and not oid:
        return []
    refs = memory._nodes(memory._goals.get(mid, {}).get("refs", ()))
    rows = []
    for key, fact in reversed(facts.items()):
        if not key.startswith("attempt/"):
            continue
        target = fact.get("subject")
        if oid and target != oid:
            continue
        item = fact["receipt"]
        if stage and item["stage"] != stage:
            continue
        if mid is not None:
            if target:
                if target not in refs:
                    continue
            else:
                prior = set(fact["goal_refs"])
                if mid == fact["mid"]:
                    if refs != prior:
                        continue
                else:
                    # A shared fixture across two goals is not a transferred target.
                    original = memory._goals.get(fact["mid"])
                    if item["feedback"] not in ("zero_gap", "reported_zero_opening"):
                        continue
                    if not original or not refs.intersection(
                        prior - memory._nodes(original["refs"])
                    ):
                        continue
        row = dict(item)
        if target:
            row["entity"] = target
        else:
            # A replan can reassign a goal ID. Preserve the original scope, even
            # when a shared reference makes this an interesting clue again.
            row.update(subject="unbound", prior_mid=fact["mid"], prior_refs=fact["goal_refs"])
        if register:
            if "past_tcp_m" in fact:
                row["past_tcp_m"] = fact["past_tcp_m"]
            reads = memory._reads if version is None else memory._historical_reads
            reads.add((version or memory.version, fact["relation_id"]))
        rows.append(deepcopy(row))
        if len(rows) == limit:
            break
    return rows


def record_closure(memory, changes, hold, arm, entry, out, opening, cell, pick):
    """A zero opening is jaw feedback, not a diagnosis of slip, support or object motion."""
    if not memory.lite_mode or not entry:
        return
    oid, mid, details, _ = entry
    if mid != hold["mid"] or (oid and hold["entity"] and oid != hold["entity"]):
        return
    target = hold["entity"] or oid or (pick[0] if pick else None)
    refs = sorted(memory._nodes(memory._goals.get(mid, {}).get("refs", ())))
    if not target and not refs:
        return
    gap = out.get("gap_mm")
    zero = gap == 0 if gap is not None else opening == 0
    if not zero and not hold["closure_stop"]:
        return
    row = dict(arm=arm, step=memory.step, stage="closure")
    if target:
        # A declared contact may describe the fixture next to the workpiece.
        row["basis"] = "pick_intent" if pick else "contact_intent"
    if cell is not None:
        row["cell"] = cell
    if gap is not None:
        row["gap_mm"] = gap
    elif opening is not None:
        row["opening"] = opening
    if zero:
        row["feedback"] = "zero_gap" if gap is not None else "reported_zero_opening"
    else:
        row["feedback"] = "closure_stop"
    if pick:
        row.update(pick[1])
    row.update({k: v for k, v in details["entry_command"].items() if k != "path"})
    if details.get("entry_gap_mm") is not None:
        row["entry_gap_mm"] = details["entry_gap_mm"]
    fact = dict(subject=target, mid=mid, goal_refs=refs, receipt=row)
    if out.get("tcp_xyz") is not None:
        fact["past_tcp_m"] = out["tcp_xyz"]
    changes[f"attempt/{hold['cycle']}"] = fact


def update_attempt(memory, changes, hold, stage, outcome):
    key = f"attempt/{hold['cycle']}"
    if not (fact := changes.get(key, memory._facts.get(key))):
        return
    row = dict(fact["receipt"])
    if outcome == "goal_unmet":
        row.update(actor_report=outcome, actor_stage=stage, actor_step=memory.step)
    else:
        row.update(feedback=outcome, stage=stage, evidence_step=memory.step)
    changes[key] = {k: v for k, v in fact.items() if k not in ("event_id", "relation_id")}
    changes[key]["receipt"] = row


def _center(facts, oid):
    """Prefer the latest fit. A newer failed localization supersedes an older candidate."""
    rows = [facts[k + oid] for k in ("position/", "candidate/") if k + oid in facts]
    if rows:
        fit = max(rows, key=lambda row: int(row.get("event_id", "E0")[1:]))
        if fit.get("center") and (
            fit["status"] == "measured"
            or (
                fit["status"] == "candidate"
                and fit.get("error_mm") is not None
                and len(set(fit["cameras"])) >= 2
            )
        ):
            return fit


def relative_entry(memory, oid, xyz):
    """Keep a translation relative to the measured body, never a stale world position."""
    if not oid or not xyz or not (fit := _center(memory._facts, oid)):
        return {}
    offset = [round(1000 * (x - c), 3) for x, c in zip(xyz, fit["center"], strict=True)]
    relative = dict(
        entry_minus_center_mm=offset,
        center_source=fit["status"],
    )
    if fit.get("error_mm") is not None:
        relative["center_error_mm"] = fit["error_mm"]
    if fit.get("extent"):
        relative["prior_extent_mm"] = [round(1000 * x, 2) for x in fit["extent"]]
    if type(fit.get("heading_mod_180")) in (int, float):
        relative["prior_axis_deg"] = fit["heading_mod_180"]
    return relative


def recall(memory, oid, *, facts=None, version=None):
    """Conditional seed on a newer fit. Never write it to the graph as an observation."""
    facts = memory._facts if facts is None else facts
    if not oid or not (fact := facts.get("retry/" + oid)):
        return
    reads = memory._reads if version is None else memory._historical_reads
    reads.add((version or memory.version, fact["relation_id"]))
    retry = deepcopy(fact["attempt"])
    fit = _center(facts, oid)
    delta = retry.get("entry_minus_center_mm")
    held = any(f.get("entity") == oid for k, f in facts.items() if k.startswith("holds/"))
    if (
        fit
        and delta
        and not held
        and int(fit.get("event_id", "E0")[1:]) > int(fact["event_id"][1:])
    ):
        reads.add((version or memory.version, fit["relation_id"]))
        if "prior_axis_deg" in retry and type(fit.get("heading_mod_180")) in (int, float):
            rotation = remainder(fit["heading_mod_180"] - retry["prior_axis_deg"], 180)
            if rotation:
                # An unoriented axis alone cannot tell which end is which.
                retry["axis_change_mod_180_deg"] = round(rotation, 3)
                retry["next"] = "Reidentify the same part before reusing the offset."
                return retry
        retry["if_orientation_unchanged"] = dict(
            entry_seed_m=[
                round(c + x / 1000, 6) for c, x in zip(fit["center"], delta, strict=True)
            ],
            new_center=fit["status"],
            **({"error_mm": fit["error_mm"]} if fit.get("error_mm") is not None else {}),
            next="Check current part and preview from the new state.",
        )
    return retry


class GraspRecovery:
    """At most one pending approach and live attempt per hand, local to an episode."""

    def __init__(self):
        self.entries = {}
        self.trials = {}

    def close(self, memory, changes, arm, hold, entry, out, width_m):
        self.trials.pop(arm, None)
        memory._notices.pop(("retry", arm), None)
        previous = None
        if hold["entity"] and hold["closure_stop"]:
            key = "retry/" + hold["entity"]
            if fact := memory._facts.get(key):
                previous = fact["attempt"]
                changes[key] = None
        if not entry or not hold["closure_stop"]:
            return
        oid, mid, pose, relative = entry
        if oid != hold["entity"] or mid != hold["mid"]:
            return
        trial = dict(arm=arm, cycle=hold["cycle"], close_step=memory.step, stage="closure")
        if mid is not None:
            trial["mid"] = mid
        trial.update({k: v for k, v in pose.items() if v is not None and v != {}})
        trial.update(relative)
        if out.get("gap_mm") is not None:
            trial["close_gap_mm"] = out["gap_mm"]
        elif type(width_m) in (int, float) and 0 < width_m < 1:
            # Some hosts estimate the span from an opening command without joint feedback.
            trial["estimated_close_width_mm"] = round(1000 * width_m, 2)
        self.trials[arm] = trial, previous

    def progress(self, arm, hold, stage, follow=None):
        trial, _ = self.trials.get(arm, (None, None))
        if trial and trial["cycle"] == hold["cycle"]:
            trial["stage"] = stage
            if follow:
                trial["trial_lift"] = follow

    def failed(self, memory, changes, arm, hold, reason):
        trial, previous = self.trials.get(arm, (None, None))
        if not trial or trial["cycle"] != hold["cycle"] or trial.get("outcome") == reason:
            return
        # A goal report cannot downgrade physical evidence or establish a lost grasp.
        if trial.get("outcome") and reason == "goal_unmet":
            return
        if hold["entity"] or reason != "goal_unmet":
            update_attempt(memory, changes, hold, trial["stage"], reason)
        if trial.get("outcome") == "gap_collapse" and reason == "lost":
            # Preserve the failing stage, even if a later confirmation involves waiting.
            if hold["entity"]:
                key = "retry/" + hold["entity"]
                fact = memory._facts.get(key, {})
                if fact.get("attempt", {}).get("cycle") == hold["cycle"]:
                    changes[key] = dict(
                        entity=hold["entity"], attempt=dict(fact["attempt"], outcome=reason)
                    )
            trial["outcome"] = reason
            return
        trial["outcome"] = reason
        attempt = dict(trial, evidence_step=memory.step)
        oid = hold["entity"]
        if oid:
            if previous:
                fields = ("arm", "entry_command", "entry_minus_center_mm", "stage")
                attempt["changed"] = [k for k in fields if previous.get(k) != trial.get(k)]
            changes["retry/" + oid] = dict(entity=oid, attempt=attempt)
        if reason == "gap_collapse" and "lost_pick" in memory._notices.get(arm, {}):
            # The normal alert already carries entry and closure. Do not send them twice.
            receipt = memory._notices[arm]["lost_pick"]
            receipt.update(
                {
                    k: attempt[k]
                    for k in ("stage", "trial_lift", "entry_minus_center_mm", "changed")
                    if k in attempt
                }
            )
        elif reason == "gap_collapse":
            memory._notices[arm]["previous_attempt"] = attempt
        elif reason == "goal_unmet" or (reason == "lost" and not memory._notices.get(arm)):
            if oid:
                attempt["entity"] = oid
            tip = (
                "Compare a different contact or approach before another lift."
                if trial.get("trial_lift") != "motion_consistent"
                else "Compare carry rotation or a supported route before changing the pinch."
            )
            memory._notices["retry", arm] = dict(previous_attempt=attempt, next=tip)

    def report(self, memory, mid, arm=None):
        """An explicitly failed goal is context only. Never infer an object from a goal."""
        goal = memory._goals.get(mid)
        if not memory.lite_mode or not goal or goal["status"] != "active":
            return
        refs = memory._nodes(goal["refs"])
        matches = [
            (a, h)
            for a, h in memory._holds.items()
            if h["mid"] == mid
            and h["status"] == "assumed"
            and (not arm or arm == a)
            and (not h["entity"] or h["entity"] in refs)
        ]
        if len(matches) == 1:
            changes = {}
            self.failed(memory, changes, *matches[0], "goal_unmet")
            if changes:
                memory._write("goal_setback", changes, milestone_id=mid)
