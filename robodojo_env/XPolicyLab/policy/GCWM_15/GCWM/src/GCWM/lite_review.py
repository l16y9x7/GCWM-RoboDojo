"""Read-only second opinion on a proposed Lite milestone, without the actor's conclusion."""

import json
import re
from types import SimpleNamespace

from .distance_review import _problem
from .execution_review import current_measurements
from .views import CAMERAS, snapshot


PROMPT = """Judge the specified target independently at the latest RGB endpoint.
Treat the task and target as criteria only. Compare the visible object, support
and relative geometry across views and time. Earlier frames provide context.
Arm arrival, contact and opening alone cannot establish an object outcome.
For a numeric limit, identify the actual corresponding boundaries in RGB,
justify metric scale and direction, and compute their separation with uncertainty.
Report the numbers and compare the interval to the requirement. A visually plausible
gap is insufficient. Earlier Python numbers are conditional hypotheses. Pixel picks,
assumed planes, fitted centers and radii may be wrong. Check each against the images.
For a physical fit, distinguish visible coverage or surface contact from actual
depth and engagement. Identify what distinguishes being seated from resting on
the edge. Check for obstruction, tilt and uneven support after release.
Approve only when the relevant conditions are supported. If key geometry is
hidden, scale is missing, an interval crosses a limit, or observations disagree,
use insufficient_evidence and specify a discriminating check.
Use not_met only for a concrete visible contradiction at the latest endpoint.
Only public RGB views, RGB geometry measurements and ordinary action feedback
are available. Suggest checks using those sources only.
Return one JSON object with verdict (approved, not_met or insufficient_evidence),
reason (brief observation), counterevidence (required for not_met, identify the
view and observed contradiction), and next_check (one useful observation or
correction if uncertain or unmet). Do not infer unobserved facts."""


def _pick(source, *keys):
    return {k: source[k] for k in keys if source.get(k) is not None}


def numeric_history(history, target):
    """Bounded numeric rows from previous, stationary cells. Never copy a claim or Python source."""
    from .geometry import intersect_plane
    from .hosts.robodojo_sight import head_view

    rows, remaining = [], 1024
    for result in reversed(history[-6:]):
        if result.get("motion"):
            break
        if result.get("error") or result.get("exception") or type(result.get("cell")) is not int:
            continue
        for raw in (result.get("stdout") or "")[:8192].splitlines():
            if len(raw) > 180 or "[" not in raw or "]" not in raw:
                continue
            # Unwrap only standard NumPy display syntax. Exclude prose and mappings,
            # including preview results, instructions and earlier acceptance claims.
            line = re.sub(r"\b(?:array|np\.float(?:32|64))\(", "(", raw.strip())
            label, _, tail = line.partition(" ")
            if label.isidentifier() and label.lower() in re.findall(r"\w+", target.lower()) and "(" in tail:
                line = tail
            if not re.fullmatch(r"[\d.eE+,()\[\]\s-]+", line) or line.count("[") != line.count("]"):
                continue
            if "(" not in line or line.count("(") != line.count(")"):
                continue
            row = {"cell": result["cell"]}
            # A calibrated image ray at an assumed height still depends on the
            # selected feature and height. Matching the ray does not verify either.
            try:
                rc_z, xyz = line.split(")", 1)
                r, c, z = [float(v) for v in rc_z.lstrip("(").split(",")]
                coordinates = [float(v) for v in xyz.strip().strip("[]").replace(",", " ").split()]
                expected = intersect_plane(head_view(), [r, c], z, None, None)
                if len(coordinates) != 3 or not max(abs(expected - coordinates)) < .0001:
                    continue
                row.update(head_rc=[r, c], assumed_z_m=z, xyz_m=coordinates)
            except ValueError:
                if not label.isidentifier() or line != tail or "array(" not in raw:
                    continue
                row.update(label=label, numeric_fit=line)
            remaining -= len(json.dumps(row))
            if remaining < 0 or len(rows) == 12:
                return rows
            rows.append(row)
    return rows


def evidence(records, step, milestone_id):
    """Use realized endpoint feedback and current observations only. Also used in offline replay."""
    actions, pairs = [], []
    for record in reversed(records):
        if isinstance(record, dict):
            record = SimpleNamespace(**dict(record, kwargs=record.get("kwargs") or record.get("args") or {}))
        summary = record.summary or {}
        at = summary.get("step")
        if at is None or at > step:
            continue
        if record.stateful:
            keys = ("reached", "blocked", "opening", "gap_mm", "dist_to_target_m", "tcp_xyz")
            action = dict(action=record.tool, step=at, **_pick(summary, *keys))
            if summary.get("arms"):
                action["arms"] = {arm: _pick(values, *keys) for arm, values in summary["arms"].items()}
            actions.append(action)
            if len(actions) == 3:
                break
        elif not actions and record.tool == "approach_gap" and at == step and record.kwargs.get("goal_id") == milestone_id:
            pairs.append(record)
    measurements = current_measurements(pairs[::-1], step=step, for_checks=True)
    return dict(actions=actions[::-1], measurements=measurements)


def endpoint_frames(robo, step):
    """Take a public current endpoint plus the nearest preceding delivered endpoint."""
    capture = getattr(getattr(robo, "_backend", None), "_capture", None)
    current = snapshot(robo, step)
    if not current:
        raise ValueError("No current images")
    frames = [(step, current)]
    if capture is not None:
        for earlier in range(step - 1, -1, -1):
            shown = capture.delivered_endpoint_cameras(earlier)
            if shown:
                previous = {c: data for c, data in snapshot(robo, earlier).items() if c in shown}
                if previous:
                    frames.insert(0, (earlier, previous))
                    break
    return frames


def build_messages(*, task, target, step, frames, measurements=(), actions=(), history=()):
    """Use native image resolution. Never include the actor's claim, notes or graph labels."""
    from .openai_runtime import image_part

    context = dict(task=task, target=target, step=step)
    if rows := numeric_history(history, target):
        context["python_observations"] = rows
    if actions:
        context["recent_actions"] = actions
    if measurements:
        context["rgb_pairs"] = [_pick(m, "measurement_id", "step", "status", "cameras", "marks_rc",
                                      "direction", "gap_m", "error_m", "lateral_offset_m", "lateral_error_m",
                                      "max_reprojection_error_px", "invalidated_reason", "lateral_problem",
                                      "precision_ok", "distinct") for m in measurements[-4:]]
    parts = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}]
    if not frames or frames[-1][0] != step or not frames[-1][1]:
        raise ValueError("Provide current endpoint images")
    for at, frame in frames[-2:]:
        if at > step:
            raise ValueError("Cannot review future observations")
        panels = ((name, frame[name]) for name in CAMERAS if name in frame) if isinstance(frame, dict) else (
            ("overview", frame),)
        for camera, data in panels:
            parts.extend(({"type": "text", "text": f"step {at} {camera}"}, image_part(data)))
    return [dict(role="system", content=PROMPT), dict(role="user", content=parts)]


def parse_reply(content):
    raw = json.loads(content)
    if not isinstance(raw, dict) or raw.get("verdict") not in ("approved", "not_met", "insufficient_evidence"):
        raise ValueError("Missing review verdict")
    fields = {k: raw[k].strip()[:800 if k == "reason" else 360] for k in ("reason", "counterevidence", "next_check")
              if isinstance(raw.get(k), str) and raw[k].strip()}
    if not fields.get("reason"):
        raise ValueError("Missing review observation")
    verdict = raw["verdict"]
    if verdict == "not_met" and not (fields.get("counterevidence") and fields.get("next_check")):
        verdict = "insufficient_evidence"
    if verdict == "insufficient_evidence":
        fields.setdefault("next_check", "Consider another view of the uncertain relation.")
        fields["advisory"] = True
    return dict(verdict=verdict, **fields)


def parse_expert(content):
    reply = parse_reply(content)
    return reply.pop("reason"), reply


def merge_decision(decision, receipt):
    """Never upgrade a local refusal or attribute the actor's approval to an uncertain reviewer."""
    if decision["verdict"] != "approved":
        return decision
    # The actor can edit its Python return value. Its copy must not change cached evidence.
    result = dict(decision, independent_review=dict(receipt))
    if receipt["verdict"] in ("approved", "not_met"):
        result.update(source="independent_verification", verdict=receipt["verdict"], reason=receipt["reason"])
        if receipt["verdict"] == "not_met":
            result.update(reason=receipt["counterevidence"], next_check=receipt["next_check"])
    return result


def valid_pairs(step, measurements):
    """Only fresh, usable RGB marks can supersede counterevidence at an unchanged endpoint."""
    pairs = set()
    for m in measurements:
        if m.get("status") != "measured" or m.get("lateral_problem") or _problem(m, step):
            continue
        marks = m.get("marks_rc") or {}
        cameras = sorted(set(m["cameras"]))
        if all(c in marks for c in cameras):
            # Reversing a pair, renaming the target and repeating an identical fit
            # provide no new image evidence, regardless of the caller's argument order.
            pairs.add(tuple((c, tuple(sorted(map(tuple, marks[c])))) for c in cameras))
    return pairs
