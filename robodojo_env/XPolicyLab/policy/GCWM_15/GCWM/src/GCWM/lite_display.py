"""Lite display only. Keep the Python values, archived calls and scene state intact."""

import ast
import inspect
import json
import keyword
import re
from dataclasses import fields
from functools import cache

from .feedback import compact_display
from .lite_measure_display import project_measurement
from .lite_phase_display import project_phase
from .lite_preview_display import group_previews, project_history, project_preview


@cache
def _schemas():
    from .robodojo import DualMove, Home, Move, State
    from .robodojo_xpl_rgb import ObjectSight

    return {cls.__name__: tuple(f.name for f in fields(cls))
            for cls in (DualMove, Home, Move, ObjectSight, State)}


def _kind(node):
    if isinstance(node, ast.Call) and not node.args and isinstance(node.func, ast.Name):
        name = node.func.id
        if _schemas().get(name) == tuple(k.arg for k in node.keywords):
            return name
    return None


def _constant(node):
    return node.value if isinstance(node, ast.Constant) else None


def physical_reason(reason, collision=None):
    """Summarize physical stops only. Do not relabel telemetry or API errors."""
    if not isinstance(reason, str):
        return
    if reason.startswith("suspected drop: "):
        return reason
    message = re.sub(r"^(?:line \d+ \| )?(?:[\w.]+\.)?ToolError: "
                     r"(?:grip|move_pose|move_both|home|wait|insert): ", "", reason)
    message = re.sub(r"^(?:planned|return) step \d+: ", "", message)
    side = message.partition(": ")[0]
    arm = side + ": " if side in ("left", "right") else ""
    message = message[len(arm):]
    if message.startswith("the line leaves the arm's reach") and "target itself is reachable" in message:
        return arm + "line out of reach (endpoint reachable)"
    if message.startswith(("out of reach", "the line leaves the arm's reach", "unreachable pose")):
        return arm + "out of reach"
    if message.startswith("IK cannot reach"):
        return arm + "out of reach"
    if message.startswith("the line passes a singular pose"):
        return arm + "singular pose"
    if "joint limit" in message.lower() or re.match(r"joint \d+ .*limit", message, re.I):
        return arm + message.partition(". ")[0].partition(";")[0]
    if isinstance(collision, dict) and all(collision.get(k) for k in ("arm", "body", "obstacle")):
        return f"collision: {collision['arm']} {collision['body']} with {collision['obstacle']}"
    if slide := re.fullmatch(r"Slide of (.+) blocked by (.+)\. Change the route\.", message):
        return f"collision: {slide[1]} with {slide[2]}"
    if hit := re.match(r"(left|right) (.+?) may intersect (?:the )?(.+?)(?: \(|\. |$)", message):
        obstacle = hit[3].strip("'\"")
        return f"collision: {hit[1]} {hit[2]} with {obstacle}"
    if message.startswith(("the line takes the arm into the table", "every solution puts part of the arm into the table",
                           "the joint-space swing to this pose passes through the table")):
        return arm + "collision: arm with table"
    if message.startswith("arms may come too close at the hands"):
        return "collision: left hand with right hand"
    if message.startswith("arms may come too close"):
        return "collision: " + message.partition(". ")[0]


def _records(root, opening, pause_reason=None):
    """Byte edits on complete result reprs only. Never rewrite an actor's explicit field print."""
    shared = {}
    if isinstance(root, ast.Dict):
        items = {_constant(k): v for k, v in zip(root.keys, root.values)}
        last, motions = items.get("motion"), items.get("motions")
        if ("completed_segments" in items and isinstance(motions, ast.List) and motions.elts
                and _kind(last) == "DualMove" and ast.dump(last) == ast.dump(motions.elts[-1])):
            # Keep the actual final record in motion, including its failure reason.
            echo = motions.elts[-1]
            yield echo.col_offset, echo.end_col_offset, b"'see motion'"
            motions.elts.pop()  # skip nested edits on this temporary print AST
    for node in ast.walk(root):
        kind = _kind(node)
        if kind is None:
            continue
        args = {kw.arg: kw.value for kw in node.keywords}
        omit = set()
        if kind in ("Move", "DualMove", "Home"):
            for k in ("ik_error", "note", "reason", "collision"):
                if k in args and isinstance(args[k], ast.Constant) and args[k].value is None:
                    omit.add(k)
            if _constant(args["blocked"]) is True or _constant(args["reached"]) is False:
                seen = {pause_reason}
                hit = args.get("collision")
                collision = ({_constant(k): _constant(v) for k, v in zip(hit.keys, hit.values)}
                             if isinstance(hit, ast.Dict) else None)
                for key in ("reason", "ik_error"):
                    value = args.get(key)
                    if short := physical_reason(_constant(value), collision if key == "reason" else None):
                        if short in seen:
                            omit.add(key)
                        else:
                            yield value.col_offset, value.end_col_offset, repr(short).encode()
                            seen.add(short)
                        if key == "reason" and short.startswith("collision:"):
                            omit.add("collision")
            if kind == "DualMove":
                for arm in ("left", "right"):
                    shared[args[arm]] = args
            elif node in shared:
                for k in ("steps_used", "truncated"):
                    a, b = args[k], shared[node][k]
                    if isinstance(a, ast.Constant) and ast.dump(a) == ast.dump(b):
                        omit.add(k)
        elif kind == "State":
            task = _constant(args["task"])
            if isinstance(task, str) and len(task) > 64 and task in opening:
                yield args["task"].col_offset, args["task"].end_col_offset, b"'[see robo.task]'"
        elif kind == "ObjectSight" and _constant(args["found"]) is False:
            # A missing mask gets a default views=1, not a corroborating view.
            for k in ("top_z", "height_m", "length_m", "width_m", "long_axis_deg",
                      "bbox", "centroid", "score", "note"):
                if isinstance(args.get(k), ast.Constant) and args[k].value is None:
                    omit.add(k)
            if (isinstance(args["center_xyz"], ast.Constant) and args["center_xyz"].value is None
                    and all(isinstance(args[k], ast.Constant) and args[k].value is None
                            for k in ("score", "note"))
                    and _constant(args["area_px"]) == 0 and _constant(args["views"]) == 1):
                omit.update(("area_px", "views"))
        for prev, kw in zip(node.keywords, node.keywords[1:]):
            if kw.arg in omit:
                yield prev.end_col_offset, kw.end_col_offset, b""


_DIAGNOSTICS = {"reason", "contact_note", "change", "advice"}
# Common print(index, pose, stage, reason) forms. Never fold candidate
# parameters, source code, JSON strings, or similar-but-different numbers.
_PARAMETERS = re.compile(
    r"(?:(?:[-+0-9.,()\[\]eE]+|(?:left|right)(?! +grasp:)|True|False|None|approach|carry|retreat|close|release) +)+"
)
_LABEL = re.compile(r"(?:[\w-]+ ){1,6}(?=ObjectSight\(found=False,|\[?\{'index': \d+, 'step': )")


def _label(line):
    match = _LABEL.match(line)
    if match and not any(keyword.iskeyword(word) for word in match[0].split()):
        return match
    return _PARAMETERS.match(line)


_FAILURE = re.compile(
    r"(?:planned step |(?:left|right)(?: grasp)?: |Finish the (?:left|right) approach, "
    r"|Supply grasp=|Measured pad contacts |Jaw gap )"
)


def _repeat_failure(message, number, notices):
    """Keep the first full failure. Different clearances can still share a fixed advisory."""
    if len(message) < 80 or not _FAILURE.match(message):
        return message
    starts = [0]
    if message.startswith("planned step "):
        split = message.find(") ")
        if split > 0 and len(message) - split > 80:
            starts.append(split + 2)
    for start in starts:
        source = notices.get(message[start:])
        if source:
            return message[:start] + f"[same {'advice' if start else 'failure'} as L{source}]"
    for start in starts:
        notices[message[start:]] = number
    return message


def _diagnostics(root):
    for node in ast.walk(root):
        if not isinstance(node, ast.Dict):
            continue
        keys = [_constant(k) for k in node.keys]
        if not {"feasible", "failed_arm", "failed_stage", "failed_segment", "index",
                "obstacle", "indices", "blocked", "contact_candidate"}.intersection(keys):
            continue
        for k, value in zip(keys, node.values):
            if k in _DIAGNOSTICS and isinstance(_constant(value), str) and len(value.value) > 46:
                yield k, value


def _verification(row, notices):
    """Lead with the decision and its basis. An accepted claim can still have warnings."""
    review = row.get("acceptance")
    if (not {"accepted", "ok", "plan_status", "milestone_id", "evidence"} <= row.keys()
            or not isinstance(review, dict) or "verdict" not in review):
        return row
    head = ("evidence_source", "step", "spacing_warning", "reason", "next_check")
    review = {k: review[k] for k in head if k in review} | review
    shown = dict(accepted=row["accepted"], plan_status=row["plan_status"],
                 milestone_id=row["milestone_id"], acceptance=review)
    shown.update((k, v) for k, v in row.items() if k not in shown)
    if (row["accepted"] is True and row["ok"] is True and row["plan_status"] == "completed"
            and review["verdict"] == "approved"):
        del shown["ok"], review["verdict"]
    # Keep the original rationale under acceptance.reason on rejection.
    if isinstance(review.get("reason"), str) and row["evidence"] == review["reason"]:
        if row["accepted"] is True:
            del review["reason"]
        else:
            del shown["evidence"]
    for field in ("reason", "next_check"):
        if isinstance(review.get(field), str) and shown.get(field) == review[field]:
            del shown[field]
    if "milestone_id" in review and repr(review["milestone_id"]) == repr(row["milestone_id"]):
        for index, notice in enumerate(notices):
            if not isinstance(notice, dict) or notice.get("milestone_id") != row["milestone_id"]:
                continue
            for field in ("outline_advice", "spacing_warning"):
                if field in review and field in notice and repr(notice[field]) == repr(review[field]):
                    review[field] = f"see milestone_notices[{index}]"
        del review["milestone_id"]
    if isinstance(review.get("outline_advice"), dict):
        review["outline_advice"] = project_measurement(review["outline_advice"])
    checkpoint = row.get("checkpoint")
    if isinstance(checkpoint, dict):
        checkpoint = shown["checkpoint"] = checkpoint.copy()
        for key, outer in (("milestone_id", "milestone_id"), ("milestone", "milestone"),
                           ("status", "plan_status")):
            if key in checkpoint and outer in row and repr(checkpoint[key]) == repr(row[outer]):
                del checkpoint[key]
    return shown


def _short_failure(row, pause_reason):
    """On a failed preview retain candidate identity, actual stage and useful geometric differences."""
    if not isinstance(row, dict):
        return row
    if isinstance(row.get("routes"), list) and {"selected_index", "next_move"} <= row.keys():
        return dict(row, routes=[_short_failure(item, pause_reason) for item in row["routes"]])
    if row.get("selected_index", -1) is None and "checked" in row and isinstance(row.get("failure"), dict):
        return dict(row, failure=_short_failure(row["failure"], pause_reason))
    if "index" in row and isinstance(row.get("groups"), list):
        row = dict(row, groups=[_short_failure(item, pause_reason) for item in row["groups"]])
    # A selected field or a custom dict printed by the caller is not a complete report.
    if not ((row.get("feasible") is False and row.get("predicted_reached") is False
             and ("paired_targets" in row or "approximate" in row)) or "indices" in row or "groups" in row):
        return row
    hit = row.get("collision")
    reason = physical_reason(row.get("reason"), hit)
    if not reason:
        return row
    shown = dict(row, reason="see motion_pause.reason" if reason == pause_reason else reason)
    if isinstance(hit, dict) and reason.startswith("collision:"):
        info = {k: hit[k] for k in ("clearance_mm", "path_progress", "hand_section",
                                    "hand_section_width_mm", "part") if k in hit}
        if info:
            shown["collision"] = info
        else:
            del shown["collision"]
        constraints = row.get("grasp_constraints")
        if (isinstance(constraints, dict) and constraints.get("code") == "blocked_before_contact"
                and all(constraints.get(k) == hit.get(k) for k in ("arm", "obstacle"))):
            shown["grasp_constraints"] = {k: constraints[k] for k in (
                "code", "entry_gap_mm", "required_gap_mm", "blocked_at_mm", "pad_advance_mm", "fingertip_trial"
            ) if k in constraints}
    return shown


def _project(row, notices, warnings, insert):
    if "acceptance" in row:
        return _verification(row, notices)
    if (warnings and "grasp_warnings" in row and repr(row["grasp_warnings"]) == repr(warnings)
            and ("geometry_only" in row or "ready" in row)):
        row = dict(row, grasp_warnings="see grasp_warnings")
    if (insert and row.get("primitive") == "insert" and row.get("preview") is False
            and repr(row.get("insert_observation")) == repr(insert)):
        row = dict(row, insert_observation="see insert_observation")
    for project in (project_phase, project_measurement, project_preview, project_history):
        view = project(row)
        if view is not row:
            if project is project_preview and "common_to_routes" not in row and "common_to_routes" in view:
                common = view["common_to_routes"]
                for key in ("reason", "failed_segment"):
                    first = view["routes"][0].get(key)
                    if first is not None and all(r.get(key) == first for r in view["routes"]):
                        common[key] = first
                        for r in view["routes"]:
                            del r[key]
            return view
    return row


def _motion_display(motion):
    """Suppress empty tracker reports, keeping the motion outcome and any recovery."""
    shown = motion.copy()
    if short := physical_reason(motion.get("reason")):
        shown["reason"] = short
    for key in ("slide", "previous_slide"):
        track = motion.get(key)
        if (isinstance(track, dict) and track.get("status") == "uncertain"
                and track.keys() <= {"object", "status", "step", "next"}):
            if track.get("next"):
                shown[key] = {k: v for k, v in track.items() if k != "status"}
            else:
                del shown[key]
    if isinstance(motion.get("earlier_issues"), list):
        shown["earlier_issues"] = [_motion_display(row) if isinstance(row, dict) else row
                                   for row in motion["earlier_issues"]]
    return shown


def compact_feedback(payload, *, stopped_before_motion=False):
    """Return a display copy, never change the ledger's original feedback."""
    result = dict(payload)
    changes = payload.get("release_change")
    memory = payload.get("scene_memory")
    if isinstance(changes, dict) and isinstance(memory, dict) and memory.get("updates"):
        # Wrist observations are also in the graph. Fold only a matching
        # report from this exact frame. Keep the graph's scope and cycle.
        shown, remaining = dict(changes), []
        for row in memory["updates"]:
            arm = row.get("arm") if isinstance(row, dict) else None
            current = changes.get(arm)
            if (current and row.get("effect") == "release_footprint_stable"
                    and row.get("status") == "contradicted" and row.get("reason") == current.get("next")
                    and all(row.get(k) == v for k, v in current.items() if k != "next")):
                shown[arm] = {k: v for k, v in row.items() if k not in ("arm", "reason")} | current
            else:
                remaining.append(row)
        result["release_change"] = shown
        result["scene_memory"] = dict(memory, updates=remaining)
    if isinstance(payload.get("motion"), dict):
        result["motion"] = _motion_display(payload["motion"])
    pause = payload.get("motion_pause") or {}
    if isinstance(pause, dict) and (short := physical_reason(pause.get("reason"))):
        result["motion_pause"] = dict(pause, reason=short)
        for field in ("exception", "error"):
            message = payload.get(field)
            if physical_reason(message) == short and "ToolError: " in message:
                if stopped_before_motion:
                    result.pop(field)
                else:
                    result[field] = message.partition("ToolError: ")[0] + "ToolError"
        motion = result.get("motion") or {}
        if short.startswith("suspected drop: ") and (alerts := motion.get("grasp_alerts")):
            # The stop and current measurements are already on the motion.
            # Keep the affected object's identity, not a presumed recovery plan.
            scene = result.get("scene_memory") or {}
            updates = []
            for row in scene.get("updates", ()):
                if (isinstance(row, dict) and row.get("arm") in alerts
                        and row.keys() <= {"arm", "next", "lost_pick", "recovery"}):
                    if lost := row.get("lost_pick"):
                        updates.append(dict(arm=row["arm"], entity=lost["entity"]))
                else:
                    updates.append(row)
            if scene.get("updates"):
                result["scene_memory"] = dict(scene, updates=updates)
        if motion.get("action") == pause.get("action") and motion.get("step") == pause.get("step"):
            if motion.get("reason") == short:
                motion.pop("reason")
            if motion.get("arms"):
                motion["arms"] = {
                    arm: {k: v for k, v in data.items() if k != "ik_error"}
                    if physical_reason(data.get("ik_error")) in (short, short.removeprefix(arm + ": "))
                    else data for arm, data in motion["arms"].items()
                }
            if (stopped_before_motion and not motion.get("reached")
                    and motion.keys() <= {"action", "arm", "step", "reached", "blocked", "arms",
                                           "milestones", "dist_to_target_m", "opening", "opening_before"}
                    and all("ik_error" not in row for row in motion.get("arms", {}).values())):
                # motion_pause already names the operation and the cause. Never
                # discard observations, earlier issues or the endpoint of a partial move.
                result.pop("motion", None)
    if isinstance(payload.get("lift_follow"), dict):
        tracks = {
            side: track for side, track in payload["lift_follow"].items()
            if not (isinstance(track, dict)
                    and track.get("status") in ("not_checked", "insufficient_evidence")
                    and track.keys() <= {"status", "camera", "close_step", "lift_step"})
        }
        if tracks:
            result["lift_follow"] = tracks
        else:
            del result["lift_follow"]
    if isinstance(payload.get("preview_history"), list):
        result["preview_history"] = [project_history(row) for row in payload["preview_history"]]
    if isinstance(payload.get("milestone_notices"), list):
        result["milestone_notices"] = [
            dict(n, outline_advice=project_measurement(n["outline_advice"]))
            if isinstance(n, dict) and isinstance(n.get("outline_advice"), dict) else n
            for n in payload["milestone_notices"]
        ]
    if isinstance(payload.get("placement_check"), list):
        result["placement_check"] = [
            {k: v for k, v in row.items() if k != "advisory"}
            if isinstance(row, dict) and row.get("advisory") is True
            and row.get("status") in ("outside_estimate", "uncertain", "occluded_or_ambiguous")
            and {"step", "limits_mm", "refs", "next"} <= row.keys() else row
            for row in payload["placement_check"]
        ]
    return result


def _outline_numbers(literal):
    """NumPy 2 can wrap scalar fit errors. Only unwrap literal floats, never strings or code."""
    if "np.float64(" not in literal or "'advisory': True" not in literal:
        return literal
    data = literal.encode("utf-8")
    calls = [n for n in ast.walk(ast.parse(literal, mode="eval")) if isinstance(n, ast.Call)]
    for node in sorted(calls, key=lambda n: n.col_offset, reverse=True):
        token = data[node.col_offset:node.end_col_offset]
        if not re.fullmatch(rb"np\.float64\(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?\)", token):
            return literal
        data = data[:node.col_offset] + token[len(b"np.float64("):-1] + data[node.end_col_offset:]
    return data.decode("utf-8")


def _printed(line):
    """Recognize complete Python reprs. Leave JSON, code, excerpts and custom formats alone."""
    if len(line) < 65 or len(line) > 65536 or "{'" not in line:
        return None
    match = _label(line)
    prefix = match[0] if match else ""
    literal = line[len(prefix):]
    if not literal.startswith(("{'", "[{'")) or not literal.endswith(("}", "}]")):
        return None
    try:
        literal = _outline_numbers(literal)
        value = ast.literal_eval(literal)
        if repr(value) != literal:
            return None
        if isinstance(value, dict) or (isinstance(value, list) and all(isinstance(x, dict) for x in value)):
            return prefix, value
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        return None


def _batch_kind(row):
    if isinstance(row, dict):
        if row.get("geometry_only") is True and row.get("feasible") is False:
            return "transport"
        if (row.get("selected_index", -1) is None and isinstance(row.get("routes"), list)
                and len(row["routes"]) == 1):
            return "routes"


def project_output(text, notices=(), warnings=None, insert=None, pause_reason=None):
    """Project only recognized prints, before line references are assigned."""
    lines = text.split("\n")
    parsed = []
    for line in lines:
        item = _printed(line)
        if item:
            prefix, raw = item
            brief = ([_short_failure(row, pause_reason) for row in raw]
                     if isinstance(raw, list) else _short_failure(raw, pause_reason))
            if raw != brief:
                lines[len(parsed)] = prefix + repr(brief)
                item = prefix, brief
        parsed.append(item)
    output = []
    i = 0
    while i < len(lines):
        item = parsed[i]
        if item is not None:
            prefix, value = item
            try:
                kind = _batch_kind(value)
                end = i + 1
                while kind and end < len(lines) and parsed[end] and _batch_kind(parsed[end][1]) == kind:
                    end += 1
                if end > i + 1 and (batch := group_previews(parsed[i:end])):
                    output.append(repr(batch) + "  # grouped display only, separate Python results")
                    i = end
                    continue
                view = ([_project(x, notices, warnings, insert) for x in value] if isinstance(value, list)
                        else _project(value, notices, warnings, insert))
                if (any(a is not b for a, b in zip(view, value)) if isinstance(value, list)
                        else view is not value):
                    lines[i] = prefix + repr(view)
                    if isinstance(view, dict) and (
                        "common_to_routes" in view or "common_to_groups" in view
                        or isinstance(view.get("failure"), dict) and "common_to_groups" in view["failure"]
                    ):
                        lines[i] += "  # grouped display only, Python keeps full rows"
            except (TypeError, ValueError, KeyError, IndexError, RecursionError, OverflowError, AttributeError):
                # A user may independently edit part of a printed structure.
                # Never turn an unfamiliar printout into a tool failure.
                pass
        output.append(lines[i])
        i += 1
    return "\n".join(output)


def compact_print(text, opening="", *, notices=(), warnings=None, insert=None, pause=None,
                  stopped_before_motion=False):
    """Compact complete single-line expressions without executing user code."""
    if len(text) < 80:
        return text
    pause_reason = physical_reason(pause.get("reason")) if isinstance(pause, dict) else None
    text = project_output(text, notices, warnings, insert, pause_reason)
    seen = {}
    notices = {}
    last_reason = None
    lines = text.split("\n")
    for i, line in enumerate(lines):
        # print(preview) followed by print(parameters, preview['reason']).
        # Preserve all parameter values. Only fold an adjacent exact echo.
        reason, last_reason = last_reason, None
        if reason and line.endswith(" " + reason):
            prefix = line[:-len(reason)]
            if re.fullmatch(r"[-+0-9., ()eE]+", prefix):
                lines[i] = prefix + f"[reason as L{i}]"
                continue
        prefix = ""
        if match := _label(line):
            prefix = match[0]
            line = line[len(prefix):]
            lines[i] = prefix + _repeat_failure(line, i+1, notices)
        if not line.startswith(("DualMove(", "Move(", "Home(", "State(", "ObjectSight(", "{", "[", "(")):
            continue
        try:
            root = ast.parse(line, mode="eval").body
        except (SyntaxError, ValueError, RecursionError):
            continue
        if not isinstance(root, (ast.Dict, ast.List, ast.Tuple)) and not _kind(root):
            continue
        if stopped_before_motion and pause_reason and not prefix and _kind(root) in ("Move", "DualMove", "Home"):
            values = {kw.arg: _constant(kw.value) for kw in root.keywords}
            if (values.get("steps_used") == 0 and not values.get("reached")
                    and any(physical_reason(values.get(key)) == pause_reason for key in ("reason", "ik_error"))):
                # A complete zero-step echo repeats the stop. Preserve explicit
                # fields and anything else the caller printed in the same cell.
                lines[i] = ""
                continue
        if isinstance(root, ast.Dict):
            header = {_constant(k): _constant(v) for k, v in zip(root.keys, root.values)}
            message = header.get("reason")
            if header.get("feasible") is False and isinstance(message, str) and len(message) > 46:
                last_reason = message
        edits = list(_records(root, opening, pause_reason))
        # A repeated message can refer only to an earlier, intact value in
        # this very printout. Keep each candidate's identity and collision data.
        counts = {}
        for key, node in sorted(_diagnostics(root), key=lambda kv: kv[1].col_offset):
            if any(start <= node.col_offset < end for start, end, _ in edits):
                continue
            counts[key] = counts.get(key, 0) + 1
            ref = seen.get((key, node.value))
            if ref is None:
                seen[key, node.value] = f"[same as L{i+1} {key} #{counts[key]}]"
            else:
                edits.append((node.col_offset, node.end_col_offset, json.dumps(ref).encode()))
        if edits:
            data = line.encode("utf-8")
            for start, end, value in sorted(edits, reverse=True):
                data = data[:start] + value + data[end:]
            lines[i] = prefix + data.decode("utf-8")
    return "\n".join(lines)


@cache
def _documents():
    """Match complete docstrings, including Python's unindented help form."""
    from .robodojo_xpl_rgb import RobodojoOfficialColourRobot

    docs = {}
    for name, method in inspect.getmembers(RobodojoOfficialColourRobot, inspect.isfunction):
        if name.startswith("_") or not method.__doc__:
            continue
        for doc in (inspect.getdoc(method), method.__doc__.rstrip()):
            if len(doc) >= 150:
                docs[doc] = docs[compact_display(doc)] = name
    return re.compile(r"^(?:" + "|".join(map(re.escape, docs)) + r")$", re.MULTILINE), docs


def doc_spans(content):
    """Locate complete, standalone API descriptions in the serialized tool message."""
    if not isinstance(content, str) or len(content) < 150 or "\\n" not in content:
        return ()
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        return ()
    if not isinstance(payload, dict):
        return ()
    pattern, docs = _documents()
    spans = []
    for key in ("stdout", "value"):
        text = payload.get(key)
        if not isinstance(text, str):
            continue
        for match in pattern.finditer(text):
            raw = json.dumps(match[0], ensure_ascii=False)[1:-1]
            prefix = '"' + key + '":' + json.dumps(text, ensure_ascii=False)
            base = content.find(prefix)
            if base < 0 or content.count(prefix) != 1:
                continue
            start = base + len(key) + 4 + len(json.dumps(text[:match.start()], ensure_ascii=False)) - 2
            if content.startswith(raw, start):
                spans.append((start, start + len(raw), docs[match[0]]))
    return sorted(spans)


def project_docs(spans, visible):
    """Return edits using character offsets in the original tool JSON for exact replay."""
    edits = []
    for start, end, name in spans:
        if name in visible:
            edits.append((start, end, f"[same robo.{name} documentation above]"))
        visible.add(name)
    return edits
