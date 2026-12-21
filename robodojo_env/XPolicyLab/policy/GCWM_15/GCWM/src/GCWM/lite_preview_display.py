"""Model-facing projections of completed preview prints. No planning or pruning."""

from itertools import groupby


def _same(a, b):
    # Parsed literals. Equality alone would merge False, 0, 0.0 and -0.0.
    return type(a) is type(b) and repr(a) == repr(b)


def _factor(rows):
    """Pull exact common fields out of dictionaries, leaving all differences in order."""
    shared, varying = {}, [row.copy() for row in rows]
    for key, first in rows[0].items():
        if not all(key in row for row in rows):
            continue
        values = [row[key] for row in rows]
        if all(_same(first, v) for v in values[1:]):
            shared[key] = first
            for remainder in varying:
                del remainder[key]
        elif all(isinstance(v, dict) for v in values):
            base, changes = _factor(values)
            if base:
                shared[key] = base
                for remainder, change in zip(varying, changes):
                    remainder[key] = change
    return shared, varying


def _detail(row):
    """Keep the numeric collision record and any advice after its rounded echo."""
    view = row.copy()
    # A failed attempted check is not a passed stage.
    if row.get("failed_stage") == "next_approach" and row.get("next_approach_checked") is True:
        del view["next_approach_checked"]
    collision, reason = row.get("collision"), row.get("reason")
    if isinstance(collision, dict) and isinstance(reason, str) and reason.startswith("planned step "):
        c, p = collision.get("clearance_mm"), collision.get("path_progress")
        if isinstance(c, float) and isinstance(p, float):
            echo = f" (padded clearance_mm={c:.2f}, path_progress={p:.4f})"
            if echo in reason:
                view["reason"] = reason.replace(echo, " (padded clearance)", 1)
        grasp = row.get("grasp_constraints")
        if isinstance(grasp, dict) and all(
            isinstance(grasp.get(k), str) and grasp[k] == collision.get(k) for k in ("arm", "obstacle")
        ):
            # The same obstruction can also be echoed by grasp diagnostics.
            details = grasp.copy()
            for k in ("arm", "obstacle", "hand_section", "hand_section_width_mm"):
                if k in grasp and k in collision and _same(grasp[k], collision[k]):
                    del details[k]
            view["grasp_constraints"] = details

    return view


def project_history(row):
    """The last failed trial need not have been the last trial."""
    if not isinstance(row, dict) or not {
        "geometry_version", "approach", "target", "failed", "passed", "current_state"
    } <= row.keys():
        return row
    view = row.copy()
    if "purpose" in view and _same(view["purpose"], view["target"]):
        del view["purpose"]
    if view["passed"] and view["failed"] and "last_reason" in view and "last_failure_reason" not in view:
        view["last_failure_reason"] = view.pop("last_reason")
    return view


def _failed(row):
    return (isinstance(row, dict) and row.get("feasible") is False
            and row.get("predicted_reached") is False and isinstance(row.get("reason"), str))


def _kind(row):
    if "routes" in row and "selected_index" in row and "next_move" in row:
        routes = row["routes"]
        if (isinstance(routes, list) and routes and all(_failed(r) for r in routes)
                and row["selected_index"] is None and row["next_move"] is None):
            return "routes"
    if (row.get("geometry_only") is True and "stages" in row and "paired_targets" in row
            and "failed_stage" in row and _failed(row)):
        return "transport"
    return None


def _solve_failure(row):
    """Groups already distinguish checked indices from skipped ones. Never promote examples."""
    groups = row.get("groups")
    if not (isinstance(groups, list) and groups and type(row.get("index")) is int
            and "common_to_groups" not in row
            and all(isinstance(g, dict) and isinstance(g.get("indices"), list)
                    and isinstance(g.get("reason"), str) for g in groups)):
        return row
    matches = [g for g in groups if row["index"] in g["indices"]]
    if len(matches) != 1:
        return row
    # The top level contains the last failure. Only remove details already supplied
    # for that exact index; an example for another candidate can have different errors.
    last = matches[0]
    detail = _detail(row)
    for key in ("failed_stage", "failed_segment", "failed_arm", "reason", "entry_requirement"):
        if key in last and key in detail and _same(last[key], detail[key]):
            del detail[key]
    if len(groups) > 1:
        shared, residual = _factor(groups)
        if shared and not {"indices", "example", "planned_steps"}.intersection(shared):
            detail.update(common_to_groups=shared, groups=residual)
    return detail


def project_preview(data: dict) -> dict:
    """Only project recognizable failures. A selected move and its execution stay verbatim."""
    kind = _kind(data)
    if kind == "routes":
        routes = [_detail(r) for r in data["routes"]]
        common, rest = _factor(routes)
        view = dict(data, routes=routes)
        if len(routes) > 1 and common and "common_to_routes" not in data:
            # Keep the API's list and routes[i].get(...) diagnostics. The
            # enclosing display already folds repeated long reason strings.
            for key in ("reason", "failed_segment"):
                if key in common:
                    value = common.pop(key)
                    for route in rest:
                        route[key] = value
            if common:
                view = {"common_to_routes": common, **data, "routes": rest}
    elif kind == "transport":
        view = _detail(data)
    elif ("selected_index" in data and data["selected_index"] is None
          and "checked" in data and isinstance(data.get("failure"), dict)):
        view = dict(data, failure=_solve_failure(data["failure"]))
    elif "groups" in data and "index" in data and "reason" in data:
        view = _solve_failure(data)
    else:
        return data
    return view if len(repr(view)) < len(repr(data)) else data


def _batch(rows):
    common, rest = _factor(rows)
    return {"common": common, "per_call": rest} if common else {"per_call": rows}


def group_previews(rows: list[tuple[str, dict]]) -> dict | None:
    """Merge consecutive independent failed calls only, preserving labels and order."""
    if len(rows) < 2:
        return None
    kind = _kind(rows[0][1])
    if not kind or any(_kind(r) != kind or "label" in r for _, r in rows):
        return None
    calls = []
    for label, raw in rows:
        view = project_preview(raw)
        if kind == "routes":
            if len(raw["routes"]) != 1 or "routes[0]" in raw:
                return None
            view = view.copy()
            view["routes[0]"] = view.pop("routes")[0]
        calls.append({"label": label.strip(), **view} if label.strip() else view)

    batch = _batch(calls)
    # A sweep can switch hands/obstacles. Share a repeated diagnosis within
    # each consecutive run only when that is shorter than one flat batch.
    runs = [_batch(list(run)) for _, run in groupby(
        calls, key=lambda r: r.get("routes[0]", r).get("reason"))]
    if len(runs) > 1 and len(repr({"runs": runs})) < len(repr(batch)):
        batch = {"runs": runs}
    if len(repr(batch)) < sum(len(label) + len(repr(raw)) for label, raw in rows):
        return batch
    return None
