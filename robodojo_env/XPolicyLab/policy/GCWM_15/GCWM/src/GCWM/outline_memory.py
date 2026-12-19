"""Advisory geometry: bind a current face, compare a prior, then commit the batch."""

from collections import defaultdict

import numpy as np


def _anchors(memory):
    """Only unique, current whole-object proxies can supply a height hypothesis."""
    occupied = {h.get("entity") for h in memory._holds.values()}
    for name, box in memory.boxes.items():
        oid = memory.owners.get(name)
        if (
            not oid
            or oid in occupied
            or name in memory.guards
            or "recheck_offset" in box
            or memory.lookup(name) != oid
            or list(memory.owners.values()).count(oid) != 1
            or memory._facts.get("proxy/" + name, {}).get("status") == "needs_review"
        ):
            continue
        yield oid, box


def _plane(box):
    return float(box["center"][2] + box["size"][2] / 2)


def _support(spec):
    if "base_z" in spec and "base_error_mm" in spec:
        z, error = float(spec["base_z"]), float(spec["base_error_mm"])
        if np.isfinite([z, error]).all() and error >= 0:
            return z, error


def _prior(memory, oid, box, spec):
    """A placement proxy is a hypothesis. Collision padding is not a z error bar."""
    fact = memory._facts.get("outline/" + oid, {})
    if fact.get("status") == "needs_review":
        return
    dims = fact.get("dimensions", {})
    if "height_mm" in dims and (base := _support(spec)):
        return dict(
            entity=oid,
            source="relative_to_base",
            step=dims.get("height_step", fact["step"]),
            z=round(base[0] + dims["height_mm"] / 1000, 6),
            z_error_mm=round(base[1] + dims["height_error_mm"], 3),
        )
    if fact.get("pose_current") and fact["anchor"] == [box["center"], box["size"]]:
        return dict(
            entity=oid,
            source="stereo_history",
            step=fact["step"],
            z=fact["z"],
            z_error_mm=fact["z_error_mm"],
        )
    return dict(entity=oid, source="proxy_estimate", z=round(_plane(box), 6))


def prepare_faces(robot, step, specs):
    """Permit an explicit graph ID in place of z. Never replace a supplied z."""
    prepared = []
    for spec in specs:
        if not isinstance(spec, dict) or "xy" in spec:
            prepared.append(spec)
            continue
        data = dict(spec)
        name = data.pop("object_id", None)
        data.pop("base_z", None)
        data.pop("base_error_mm", None)
        if name is not None:
            memory = robot._ledger.memory
            oid = memory.lookup(name) if isinstance(name, str) else None
            if not oid or memory.step != step:
                raise ValueError("Use a current registered object_id for the outline.")
            if "z" not in data:
                box = dict(_anchors(memory)).get(oid)
                ref = box and _prior(memory, oid, box, spec)
                if ref:
                    data["z"] = ref["z"]
                    data["z_error_mm"] = max(
                        float(data.get("z_error_mm", 0)), ref.get("z_error_mm", 0)
                    )
        prepared.append(data)
    return prepared


def _footprint(source, z):
    xy, _, info, _, _, slope = source
    moved = xy + (z - info["z"]) * slope
    return (moved.min(0) + moved.max(0)) / 2, np.ptp(moved, axis=0)


def _associate(memory, source, spec, fit):
    if source[2].get("enclosed_by_rectangle"):
        return
    matches = []
    for oid, box in _anchors(memory):
        if "object_id" in spec and memory.lookup(spec["object_id"]) != oid:
            continue
        z = fit["z"] if fit else _plane(box)
        center, span = _footprint(source, z)
        width = np.asarray(box["size"][:2])
        if (
            np.all(abs(center - box["center"][:2]) <= 0.25 * width)
            and np.all(abs(span - width) <= 0.25 * width)
            and abs(z - _plane(box)) <= max(0.5 * box["size"][2], 0.01)
        ):
            matches.append((oid, box))
    if len(matches) == 1:
        return matches[0]


def check_inferred_id(robot, spec, source):
    if "object_id" in spec and "z" not in spec and "xy" not in spec:
        if not _associate(robot._ledger.memory, source, spec, None):
            raise ValueError("Image footprint disagrees with object_id. Supply an independent z.")


def _observation(oid, box, step, source, spec, fit):
    """Keep physical sizes separate from the current world plane and box estimates."""
    meta = source[2]
    _, span = _footprint(source, fit["z"])
    extra = float(np.linalg.norm(source[5], axis=1).max()) * fit["z_error_mm"]
    error = meta["error_mm"] + extra
    dims = dict(span_xy_mm=(span * 1000).round(2).tolist(), span_error_mm=round(2 * error, 2))
    if meta["source"] == "circle":
        dims.update(radius_mm=round(float(span.mean()) * 500, 2), radius_error_mm=round(error, 2))
    if (base := _support(spec)) and (fit["z"] - base[0]) * 1000 > fit["z_error_mm"] + base[1]:
        dims.update(
            height_mm=round((fit["z"] - base[0]) * 1000, 3),
            height_error_mm=round(fit["z_error_mm"] + base[1], 3),
        )
    return dict(
        entity=oid,
        status="stereo_estimate",
        step=step,
        pose_current=True,
        dimensions=dims,
        z=fit["z"],
        z_error_mm=fit["z_error_mm"],
        cameras=[meta["camera"], fit["camera"]],
        **({"wrist_step": fit["step"]} if fit.get("source") == "historical_wrist" else {}),
        coverage=fit["coverage"],
        anchor=[box["center"], box["size"]],
    )


def _disagree(a, b):
    return abs(a["z"] - b["z"]) * 1000 > a["z_error_mm"] + b["z_error_mm"]


def single_face(robot, step, spec, camera, eps, images, pending, reason):
    """A missing inner boundary still permits measuring the object itself."""
    from .outline_stereo import estimate_height
    from .outline_vision import _source

    row = dict(step=step, status="unknown", reason=reason, advisory=True)
    if not robot._ledger.memory.lite_mode:
        return row
    try:
        (face,) = prepare_faces(robot, step, [spec])
        budgets = []
        source = _source(robot, step, face, camera, float(eps), images, None, budgets=budgets)
        if source[3] is None:
            return row
        check_inferred_id(robot, spec, source)
        row["sources"] = [source[2]]
        fit = estimate_height(robot, step, source, images, pixel_error_px=max(2.0, budgets[0][0]))
        if fit:
            row["second_view"] = dict(heights={"A": fit}, advisory=True)
        note = enrich(robot, step, [spec], [source], None, None, budgets, row)
        if pending is not None:
            pending.append(note)
    except (ValueError, TypeError, LookupError, ArithmeticError, AttributeError):
        # Preserve the absence of the destination. Do not fabricate a polygon.
        pass
    return row


def enrich(robot, step, specs, sources, axis, limits, budgets, row):
    """Read a pre-batch snapshot. No hypothesis in this batch can teach another."""
    from .outline_vision import at_heights

    memory = robot._ledger.memory
    if not memory.lite_mode or memory.step != step:
        return
    stereo = row.get("second_view", {}).get("heights", {})
    alternatives, observed, targets = {}, [], []
    for label, source, spec in zip("AB"[: len(sources)], sources, specs, strict=True):
        meta = source[2]
        if source[3] is None:
            continue
        fit = stereo.get(label)
        if fit and fit.get("prior_head") == "arm_occlusion":
            # Keep a cross-frame hypothesis in the comparison. It cannot
            # replace current object identity, pose, or a verified plane.
            fit = None
        link = _associate(memory, source, spec, fit)
        ref = None
        if link:
            oid, box = link
            ref = _prior(memory, oid, box, spec)
            meta["object_id"] = oid
            if "z" not in spec and ref:
                meta["z_source"] = ref["source"]
            if ref:
                alternatives[label] = ref
            if fit and fit.get("coverage", 0) > 0 and fit["z_error_mm"] > 0:
                observed.append(_observation(oid, box, step, source, spec, fit))
        z = (fit or ref or meta)["z"]
        if meta["camera"] == "cam_head":
            center, span = _footprint(source, z)
            radius = float(np.linalg.norm(span) / 2)
            if meta["source"] == "circle":
                radius = float(span.max()) / 2
            targets.append((label, [*center.tolist(), z], radius))
    if len({r["entity"] for r in alternatives.values()}) != len(alternatives):
        # Two competing correspondences for the same face.
        alternatives.clear()
        observed.clear()
    if alternatives:
        fits = {}
        for label, ref in alternatives.items():
            # Reuse the caller's error budget for an estimated proxy top.
            # The graph still reports that its actual height error is unknown.
            fits[label] = dict(ref, z_error_mm=ref.get("z_error_mm", 0.0))
        check = (
            at_heights(robot, step, sources, axis, limits, budgets, fits)
            if len(sources) == 2
            else dict(advisory=True)
        )
        if check:
            check["heights"] = alternatives
            if any("z_error_mm" not in r for r in alternatives.values()):
                check["assumption"] = "Proxy top is estimated; its height error is unknown."
            row["graph_check"] = check
    verdict = "spacing" if limits is not None else "containment"
    reviews = [row] + [row[k] for k in ("second_view", "graph_check") if k in row]
    conflict = len({r.get(verdict) for r in reviews}) > 1
    incomplete = any(not fit for fit in stereo.values()) or not stereo
    unresolved = conflict or any(r.get(verdict) == "borderline" for r in reviews)
    if not unresolved and not incomplete:
        targets.clear()
    elif not unresolved:
        targets = [t for t in targets if not stereo.get(t[0])]
    return observed, targets, unresolved


def _merge_sizes(best, group):
    """Resolve each independent dimension once, without counting duplicate fits."""
    dims = best["dimensions"].copy()
    for name in ("height", "radius"):
        value, error, origin = name + "_mm", name + "_error_mm", name + "_step"
        options = [
            (d[error], d[value], d.get(origin, f["step"]))
            for f in group
            if value in (d := f.get("dimensions", {}))
        ]
        if not options:
            continue
        lo = max(v - e for e, v, _ in options)
        hi = min(v + e for e, v, _ in options)
        if lo > hi:
            for key in (value, error, origin):
                dims.pop(key, None)
        else:
            dims[error], dims[value], dims[origin] = min(options)
    return dims


def _commit(memory, step, observations):
    changes = {}
    for oid, group in observations.items():
        key = "outline/" + oid
        old = memory._facts.get(key, {})
        best = min(group, key=lambda r: (r["z_error_mm"], r["z"], r["cameras"]))
        if old.get("pose_current") and old["anchor"] == best["anchor"]:
            group = group + [old]
        if any(_disagree(item, other) for i, item in enumerate(group) for other in group[:i]) or (
            old.get("status") == "needs_review" and old.get("step") == step
        ):
            if old.get("status") != "needs_review":
                changes[key] = dict(
                    entity=oid,
                    status="needs_review",
                    step=step,
                    reason="Conflicting stereo planes",
                    pose_current=False,
                )
            continue
        best = dict(best, dimensions=_merge_sizes(best, observations[oid] + [old]))
        if not all(old.get(k) == v for k, v in best.items()):
            changes[key] = best
    if changes:
        memory._write("outline_geometry", changes)


def finish_batch(robot, step, rows, *, record=True):
    """At most one view proposal for the whole batch. No action or authorization."""
    from .outline_observer import suggest_observer

    facts, options, reviews = defaultdict(list), [], []
    for row, note in rows:
        if "spacing_review" in row:
            reviews.append(row)
        if not note:
            continue
        observed, targets, unresolved = note
        for fact in observed:
            facts[fact["entity"]].append(fact)
        if targets:
            options.append((unresolved, row, targets))
    if facts and record and robot._ledger.memory.step == step:
        _commit(robot._ledger.memory, step, facts)
    if options:
        _, row, targets = max(options, key=lambda item: item[0])
        option = suggest_observer(robot, targets)
        if option:
            if row.get("spacing_review", {}).get("status") == "uncertain":
                labels = ", ".join(t[0] for t in targets)
                option = dict(option, note=(
                    f"Optional second view of {labels} to check heights and gap. "
                    "Projected visibility only. Remeasure after moving."
                ))
            row["observer_option"] = option
    if reviews and record:
        memory = robot._ledger.memory
        if memory.step == step and hasattr(memory, "review_spacing"):
            memory.review_spacing(reviews)
