"""Bind a distance verdict to current observations, never to numbers in the claim."""
from __future__ import annotations

import math
import re

DISTANCE_PROMPT = (
    " For each distance_limits entry check the indicated edges and sign in the live endpoint. "
    "Use an existing matching current_rgb_measurements ref or call approach_gap on original "
    "pixels (pixel_error_px >= 2). Measure along the requested world axis, not between "
    "assumed centers. For multiple limits pass limit_index (zero-based) on each gap call. "
    "An approval MUST include distance_refs in limit order, e.g. [\"r1\"]. Identify each "
    "landmark pair in reason. Only accept a measured gap with its entire uncertainty interval "
    "strictly inside the limits. Unknown, conflicting or borderline evidence needs another "
    "measurement. Never substitute an estimate or reduce pixel error to pass."
)

_UNIT = r"(?:millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|mm|cm|m|毫米|厘米|米)(?![a-z])"
_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_RANGE = re.compile(
    rf"(?<![\d.])(?P<between>between\s+)?(?P<a>{_NUM})\s*(?P<u>{_UNIT})?\s*"
    rf"(?P<op>[-–—~～至到]|to\b|(?(between)and\b|(?!))|±|\+/[-−])\s*(?P<b>{_NUM})\s*(?P<v>{_UNIT})",
    re.I,
)
# Match complete comparisons, so a negation cannot leave an inverted suffix.
_BOUND = re.compile(
    rf"(?:(?P<low>at least|(?:no|not) less than|greater than|more than|>=?|≥|至少|不小于)|"
    r"at most|(?:no|not) (?:more|greater) than|less than|within|up to|<=?|≤|至多|不超过|小于|"
    r"(?P<sym>±))"
    rf"\s*(?:±\s*)?(?P<n>{_NUM})\s*(?P<u>{_UNIT})", re.I,
)
_CHAIN = re.compile(
    rf"(?P<a>{_NUM})\s*(?P<u>{_UNIT})?\s*(?P<left><=?|>=?|≤|≥)"
    rf"\s*[^<>=≤≥,;]{{1,48}}?(?P<right><=?|>=?|≤|≥)\s*(?P<b>{_NUM})\s*(?P<v>{_UNIT})",
    re.I,
)
_RELATION = re.compile(
    r"\b(gaps?|clearances?|spac(?:ing|ed)|distances?|separat(?:ed|ion)|apart|offsets?|"
    r"behind|beside|between|above|below|away|within|to (?:the )?(?:left|right)|(?:left|right) of|in front of)\b"
    r"|间距|间隙|距离|相隔|净空|偏移", re.I,
)
_MAGNITUDE = re.compile(
    r"\b(?:offset|alignment|deviation|error|cent(?:er|re))\b|偏移|偏差|对中", re.I,
)


def _metres(value, unit):
    unit = unit.lower()
    scale = 0.001 if unit.startswith(("mm", "milli", "毫米")) else (
        0.01 if unit.startswith(("cm", "centi", "厘米")) else 1.)
    return round(float(value) * scale, 12)


def _limits(text):
    for clause in re.split(r"[;；。\n]|\.(?!\d)", text):
        if not _RELATION.search(clause) and not re.search(_UNIT + r"\s+from\b", clause, re.I):
            continue
        chain = _CHAIN.search(clause)
        if chain:
            ascending = chain["left"][0] in "<≤"
            if ascending == (chain["right"][0] in "<≤"):
                a = _metres(chain["a"], chain["u"] or chain["v"])
                b = _metres(chain["b"], chain["v"])
                yield ((a, b) if ascending else (b, a)), clause.strip()
                continue
        intervals = list(_RANGE.finditer(clause))
        for m in intervals:
            dimension = r"\s*(wide|long|tall|thick|diameter|width|高|宽|厚)\b"
            if re.match(dimension, clause[m.end():], re.I):
                continue
            a = _metres(m["a"], m["u"] or m["v"])
            b = _metres(m["b"], m["v"])
            if m["op"].startswith(("±", "+")):
                a, b = a - b, a + b
            if a < b and math.isfinite(b):
                yield (a, b), clause.strip()
        bounds = []
        for m in _BOUND.finditer(clause):
            if m["sym"] and (intervals or not _MAGNITUDE.search(clause)):
                continue
            n = _metres(m["n"], m["u"])
            if math.isfinite(n):
                bounds.append((m, (n, None) if m["low"] else (None, n)))
        # "at least ... and at most ..." describes one interval, not two measurements.
        if len(bounds) == 2:
            (first, (lo, _)), (second, (_, hi)) = bounds
            joiner = clause[first.end():second.start()].strip().lower()
            if lo is not None and hi is not None and joiner in ("", "and", "but", ",", "且"):
                bounds = [(first, (lo, hi))]
        for _, bound in bounds:
            yield bound, clause.strip()


def _subjects(text):
    """Ignore shared reference objects following the relation, e.g. 'behind the base'."""
    prefix = _RELATION.split(text, maxsplit=1)[0].lower()
    return set(re.findall(r"[a-z]{3,}", prefix)) - {
        "the", "and", "with", "for", "its", "edge", "edges", "place", "put", "leave",
        "placed", "center", "centered", "between", "least", "most", "within", "from",
        "upright", "released", "stable", "keep", "set", "resting", "table", "tabletop",
    }


def _joint_subjects(clause):
    """Only separate an explicit list with plural gaps or a per-object requirement."""
    if not re.search(r"\b(gaps|clearances|distances|offsets|each|respectively)\b", clause, re.I):
        return []
    head = _RELATION.split(clause, maxsplit=1)[0]
    head = re.split(r"\s+(?:with|each|at|have|has|are|must)\b", head, flags=re.I)[0]
    subjects = [s.strip() for s in re.split(r",|\band\b|&", head, flags=re.I) if s.strip()]
    return subjects if len(subjects) > 1 else []


def distance_limits(item, task):
    """Use the registered outcome, not incidental dimensions in observations or other goals."""
    target = item.get("target") or item.get("name", "")
    evidence = item.get("evidence", "")
    limits = list(_limits(target))
    # The same criterion is often repeated under evidence in a different unit.
    registered = {pair for pair, _ in limits}
    limits.extend((pair, text) for pair, text in _limits(evidence) if pair not in registered)
    if _RELATION.search(target + " " + evidence) and len(limits) <= 1:
        # Keep the task bounds if a shortened milestone omitted or loosened them.
        words = _subjects(target)
        candidates = [(pair, text) for pair, text in _limits(task or "") if words & _subjects(text)]
        if len(candidates) == 1 and not limits:
            limits = candidates
        elif len(candidates) == 1:
            (a, b), clause = limits[0]
            (c, d), _ = candidates[0]
            lo = max((n for n in (a, c) if n is not None), default=None)
            hi = min((n for n in (b, d) if n is not None), default=None)
            limits = [((lo, hi), clause)]
    result = []
    for (lo, hi), text in limits:
        rule = dict(min_m=lo, max_m=hi, criterion=text[:250])
        if lo is None and _MAGNITUDE.search(text):
            rule["magnitude"] = True
        subjects = _joint_subjects(text)
        # One outcome can inherit a shared task range for just its own subject.
        if subjects and text not in (target, evidence):
            subjects = [s for s in subjects if _subjects(s) & _subjects(target)]
        if len(subjects) > 1:
            result.extend(dict(rule, subject=s[:100]) for s in subjects)
        else:
            result.append(rule)
    return result


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def bound_pixel_error(m):
    """Conservatively widen a copy of a host fit with intact paired pixel marks."""
    from .geometry import marks_distinct

    pixels = m.get("requested_pixel_error_px")
    if not _finite(pixels) or not 0 < pixels < 2 or pixels != m.get("pixel_error_px"):
        return
    marks = m.get("marks_rc") or {}
    views = [(c, marks[c]) for c in m.get("cameras", ()) if c in marks]
    if len(views) < 2 or len(views) != len(m["cameras"]) or not marks_distinct(views, 2.):
        return
    # geometry.position_uncertainty uses nonnegative absolute Jacobian weights
    # on (pixels + residual). Scaling by 2 / pixels thus upper-bounds the same
    # fit at 2 px, including transverse norms, minima and sums over both points.
    scale = 2. / pixels
    for key in ("error_m", "lateral_error_m"):
        if _finite(m.get(key)):
            m[key] *= scale
    m.update(requested_pixel_error_px=2., error_scale=scale)


def _sign_only(m):
    # A successful fit may bound an absolute offset even if its direction is unknown.
    from .geometry import UNRESOLVED_SIGN

    return (m.get("status") == "unknown" and m.get("reason") == UNRESOLVED_SIGN
            and m.get("distinct") is True and m.get("min_ray_angle_deg", 0) >= 5
            and _finite(m.get("max_reprojection_error_px"))
            and abs(m["gap_m"]) <= m["error_m"])


def _problem(m, step, *, magnitude=False):
    if m.get("provenance") == "projection":
        return "Projected pixels cannot verify a distance."
    if m.get("invalidated_reason"):
        return m["invalidated_reason"]
    if m.get("step") != step:
        return "Measurement is from a different action endpoint."
    numeric = _finite(m.get("gap_m")) and _finite(m.get("error_m")) and m["error_m"] > 0
    if m.get("error") or not (m.get("status") == "measured" or
                              (magnitude and numeric and _sign_only(m))):
        return str(m.get("reason") or m.get("error") or "The gap was not measured.")[:200]
    if not numeric:
        return "A finite measurement and positive error bound are required."
    pixels = m.get("requested_pixel_error_px", m.get("pixel_error_px"))
    if not _finite(pixels) or pixels < 2:
        return "Use at least two pixels of uncertainty before automatic refinement."
    if len(set(m.get("cameras", ()))) < 2 or m.get("distinct") is False:
        return "Check corresponding distinct landmarks in two calibrated views."
    reprojection = m.get("max_reprojection_error_px", 0)
    if (m.get("precision_ok") is False or not _finite(reprojection)
            or reprojection > 5 or not _axis_order(m, m)):
        return "Camera correspondence or precision is insufficient."
    return None


def _interval(m):
    return m["gap_m"] - m["error_m"], m["gap_m"] + m["error_m"]


def _axis_order(a, b):
    """Return +1 or -1 for parallel axes and zero for unrelated projections."""
    x, y = a.get("direction"), b.get("direction")
    if not all(isinstance(v, (list, tuple)) and len(v) == 3 and all(map(_finite, v))
               for v in (x, y)):
        return 0
    norm = math.hypot(*x) * math.hypot(*y)
    product = sum(i * j for i, j in zip(x, y, strict=True))
    if not norm or abs(product) < .999 * norm:
        return 0
    return 1 if product > 0 else -1


def _mark_order(a, b):
    """Recognize the same physical pair in either order, allowing another camera."""
    first, second = a.get("marks_rc") or {}, b.get("marks_rc") or {}
    tolerance = sum(m.get("requested_pixel_error_px", m.get("pixel_error_px", 2)) for m in (a, b))
    for camera in first.keys() & second.keys():
        p, q = first[camera], second[camera]
        for order in (1, -1):
            if len(p) == len(q) == 2 and all(
                math.dist(x, y) <= tolerance for x, y in zip(p, q[::order], strict=True)
            ):
                return order
    return 0


def _invalidate(m, message):
    m["invalidated_reason"] = message
    m.pop("lateral_delta_xyz", None)


def reconcile_measurements(measurements, limits=(), *, check_lateral=False):
    """One chronological conflict check for the correction prompt and the verifier."""
    for i, new in enumerate(measurements):
        if new.get("status") != "measured":
            new.pop("lateral_delta_xyz", None)
        if new.get("provenance") == "projection":
            continue  # A prediction neither confirms nor contradicts an observation.
        for old in measurements[:i]:
            axis = _axis_order(old, new)
            if not axis or old.get("step") != new.get("step"):
                continue
            # A reviewer may bind different visible landmarks to one criterion.
            idx = old.get("limit_index")
            limit = limits[idx] if type(idx) is int and 0 <= idx < len(limits) else None
            same_limit = limit and idx == new.get("limit_index") and axis == 1
            order = _mark_order(old, new)
            if not order and not same_limit:
                continue
            if old.get("invalidated_reason"):
                # Replaying the same inputs cannot restore a rejected measurement.
                if order and all(old["marks_rc"].get(c) == rc[::order]
                                 for c, rc in new["marks_rc"].items()):
                    _invalidate(new, old["invalidated_reason"])
                continue
            step = old.get("step")
            if _problem(old, step, magnitude=True):
                continue
            if _problem(new, step, magnitude=True):
                _invalidate(old, "A later check of this pair was inconclusive.")
                continue
            sign = axis * (order or 1)
            if abs(old["gap_m"] - sign * new["gap_m"]) > old["error_m"] + new["error_m"]:
                for row in (old, new):
                    _invalidate(row, "Measurements of this pair disagree. Remeasure it.")
            elif (check_lateral and order
                  and all(_finite(m.get(k)) for m in (old, new) for k in ("lateral_offset_m", "lateral_error_m"))
                  and abs(old["lateral_offset_m"] - new["lateral_offset_m"]) >
                      old["lateral_error_m"] + new["lateral_error_m"]):
                for row in (old, new):
                    row["lateral_problem"] = "Transverse measurements of this pair disagree."
            elif limit and not _within(new, limit, sign):
                _invalidate(old, "A later measurement touches or exceeds the limits.")


def _within(m, limit, sign=1):
    lo, hi = _interval(m)
    if sign < 0:
        lo, hi = -hi, -lo
    # A one-sided distance cap is a bound on magnitude. A large negative
    # projection is not evidence that two features are close.
    if limit["min_m"] is None:
        return max(abs(lo), abs(hi)) < limit["max_m"] - 1e-12
    return (lo > limit["min_m"] + 1e-12
            and (limit["max_m"] is None or hi < limit["max_m"] - 1e-12))


class DistanceReview:
    """One independent review. Only the host can create a source and supply its values."""

    def __init__(self, step, limits, measurements):
        self.step = step
        self.limits = limits
        self.sources = {}
        self.count = 0
        for m in measurements:
            if m.get("tool") == "approach_gap":
                ref = f"a{m['measurement_id']}"
                m["ref"] = ref
                self.sources[ref] = m

    def observe(self, args, result):
        self.count += 1
        ref = f"r{self.count}"
        result["ref"] = ref
        marks = args.get("views") if "error" not in result else None
        if marks and result.get("projected_views"):
            marks = {k: v for k, v in marks.items() if k not in result["projected_views"]}
        self.sources[ref] = {"direction": args.get("direction"),
                             "marks_rc": marks,
                             "limit_index": args.get("limit_index"), **result}

    def validate(self, refs, *, evidence_only=False):
        """Lite uses the same quality checks, then separates uncertainty from contradiction."""
        if (not isinstance(refs, list) or len(refs) != len(self.limits)
                or not all(isinstance(k, str) and k in self.sources for k in refs)
                or len(set(refs)) != len(refs)):
            return "Each distance needs its own current approach_gap reference.", []
        # Assign only the cited actor records and the verifier's own calls to criteria.
        # Work on copies so checking a proposal cannot rewrite the raw observations.
        sources = {key: dict(m) for key, m in self.sources.items()}
        for key, row in sources.items():
            if key.startswith("r") and len(self.limits) == 1 and row.get("limit_index") is None:
                row["limit_index"] = 0
        for index, ref in enumerate(refs):
            if ref.startswith("a"):
                sources[ref]["limit_index"] = index
        reconcile_measurements(list(sources.values()), self.limits)
        checks = []
        for i, (limit, ref) in enumerate(zip(self.limits, refs, strict=True)):
            m = sources[ref]
            if (m.get("limit_index") not in (None, i)
                    or (len(refs) > 1 and ref.startswith("r") and m.get("limit_index") is None)):
                return "Measurement refers to another distance.", []
            if any(_axis_order(m, sources[k]) and _mark_order(m, sources[k])
                   for k in refs[:i]):
                return "Use independent landmark pairs for separate distances.", []
            problem = _problem(m, self.step, magnitude=limit.get("magnitude", False))
            if problem:
                if evidence_only:
                    checks.append(dict(ref=ref, problem=problem))
                    continue
                return problem, []
            if not evidence_only and not _within(m, limit):
                lo, hi = _interval(m)
                return f"Interval [{lo:.6g}, {hi:.6g}] m touches or exceeds the limits.", []
            checks.append(dict(ref=ref, step=self.step, gap_m=m["gap_m"], error_m=m["error_m"],
                               cameras=m["cameras"], direction=m.get("direction"),
                               min_m=limit["min_m"], max_m=limit["max_m"]))
        return None, checks
