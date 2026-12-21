"""Episode-local summaries of predicted paths, grouped by the actor's contact objective."""

from collections import Counter, OrderedDict
from copy import deepcopy
from itertools import islice
from math import dist

from .preview_search import preview_passed

_ANY_MILESTONE = object()


def _axis(delta):
    """Dominant world axis between submitted waypoints, not a sampled tool path."""
    index = max(range(3), key=lambda i: abs(delta[i]))
    if abs(delta[index]) < 1e-6:
        return "stationary"
    return ("+" if delta[index] > 0 else "-") + "xyz"[index]


def _approach(route, starts, skill):
    """Group by commanded approach, independently of the planner's outcome."""
    approach = {}
    for arm in ("left", "right"):
        commands = [s[arm] for s in route if arm in s and not s[arm].get("hold")]
        if not commands:
            continue
        poses = [cmd for cmd in commands if "xyz" in cmd]
        if not poses:
            approach[arm] = "grip"
            continue
        last = poses[-1]
        start = poses[-2]["xyz"] if len(poses) > 1 else starts.get(arm)
        direction = _axis([v - u for v, u in zip(last["xyz"], start)]) if start is not None else "unknown"
        approach[arm] = f"{last.get('path', 'auto')} {direction}"
    if not approach:
        # Native insert and home previews are high-level commands, not waypoint pairs.
        cmd = route[-1]
        approach[cmd.get("arm", "both")] = _axis(cmd["direction"]) if "direction" in cmd else skill or "unknown"
    return approach


def _contact_key(route):
    contacts = []
    for segment in route:
        contact = segment.get("contact")
        if not isinstance(contact, dict):
            continue
        pair = tuple(contact.get(k) for k in ("arm", "body", "obstacle"))
        try:
            start = float(contact.get("start"))
        except (TypeError, ValueError, OverflowError):
            continue
        if all(isinstance(s, str) for s in pair) and 0 <= start <= 1:
            part = contact.get("part")
            contacts.append((*pair, start, part) if type(part) is int else (*pair, start))
    return tuple(dict.fromkeys(contacts))


def _entry_coordinates(route, approach):
    """Coordinate across each requested approach; depth alone does not change the entry."""
    cross_sections = []
    for arm, description in approach.items():
        point = next((s[arm]["xyz"] for s in reversed(route) if "xyz" in s.get(arm, {})),
                     route[-1].get("entry_xyz"))
        if point is not None:
            axis = description.split()[-1]
            cross_sections.append(tuple(v for name, v in zip("xyz", point) if axis not in ("+" + name, "-" + name)))
    return tuple(cross_sections)


def _entry_index(entries, key, across):
    # Anchor to the first entry so small changes cannot drift to a parallel corridor.
    anchors = entries.setdefault(key, [])
    for i, anchor in enumerate(anchors):
        if len(anchor) == len(across) and all(
            dist(a, b) <= .03 for a, b in zip(anchor, across, strict=True)
        ):
            return i
    anchors.append(across)
    return len(anchors) - 1


class _PredictedObstructions:
    """Advisory counts across scene edits during one unchanged physical state."""

    def __init__(self, epoch=None):
        self.epoch = epoch
        self.entries = {}
        self.families = {}

    def observe(self, *, owners, cell, version, scope, approach, contacts, across, segment,
                blocker, collision, data):
        arm, body, proxy = blocker
        owner = owners.get(proxy)
        if not isinstance(owner, str) or not owner:
            return False
        # At the live start, changing the far endpoint or the allowed contact does
        # not move the hand. Later legs need the same entry and contact conditions.
        at_start = segment == 0 and collision.get("path_progress") == 0
        key = (scope, tuple(approach.items()), segment, at_start, arm, body, owner)
        if not at_start:
            allowed = tuple((a, b, owners.get(o) or o, t, *part) for a, b, o, t, *part in contacts)
            key = (*key, allowed)
            key = (*key, _entry_index(self.entries, key, across))
        first, counts, seen, reported = self.families.setdefault(key, (cell, Counter(), {}, set()))
        section = collision.get("hand_section")
        if not isinstance(section, str) or not section:
            section = body
        counts[section] += 1
        first_version, first_cell = seen.setdefault(section, (version, cell))
        if first_version == version or first_cell == cell:
            return False
        # Copy the counts. New observations must not change earlier revision summaries.
        data["recurring_obstacle"] = dict(
            owner_id=owner, arm=arm, body=body, at_start=at_start, first_cell=first,
            blocked_candidates=sum(counts.values()), by_section=dict(counts),
            next=("Start conflict after scene edits. Check clearance and a safe exit."
                  if at_start else "Path conflict after scene edits. Check clearance or reroute."),
        )
        if section in reported:
            return False
        reported.add(section)
        return True


def _include(bounds, name, values):
    point = [round(float(v), 5) for v in values]
    if len(point) == 1:
        value = point[0]
        low, high = bounds.get(name, (value, value))
        bounds[name] = [min(low, value), max(high, value)]
        return
    if name not in bounds:
        bounds[name] = [point, point.copy()]
        return
    lo, hi = bounds[name]
    for i, value in enumerate(point):
        lo[i] = min(lo[i], value)
        hi[i] = max(hi[i], value)


def _include_pose(bounds, segment):
    for arm in ("left", "right"):
        pose = segment.get(arm, {})
        if "xyz" in pose:
            arm_bounds = bounds.setdefault(arm, {})
            _include(arm_bounds, "xyz_m", pose["xyz"])
            for angle in ("pitch", "yaw", "roll"):
                if angle in pose:
                    _include(arm_bounds, angle + "_deg", [pose[angle]])
        if "opening" in pose:
            _include(bounds.setdefault(arm, {}), "opening_fraction", [pose["opening"]])
    if "entry_xyz" in segment:
        _include(bounds, "entry_xyz_m", segment["entry_xyz"])
        _include(bounds, "requested_depth_m", [segment["depth"]])


class PreviewHistory:
    """Compact each route family within one modeled geometry revision; never gate motion."""

    def __init__(self):
        self.geometry_version = 0
        self._groups = OrderedDict()
        self._entries = {}
        self._obstructions = _PredictedObstructions()

    def geometry_changed(self):
        self.geometry_version += 1
        self._entries.clear()

    def record(self, results, routes, *, target, purpose, cell, skill=None, milestone_id=None,
               starts=None, owner_ids=None, physical_epoch=None):
        """Return True on the first cross-cell recurrence of a predicted obstruction."""
        if self._obstructions.epoch != physical_epoch:
            self._obstructions = _PredictedObstructions(physical_epoch)
        repeated = False
        for outcome, route in zip(results, routes):
            if type(outcome.get("feasible")) is not bool or not route:
                continue
            passed = preview_passed(outcome)
            failed_segment = outcome.get("failed_segment", 0 if len(route) == 1 else None)
            known_failure = (
                not passed and type(failed_segment) is int and 0 <= failed_segment < len(route)
            )
            # A planner that stopped at the entrance checked none of the later waypoints.
            checked_route = route[:failed_segment + 1] if known_failure else route
            # Manual focus can span different operations. Preserve the native
            # operation on this candidate only, without parsing model prose.
            slide = outcome.get("slide") or {}
            detected = (slide.get("object") if isinstance(slide, dict)
                        and slide.get("status") == "blocked" and not passed and not skill else None)
            operation = "slide" if detected else skill
            approach = _approach(checked_route, starts or {}, operation)
            contacts = _contact_key(checked_route)
            stage = (checked_route[-1].get("handoff") or {}).get("stage")
            key = (self.geometry_version, target, purpose, milestone_id, operation, stage,
                   tuple(approach.items()), contacts)
            across = _entry_coordinates(checked_route, approach)
            key = (*key, _entry_index(self._entries, key, across))
            if key not in self._groups:
                data = dict(target=target, purpose=purpose, milestone_id=milestone_id,
                            geometry_version=self.geometry_version, approach=approach,
                            first_cell=cell, last_cell=cell, passed=0, failed=0)
                if contacts:
                    data["allowed_contacts"] = [
                        dict(zip(("arm", "body", "obstacle", "start", "part"), contact)) for contact in contacts
                    ]
                if operation:
                    data["skill"] = operation
                if detected:
                    data["skill_target"] = detected
                if stage:
                    data["stage"] = stage
                self._groups[key] = (data, Counter(), {}, set())
            data, blockers, first_seen, reported = self._groups[key]
            self._groups.move_to_end(key)
            if data["last_cell"] != cell:
                data.pop("bounds_recheck", None)
            data["last_cell"] = cell
            data.pop("recurring_obstacle", None)
            if passed:
                data["passed"] += 1
                _include_pose(data.setdefault("passed_endpoint_bounds", {}), route[-1])
                continue
            data["failed"] += 1
            if known_failure:
                data["last_failed_segment"] = failed_segment
                _include_pose(data.setdefault("blocked_command_bounds", {}), route[failed_segment])
                if failed_segment:
                    _include_pose(data.setdefault("passed_prefix_endpoint_bounds", {}), route[failed_segment - 1])
            else:
                data.pop("last_failed_segment", None)
            collision = outcome.get("collision")
            if outcome.get("reason"):
                has_entry = isinstance(collision, dict) and collision.get("entry")
                data["last_reason"] = str(outcome["reason"])[:360 if has_entry else 180]
            else:
                data.pop("last_reason", None)
            if not isinstance(collision, dict):
                continue
            blocker = tuple(collision.get(k) for k in ("arm", "body", "obstacle"))
            if not all(isinstance(v, str) and v for v in blocker):
                continue
            if collision.get("reduced_bounds"):
                # This candidate passed the current boxes but hit an older extent.
                # Keep that distinction even if the next candidate fails elsewhere.
                notice = data.setdefault("bounds_recheck", dict(
                    hits=0, next="Recheck prior extent with multi-view locate or reroute."))
                notice.update(hits=notice["hits"] + 1, last_obstacle=blocker[2])
                if collision.get("prior_span_mm"):
                    notice["last_prior_span_mm"] = list(collision["prior_span_mm"])
                else:
                    notice.pop("last_prior_span_mm", None)
                if not collision.get("entry"):
                    data["last_reason"] = (f"{blocker[0]} {blocker[1]} path conflicts with prior bounds of "
                                           f"{blocker[2][:32]!r}. Use multi-view locate or reroute.")
            blockers[blocker] += 1
            if owner_ids and physical_epoch is not None and cell is not None and known_failure:
                scope = (target, owner_ids.get(target), purpose, milestone_id, operation, stage)
                if self._obstructions.observe(
                    owners=owner_ids, cell=cell, version=self.geometry_version, scope=scope,
                    approach=approach, contacts=contacts, across=across, segment=failed_segment,
                    blocker=blocker, collision=collision, data=data,
                ):
                    repeated = True
            if cell is not None and first_seen.setdefault(blocker, cell) != cell and blocker not in reported:
                reported.add(blocker)
                repeated = True
        return repeated

    def summary(self, target=None, purpose=None, limit=5, *, milestone_id=_ANY_MILESTONE):
        """Newest matching rows, keeping one failed family visible in bounded summaries."""
        filters = {"target": target, "purpose": purpose}
        matches = (group for group in reversed(self._groups.values())
                   if (milestone_id is _ANY_MILESTONE or group[0]["milestone_id"] == milestone_id)
                   and all(value is None or group[0][field] == value for field, value in filters.items()))
        if limit is None:
            selected = matches
        else:
            selected = list(islice(matches, max(0, limit)))
            if len(selected) >= 2 and not any(group[0]["failed"] for group in selected):
                previous_failure = next((group for group in matches if group[0]["failed"]), None)
                if previous_failure is not None:
                    selected[-1] = previous_failure
        rows = []
        for data, counts, _, _ in selected:
            row = deepcopy(data)
            row["current_state"] = data["geometry_version"] == self.geometry_version
            # Keep old notices in the archive, not in compact guidance for a new pose.
            if limit is not None and not row["current_state"]:
                row.pop("recurring_obstacle", None)
                row.pop("bounds_recheck", None)
            if counts:
                row["blockers"] = [dict(arm=a, body=b, obstacle=o, count=n)
                                   for (a, b, o), n in counts.most_common(3)]
            rows.append(row)
        return rows
