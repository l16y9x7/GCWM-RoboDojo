"""GCWM-Mem: episode-local observations, versioned facts and decision dependencies.

Geometry represents an estimate, never proof of a grasp or physical contact.
A snapshot is an append-only delta; a decision points to the preceding version.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from math import dist, isfinite
from time import time

from .deferred_goals import DeferredGoals
from .grasp_recovery import (
    GraspRecovery,
    recall,
    recent_attempts,
    record_closure,
    relative_entry,
    update_attempt,
)
from .gripper import MAX_GAP_MM
from .height_evidence import HeightEvidence
from .milestone_status import lite_goal_id
from .scene_catalog import SceneCatalog, SceneInputError


def _vec(values):
    if not isinstance(values, list | tuple) or len(values) != 3:
        return None
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError, OverflowError):
        return None
    return out if all(map(isfinite, out)) else None


def _box(data):
    center, size = _vec(data.get("center")), _vec(data.get("size"))
    if center and size and min(size) > 0:
        box = dict(center=center, size=size, margin=float(data.get("margin", 0.01)))
        # Existing graph consumers use world extents. Preserve local shape
        # separately so a rotated or hollow object can be reconstructed.
        if "yaw_deg" in data or "parts" in data:
            from .hosts.robodojo_scene import world_size
            box["shape"] = {k: deepcopy(data[k]) for k in ("size", "yaw_deg", "parts") if k in data}
            box["size"] = world_size(data).tolist()
        return box


def _label(value):
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or len(value) > 320:
        raise ValueError("Use a single line of up to 320 characters.")
    return " ".join(value.strip().split())


def _tag_changed(old, new):
    # Preserve prose as an observation. Different wording alone says nothing
    # about physical motion. Only compare compact, machine-readable tags.
    a, b = (text.casefold().replace("-", "_") for text in (old, new))
    return a.isidentifier() and b.isidentifier() and a != b


def _orientation_changed(key, new, snapshots):
    # Unknown describes the view, not a direction. Keep it in the audit trail,
    # but compare concrete tags across such views only within the same pose.
    unknown = {"unknown", "unclear", "uncertain"}
    if new.casefold() in unknown:
        return False
    for snapshot in reversed(snapshots):
        if key not in snapshot["changes"]:
            continue
        prior = snapshot["changes"][key]
        if not prior or prior["status"] == "needs_review":
            break
        if prior["value"].casefold() not in unknown:
            return _tag_changed(prior["value"], new)
    return False


def _union(a, b):
    lo = [min(box["center"][i] - box["size"][i] / 2 for box in (a, b)) for i in range(3)]
    hi = [max(box["center"][i] + box["size"][i] / 2 for box in (a, b)) for i in range(3)]
    return dict(
        center=[(low + high) / 2 for low, high in zip(lo, hi, strict=True)],
        size=[high - low for low, high in zip(lo, hi, strict=True)],
    )


def _partition(parts, old):
    """Advisory association only. Require a single contiguous set of parallel slices."""
    if len(parts) < 3:
        return False
    for axis in (0, 1, 2):
        widths = [b["size"][axis] for b in parts]
        if max(widths) > 0.45 * old["size"][axis]:
            continue
        intervals = sorted(
            (b["center"][axis] - w / 2, b["center"][axis] + w / 2)
            for b, w in zip(parts, widths, strict=True)
        )
        if any(
            abs(a[1] - b[0]) > 0.2 * min(widths)
            for a, b in zip(intervals[:-1], intervals[1:], strict=True)
        ):
            continue
        if not 0.75 <= (intervals[-1][1] - intervals[0][0]) / old["size"][axis] <= 1.25:
            continue
        if (
            abs((intervals[0][0] + intervals[-1][1]) / 2 - old["center"][axis])
            > 0.15 * old["size"][axis]
        ):
            continue
        if all(
            max(abs(b["center"][j] - old["center"][j]) for b in parts)
            <= 0.15 * old["size"][j] + 0.006
            and max(b["center"][j] for b in parts) - min(b["center"][j] for b in parts) < 0.002
            and 0.6 <= max(b["size"][j] for b in parts) / old["size"][j] <= 2
            for j in range(3)
            if j != axis
        ):
            return True
    return False


class SceneMemory:
    def __init__(self):
        self.physical_epoch = self.step = self.geometry = 0
        self.lite_mode = False
        self.entities = {}
        self.catalog = None  # Legacy tool traces have no opening inventory.
        self._goals = {}
        self._current = None
        self._entry_goal = None
        self.boxes = {}
        self.owners = {}
        self._removed = {}
        self._written = set()
        self._inferred = set()
        self._holds = {}
        self.retry = GraspRecovery()
        self._pick_entries = {}  # Descriptive intent only. Never a physical hold or permission.
        self._reported_issues = set()
        self.deferred_goals = DeferredGoals()
        self.height_evidence = HeightEvidence()
        self._recent_spacing = {}
        self._cycle = 0
        self._risks = {}
        self._object_risks = {}
        self._handled = {}
        self._facts = {}
        self._events = []
        self._decisions = []
        self._committed = set()
        self._measurements = {}
        self._changes = []
        self._reads = set()
        self._historical_reads = set()
        self._notices = {}
        self._revised_bounds = ()
        self._catalog_delta = {}
        self._introduced = False
        self._pickup_hints = set()
        self._grasp_offer = None
        self._section_hints = {}
        self._transport_intent = None
        self._transport_retry = None
        self._transport_trial = None
        self._placement_keys = set()
        self._delivery_checks = {}
        self._other_pickups = set()
        self.guards = {}

    def enable_graph(self):
        if self.catalog is None:
            self.catalog = SceneCatalog(self.entities)

    def declare(self, names=(), *, aliases=None):
        self.enable_graph()
        old = set(self.entities)
        known = set(self.catalog.aliases)
        result = self.catalog.declare(names, aliases=aliases)
        changes = {}
        for name, oid in result.items():
            if name not in old:
                changes["node/" + oid] = dict(entity=oid, name=name, status="declared")
                self._catalog_delta.setdefault("objects", {})[name] = oid
        if not old and result:
            self._catalog_delta["usage"] = (
                "Use registered IDs for locate/protect. Bind a new search label first via "
                "robo.objects(aliases={label: oid}). observe evidence must name one delivered camera."
            )
        for alias, oid in self.catalog.aliases.items():
            if alias not in known:
                changes["alias/" + alias] = dict(entity=oid, status="declared")
                self._catalog_delta.setdefault("aliases", {})[alias] = oid
        if changes:
            self._write("objects", changes)
        return result

    def lookup(self, name, *, part=False):
        if self.catalog is not None:
            return self.catalog.lookup(name, part=part)
        return self.entities.get(name)

    def entity(self, name, *, part=False):
        if self.catalog is not None:
            oid = self.lookup(name, part=part)
            if not oid:
                if not self.entities:
                    raise SceneInputError(
                        f"Unknown object {name!r}. Inventory empty. Call robo.objects([name, ...]) "
                        "with visible objects, then retry in the same cell using the returned ID."
                    )
                names = ", ".join(f"{key}={label[:45]!r}" for label, key in list(self.entities.items())[:6])
                more = " More at robo.objects()." if len(self.entities) > 6 else ""
                raise SceneInputError(
                    f"Unknown object {name!r}. Registered: {names}.{more} Use its ID, bind a visual "
                    "label first with robo.objects(aliases={label: oid}), or declare a distinct new object."
                )
            return oid
        if name not in self.entities:
            self.entities[name] = f"O{len(self.entities) + 1}"
        return self.entities[name]

    def resolve_refs(self, refs):
        if not self.entities:
            raise ValueError("Register visible physical objects with robo.objects([...]) first.")
        return self.catalog.resolve_refs(refs)

    @staticmethod
    def _nodes(refs):
        return {oid for ref in refs for oid in ([ref] if isinstance(ref, str) else ref[::2])}

    @property
    def active_goal(self):
        """Bind measurements when made, even if the actor later changes goals."""
        if self.lite_mode:
            statuses = {mid: goal["status"] for mid, goal in self._goals.items()}
            return lite_goal_id(self._current, statuses)
        if self._current is not None:
            return self._current
        active = [mid for mid, goal in self._goals.items() if goal["status"] == "active"]
        return active[0] if len(active) == 1 else None

    def pending_placement(self, mid):
        refs = self._nodes(self._goals.get(mid, {}).get("refs", ()))
        return any(hold.get("entity") in refs and hold.get("closure_stop")
                   and hold["status"] == "assumed" for hold in self._holds.values())

    def review_spacing(self, rows):
        if self.lite_mode and self._goals and rows:
            from .completion_memory import compare

            compare(self, rows)

    def sync_plan(self, plan):
        """Keep the verdict and any explicit numeric receipts on the goal, separate from object state."""
        if self.catalog is None:
            return
        goals = {}
        for item in plan.get("milestones", ()):
            mid = item["id"]
            refs = self.resolve_refs(item.get("refs"))
            review = item.get("acceptance") or {}
            goals[mid] = dict(
                milestone_id=mid,
                refs=refs,
                target=item.get("target") or item["name"],
                evidence=item.get("evidence", ""),
                status=item["status"],
                approved=item["status"] == "completed" and review.get("verdict") == "approved",
            )
            warning = review.get("spacing_warning")
            if self.lite_mode and item.get("before_id") is not None:
                goals[mid]["before_id"] = item["before_id"]
            if self.lite_mode and warning:
                goals[mid]["spacing_warning"] = warning
            if self.lite_mode and isinstance(review.get("checks"), (list, tuple)) and review["checks"]:
                fields = ("measurement_id", "field", "value_m", "error_m", "status", "step")
                receipts = [{k: row[k] for k in fields if k in row} for row in review["checks"]
                            if isinstance(row, dict) and "status" in row]
                if receipts:
                    goals[mid]["checks"] = receipts
            if self.lite_mode and item["status"] == "completed":
                from .completion_memory import completion, pair

                info = goals[mid]["completion"] = completion(item, review)
                prior = self._goals.get(mid, {})
                if (prior.get("refs") == refs and prior.get("target") == goals[mid]["target"]
                        and prior.get("completion", {}).get("step") == info["step"]
                        and "outline" in prior.get("completion", {})):
                    info["outline"] = deepcopy(prior["completion"]["outline"])
                elif (note := self._recent_spacing.get(pair(goals[mid]))) and note["step"] == self.step:
                    info["outline"] = deepcopy(note)
            elif self.lite_mode:
                self._notices.pop(("completion", mid), None)
        changes = {
            f"goal/M{mid}": goals.get(mid)
            for mid in sorted(self._goals.keys() | goals.keys())
            if self._goals.get(mid) != goals.get(mid)
        }
        previous, self._current = self._current, plan.get("next_id")
        for arm, (_, mid, _, _) in list(self.retry.entries.items()):
            if previous != self._current or f"goal/M{mid}" in changes:
                self.retry.entries.pop(arm)
        for arm, (_, mid, _) in list(self._pick_entries.items()):
            if previous != self._current or f"goal/M{mid}" in changes:
                self._pick_entries.pop(arm)
        self._reported_issues = {mid for mid in self._reported_issues if mid in goals
                                 and goals[mid]["status"] == "active"
                                 and goals[mid]["refs"] == self._goals[mid]["refs"]}
        self._goals = goals
        prior = self._transport_intent or self._transport_retry
        if previous != self._current or (prior and prior[0] != self._goal_key()):
            self._grasp_offer = None
            self._transport_intent = None
            self._transport_retry = None
        self.deferred_goals.prune(goals)
        if changes:
            self._write("plan", changes)
        if previous != self._current and self.lite_mode:
            # Previewing another hand may switch focus several times within a cell.
            self._notices.pop("unfinished", None)
            self._notices.pop("prior_search", None)
        origin = self._entry_goal if self.lite_mode else previous
        if previous != self._current and origin != self._current and self._current in goals:
            if goals.get(origin, {}).get("status") == "active":
                old = goals[origin]
                self._notices["unfinished"] = dict(
                    deferred=origin, outstanding=(old["evidence"] or old["target"])[:110],
                    next="Keep a return condition for this unfinished goal.",
                )
            if prior := self._prior_search(self._current):
                self._notices["prior_search"] = prior

    def focus_label(self, target):
        if self.catalog and (oid := self.lookup(target, part=True)):
            return next(k for k, v in self.entities.items() if v == oid)
        return target

    def require_plan(self):
        if not self.lite_mode and self.catalog and (not self.entities or not self._goals):
            raise ValueError(
                "Before motion, call robo.objects([...]) and plan.add_milestone(..., refs=[...])."
            )

    def check_call(self, tool, kwargs, *, stateful):
        """Reject unbound writes before they can reach the backend."""
        if self.catalog is None:
            return
        if stateful:
            return self.require_plan()
        if tool == "scene" and kwargs.get("op") == "protect":
            self.entity(kwargs.get("name"), part=True)
        if tool == "locate":
            self.entity(kwargs.get("text_prompt"))

    def _write(self, kind, changes, *, call=None, observed=None, **data):
        if self.lite_mode and self._placement_keys and changes:
            # Refresh dependent targets in the same snapshot as their reference.
            from .relative_goal import refresh

            refresh(self, changes)
        index = len(self._events) + 1
        now = time()
        event = dict(
            event_id=f"E{index}",
            kind=kind,
            step=self.step,
            physical_epoch=self.physical_epoch,
            t_obs=observed if observed is not None else now,
            call_index=call,
            **data,
        )
        self._events.append(event)
        delta = {}
        for key, value in changes.items():
            if value is None:
                self._facts.pop(key, None)
                delta[key] = None
            else:
                fact = dict(
                    **deepcopy(value),
                    event_id=event["event_id"],
                    relation_id=f"R{index}.{len(delta)}",
                )
                self._facts[key] = delta[key] = fact
        self._changes.append(
            dict(
                snapshot_id=f"v{index}",
                event_id=event["event_id"],
                t_commit=now,
                geometry_version=self.geometry,
                changes=delta,
            )
        )
        return event["event_id"]

    def begin_measurement(self, record):
        # Capture the observation endpoint before the underlying computation.
        self._measurements[record.index] = (self.physical_epoch, self.step, record.started_at)

    def pace_uncertain(self, arm):
        """Do not recommend speeding up the current grasp after a suspect lift."""
        hold = self._holds.get(arm)
        return bool(hold and (hold.get("lift_observation") or hold.get("identity_uncertain")
                              or hold["status"] in ("releasing", "needs_review")))

    def watched_arms(self):
        """Watch a positive closure even before the actor has fitted a payload.

        This supplies no permission and does not affect planning or IK.
        """
        return {
            arm
            for arm, hold in self._holds.items()
            if hold.get("closure_stop") and hold["status"] != "releasing"
        }

    def unladen_for_review(self):
        """Absence of load records is a prerequisite, never proof that jaws are empty."""
        return bool(self.catalog and self.entities and not self._holds and not any(
            key.startswith(("load/", "support/")) for key in self._facts
        ))

    def projected_geometry(self, version):
        """Finish the pending locate transaction before the ledger publishes it."""
        self._clear_entry_hints()
        self.geometry = version
        self._changes[-1]["geometry_version"] = version

    @property
    def version(self):
        return f"v{len(self._changes)}"

    def archive(self):
        return dict(
            schema="GCWM-Mem/1",
            latest=self.version,
            entities=self.entities,
            **({"aliases": self.catalog.aliases, "goals": self._goals} if self.catalog else {}),
            events=self._events,
            snapshots=self._changes,
            decisions=self._decisions,
        )

    def begin_cell(self):
        self._entry_goal = self.active_goal if self.lite_mode else None
        self._reads.clear()
        self._historical_reads.clear()
        self._notices.clear()
        self._catalog_delta.clear()

    def reported_issue(self, mid):
        """Compare actor-reported blocks before another move. Never transfer a physical loss."""
        if not self.lite_mode or mid not in self._goals or mid in self._reported_issues:
            return
        self._reported_issues.add(mid)
        if len(self._reported_issues) < 2:
            return
        matched, unmatched = set(), []
        for goal_id in sorted(self._reported_issues):
            refs = self._nodes(self._goals.get(goal_id, {}).get("refs", ()))
            objects = refs.intersection(self.entities.values())
            losses = {obj for obj in objects if "last_grasp_loss/" + obj in self._facts}
            if losses:
                matched.update(losses)
            elif objects:
                unmatched.append(f"M{goal_id}")
        if matched and unmatched:
            self._notices["grasp_scope"] = dict(
                grasp_loss_on=sorted(matched), reported_without_matching_loss=unmatched,
                next="Assess these goals separately. A lost grasp only tests that pickup.",
            )

    def _end_edits(self):
        self._removed.clear()
        self._written.clear()

    def _resolve_edits(self):
        # The hints never change collision permission, attachment or measured pose.
        if self.catalog is None and self._removed and self._written:
            names = sorted(self._written)
            parts = [self.boxes[n] for n in names]
            possible = [oid for oid, box in self._removed.items() if _partition(parts, box)]
            if len(possible) == 1:
                (oid,) = possible
                for name in names:
                    if self.owners[name] == self.entities[name] or name in self._inferred:
                        self.owners[name] = oid
                        self._inferred.add(name)
                self._write(
                    "partition_hint",
                    {
                        "owner/" + n: dict(entity=oid, status="inferred")
                        for n in names
                        if n in self._inferred
                    },
                )
        self._end_edits()

    def decision(self, record, cell, scope, milestones=None):
        self._resolve_edits()
        mid, target, purpose = scope
        if self.lite_mode and milestones is not None:
            # Missing or rejected arm IDs must not inherit the selected outcome.
            if mid not in milestones.values():
                target = purpose = ""
            mid = None
        elif mid is None and self.catalog:
            mid = self.active_goal if self.lite_mode else self._current
        selected = set(milestones.values()) if milestones else {mid}
        linked = {m: g["refs"] for m, g in self._goals.items() if m in selected}
        subjects = {self.lookup(target, part=True)} - {None}
        for links in linked.values():
            subjects.update(self._nodes(links))
        refs = set()
        historical = set(self._historical_reads)
        active = {fact["relation_id"] for fact in self._facts.values()}
        for version, relation in self._reads:
            if relation in active:
                refs.add(relation)
            else:
                historical.add((version, relation))
        for key, fact in self._facts.items():
            if (
                key.startswith(
                    (
                        "proxy/",
                        "load/",
                        "holds/",
                        "owner/",
                        "guard/",
                        "support/",
                        "boundary/",
                        "operation/",
                    )
                )
                or fact.get("entity") in subjects
                or fact.get("other") in subjects
                or (key.startswith(("goal/", "strategy/")) and fact["milestone_id"] in linked)
            ):
                refs.add(fact["relation_id"])
        self._decisions.append(
            dict(
                decision_id=f"D{record.index}",
                call_index=record.index,
                cell=cell,
                milestone_id=mid,
                assignments=dict(milestones or {}),
                **({"milestone_refs": deepcopy(linked)} if linked else {}),
                target=target,
                purpose=purpose,
                snapshot_id=self.version,
                t_decision=time(),
                inputs=sorted(refs),
                historical_reads=[
                    dict(snapshot_id=v, relation_id=r) for v, r in sorted(historical)
                ],
            )
        )

    def pose_risk(self, mid, *, target=None):
        """Resolve actual manipulation links or an exact name, never a substring guess."""
        subjects = set(self._handled.get(mid, ()))
        if isinstance(target, str) and target not in self._inferred:
            subjects.add(self.owners.get(target) or self.lookup(target, part=True))
        for ref in self._goals.get(mid, {}).get("refs", ()):
            subjects.add(ref if isinstance(ref, str) else ref[0])
        risks = [self._risks.get(mid), *(self._object_risks.get(oid) for oid in subjects)]
        return deepcopy(
            max(filter(None, risks), key=lambda r: int(r["event_id"][1:]), default=None)
        )

    def _handled_object(self, mid, oid):
        if mid is not None and oid:
            self._handled.setdefault(mid, set()).add(oid)

    def _risk(self, mid, reason, event, oid=None):
        evidence = dict(step=self.step, reason=reason, event_id=event, source_milestone=mid)
        if oid:
            evidence["entity"] = oid
            self._object_risks[oid] = evidence
        if mid is not None:
            self._risks[mid] = evidence

    def notice(self, *, paused=False):
        # Publish the inventory in the declaring tool reply. Prior replies stay immutable.
        if self.lite_mode:
            if paused and self._notices.pop("registration", None):
                # Save the one-off API introduction for a later registration.
                self._introduced = False
            self.deferred_goals.publish(self)
            self.height_evidence.publish(self)
        if self._notices or self._catalog_delta:
            report = dict(snapshot_id=self.version, **deepcopy(self._catalog_delta))
            if self._notices:
                # Surface unresolved closures even when several objects changed.
                notes = sorted(self._notices.values(), key=lambda note: not (
                    isinstance(note, dict) and (note.get("closure") == "unconfirmed"
                                                or note.get("status") == "contradicted"
                                                or "recovery" in note or "grasp_loss_on" in note)
                ))
                report["updates"] = notes[:3]
                if self.lite_mode:
                    self.height_evidence.delivered(self, report["updates"])
            return report

    def note_revised_bounds(self, prior):
        """A former collision describes an old estimate. Do not restore that solid."""
        keys = tuple(sorted((arm, name) for arm, boxes in prior.items() for name in boxes))
        if keys != self._revised_bounds:
            self._revised_bounds = keys
            self._notices.pop("bounds_edit", None)
            if keys:
                self._notices["bounds_edit"] = dict(
                    former_bounds=sorted({name for _, name in keys}),
                    advice="Bounds changed after a conflict. Only the current shapes are active. Check exposed edges.",
                )

    @staticmethod
    def _center_disagrees(box, fact):
        error = (fact.get("error_mm") or 0.0) / 1000
        return dist(box["center"][:2], fact["center"][:2]) > max(0.005, error + box["margin"])

    def _check_center(self, name):
        oid = self.lookup(name)
        if not oid:
            return
        fact = max(
            (
                self._facts[key]
                for key in ("position/" + str(oid), "candidate/" + str(oid))
                if key in self._facts
            ),
            key=lambda f: int(f["event_id"][1:]),
            default=None,
        )
        box = self.boxes.get(name)
        if not box or not fact or fact["status"] not in ("measured", "candidate"):
            self._notices.pop(oid, None)
            return
        if self._center_disagrees(box, fact):
            self._notices[oid] = dict(
                entity=name,
                event=fact["event_id"],
                center_xyz=fact["center"],
                proxy_center=box["center"],
                additional_obstacle=name in self.guards,
                compare_edges="recheck_offset" in box,
                next="Check identity and update protection from measured bounds before approach.",
            )
        else:
            self._notices.pop(oid, None)

    def projection_key(self):
        offsets = {n: b["recheck_offset"] for n, b in self.boxes.items() if "recheck_offset" in b}
        return self.guards.copy(), offsets

    @staticmethod
    def _comparison(box, fact):
        """Compare plausible alternate boundaries without replacing the registered box."""
        measured = fact.get("status") == "measured"
        if not measured and (
            fact.get("status") != "candidate"
            or len(set(fact["cameras"])) < 2
            or fact["error_mm"] is None
        ):
            return
        extent = fact.get("extent")
        if measured and (
            not extent
            or not all(
                0.75 <= a / b <= 1.25
                for a, b in zip(sorted(extent[:2]), sorted(box["size"][:2]), strict=True)
            )
            or abs(extent[2] - box["size"][2]) > max(0.005, 0.25 * box["size"][2])
        ):
            return
        dx = dist(box["center"][:2], fact["center"][:2])
        error = (fact.get("error_mm") or 0.0) / 1000
        if not max(0.005, box["margin"] + error) < dx < max(box["size"][:2]):
            return
        if abs(fact["center"][2] - box["center"][2]) > max(0.005, 0.25 * box["size"][2]):
            return
        shift = [fact["center"][i] - box["center"][i] for i in (0, 1)] + [0.0]
        if all(abs(shift[i]) <= box["size"][i] / 2 + box["margin"] for i in (0, 1)):
            return "boundary", shift
        # A model fit cannot create an independent obstacle.
        if measured and dx > 0.01:
            return "guard", dict(box, center=fact["center"][:2] + box["center"][2:])

    def _reconcile(self, name, changes):
        """The same active evidence must yield the same protection in any write order."""
        box = self.boxes.get(name)
        if not box:
            return
        oid = self.lookup(name)
        if not oid:
            # A part's center and size must never be compared to a whole-object fit.
            return
        if self.guards.pop(name, None):
            changes["guard/" + name] = None
        if box.pop("recheck_offset", None) is not None or "boundary/" + name in self._facts:
            changes["boundary/" + name] = None
        if (
            name in self._inferred
            or self.owners.get(name) != oid
            or (self.catalog is None and sum(owner == oid for owner in self.owners.values()) != 1)
            or any(h["entity"] == oid for h in self._holds.values())
        ):
            return
        # A candidate cannot erase an unresolved multi-view conflict.
        for key in ("position/" + oid, "candidate/" + oid):
            fact = changes.get(key, self._facts.get(key))
            if self.lite_mode and fact and fact.get("status") != "measured":
                # Keep candidate disagreements visible via _check_center. An
                # expired or speculative center cannot create a second solid.
                continue
            if fact and fact["status"] in ("unconfirmed", "needs_review"):
                fact = fact.get("prior_bounds")
            comparison = self._comparison(box, fact) if fact else None
            if comparison:
                kind, value = comparison
                if kind == "guard":
                    self.guards[name] = value
                    changes["guard/" + name] = dict(
                        entity=oid, status="additional_obstacle", **value
                    )
                else:
                    box["recheck_offset"] = value
                    changes["boundary/" + name] = dict(
                        entity=oid, status="compare_edges", offset=value, source=fact["status"]
                    )
                return

    def _fit_boxes(self, name):
        # Keep separate obstacles and contact permissions, even for shared owners.
        if self.catalog is None:
            return [name]
        oid = self.lookup(name)
        return [n for n in self.boxes if oid and self.lookup(n) == oid]

    def _scene(self, record):
        k = record.kwargs
        op = k.get("op")
        if op == "scene":
            return
        arm, name = k.get("arm"), k.get("name")
        changes = {}
        if op in ("protect", "unprotect") and name:
            self._section_hints.pop(name, None)
            self._notices.pop(("sweep", name), None)
        if op == "protect" and name:
            box = _box(record.summary.get("registered_box") or k)
            if not box:
                return
            oid = self.entity(name, part=True)
            self.boxes[name] = box
            self.owners.setdefault(name, oid)
            prior = self._facts.get("outline/" + self.owners[name])
            if prior and prior.get("pose_current") and prior["anchor"] != [box["center"], box["size"]]:
                self._expire_plane(self.owners[name], changes)
            if self._removed:
                self._written.add(name)
            changes["proxy/" + name] = dict(entity=self.owners[name], status="estimated", **box)
            if self.catalog and name not in self.entities:
                changes["owner/" + name] = dict(entity=oid, status="declared")
            self._reconcile(name, changes)
        elif op == "unprotect" and name:
            if self.guards.pop(name, None):
                changes["guard/" + name] = None
            box = self.boxes.pop(name, None)
            if box and box.pop("recheck_offset", None) is not None:
                changes["boundary/" + name] = None
            owner = self.owners.pop(name, None)
            self._inferred.discard(name)
            if box and owner:
                self._removed[owner] = (
                    _union(self._removed[owner], box) if owner in self._removed else box
                )
            self._written.discard(name)
            changes.update({"proxy/" + name: None, "owner/" + name: None})
            if self.catalog and owner:
                for other in self.boxes:
                    if self.lookup(other) == owner:
                        self._reconcile(other, changes)
            self._notices.pop(owner, None)
        elif op in ("payload", "clear_payload") and arm:
            self._end_edits()
            if self._notices.get("close/" + arm, {}).get("world_box"):
                self._notices.pop("close/" + arm)
            hold = self._holds.get(arm, {})
            changes["load/" + arm] = (
                dict(
                    entity=hold.get("entity"),
                    cycle=hold.get("cycle"),
                    size=k.get("size"),
                    offset=k.get("offset"),
                    **({"parts": k["parts"]} if "parts" in k else {}),
                    **({"axes": k["axes"], "margin": k["margin"]} if "axes" in k else {}),
                    status="estimated",
                )
                if op == "payload"
                else None
            )
        else:
            return
        self._write(op, changes, call=record.index)
        if op == "protect":
            self._check_center(name)
            if not self._introduced:
                self._introduced = True
                from .transport_solver import INVITE

                self._notices["registration"] = (
                    "Custom fit: robo.memory(name, center_xyz=xyz, step=step, cameras=[...], "
                    "error_mm=err). Bind box parts with proxies=[...]. Before a difficult pickup "
                    "compare loaded reach and the other hand's clearance via robo.preview_transport("
                    "name, arm, held_span_mm=..., approach=..., carry=..., retreat=None) with preview_routes "
                    "segments to a staging pose. Supply retreat to test release and exit. When "
                    "clearing a path, include next_approach for either hand. Geometry only. " + INVITE
                )

    def observe(self, name, *, evidence, orientation=None, relation=None, visibility=None,
                changed=False, uncertain=False):
        """Record qualitative reports separately from sensor measurements and goal edges."""
        if self.catalog is None:
            raise ValueError("Register visible objects with robo.objects first.")
        oid = self.entity(name)
        if type(uncertain) is not bool or type(changed) is not bool:
            raise ValueError("Use booleans for changed and uncertain.")
        if evidence not in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            raise ValueError("Supply the camera used for this observation.")
        fields = {}
        if orientation is not None:
            fields["orientation"] = dict(value=_label(orientation))
        if relation is not None:
            if not isinstance(relation, (list, tuple)) or len(relation) != 2:
                raise ValueError("Use relation=(predicate, other_object).")
            target = relation[1]
            if self.lite_mode and target in ("left", "right") and not self.lookup(target):
                target = "@" + target
            other = self.catalog.arm_anchor(target) or self.entity(target)
            if oid == other:
                raise ValueError("Use two distinct objects for a relation.")
            fields["relation"] = dict(value=_label(relation[0]), other=other)
        if visibility is not None:
            if visibility not in ("visible", "partial", "hidden"):
                raise ValueError("Use visible, partial or hidden.")
            if visibility == "hidden" and (fields or changed):
                raise ValueError("A hidden object has no visible pose or relation in this view.")
            fields["visibility"] = dict(value=visibility)
        if not fields and not (self.lite_mode and changed):
            raise ValueError("Supply orientation, relation or visibility.")

        changes = {}
        status = "uncertain" if uncertain else "reported"
        conflicts = []
        for field, data in fields.items():
            key = f"visual/{oid}/{field}"
            old = self._facts.get(key)
            report = dict(entity=oid, **data, evidence=evidence, step=self.step, status=status)
            if old and all(old.get(k) == v for k, v in report.items()):
                continue
            changes[key] = report
            if not old or old["status"] == "needs_review":
                continue
            if field == "orientation" and _orientation_changed(key, data["value"], self._changes):
                conflicts.append(field)
            elif field == "relation" and (
                _tag_changed(old["value"], data["value"]) or old["other"] != data["other"]
            ):
                conflicts.append(field)
        # Seeing a feature again disproves total occlusion in that camera only.
        visibility_key = f"visual/{oid}/visibility"
        last_view = self._facts.get(visibility_key, {})
        if (visibility is None and last_view.get("value") == "hidden"
                and last_view["evidence"] == evidence):
            changes[visibility_key] = None
        if changed or conflicts:
            self._expire_reports(oid, changes, "visual change", older_only=True)
            self._expire_extents(oid, changes)

        # An earlier fit can constrain collisions even after it ceases to be a
        # usable grasp target. Only physical evidence can release that protection.
        stale = []
        for prefix in ("position", "candidate"):
            key = f"{prefix}/{oid}"
            fit = self._facts.get(key)
            if not fit or fit["status"] not in ("measured", "candidate", "observed_motion"):
                continue
            source = self._events[int(fit["event_id"][1:]) - 1]
            if not conflicts and not (changed and source["physical_epoch"] < self.physical_epoch):
                continue
            changes[key] = dict(
                entity=oid, status="needs_review", reason="visual change", previous=fit["relation_id"],
                prior_bounds=fit,
            )
            stale.append(prefix)
        if changes or (self.lite_mode and changed):
            event = self._write("visual_report", changes, entity=oid, camera=evidence, changed=changed,
                                conflicts=conflicts, invalidated=stale)
            if "orientation" in conflicts:
                self._risk(None, "orientation report changed", event, oid)
            if stale or conflicts:
                self._notices.pop(oid, None)
                self._notices["visual/" + oid] = dict(
                    entity=oid, conflicts=conflicts, invalidated=stale,
                    next="Recheck this object's pose before relying on earlier geometry.",
                )
        return dict(object_id=oid, snapshot_id=self.version, invalidated=stale, conflicts=conflicts)

    def register(self, name, proxies, center, error, cameras, step):
        """Bind proxies or candidate estimates. Neither can confirm contact or release."""
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Supply one stable nonempty object name.")
        if not isinstance(proxies, list | tuple) or any(
            not isinstance(p, str) or p not in self.boxes for p in proxies
        ):
            raise ValueError("Bind only active protection names.")
        if center is not None:
            center = _vec(center)
            if (
                center is None
                or type(step) is not int
                or step != self.step
                or not cameras
                or not isinstance(cameras, list | tuple)
                or any(c not in ("cam_head", "cam_left_wrist", "cam_right_wrist") for c in cameras)
                or (
                    error is not None
                    and (type(error) not in (int, float) or not isfinite(error) or error < 0)
                )
            ):
                raise ValueError(
                    "Give a current step, cameras, finite world center and optional error_mm."
                )
        elif error is not None or cameras or step is not None:
            raise ValueError("Measurement fields need a center.")
        if not proxies and center is None:
            return self.read(name)
        oid = self.entity(name)
        if self.catalog and any(self.owners[p] != oid for p in proxies):
            raise ValueError(
                "A proxy cannot change objects. Use its registered parent or remove it first."
            )
        changes = {}
        for p in proxies:
            self._inferred.discard(p)
            self.owners[p] = oid
            changes["owner/" + p] = dict(entity=oid, status="declared")
        if center:
            changes["candidate/" + oid] = dict(
                entity=oid, center=center, status="candidate", cameras=list(cameras), error_mm=error
            )
        for proxy in sorted(set(proxies).union(self._fit_boxes(name))):
            self._reconcile(proxy, changes)
        self._write("registration", changes)
        for proxy in self._fit_boxes(name):
            self._check_center(proxy)
        return self.read(name)

    def record_feature(self, name, label, evidence):
        """Store an explicit choice separately from geometry, observations and contact evidence."""
        oid = self.lookup(name) if isinstance(name, str) else None
        if not oid or not isinstance(label, str) or not 0 < len(label.strip()) <= 64 or "/" in label:
            raise ValueError("Use a registered object ID and a short measurement label without '/'.")
        key = f"feature/{oid}/{label.strip()}"
        old = self._facts.get(key)
        item = dict(entity=oid, step=evidence["step"], advisory=True,
                    status="selected", evidence=evidence)
        if old and old["step"] == item["step"]:
            prior = old["evidence"]
            if old["status"] == "conflict":
                return dict(status="conflict", key=key, snapshot_id=self.version)
            if (prior["metric"] != evidence["metric"]
                    or abs(prior["distance_mm"] - evidence["distance_mm"])
                    > prior["error_mm"] + evidence["error_mm"]):
                item.update(status="conflict", prior=prior)
        self._write("feature", {key: item})
        return dict(status=item["status"], key=key, snapshot_id=self.version)

    def forget_pick_section(self, name, label):
        """An unsuccessful remeasurement cannot silently supply a previous Pick site."""
        oid = self.lookup(name) if isinstance(name, str) else None
        if not oid or not isinstance(label, str):
            return
        key = f"feature/{oid}/{label.strip()}"
        old = self._facts.get(key)
        if old and "section_xyz" in old["evidence"]:
            value = {k: v for k, v in old.items() if k not in ("relation_id", "event_id")}
            value["evidence"] = {k: v for k, v in old["evidence"].items() if k != "section_xyz"}
            self._write("feature", {key: value})

    def grasp_offer_key(self, name, arm):
        return (name, arm, self._current, self.step, self.physical_epoch, self.geometry)

    def _goal_key(self):
        goal = self._goals.get(self._current, {})
        return self._current, goal.get("target"), goal.get("refs")

    def remember_placement(self, name, relative_to, center, axes) -> bool:
        """Bind an explicit desired object pose, never a measurement or motion grant."""
        if not self.lite_mode or not isinstance(name, str) or not isinstance(relative_to, str):
            return False
        from .relative_goal import remember

        return remember(self, name, relative_to, _vec(center), axes)

    @contextmanager
    def transport_trials(self, *, first_pass=False):
        """Ordered search selects the first pass. Ranked search commits after comparison."""
        previous = self._transport_trial
        self._transport_trial = "first" if first_pass and previous != "compare" else "compare"
        try:
            yield
        finally:
            self._transport_trial = previous

    def selected_transport(self, result):
        return (self._transport_trial != "compare" and result.get("feasible") is True
                and result.get("predicted_reached") is True)

    def remember_transport(self, request, source_box, *, retry=False):
        """Keep a set-down target for later suggestions, never a contact grant."""
        if self._current is None or not request.get("retreat"):
            return
        from .transport_search import placement_target

        target = placement_target(request, source_box)
        key = self._goal_key(), request["object_name"], request["arm"]
        if retry:
            # A standalone failed full preflight can still guide a subsequent
            # lift-only retry. It cannot replace a plan or invalidate grasp options.
            self._transport_retry = (*key, target) if target else None
            return
        if self._transport_intent and self._transport_intent[:3] == key and self._transport_intent[3] != target:
            self._grasp_offer = None
        self._transport_retry = None
        self._transport_intent = (*key, target)

    def transport_target(self, name, arm):
        prior = self._transport_intent or self._transport_retry
        if prior and prior[:3] == (self._goal_key(), name, arm):
            return deepcopy(prior[3])

    def offered_grasps(self, name, arm):
        if self._grasp_offer and self._grasp_offer[0] == self.grasp_offer_key(name, arm):
            return self._grasp_offer[1]

    def offer_grasps(self, name, arm, plans, report, options=()):
        """Keep exact replayable arguments only for this live pose and protection scene."""
        self._grasp_offer = (self.grasp_offer_key(name, arm), deepcopy(plans), deepcopy(options))
        self._notices.pop("grasp_search", None)
        oid = self.lookup(name, part=True)
        self._write("grasp_candidates", {}, entity=oid, arm=arm, suggestion=deepcopy(report))

    def _pick_rows(self, facts, oid, version=None):
        """Show the latest attempts, including misses, without implying current possession."""
        rows = []
        if oid:
            reads = self._reads if version is None else self._historical_reads
            for key, fact in reversed(facts.items()):
                if key.startswith("pick/") and fact["entity"] == oid:
                    reads.add((version or self.version, fact["relation_id"]))
                    rows.append(deepcopy(fact["attempt"]))
                    if len(rows) == 4:
                        break
        return rows

    def pick_history(self, name):
        """Advisory, newest first. A closure alone does not establish object following."""
        return self._pick_rows(self._facts, self.lookup(name, part=True))

    def recent_attempts(self, mid=None, *, name=None, stage=None, limit=3):
        """Prior feedback only. Reading this view does not change graph or motion state."""
        return recent_attempts(self, mid, name=name, stage=stage, limit=limit)

    def read(self, name, version=None):
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("Supply one stable nonempty object name.")
        facts = self._facts
        if version is not None:
            facts = {}
            for snap in self._changes:
                for key, value in snap["changes"].items():
                    if value is None:
                        facts.pop(key, None)
                    else:
                        facts[key] = value
                if snap["snapshot_id"] == version:
                    break
            else:
                if version != "v0":
                    raise ValueError("Unknown scene snapshot.")
                facts.clear()
        anchor = self.catalog.arm_anchor(name) if self.catalog else None
        oid = anchor or self.lookup(name, part=True)
        subset = {}
        for key, fact in facts.items():
            if key.startswith(("pick/", "retry/")):
                continue
            owner = facts.get("owner/" + key[6:]) if key.startswith("proxy/") else None
            if oid and (
                (owner or fact).get("entity") == oid
                or fact.get("other") == oid
                or (key.startswith(("goal/", "strategy/")) and oid in self._nodes(fact["refs"]))
            ):
                subset[key] = deepcopy(fact)
        reads = self._reads if version is None else self._historical_reads
        reads.update((version or self.version, v["relation_id"]) for v in subset.values())
        result = dict(
            snapshot_id=version or self.version, object_id=oid if subset else None, facts=subset
        )
        if attempts := self._pick_rows(facts, oid, version):
            result.update(object_id=oid, pick_history=attempts)
        if recovery := recall(self, oid, facts=facts, version=version):
            result.update(object_id=oid, previous_attempt=recovery)
        if prior := recent_attempts(self, name=name, facts=facts, version=version):
            result.update(object_id=oid, prior_attempts=prior)
        if version is None and self._grasp_offer:
            proxy, arm = self._grasp_offer[0][:2]
            if name == proxy and (plans := self.offered_grasps(proxy, arm)):
                result["grasp_candidates"] = deepcopy(plans)
                if self._grasp_offer[2]:
                    result["transport_options"] = deepcopy(self._grasp_offer[2])
        if self.catalog and subset:
            recent = []
            for i in range(int(result["snapshot_id"][1:]) - 1, -1, -1):
                snap = self._changes[i]
                for key, fact in snap["changes"].items():
                    if key.startswith("operation/") and fact and fact.get("entity") == oid:
                        recent.append(dict(snapshot_id=snap["snapshot_id"], **deepcopy(fact)))
                        self._historical_reads.add((snap["snapshot_id"], fact["relation_id"]))
                if len(recent) >= 6:
                    break
            if recent:
                result["operations"] = recent[:6][::-1]
        return result

    def release_in_progress(self, arm):
        """Explain a blocked movement, never confer permission to move or release."""
        return self._holds.get(arm, {}).get("status") == "releasing"

    def preview_geometry(self, mid, history):
        """Give the stall reviewer only the active, explicitly contacted gripper target."""
        if not self.catalog or not history or mid not in self._goals:
            return
        row = history[0]
        if (not row.get("current_state") or row.get("geometry_version") != self.geometry
                or row.get("milestone_id") != mid or not row.get("failed")
                or row.get("skill") or row.get("stage")):
            return
        refs = self._nodes(self._goals[mid]["refs"])
        held = {h.get("entity") for h in self._holds.values()}
        spans = {}
        for contact in row.get("allowed_contacts", ()):
            name = contact["obstacle"]
            oid = self.owners.get(name)
            if (contact["body"] != "gripper" or contact["arm"] in self._holds or oid in held
                    or not oid or oid not in refs or oid in spans or name not in self.boxes):
                continue
            extent = None
            for part, box in self.boxes.items():
                if self.owners.get(part) != oid:
                    continue
                # A missing or disputed part makes the union unreliable. Never
                # present a smaller envelope assembled from the remaining parts.
                if (part in self._inferred or part in self.guards or "recheck_offset" in box
                        or self._facts.get("proxy/" + part, {}).get("status") not in ("estimated", "observed_motion")):
                    break
                extent = _union(extent, box) if extent else box
            else:
                if extent:
                    spans[oid] = [round(v * 1000, 1) for v in extent["size"]]
        if spans:
            note = "Estimated exterior only. Check opposing contact span against jaw capacity."
            if row.get("bounds_recheck"):
                note += " Remeasure disputed bounds before relying on a smaller fit."
            return dict(max_jaw_gap_mm=MAX_GAP_MM, proxy_world_span_mm=spans, note=note)

    def measured_centers(self, objects):
        """Current graph estimates only. No read attribution or collision-only prior bounds."""
        centers = []
        for oid in objects:
            fact = self._facts.get("position/" + oid)
            if fact and fact["status"] in ("measured", "observed_motion") and fact.get("center"):
                event = self._events[int(fact["event_id"][1:]) - 1]
                centers.append(dict(entity=oid, step=event["step"], source=fact["status"],
                                    world_m=list(fact["center"]), error_mm=fact.get("error_mm")))
        return sorted(centers, key=lambda x: x["step"], reverse=True)

    def review_context(self, mid):
        """Current bindings only. Facts here never grant permission to move."""
        if not self.catalog:
            return {}
        refs = self._goals.get(mid, {}).get("refs", [])
        arms = {
            f["arm"]: {k: f[k] for k in (
                "entity", "cycle", "status", "step", "opening", "closure", "measured_gap_mm"
            ) if k in f}
            for key, f in self._facts.items()
            if key.startswith("operation/")
        }
        ids = self._nodes(refs) | {f["entity"] for f in arms.values()}
        ids.discard(None)
        reports = {
            key: {k: f[k] for k in ("entity", "other", "value", "step", "evidence", "status") if k in f}
            for key, f in self._facts.items()
            if key.startswith("visual/") and f["status"] != "needs_review"
            and (f["entity"] in ids or f.get("other") in ids)
        }
        blocked = [
            dict(entity=f["entity"], arm=f["arm"], reason=f["reason"], count=f["count"])
            for key, f in self._facts.items()
            if key.startswith("refusal/")
            and f["epoch"] == self.physical_epoch
            and f["entity"] in ids
        ]
        strategy = []
        if (prior := self._prior_search(mid)) and prior["current_state"]:
            strategy.append(prior)
        comparisons = []
        for key, item in self._facts.items():
            if item.get("milestone_id") != mid:
                continue
            if (key.startswith("strategy/") and item.get("status") == "needs_evidence"
                    and item["refs"] == refs and item["attempts"] > 1 and item["epoch"] == self.physical_epoch
                    and item["cycle"] == self._holds.get(item["arm"], {}).get("cycle")):
                strategy.append({k: item[k] for k in ("arm", "purpose", "attempts", "reason")})
            if (key.startswith("transport/") and item["epoch"] == self.physical_epoch
                    and item["step"] == self.step and item["refs"] == refs
                    and item["geometry_version"] == self.geometry and item.get("entity") in ids):
                comparisons.append(item)
        for item in sorted(comparisons, key=lambda it: int(it["event_id"][1:]))[-2:]:
            strategy.append({k: deepcopy(item[k]) for k in (
                "geometry_only", "entity", "arm", "pickup", "destination", "scope", "status",
                "failed_stage", "reason", "next_approach_checked", "blocked_by",
                "exchange", "receiver", "receiver_transport_checked",
                "held_span_mm", "grasp_constraints", "grasp_trials",
            ) if k in item})
        return dict(
            objects={v: k for k, v in self.entities.items() if v in ids},
            arms=arms,
            **({"strategy_history": strategy[-3:]} if strategy else {}),
            **({"visual_reports": reports} if reports else {}),
            **({"recent_blocks": blocked} if blocked else {}),
        )

    def remember_search(self, stall, history, advice):
        """Preserve a planning diagnosis separately from physical failures and authorizations."""
        mid = stall["milestone_id"]
        if self.catalog is None or mid not in self._goals:
            return
        refs = self._goals[mid]["refs"]
        entry = dict(milestone_id=mid, refs=refs, entity=self.lookup(stall["target"], part=True),
                     epoch=self.physical_epoch, geometry_version=self.geometry,
                     step=self.step, purpose=stall["purpose"][:80], target=stall["target"][:100],
                     status="preview_only", suggestion=advice[:220])
        for row in history:  # PreviewHistory.summary is newest first.
            if row.get("current_state") and row.get("last_reason"):
                entry["constraint"] = row["last_reason"][:120]
                if row.get("bounds_recheck"):
                    entry["bounds_recheck"] = dict(row["bounds_recheck"])
                if row.get("skill") == "slide" and row.get("skill_target"):
                    name = row["skill_target"]
                    entry.update(focus=dict(target=entry["target"], purpose=entry["purpose"]),
                                 purpose="slide", target=name, entity=self.lookup(name, part=True))
                break
        self._write("preview_diagnosis", {f"strategy/{mid}/search": entry})

    def _prior_search(self, mid):
        entry = self._facts.get(f"strategy/{mid}/search")
        if entry and entry["refs"] == self._goals.get(mid, {}).get("refs"):
            current = (entry["epoch"], entry["geometry_version"]) == (self.physical_epoch, self.geometry)
            prior = {k: deepcopy(entry[k]) for k in (
                "status", "step", "target", "purpose", "constraint", "suggestion", "bounds_recheck"
            ) if k in entry}
            prior["current_state"] = current
            if not current:
                prior.pop("constraint", None)
                prior.pop("bounds_recheck", None)
                prior.pop("suggestion")
            return prior

    def pickup_subject(self, route):
        """A declared grasp contact identifies a subject. A blocker never does."""
        subjects = set()
        for segment in route:
            contact = segment.get("contact") or {}
            arm = contact.get("arm")
            if (contact.get("body") != "gripper" or arm in self._holds
                    or not segment.get(arm, {}).get("grasp")):
                continue
            name = contact.get("obstacle")
            oid = self.owners.get(name)
            if not oid or name in self._inferred or self.lookup(name, part=True) != oid:
                return None
            subjects.add(oid)
        return next(iter(subjects)) if len(subjects) == 1 else None

    def alternative_pickup(self, mid, oid):
        """Keep an explicitly different pickup separate without switching the plan."""
        goal = self._goals.get(mid)
        if not oid or not goal or mid != self._current:
            return
        refs = self._nodes(goal["refs"])
        if oid in refs or not refs.intersection(self.entities.values()):
            return
        key = (mid, oid, frozenset(refs))
        if key not in self._other_pickups:
            self._other_pickups.add(key)
            self._notices["alternative_pickup"] = dict(
                pickup=oid, current_milestone=mid, refs=sorted(refs),
                next="This pickup is outside the current goal. If switching goals, use "
                     "plan.set_next before retrying. For setup use robo.preview_focus.",
            )
        return self.focus_label(oid)

    def note_delivery(self, request, identity, scope, report, passed):
        """Retain the last intended destination per object and arm, separately from pickup."""
        name, arm = request["object_name"], request["arm"]
        context = self.grasp_offer_key(name, arm), self._goal_key(), identity[0]
        if self._current is None:
            return
        if scope == "through_carry":
            self._delivery_reminder(name, arm, identity[0])
            return
        previous = self._delivery_checks.get((name, arm))
        if previous and previous[:2] == (context, identity):
            # A bad entry cannot undo a complete solution or erase a known downstream blocker.
            if previous[2] or (not passed and report.get("failed_stage") in ("approach", "close")):
                return
        self._notices.pop(("delivery", name, arm), None)
        receiver = "right" if arm == "left" else "left"
        route = request.get("next_approach")
        relay = isinstance(route, dict)
        terminal = (route if relay else request)["carry"][-1][receiver if relay else arm]
        evidence = dict(object=name, arm=arm, scope=scope, destination_tcp=tuple(terminal.get("xyz", ())),
                        **{k: report[k] for k in ("failed_stage", "failed_segment", "obstacle") if k in report})
        self._delivery_checks[name, arm] = context, identity, passed, evidence

    def _delivery_reminder(self, name, arm, focus):
        record = self._delivery_checks.get((name, arm))
        if not record or record[2] or record[0] != (self.grasp_offer_key(name, arm), self._goal_key(), focus):
            return
        evidence = record[3]
        if evidence.get("failed_stage") not in ("approach", "close", None):
            self._notices["delivery", name, arm] = dict(
                previous_route=evidence,
                next="This pickup or lift alone does not resolve the earlier delivery failure. "
                     "Compare a full route to the destination, a layout change or another grasp.")

    def pickup_options(self, mid, routes, *, focus=None):
        """Offer the chain check at a real pickup choice, never require it for motion."""
        entries = ((route, i, segment) for route in routes for i, segment in enumerate(route))
        for route, i, end in entries:
            contact = end.get("contact") or {}
            name, arm = contact.get("obstacle"), contact.get("arm")
            if (contact.get("body") != "gripper" or arm in self._holds
                    or not end.get(arm, {}).get("grasp") or name not in self.boxes):
                continue
            oid = self.owners.get(name)
            key = (self._current if mid is None else mid, oid, arm)
            if self.lite_mode and key[0] == self._current:
                self._delivery_reminder(name, arm, focus)
            if (not oid or key in self._pickup_hints or self.lookup(name) != oid
                    or list(self.owners.values()).count(oid) != 1):
                continue
            self._notices["pickup"] = dict(
                entity=oid, arm=arm,
                next=f"If carrying, compare the final pose and exit before pickup: robo.preview_transport("
                     f"{name!r}, {arm!r}, held_span_mm=width_mm, approach=..., carry=..., retreat=...). "
                     "Set a wider entry_gap_mm on approach. retreat=None tests only through carry.",
            )
            if any("xyz" in follow.get(arm, {}) for follow in route[i + 1:]):
                self._notices["pickup"]["unloaded_preview"] = (
                    f"Ordinary routes do not assume pickup. If carrying, split after segment {i} "
                    f"(zero based). Use approach=segments[:{i+1}] and carry=segments[{i+1}:] "
                    "with the grip held and payload contacts checked."
                )
            self._pickup_hints.add(key)
            break

    @staticmethod
    def _grasp_trials(attempt, prior):
        """Retain observed extremes, not a claim that intermediate values were checked."""
        current = attempt.get("grasp_constraints") or {}
        old = prior.get("grasp_constraints") or {}
        scope = ("proxy", "milestone_id", "refs", "epoch", "step", "geometry_version")
        # Only the carrying hand's approach and simulated closure have a held span.
        if ("held_span_mm" not in current or "held_span_mm" not in old or current.get("arm") != attempt["arm"]
                or old.get("arm") != attempt["arm"] or any(prior.get(k) != attempt[k] for k in scope)):
            return
        prev = prior.get("grasp_trials", {})
        bounds = {}
        for field in ("declared_width_mm", "entry_gap_mm", "held_span_mm"):
            if field in old and field in current:
                values = (*prev.get("min_max", {}).get(field, [old[field]]), current[field])
                bounds[field] = [min(values), max(values)]
        trials = dict(count=prev.get("count", 1) + 1, min_max=bounds)
        # Preserve an earlier fit interval when a subsequent sweep is blocked
        # (or vice versa). Each interval keeps its own reference pose and axis.
        if current.get("code") != old.get("code"):
            trials["other_failure"] = dict(event_id=prior["event_id"], **old)
        elif "other_failure" in prev:
            trials["other_failure"] = prev["other_failure"]
        attempt["grasp_trials"] = trials

    def remember_section(self, name, profile, rotation):
        """Keep only the prior section assumption, never position or approval."""
        if name in self.boxes:
            radius = profile.get("radius_mm")
            self._section_hints[name] = (rotation, float(radius) if radius else None,
                                         None if radius else float(profile["size_mm"][1]))

    def transport_result(self, request, result, *, alternative=False, relative_to=None):
        """Keep the last alternative per outcome. Geometry never proves a grasp or release."""
        name, arm = request["object_name"], request["arm"]
        if self.lite_mode and name in self._section_hints:
            from .grasp_search import sweep_warning

            if warning := sweep_warning(request, self._section_hints[name]):
                result["sweep_warning"] = warning
                # The actor may only print feasible or reason. Preserve one passing
                # example per object in the tool reply without changing any fact.
                if result.get("feasible") and result.get("predicted_reached"):
                    self._notices.setdefault(("sweep", name), dict(
                        object=name, arm=arm, sweep_warning=deepcopy(warning)))
        if self.catalog is None:
            return
        if self.lite_mode and not alternative:
            if self.selected_transport(result):
                self.remember_transport(request, self.boxes.get(name))
            elif self._transport_trial is None and relative_to is None and not self._transport_intent:
                self.remember_transport(request, self.boxes.get(name), retry=True)
        oid = self.owners.get(name) or self.lookup(name, part=True)
        if not oid:
            return
        self._pickup_hints.add((self._current, oid, arm))
        hint = self._notices.get("pickup")
        if hint and (hint["entity"], hint["arm"]) == (oid, arm):
            self._notices.pop("pickup")
        passed = result.get("feasible") and result.get("predicted_reached")
        stage = result.get("failed_stage")
        status = "passed" if passed else "blocked"
        entry = request["approach"][-1][arm]
        mid = None if alternative else self._current
        attempt = dict(
            entity=oid, proxy=name, arm=arm, milestone_id=mid, step=self.step,
            epoch=self.physical_epoch, refs=self._goals.get(mid, {}).get("refs", []),
            geometry_version=self.geometry, geometry_only=True, status=status,
            scope=result.get("scope", "full"), gap_mm=request["gap_mm"], held_span_mm=request["gap_mm"],
            pickup={k: entry[k] for k in ("xyz", "pitch", "yaw", "roll") if k in entry},
            destination=request["carry"][-1][arm].get("xyz"),
        )
        if result.get("receiver") and isinstance(request.get("next_approach"), dict):
            receiver = result["receiver"]
            attempt.update(receiver=receiver, exchange=attempt["destination"],
                           receiver_transport_checked=result["receiver_transport_checked"],
                           destination=request["next_approach"]["carry"][-1][receiver]["xyz"])
        if "next_approach_checked" in result:
            attempt["next_approach_checked"] = result["next_approach_checked"]
        if passed and result.get("grasp_warnings"):
            # Keep fit reservations with a usable path, never as physical
            # evidence of a grasp or as the cause of a blocked trajectory.
            attempt["grasp_warnings"] = deepcopy(result["grasp_warnings"])
            if result.get("grasp_constraints"):
                attempt["grasp_constraints"] = deepcopy(result["grasp_constraints"])
        if not passed:
            attempt.update(failed_stage=stage, failed_segment=result.get("failed_segment"),
                           reason=str(result.get("reason", ""))[:150])
            if result.get("grasp_constraints"):
                attempt["grasp_constraints"] = result["grasp_constraints"]
            obstacle = (result.get("collision") or {}).get("obstacle")
            if stage == "approach" and obstacle and (blocker := self.owners.get(obstacle)):
                attempt["blocked_by"] = blocker
        key = f"transport/{oid}/{arm}/{status}"
        if not passed:
            self._grasp_trials(attempt, self._facts.get(key, {}))
        if self.lite_mode and not alternative:
            # A short pointer once per stalled search. Full numbers stay in memory.
            trials = attempt.get("grasp_trials", {})
            prior = self._facts.get(f"transport/{oid}/{arm}/passed", {})
            if passed or stage != "approach" or not trials:
                self._notices.pop("grasp_search", None)
            elif (trials["count"] == 2 and prior.get("geometry_version") != self.geometry
                  and "declared_width_mm" in trials["min_max"]):
                self._notices["grasp_search"] = dict(
                    entity=oid, arm=arm,
                    next="With a measured section, try robo.preview_grasps for entry depth and gap. "
                         "Keep full guards. Details in memory.")
        if passed and mid is not None and "next_approach_checked" in attempt:
            self._check_followup(attempt, self._facts.get(key, {}))
        self._write("transport_preview", {key: attempt})

    def _check_followup(self, attempt, prior):
        """A passing relocation may still obstruct another active pickup."""
        oid, arm = attempt["entity"], attempt["arm"]
        notice = ("next_approach", oid, arm)
        if attempt["next_approach_checked"]:
            self._notices.pop(notice, None)
            return
        blocked = self._facts.get(f"transport/{oid}/{arm}/blocked", {})
        peer = blocked.get("blocked_by")
        if not peer or peer == oid or peer in self._nodes(attempt["refs"]):
            return
        context = ("milestone_id", "refs", "epoch", "step", "geometry_version")
        if any(blocked[k] != attempt[k] for k in context):
            return
        if "next_approach_checked" in prior and all(prior[k] == attempt[k] for k in context):
            return
        if any(goal["status"] == "active" and peer in self._nodes(goal["refs"])
               for goal in self._goals.values()):
            self._notices[notice] = dict(
                entity=oid, blocked_by=peer,
                next=f"{peer} blocked an earlier approach. If moving {oid} to clear {peer}, "
                     f"compare placements with next_approach for {peer} before pickup. "
                     "Either hand can approach. Loaded travel remains unchecked for that next pickup.")

    def evidence_attempt(self, arm, purpose, step, reason=None):
        """Group missing evidence by goal and grasp. A ready check ends only its own run."""
        if self.catalog is None or purpose not in ("grasp", "release", "insert"):
            return
        hold = self._holds.get(arm, {})
        oid, cycle = hold.get("entity"), hold.get("cycle")
        mid = self._current
        if oid and oid not in self._nodes(self._goals.get(mid, {}).get("refs", [])):
            mid = hold.get("mid", mid)
        refs = self._goals.get(mid, {}).get("refs", [])
        key = f"strategy/{mid}/{arm}/{purpose}"
        prior = self._facts.get(key, {})
        scope = dict(entity=oid, cycle=cycle, arm=arm, purpose=purpose, milestone_id=mid, refs=refs)
        retry = prior.get("status") == "needs_evidence" and all(
            prior.get(k) == v for k, v in scope.items()
        )
        if reason is None:
            if retry:
                self._write("evidence_recovered", {key: dict(
                    **scope, status="check_accepted", step=step, attempts=prior["attempts"]
                )})
            return
        same = retry and (prior["step"], prior["epoch"]) == (step, self.physical_epoch)
        count = prior["attempts"] + 1 if retry else 1
        here = prior["at_endpoint"] + 1 if same else 1
        item = dict(**scope, status="needs_evidence", step=step, epoch=self.physical_epoch,
                    reason=reason[:150], attempts=count, at_endpoint=here)
        self._write("evidence_missing", {key: item})
        if here == 2 or (cycle is not None and count == 4):
            self._notices[key] = dict(
                arm=arm, entity=oid, purpose=purpose, repeated=count, at_endpoint=here,
                next="Use a distinct visible feature or another clear view. Predictions are not observations. "
                     "If still hidden, compare a different approach while preserving support.",
            )

    def refusal(self, record):
        """Log a confirmed zero-motion refusal without overwriting grip progress."""
        if self.catalog is None:
            return
        collision = record.summary.get("collision")
        if not isinstance(collision, dict):
            collision = {}
        arm = collision.get("arm") or record.kwargs.get("arm")
        if arm not in ("left", "right"):
            return
        hold = self._holds.get(arm, {})
        obstacle = self.lookup(collision.get("obstacle"), part=True)
        oid = hold.get("entity") or obstacle
        if not oid:
            return
        key = f"refusal/{arm}/{oid}"
        prior = self._facts.get(key, {})
        issue = dict(
            entity=oid,
            arm=arm,
            cycle=hold.get("cycle"),
            obstacle=obstacle,
            reason=str(record.summary.get("reason") or record.error)[:240],
            epoch=self.physical_epoch,
            tool=record.tool,
        )
        repeated = all(prior.get(k) == v for k, v in issue.items())
        issue.update(step=self.step, count=prior.get("count", 0) + 1 if repeated else 1)
        self._write("zero_step_refusal", {key: issue}, call=record.index)
        if repeated:
            self._notices[key] = dict(
                entity=oid,
                arm=arm,
                repeated=issue["count"],
                reason=issue["reason"],
                motion_steps=0,
                geometry_retained=True,
            )

    def _locate(self, record, capture):
        data = record.summary
        name = record.kwargs.get("text_prompt")
        if not isinstance(name, str) or not name.strip():
            return
        epoch, step, observed = capture
        if epoch != self.physical_epoch:
            self._write(
                "late_locate",
                {},
                call=record.index,
                observed=observed,
                source_step=step,
                source_epoch=epoch,
                label=name,
                center=_vec(data.get("center_xyz")),
            )
            return
        oid = self.entity(name)
        center = _vec(data.get("center_xyz"))
        valid = (
            data.get("found")
            and center
            and (data.get("views") or 0) >= 2
            and not data.get("geometry_error")
            and not data.get("height_guess")
        )
        fact = dict(
            entity=oid,
            status="measured" if valid else "unconfirmed",
            center=center,
            views=data.get("views"),
            camera=record.kwargs.get("camera"),
            extent=_vec([data.get("length_m"), data.get("width_m"), data.get("height_m")]),
            heading_mod_180=data.get("long_axis_deg"),
            error_mm=None,
        )
        changes = {"position/" + oid: fact}
        if self.lite_mode:
            self.height_evidence.located(oid, step, fact, data.get("top_z"))
        if not valid:
            # Losing the view is not evidence that the old obstruction has gone.
            # Preserve the last bounds for collision checking only, not for grasping.
            prior = self._facts.get("position/" + oid, {})
            bounded = prior if prior.get("status") == "measured" else prior.get("prior_bounds")
            if bounded:
                fact["prior_bounds"] = bounded
        if valid:
            self._notices.pop("visual/" + oid, None)
            actual = data.get("slide_proxy") or {}
            proxy = actual.get("name")
            if proxy in self.boxes and (box := _box(actual)):
                self.boxes[proxy] = box
                changes["proxy/" + proxy] = dict(
                    entity=self.owners[proxy], status="observed_motion", **box
                )
            if "candidate/" + oid in self._facts:
                changes["candidate/" + oid] = None
            for proxy_name in self._fit_boxes(name):
                self._reconcile(proxy_name, changes)
        self._write("locate", changes, call=record.index, observed=observed, source_step=step)
        for proxy_name in self._fit_boxes(name):
            self._check_center(proxy_name)

    def _expire_reports(self, oid, changes, reason, *, older_only=False):
        # A spatial relation may be affected by movement of either endpoint.
        for key, fact in self._facts.items():
            if (not key.startswith("visual/") or key in changes
                    or fact["status"] == "needs_review"
                    or oid not in (fact["entity"], fact.get("other"))
                    or (older_only and fact["step"] == self.step)):
                continue
            changes[key] = dict(
                entity=fact["entity"], status="needs_review", reason=reason, previous=fact["relation_id"],
                **({"other": fact["other"]} if "other" in fact else {}),
            )

    def _expire_plane(self, oid, changes):
        key = "outline/" + oid
        if (fact := self._facts.get(key)) and fact.get("pose_current"):
            # Dimensions can still be compared, but the old world plane cannot.
            changes[key] = dict(entity=oid, status=fact["status"], step=fact["step"],
                                dimensions=fact["dimensions"], pose_current=False,
                                previous=fact["relation_id"])

    def _expire_extents(self, oid, changes):
        """Keep the collision boxes, withdraw their use as current grasp estimates."""
        if self.lite_mode:
            self.height_evidence.forget(oid, self.step)
        self._expire_plane(oid, changes)
        if not self.catalog:
            return
        for name, box in self.boxes.items():
            if self.owners.get(name) != oid:
                continue
            key = "proxy/" + name
            if self._facts.get(key, {}).get("status") in ("estimated", "observed_motion"):
                changes[key] = dict(entity=oid, status="needs_review", **box)
        self._clear_entry_hints(oid)

    def _invalidate(self, oid, changes, reason):
        if not oid:
            return
        for arm, (target, _, _, _) in list(self.retry.entries.items()):
            if target == oid:
                self.retry.entries.pop(arm)
        for arm, (target, _, _) in list(self._pick_entries.items()):
            if target == oid:
                self._pick_entries.pop(arm)
        self._expire_extents(oid, changes)
        for key, fact in self._facts.items():
            if key.startswith(f"outcome/{oid}/") and key not in changes:
                changes[key] = None
                # A later action in this cell can supersede an earlier observation.
                if fact["status"] != "contradicted":
                    self._notices.pop(key, None)
        for prefix in ("position/", "candidate/", "orientation/"):
            key = prefix + oid
            if key in self._facts and (
                self._facts[key]["status"] != "needs_review" or "prior_bounds" in self._facts[key]
            ):
                changes[key] = dict(
                    entity=oid,
                    status="needs_review",
                    reason=reason,
                    previous=self._facts[key]["relation_id"],
                )
        self._expire_reports(oid, changes, reason)
        self._notices.pop("visual/" + oid, None)
        self._notices.pop(oid, None)
        for name, box in self.boxes.items():
            if self.lookup(name, part=True) == oid and box.pop("recheck_offset", None) is not None:
                changes["boundary/" + name] = None
        for name in list(self.guards):
            if self.lookup(name, part=True) == oid:
                del self.guards[name]
                changes["guard/" + name] = None

    def _disturb(self, name, changes):
        """Nearby observations may be stale even if the detector label differs.

        Never merge identities or grant contact from spatial overlap.
        """
        box = self.boxes.get(name)
        if not box:
            return
        for key, fact in self._facts.items():
            if key.startswith(("position/", "candidate/")) and fact.get("center"):
                if all(
                    abs(x - y) <= 0.5 * w + 0.005
                    for x, y, w in zip(fact["center"], box["center"], box["size"], strict=True)
                ):
                    self._invalidate(fact["entity"], changes, "possible contact in measured region")

    def loss(self, arm, step):
        self._pick_entries.pop(arm, None)
        hold = self._holds.pop(arm, None)
        if hold:
            changes = {"holds/" + arm: None, "load/" + arm: None, "support/" + arm: None}
            self._pick_update(changes, hold, "lost", step)
            self.retry.failed(self, changes, arm, hold, "lost")
            self._operation(changes, arm, hold, "lost", step=step)
            self._invalidate(hold["entity"], changes, "loss")
            event = self._write("confirmed_empty", changes, arm=arm, review_step=step)
            self._risk(hold["mid"], "grasp lost", event, hold["entity"])

    def tip_features(self, arm, choices):
        """Record point identities, never an insertion or release authorization."""
        hold = self._holds.get(arm)
        if not self.lite_mode or not hold or not hold.get("entity"):
            return
        key = f"tip_features/{arm}"
        fact = dict(entity=hold["entity"], cycle=hold["cycle"], arm=arm, step=choices.stamp[0],
                    advisory=True, selected=choices.active,
                    points={name: dict(local_m=p.local.tolist(), error_mm=round(p.error_m*1000, 3))
                            for name, p in choices.points.items()})
        if any(self._facts.get(key, {}).get(k) != v for k, v in fact.items()):
            self._write("tip_features", {key: fact})

    def forget_tip_features(self, arm):
        key = f"tip_features/{arm}"
        if key in self._facts:
            self._write("tip_recheck", {key: None}, arm=arm)

    def tip_cleanup(self, arm, *, retained):
        """Audit a logical cleanup without synthesizing any physical progress."""
        if self.catalog and (hold := self._holds.get(arm)):
            self._write(
                "held_tip_clear",
                {f"tip_features/{arm}": None} if f"tip_features/{arm}" in self._facts else {},
                arm=arm,
                entity=hold["entity"],
                cycle=hold["cycle"],
                exit_reference_retained=retained,
            )

    def _operation(self, changes, arm, hold, status, *, opening=None, holding=None, step=None):
        if self.catalog is None:
            return
        changes["operation/" + arm] = dict(
            entity=hold.get("entity"),
            cycle=hold["cycle"],
            arm=arm,
            status=status,
            step=self.step if step is None else step,
            **({"opening": opening} if isinstance(opening, int | float) else {}),
            **({"reported_holding": holding} if type(holding) is bool else {}),
        )
        key = "exit/" + arm
        if status == "withdrawn":
            self._notices[key] = dict(
                arm=arm,
                entity=hold.get("entity"),
                cycle=hold["cycle"],
                withdrawal="verified",
                fully_open=False,
            )
        else:
            self._notices.pop(key, None)

    def _clear_entry_hints(self, oid=None):
        if self._grasp_offer and (oid is None or self.owners.get(self._grasp_offer[0][0]) == oid):
            self._grasp_offer = None
        if oid is None or self._notices.get("grasp_search", {}).get("entity") == oid:
            self._notices.pop("grasp_search", None)
        for arm in ("left", "right"):
            key = "close/" + arm
            note = self._notices.get(key, {})
            if "stationary_contact" in note and (oid is None or note["entity"] == oid):
                self._notices.pop(key)

    def _outcome(self, changes, oid, effect, result, **context):
        """An observed effect belongs to one object and endpoint. It grants no motion."""
        if not oid or not self.lite_mode:
            return
        fact = dict(result, entity=oid, effect=effect, step=self.step, **context)
        key = f"outcome/{oid}/{effect}"
        changes[key] = fact
        notify = fact.get("next")
        if effect == "release_footprint_stable":
            # A missing track says nothing about whether it is safe to withdraw.
            notify = fact["status"] == "contradicted" or "shift_mm" in fact or "yaw_deg" in fact
        if notify and fact["status"] != "confirmed":
            self._notices[key] = fact
        else:
            self._notices.pop(key, None)

    def _start_grasp(self, changes, arm, oid, mid, holding, opening, pickup=None):
        """Publish one grasp cycle. Physical payload geometry is managed by the host."""
        self._cycle += 1
        hold = dict(entity=oid, cycle=self._cycle, mid=mid, status="assumed",
                    start=self.step, closure_stop=holding is True)
        if self.lite_mode and oid and holding is True:
            if pickup:
                hold["pickup"] = pickup
            key = "last_grasp_loss/" + oid
            if key in self._facts:
                changes[key] = None  # Older snapshots still contain the previous attempt.
        self._holds[arm] = hold
        changes["holds/" + arm] = hold.copy()
        self._operation(changes, arm, hold, "grasp", opening=opening, holding=holding)
        # The previous fit and support declaration applied to a different pinch.
        if load := self._facts.get("load/" + arm):
            changes["load/" + arm] = dict(
                entity=oid, cycle=self._cycle, status="needs_review", previous=load["relation_id"]
            )
        if "support/" + arm in self._facts:
            changes["support/" + arm] = None
        # A new pinch retires only this arm's cycle-specific checks. The old
        # snapshot still exposes them to an explicit historical read.
        for key, fact in self._facts.items():
            if (key.startswith(("strategy/", "refusal/")) and fact.get("arm") == arm
                    and fact.get("cycle") is not None):
                changes[key] = None
                self._notices.pop(key, None)

    def _pick_intent(self, record, arm, spec, mid, name, out):
        """Bind a reached entry to just the next stationary close on this hand."""
        pending = self._pick_entries.pop(arm, None)
        s, k = record.summary, record.kwargs
        steps = record.env_steps if record.env_steps is not None else s.get("steps_used")
        if (not record.ok or not steps or type(s.get("step")) is not int
                or s.get("blocked") or s.get("truncated") or s.get("reached") is False
                or out.get("blocked") or out.get("reached") is False or k.get("handoff")
                or s.get("slide") or arm in (s.get("grasp_alerts") or {})
                or arm in (s.get("grasp_changes") or {})):
            return
        if "xyz" in spec:
            pick = spec.get("pick")
            fields = ("grasp_part", "approaching_direction", "closing_axis")
            if (record.tool not in ("move_pose", "move_both") or s.get("reached") is not True
                    or spec.get("gripper") == 1 or not isinstance(pick, dict)
                    or any(not isinstance(pick.get(f), str) or not pick[f].strip()
                           for f in ("name", *fields))):
                return
            oid = self.lookup(pick["name"], part=True)
            if not oid or any(h.get("entity") == oid and h["status"] != "releasing"
                              for h in self._holds.values()):
                return
            if arm in self._holds and self._holds[arm]["status"] != "releasing":
                return
            description = {f: pick[f] for f in fields}
        elif pending and spec.get("gripper") == 1:
            oid, goal, description = pending
            if mid != goal:
                return
        else:
            return
        if name and ((k.get("contact") or {}).get("body") != "gripper"
                     or self.lookup(name, part=True) != oid or name in self._inferred):
            return
        if "xyz" in spec:
            self._pick_entries[arm] = (oid, mid, description)
        else:
            return oid, description

    @staticmethod
    def _pick_key(hold):
        return f"pick/{hold['cycle']}"

    def _pick_update(self, changes, hold, status, step):
        key = self._pick_key(hold)
        if fact := changes.get(key, self._facts.get(key)):
            old = fact["attempt"]
            # A later or stale track must not upgrade a suspected loss into a good lift.
            if old["status"] == "gap_collapse" and status != "lost":
                return
            attempt = dict(old, status=status, evidence_step=step)
            changes[key] = dict(entity=fact["entity"], attempt=attempt)

    def _motion(self, record):
        s, k = record.summary, record.kwargs
        specs = k if record.tool == "move_both" else {k.get("arm"): k}
        self.step = s.get("step") if type(s.get("step")) is int else self.step
        no_steps = record.env_steps == 0 or (record.env_steps is None and s.get("steps_used") == 0)
        if no_steps and not (
            s.get("grasp_alerts") or s.get("grasp_changes") or s.get("steps_used")
        ):
            for arm in ("left", "right"):
                spec = specs.get(arm) or {}
                if "xyz" in spec or spec.get("gripper") or not record.ok:
                    self._pick_entries.pop(arm, None)
                    self.retry.entries.pop(arm, None)
                key = "close/" + arm
                note = self._notices.get(key, {})
                if "step" in note and note["step"] != self.step:
                    self._notices.pop(key)
                    if spec.get("gripper") == 1 and not s.get("truncated") and s.get("blocked"):
                        self._notices[key] = dict(
                            arm=arm, step=self.step,
                            next="Closure blocked. Inspect the new frame. Optional pad check: grasp_check. "
                                 "Declare only intended contact for this stroke.",
                        )
            return
        self._end_edits()
        self.physical_epoch += 1
        self._recent_spacing.clear()
        self._reported_issues.clear()
        self._notices.pop("grasp_search", None)
        decision = (
            self._decisions[-1]
            if self._decisions and self._decisions[-1]["call_index"] == record.index
            else {}
        )
        mid = decision.get("milestone_id")
        owners = decision.get("assignments", {})
        contact = k.get("contact") or {}
        handoff = k.get("handoff") or {}
        if not isinstance(contact, dict):
            contact = {}
        # Pixel selections are tied to a particular view and physical state.
        changes = {key: None for key in self._facts
                   if key.startswith(("feature/", "tip_features/"))}
        risks = []
        alerts = set(s.get("grasp_alerts") or {}) | set(s.get("grasp_changes") or {})
        for arm in ("left", "right"):
            spec = specs.get(arm) or {}
            out = (s.get("arms") or {}).get(arm, {})
            repositioned = record.tool in ("insert", "home") and k.get("arm") in (arm, "both")
            acted = "xyz" in spec or bool(spec.get("gripper")) or repositioned
            recheck = acted or arm in alerts or not record.ok
            if recheck:
                self._notices.pop("close/" + arm, None)
            if (self.catalog and record.ok and not alerts and not handoff
                    and arm not in self._holds and arm in s.get("entry_view", {})):
                self._notices["close/" + arm] = s["entry_view"][arm]
            # The hand can be a visual endpoint even without a confirmed grasp.
            if self.catalog and recheck:
                self._expire_reports("@" + arm, changes, "arm motion or grip change")
            hand_mid = owners.get(arm, mid)
            name = contact.get("obstacle") if contact.get("arm") == arm else None
            oid = self.owners.get(name) if name not in self._inferred else None
            pick = None
            if recheck and (arm in self._pick_entries or spec.get("pick")):
                pick = self._pick_intent(record, arm, spec, hand_mid, name, out)
            if self.lite_mode and oid and acted:
                self.height_evidence.forget(oid, self.step)
            # Consume the reached entry before the close invalidates nearby fits.
            entry = self.retry.entries.pop(arm, None) if recheck else None
            if spec.get("gripper") == 1 and name:
                self._disturb(name, changes)
            if spec.get("gripper") == 1 and self._notices.get("pickup", {}).get("arm") == arm:
                self._notices.pop("pickup")
            prior_hold = self._holds.get(arm)
            holding = out.get("holding", s.get("holding") if k.get("arm") == arm else None)
            new_close = (not prior_hold or "xyz" not in spec or record.tool == "grip"
                         or (prior_hold["status"] == "releasing" and holding is True))
            opening = out.get("opening", s.get("opening") if k.get("arm") == arm else None)
            full = isinstance(opening, int | float) and opening >= 0.97
            previous = self._facts.get("operation/" + arm)
            interrupted = s.get("blocked") or s.get("truncated") or s.get("reached") is False
            if (self.lite_mode and not prior_hold and not handoff and not s.get("slide")
                    and record.ok and s.get("reached") is True and not interrupted and not alerts
                    and "xyz" in spec and spec.get("gripper") != 1
                    and (not name or (oid and contact.get("body") == "gripper"))
                    and record.env_steps and not out.get("blocked") and out.get("reached") is not False):
                # A command gives intent. Keep it distinct from measured TCP and gap at closure.
                pose = {k: spec[k] for k in ("pitch", "yaw", "roll", "path") if k in spec}
                details = dict(entry_command=pose, entry_gap_mm=out.get("gap_mm"))
                self.retry.entries[arm] = (oid, hand_mid, details, relative_entry(self, oid, _vec(spec["xyz"])))
            # The next Python cell can check and close together. Send the reminder
            # with the completed entry, without carrying contact into any command.
            if (self.catalog and oid and record.tool in ("move_pose", "move_both") and record.ok
                    and record.env_steps and record.env_steps > 0 and s.get("reached") is True
                    and type(s.get("step")) is int and not interrupted and not alerts
                    and not out.get("blocked") and not handoff and not s.get("slide")
                    and "xyz" in spec and spec.get("grasp") and spec.get("gripper") != 1
                    and contact.get("body") == "gripper" and name in self.boxes
                    and arm not in self._holds and not any(h.get("entity") == oid for h in self._holds.values())):
                self._notices["close/" + arm] = dict(
                    arm=arm, step=self.step, entity=oid,
                    stationary_contact=dict(arm=arm, body="gripper", obstacle=name, start=0),
                    next="Optional pad check: grasp_check. Only if touching this target alone, "
                         "pass the stationary_contact dictionary as contact when closing in place. "
                         "Keep neighbours protected.",
                )
            if (
                spec.get("gripper") == 1
                and new_close
                and record.ok
                and not out.get("blocked")
                and holding is not False
                and (not interrupted or holding is True)
            ):
                if handoff.get("stage") == "close" and handoff.get("receiver") == arm:
                    giver = "left" if arm == "right" else "right"
                    oid = self._holds.get(giver, {}).get("entity")
                elif not name or contact.get("body") != "gripper":
                    # A payload obstacle is the surface touched by the load. Only
                    # an uninterrupted, stationary re-pinch can suggest the old subject.
                    oid = None
                    if (prior_hold and prior_hold.get("closure_stop") and not prior_hold.get("identity_uncertain")
                            and holding is True and arm not in alerts and "xyz" not in spec and not full):
                        oid = prior_hold["entity"]
                pickup = {}
                if handoff or "xyz" in spec:
                    entry = None
                if self.lite_mode and oid and holding is True:
                    if entry and entry[0] == oid:
                        pickup.update(entry[2])
                    if "gap_mm" in out:
                        pickup["close_gap_mm"] = out["gap_mm"]
                    if tcp := _vec(out.get("tcp_xyz")):
                        pickup["close_tcp_m"] = tcp
                self._start_grasp(changes, arm, oid, hand_mid, holding, opening, pickup)
                if (not interrupted and arm not in alerts and record.env_steps
                        and (not name or (oid and contact.get("body") == "gripper"))):
                    record_closure(self, changes, self._holds[arm], arm, entry, out, opening,
                                   decision.get("cell"), pick)
                width = out.get("width_m", s.get("width_m") if k.get("arm") == arm else None)
                self.retry.close(self, changes, arm, self._holds[arm], entry, out, width)
                if pick:
                    target, description = pick
                    hold = self._holds[arm]
                    attempt = dict(description, arm=arm, cycle=hold["cycle"], close_step=self.step,
                                   status="unconfirmed")
                    if out.get("gap_mm") is not None:
                        attempt["close_gap_mm"] = out["gap_mm"]
                    changes[self._pick_key(hold)] = dict(entity=target, attempt=attempt)
                if (self.catalog and holding is True and (out.get("gap_mm") or 0) > 0
                        and not prior_hold and not interrupted
                        and not handoff and arm not in alerts and oid and name in self.boxes
                        and contact.get("body") == "gripper"):
                    self._notices["close/" + arm] = dict(
                        arm=arm, entity=oid, step=self.step, world_box=name,
                        next="Verify the grasp. For a current world-axis box before moving, use "
                             f"robo.payload_world('{arm}', center, size, margin) in metres. "
                             "Only remove the picked object's stale guard. Recheck after slip. "
                             "If lifting off a table, declare payload/table contact from start=0 on that lift.",
                    )
                if self.catalog and holding is None and ("holding" in out or (k.get("arm") == arm and "holding" in s)):
                    feedback = dict(closure="unconfirmed")
                    if "gap_mm" in out:
                        feedback["measured_gap_mm"] = out["gap_mm"]
                    changes["operation/" + arm].update(feedback)
                    self._notices["close/" + arm] = dict(
                        arm=arm, entity=oid, **feedback,
                        next="No closure stop confirmed. Check both pads and the object before lifting "
                             "or removing its protection. Keep neighbours protected.",
                    )
            hold = self._holds.get(arm)
            if hold and (acted or arm in alerts) and hold["start"] != self.step and record.ok:
                stage = ("handoff" if handoff else "insert" if record.tool == "insert"
                         else "release" if spec.get("gripper") == -1
                         else "carry" if "xyz" in spec else "hold")
                self.retry.progress(arm, hold, stage)
            follow = (s.get("lift_follow") or {}).get(arm)
            if (follow and hold and hold.get("status") == "assumed"
                    and not hold.get("identity_uncertain") and spec.get("gripper") != -1
                    and follow.get("close_step") == hold["start"]
                    and follow.get("lift_step") == self.step
                    and follow.get("status") in ("motion_consistent", "possible_lag")):
                self._pick_update(changes, hold, follow["status"], self.step)
                self.retry.progress(arm, hold, "trial_lift", follow["status"])
                update_attempt(self, changes, hold, "trial_lift", follow["status"])
            if hold and (lag := (s.get("lift_observation") or {}).get(arm)):
                # Keep a weak visual finding local to this grasp. It does not
                # change grasp status, release permission or collision geometry.
                hold["lift_observation"] = deepcopy(lag)
                changes["holds/" + arm] = hold.copy()
            if not hold and previous and previous["status"] == "withdrawn":
                if arm in alerts or not record.ok or spec.get("gripper") == 1:
                    self._operation(changes, arm, previous, "needs_review")
                elif full and holding is not True:
                    self._operation(
                        changes, arm, previous, "fully_open", opening=opening, holding=holding
                    )
            if arm in alerts or (hold and not record.ok):
                cause = "possible grip change" if record.ok else "motion result unknown"
                owner = hold["mid"] if hold and hold["mid"] is not None else hand_mid
                risks.append((owner, cause, hold.get("entity") if hold else oid))
                if hold:
                    hold["status"] = "needs_review"
                    hold["identity_uncertain"] = True
                    self._operation(changes, arm, hold, "needs_review", opening=opening)
                    changes["holds/" + arm] = hold.copy()
                    changes["load/" + arm] = dict(
                        entity=hold["entity"], status="needs_review", cycle=hold["cycle"]
                    )
                self._notices[arm] = dict(
                    arm=arm,
                    next="Check grip and orientation before transport. Renew contact measurements.",
                )
                alert = (s.get("grasp_alerts") or {}).get(arm) or {}
                if not isinstance(alert, dict):
                    alert = {}  # Legacy records only carried warning text.
                if hold:
                    lost = (alert.get("kind") == "gap_collapse" and alert.get("gap_mm") == 0
                            and alert.get("initial_gap_mm", 0) > 3 and hold.get("closure_stop"))
                    status = "gap_collapse" if lost else "needs_review"
                    self._pick_update(changes, hold, status, self.step)
                    if (self.lite_mode and record.ok and hold["start"] != self.step
                            and not lost and hold.get("closure_stop")
                            and alert.get("kind") == "visual_shift"):
                        update_attempt(self, changes, hold, stage, "possible_shift")
                if self.lite_mode and hold and hold.get("entity"):
                    self._outcome(changes, hold["entity"], "retained",
                                  dict(status="contradicted" if lost else "uncertain",
                                       reason=alert.get("kind") or cause),
                                  arm=arm, cycle=hold["cycle"])
                    if lost:
                        loss = dict(entity=hold["entity"], arm=arm, cycle=hold["cycle"], mid=hold["mid"],
                                    step=self.step, reason="gap_collapse", gap_mm=alert["gap_mm"],
                                    before_loss_gap_mm=alert["initial_gap_mm"],
                                    **hold.get("pickup", {}))
                        changes["last_grasp_loss/" + hold["entity"]] = loss
                        self._notices[arm].update(
                            lost_pick=loss,
                            next="Loss applies to this pickup only. Consider another contact or approach "
                                 "and check that the object follows a short lift.",
                        )
                        self._notices[arm]["recovery"] = (
                            "Only if a current delivered view shows empty jaws and the separate object, "
                            f"report robo.observe({hold['entity']!r}, evidence=cam, visibility='visible', "
                            f"relation=('separate_from','@{arm}'), changed=True). On confirmed_empty, "
                            f"robo.clear_payload({arm!r}) and protect the dropped object before reopening in place."
                        )
                if self.lite_mode and hold and lost:
                    self.retry.failed(self, changes, arm, hold, "gap_collapse")
            if hold:
                if acted and record.ok:
                    self._handled_object(hand_mid, hold["entity"])
                if recheck:
                    self._invalidate(hold["entity"], changes, "held object moved or grip changed")
                if (
                    spec.get("gripper") == -1
                    and record.ok
                    and arm not in alerts
                    and not out.get("blocked")
                ):
                    hold["status"] = "releasing"
                    changes["holds/" + arm] = hold.copy()
                    self._operation(
                        changes,
                        arm,
                        hold,
                        "partial_open" if not full else "fully_open",
                        opening=opening,
                        holding=holding,
                    )
                if hold["status"] == "releasing" and ("xyz" in spec or repositioned):
                    hold["identity_uncertain"] = True
                    changes["holds/" + arm] = hold.copy()
                exited = (
                    arm in (s.get("verified_exits") or ())
                    and record.ok
                    # A measured exit can be valid even if a tighter waypoint was missed.
                    and isinstance(s.get("reached"), bool)
                    and not (s.get("blocked") or s.get("truncated") or s.get("ik_error") or s.get("collision"))
                    and not (out.get("blocked") or out.get("ik_error"))
                    and arm not in alerts
                )
                if hold["status"] == "releasing" and (full or exited):
                    self._operation(
                        changes,
                        arm,
                        hold,
                        "fully_open" if full else "withdrawn",
                        opening=opening,
                        holding=holding,
                    )
                    self._holds.pop(arm, None)
                    changes["holds/" + arm] = None
                    changes["load/" + arm] = None
                    changes["support/" + arm] = None
            if not alerts and (
                out.get("blocked") or (spec and (s.get("blocked") or not record.ok))
            ):
                self._invalidate(oid, changes, "obstructed approach")
                risks.append((hand_mid, "obstructed motion", hold.get("entity") if hold else oid))
        for arm, observation in (s.get("release_observation") or {}).items():
            oid = observation["entity"]
            if observation["status"] == "contradicted":
                self._invalidate(oid, changes, "visible motion during release")
                risks.append((owners.get(arm, mid), "visible motion during release", oid))
            self._outcome(changes, oid, "release_footprint_stable", observation, arm=arm)
        if handoff.get("stage") in ("close", "release"):
            receiver = handoff.get("receiver")
            subject = self._holds.get(receiver, {}).get("entity")
            self._handled_object(owners.get(receiver, mid), subject)
            risks.append((mid, "handoff", subject))
        slide = s.get("slide") or {}
        if slide.get("object"):
            from .slide_observation import slide_outcome

            name = slide["object"]
            self._disturb(name, changes)
            oid = (
                self.entity(name, part=True)
                if name in self._inferred
                else self.owners.get(name) or self.entity(name, part=True)
            )
            self._invalidate(oid, changes, "slide")
            self._handled_object(mid, oid)
            status = slide_outcome(slide.get("status"))
            # No track invalidates the old pose without establishing a failure.
            if status == "contradicted":
                self._outcome(changes, oid, "slide_followed",
                              dict(status=status, reason=slide["status"]),
                              next=slide.get("next") or "Check actual object travel.")
                risks.append((mid, "slide " + slide["status"], oid))
            elif status == "confirmed":
                self._outcome(changes, oid, "slide_followed", dict(status=status))
            if status == "confirmed" and _vec(slide.get("center")):
                if self.catalog is None or self.lookup(name) == oid:
                    changes["position/" + oid] = dict(
                        entity=oid,
                        center=slide["center"],
                        status="observed_motion",
                        yaw_delta_deg=slide.get("yaw_deg"),
                    )
                if name in self.boxes and _vec(slide.get("size")):
                    box = dict(
                        self.boxes[name], center=_vec(slide["center"]), size=_vec(slide["size"])
                    )
                    self.boxes[name] = box
                    changes["proxy/" + name] = dict(entity=oid, status="observed_motion", **box)
                    if self.lite_mode and isinstance(slide.get("yaw_deg"), int | float):
                        # Slide reports increments. Keep the observed heading separate
                        # from the registered collision shape and its world extents.
                        prior = self._facts.get("proxy/" + name, {})
                        yaw = prior.get("tracked_yaw_deg", box.get("shape", {}).get("yaw_deg", 0.))
                        changes["proxy/" + name]["tracked_yaw_deg"] = yaw + slide["yaw_deg"]
                        if "shape" not in box and prior.get("size"):
                            changes["proxy/" + name]["tracked_size"] = prior.get(
                                "tracked_size", prior["size"])
        event = self._write(
            record.tool,
            changes,
            call=record.index,
            alerts=deepcopy(s.get("grasp_alerts")),
            grasp_changes=deepcopy(s.get("grasp_changes")),
            arms=deepcopy(s.get("arms")),
            tool_ok=record.ok,
            reached=s.get("reached"),
            blocked=s.get("blocked"),
            truncated=s.get("truncated"),
        )
        for owner, reason, oid in risks:
            self._risk(owner, reason, event, oid)

    def commit(self, record, geometry):
        if record.index in self._committed:
            return
        self._committed.add(record.index)
        capture = self._measurements.pop(record.index, None)
        if self.geometry != geometry:
            self._clear_entry_hints()
            self._recent_spacing.clear()
        self.geometry = geometry
        if record.stateful:
            self._motion(record)
        elif record.ok:
            if record.tool == "scene":
                self._scene(record)
            elif record.tool == "locate":
                self._locate(record, capture or (self.physical_epoch, self.step, record.started_at))
            elif record.tool == "hold":
                arm = record.kwargs["arm"]
                hold = self._holds.get(arm, {})
                support = dict(
                    entity=hold.get("entity"), cycle=hold.get("cycle"), status="declared"
                )
                self._write(
                    "hold",
                    {"support/" + arm: support if record.kwargs["active"] else None},
                    call=record.index,
                )
            elif record.tool in ("approach_gap", "contact_check", "grasp_check"):
                data = record.summary
                if self.catalog and data.get("provenance") == "projection":
                    self._notices["projection"] = (
                        "Projected marks predict where to look. Use visible image features for an independent check."
                    )
                if data.get("status") == "ready" and record.tool in ("contact_check", "grasp_check"):
                    self.evidence_attempt(data.get("arm"), data.get("purpose", "grasp"), data.get("step"))
                    if self.catalog and self.boxes and record.tool == "grasp_check":
                        arm = data["arm"]
                        self._notices["close/" + arm] = dict(
                            arm=arm, step=data["step"],
                            next="Ready checks your report. Confirm the same target is visibly between both "
                                 "pads, clear of neighbours. Contact is per motion. If already touching only "
                                 "that protected target, check stationary closure with "
                                 f"contact=dict(arm={arm!r}, body='gripper', obstacle=target, start=0). "
                                 "Keep all other obstacles protected.",
                        )
                        other = "right" if arm == "left" else "left"
                        load = self._holds.get(other)
                        if self.lite_mode and load and load["status"] == "assumed":
                            self._notices["close/" + arm]["other_hand"] = (
                                f"{other} already carries {load['entity'] or 'a load'}. Before closing, "
                                "check the loaded route and exit with both hands occupied. "
                                "If blocked, consider staging the first load or a handoff."
                            )
                hold = self._holds.get(data.get("arm", record.kwargs.get("arm")))
                subject = (
                    dict(entity=hold["entity"], cycle=hold["cycle"])
                    if self.catalog and hold and record.tool == "contact_check"
                    else {}
                )
                changes = {}
                if data.get("seat") and subject.get("entity"):
                    self._outcome(changes, subject["entity"], "seated", data["seat"],
                                  arm=data.get("arm"), cycle=subject["cycle"])
                elif self.lite_mode and data.get("seat"):
                    self._notices["seat/" + data["arm"]] = dict(arm=data["arm"], seat=data["seat"])
                if self.lite_mode and record.tool == "approach_gap":
                    subject["milestone_id"] = record.kwargs.get("goal_id")
                self._write(
                    record.tool,
                    changes,
                    call=record.index,
                    **subject,
                    measurement={
                        key: deepcopy(data[key])
                        for key in (
                            "arm",
                            "step",
                            "status",
                            "purpose",
                            "provenance",
                            "gap_m",
                            "error_m",
                            "cameras",
                        )
                        if key in data
                    },
                )
            elif record.tool == "view_env_state" and record.kwargs.get("step", -1) == -1:
                if type(record.summary.get("step")) is int:
                    self.step = record.summary["step"]
