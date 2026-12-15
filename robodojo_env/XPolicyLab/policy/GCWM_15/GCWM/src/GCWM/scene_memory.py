"""GCWM-Mem: episode-local observations, versioned facts and decision dependencies.

Geometry represents an estimate, never proof of a grasp or physical contact.
A snapshot is an append-only delta; a decision points to the preceding version.
"""

from __future__ import annotations

from copy import deepcopy
from math import dist, isfinite
from time import time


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
        return dict(center=center, size=size, margin=float(data.get("margin", 0.01)))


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
        self.entities = {}
        self.boxes = {}
        self.owners = {}
        self._removed = {}
        self._written = set()
        self._inferred = set()
        self._holds = {}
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
        self._introduced = False
        self.guards = {}

    def entity(self, name):
        if name not in self.entities:
            self.entities[name] = f"O{len(self.entities) + 1}"
        return self.entities[name]

    def _write(self, kind, changes, *, call=None, observed=None, **data):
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

    def watched_arms(self):
        """Watch a positive closure even before the actor has fitted a payload.

        This supplies no permission and does not affect planning or IK.
        """
        return {
            arm
            for arm, hold in self._holds.items()
            if hold.get("closure_stop") and hold["status"] != "releasing"
        }

    def projected_geometry(self, version):
        """Finish the pending locate transaction before the ledger publishes it."""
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
            events=self._events,
            snapshots=self._changes,
            decisions=self._decisions,
        )

    def begin_cell(self):
        self._reads.clear()
        self._historical_reads.clear()
        self._notices.clear()

    def _end_edits(self):
        self._removed.clear()
        self._written.clear()

    def _resolve_edits(self):
        # The hints never change collision permission, attachment or measured pose.
        if self._removed and self._written:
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
        refs = set()
        historical = set(self._historical_reads)
        active = {fact["relation_id"] for fact in self._facts.values()}
        for version, relation in self._reads:
            if relation in active:
                refs.add(relation)
            else:
                historical.add((version, relation))
        for key, fact in self._facts.items():
            if key.startswith(
                ("proxy/", "load/", "holds/", "owner/", "guard/", "support/", "boundary/")
            ) or (target and fact.get("entity") == self.entities.get(target)):
                refs.add(fact["relation_id"])
        self._decisions.append(
            dict(
                decision_id=f"D{record.index}",
                call_index=record.index,
                cell=cell,
                milestone_id=mid,
                assignments=dict(milestones or {}),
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
            subjects.add(self.owners.get(target) or self.entities.get(target))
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

    def notice(self):
        if self._notices:
            return dict(snapshot_id=self.version, updates=list(self._notices.values())[:3])

    def _check_center(self, name):
        oid = self.entities.get(name)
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
        error = (fact.get("error_mm") or 0.0) / 1000
        if dist(box["center"][:2], fact["center"][:2]) > max(0.005, error + box["margin"]):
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
        oid = self.entities[name]
        if self.guards.pop(name, None):
            changes["guard/" + name] = None
        if box.pop("recheck_offset", None) is not None or "boundary/" + name in self._facts:
            changes["boundary/" + name] = None
        if (
            name in self._inferred
            or self.owners.get(name) != oid
            or sum(owner == oid for owner in self.owners.values()) != 1
            or any(h["entity"] == oid for h in self._holds.values())
        ):
            return
        # A candidate cannot erase an unresolved multi-view conflict.
        for key in ("position/" + oid, "candidate/" + oid):
            fact = changes.get(key, self._facts.get(key))
            if fact and fact["status"] == "unconfirmed":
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

    def _scene(self, record):
        k = record.kwargs
        op = k.get("op")
        if op == "scene":
            return
        arm, name = k.get("arm"), k.get("name")
        changes = {}
        if op == "protect" and name:
            box = _box(record.summary.get("registered_box") or k)
            if not box:
                return
            oid = self.entity(name)
            self.boxes[name] = box
            self.owners.setdefault(name, oid)
            if self._removed:
                self._written.add(name)
            changes["proxy/" + name] = dict(entity=self.owners[name], status="estimated", **box)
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
            self._notices.pop(owner, None)
        elif op in ("payload", "clear_payload") and arm:
            self._end_edits()
            hold = self._holds.get(arm, {})
            changes["load/" + arm] = (
                dict(
                    entity=hold.get("entity"),
                    cycle=hold.get("cycle"),
                    size=k.get("size"),
                    offset=k.get("offset"),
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
                self._notices["registration"] = (
                    "Custom fit: robo.memory(name, center_xyz=xyz, step=step, cameras=[...], "
                    "error_mm=err). Bind box parts with proxies=[...]. For a transport chain use "
                    "robo.preview_transport(name, arm, gap_mm=..., approach=..., carry=..., "
                    "retreat=..., next_approach=...) with preview_routes segments. Geometry only."
                )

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
        changes = {}
        for p in proxies:
            self._inferred.discard(p)
            self.owners[p] = oid
            changes["owner/" + p] = dict(entity=oid, status="declared")
        if center:
            changes["candidate/" + oid] = dict(
                entity=oid, center=center, status="candidate", cameras=list(cameras), error_mm=error
            )
        for proxy in sorted(set(proxies).union([name])):
            self._reconcile(proxy, changes)
        self._write("registration", changes)
        self._check_center(name)
        return self.read(name)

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
        oid = self.entities.get(name)
        subset = {}
        for key, fact in facts.items():
            owner = facts.get("owner/" + key[6:]) if key.startswith("proxy/") else None
            if oid and (owner or fact).get("entity") == oid:
                subset[key] = deepcopy(fact)
        reads = self._reads if version is None else self._historical_reads
        reads.update((version or self.version, v["relation_id"]) for v in subset.values())
        return dict(
            snapshot_id=version or self.version, object_id=oid if subset else None, facts=subset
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
        if not valid:
            # Losing the view is not evidence that the old obstruction has gone.
            # Preserve the last bounds for collision checking only, not for grasping.
            prior = self._facts.get("position/" + oid, {})
            bounded = prior if prior.get("status") == "measured" else prior.get("prior_bounds")
            if bounded:
                fact["prior_bounds"] = bounded
        if valid:
            actual = data.get("slide_proxy") or {}
            proxy = actual.get("name")
            if proxy in self.boxes and (box := _box(actual)):
                self.boxes[proxy] = box
                changes["proxy/" + proxy] = dict(
                    entity=self.owners[proxy], status="observed_motion", **box
                )
            if "candidate/" + oid in self._facts:
                changes["candidate/" + oid] = None
            self._reconcile(name, changes)
        self._write("locate", changes, call=record.index, observed=observed, source_step=step)
        self._check_center(name)

    def _invalidate(self, oid, changes, reason):
        if not oid:
            return
        for prefix in ("position/", "candidate/", "orientation/"):
            key = prefix + oid
            if key in self._facts and self._facts[key]["status"] != "needs_review":
                changes[key] = dict(
                    entity=oid,
                    status="needs_review",
                    reason=reason,
                    previous=self._facts[key]["relation_id"],
                )
        self._notices.pop(oid, None)
        for name, box in self.boxes.items():
            if self.entities.get(name) == oid and box.pop("recheck_offset", None) is not None:
                changes["boundary/" + name] = None
        for name in list(self.guards):
            if self.entities.get(name) == oid:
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
        hold = self._holds.pop(arm, None)
        if hold:
            changes = {"holds/" + arm: None, "load/" + arm: None, "support/" + arm: None}
            self._invalidate(hold["entity"], changes, "loss")
            event = self._write("confirmed_empty", changes, arm=arm, review_step=step)
            self._risk(hold["mid"], "grasp lost", event, hold["entity"])

    def _motion(self, record):
        s, k = record.summary, record.kwargs
        self.step = s.get("step") if type(s.get("step")) is int else self.step
        if record.env_steps == 0 or (record.env_steps is None and s.get("steps_used") == 0):
            return
        self._end_edits()
        self.physical_epoch += 1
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
        changes, risks = {}, []
        alerts = set(s.get("grasp_alerts") or {}) | set(s.get("grasp_changes") or {})
        for arm in ("left", "right"):
            spec = (
                k.get(arm, {}) if record.tool == "move_both" else k if k.get("arm") == arm else {}
            )
            out = (s.get("arms") or {}).get(arm, {})
            hand_mid = owners.get(arm, mid)
            name = contact.get("obstacle") if contact.get("arm") == arm else None
            oid = self.owners.get(name) if name not in self._inferred else None
            if spec.get("gripper") == 1 and name:
                self._disturb(name, changes)
            new_close = arm not in self._holds or record.tool == "grip" or "xyz" not in spec
            holding = out.get("holding", s.get("holding"))
            interrupted = s.get("blocked") or s.get("truncated") or s.get("reached") is False
            if (
                spec.get("gripper") == 1
                and new_close
                and record.ok
                and not out.get("blocked")
                and holding is not False
                and (not interrupted or holding is True)
            ):
                if handoff.get("stage") == "close":
                    giver = "left" if arm == "right" else "right"
                    oid = self._holds.get(giver, {}).get("entity")
                self._cycle += 1
                self._holds[arm] = dict(
                    entity=oid,
                    cycle=self._cycle,
                    mid=hand_mid,
                    status="assumed",
                    start=self.step,
                    closure_stop=holding is True,
                )
                changes["holds/" + arm] = self._holds[arm].copy()
            hold = self._holds.get(arm)
            if arm in alerts or (hold and not record.ok):
                cause = "possible grip change" if record.ok else "motion result unknown"
                owner = hold["mid"] if hold and hold["mid"] is not None else hand_mid
                risks.append((owner, cause, hold.get("entity") if hold else oid))
                if hold:
                    hold["status"] = "needs_review"
                    changes["holds/" + arm] = hold.copy()
                    changes["load/" + arm] = dict(
                        entity=hold["entity"], status="needs_review", cycle=hold["cycle"]
                    )
                self._notices[arm] = dict(
                    arm=arm,
                    next="Check grip and orientation before transport. Renew contact measurements.",
                )
            if hold:
                repositioned = record.tool in ("insert", "home") and k.get("arm") in (arm, "both")
                if ("xyz" in spec or spec.get("gripper") or repositioned) and record.ok:
                    self._handled_object(hand_mid, hold["entity"])
                if (
                    "xyz" in spec
                    or arm in alerts
                    or spec.get("gripper")
                    or repositioned
                    or not record.ok
                ):
                    self._invalidate(hold["entity"], changes, "held object moved or grip changed")
                if spec.get("gripper") == -1 and record.ok:
                    hold["status"] = "releasing"
                    changes["holds/" + arm] = hold.copy()
                opening = out.get("opening", s.get("opening") if k.get("arm") == arm else None)
                if (
                    hold["status"] == "releasing"
                    and isinstance(opening, int | float)
                    and opening >= 0.97
                ):
                    self._holds.pop(arm, None)
                    changes["holds/" + arm] = None
                    changes["load/" + arm] = None
                    changes["support/" + arm] = None
            if not alerts and (
                out.get("blocked") or (spec and (s.get("blocked") or not record.ok))
            ):
                self._invalidate(oid, changes, "obstructed approach")
                risks.append((hand_mid, "obstructed motion", hold.get("entity") if hold else oid))
        if handoff.get("stage") in ("close", "release"):
            receiver = handoff.get("receiver")
            subject = self._holds.get(receiver, {}).get("entity")
            self._handled_object(owners.get(receiver, mid), subject)
            risks.append((mid, "handoff", subject))
        slide = s.get("slide") or {}
        if slide.get("object"):
            name = slide["object"]
            self._disturb(name, changes)
            oid = (
                self.entity(name)
                if name in self._inferred
                else self.owners.get(name) or self.entity(name)
            )
            self._invalidate(oid, changes, "slide")
            self._handled_object(mid, oid)
            if slide.get("status") == "followed" and _vec(slide.get("center")):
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
            else:
                risks.append((mid, "slide not confirmed", oid))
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
                self._write(
                    record.tool,
                    {},
                    call=record.index,
                    measurement={
                        key: deepcopy(data[key])
                        for key in (
                            "arm",
                            "step",
                            "status",
                            "purpose",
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
