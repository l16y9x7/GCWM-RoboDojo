"""Bound read-only route exploration within one agent Python call."""

from collections import Counter
from copy import deepcopy
from keyword import iskeyword


def preview_passed(result):
    """Older backends only report whether a path is feasible."""
    return result.get("feasible") is True and result.get("predicted_reached", True) is True


def transfer_giver(segment):
    """Only an explicit receiving grasp on a stationary peer's load is a candidate."""
    contact = segment.get("contact")
    if not isinstance(contact, dict) or contact.get("body") != "gripper":
        return None
    receiver = contact.get("arm")
    if receiver not in ("left", "right"):
        return None
    giver = "right" if receiver == "left" else "left"
    pose = segment.get(receiver, {})
    if (contact.get("obstacle") == giver + "_payload" and segment.get(giver, {}).get("hold")
            and "xyz" in pose and pose.get("grasp") and pose.get("gripper", 0) == 0):
        return giver
    return None


def transfer_plan_hint(giver):
    return (f"Optional full route for a registered load: robo.transfer('{giver}', 'plan', "
            "dict(name=obj, approach=a, held_span_mm=w, withdraw=giver_exit, carry=c, retreat=r), "
            "preview=True). Use preview_routes segments with explicit paths, receiver "
            "closed width w and destination pose in c.")


def receiver_clear(check):
    return check["within_2_mm"] and check["closure_clear"]


def withdrawal_call(option, row, output, namespace):
    """Reuse an already displayed option only through a live Python binding."""
    literal = repr(option)
    if literal in output["stdout"] or literal in output.get("value", ""):
        current = row.get("withdrawal_option")
        if type(current) is dict and repr(current) == literal:
            for name, value in namespace.items():
                if type(name) is not str or not name.isidentifier() or iskeyword(name):
                    continue
                if value is current:
                    return f"robo.move_both(**{name})"
                if value is row:
                    return f"robo.move_both(**{name}['withdrawal_option'])"
                rows = value.get("routes") if type(value) is dict else value
                if type(rows) is list and len(rows) <= 4:
                    for index, item in enumerate(rows):
                        if item is row:
                            source = name if rows is value else f"{name}['routes']"
                            return f"robo.move_both(**{source}[{index}]['withdrawal_option'])"
    # The policy can discard, overwrite or mutate the preview before returning.
    return f"robo.move_both(**{literal})"


class PreviewSearchStopped(BaseException):
    """Hand control back to the actor before dispatching another preview."""


class PreviewSearch:
    MAX_CANDIDATES = 32
    MAX_SECONDS = 45.0
    MAX_SAME_BLOCKER = 12

    def __init__(self, *, lite_mode=False):
        self.lite_mode = lite_mode
        self.checked = 0
        self.diagnostics = []
        self.seconds = 0.0
        self.stopped = None
        self.scope = None
        self.only_blocked = True
        self.grasp_attempts = []
        self.grasp_context = None
        self.transport_failure = None
        self.transport_passed = False
        self.transport_checks = []
        self.transport_solution = None
        # Per-cell planning notes survive unprotecting the pickup in this cell.
        self.goal_previews = {}
        self.goal_epoch = None
        # A rendered candidate outlives the mutable "last attempt per arm" notes.
        self.forecasts = {}
        self.placement_checks = {}
        self.transport_height_checked = False
        self.route_advice = None
        self.detour_checked = False
        self.goal_probes = set()
        self.wrist_probed = False
        self.wrist_option = None
        self.single_transport = False
        self.handoff_hint = None
        self.handoff_object = None
        self.handoff_giver = None
        self.transfer_check = None
        self.pace_option = None
        self.explicit_grasp_search = False
        self.blockers = Counter()
        self.layout_blockers = Counter()
        self.last_failure = None
        self.feasible_route = None
        self.pair_draft = None
        self.feasible_skill = None
        self.withdrawals_checked = set()
        self.withdrawal = None
        self.slide_checked = False
        self.slide_goal = None
        self.slide_setup = None
        self.slide_pause = None
        self.fit_note = None
        self.fit_probed = False
        self.fit_points = set()
        self.fit_draft = None

    def at_endpoint(self, memory):
        """Scope automatic placement advice to the observed physical endpoint."""
        endpoint = memory.physical_epoch, memory.step
        if endpoint != self.goal_epoch:
            self.goal_previews.clear()
            self.goal_epoch = endpoint
        return endpoint

    def bind_forecast(self, label, memory, caption, *, automatic=True, note=None, route=None):
        self.forecasts[label] = dict(endpoint=self.at_endpoint(memory), caption=caption,
                                     automatic=automatic, note=deepcopy(note), route=route)

    def resolve_placement(self, name, arm):
        """A passing alternative supersedes an automatic illustration for this load only."""
        self.goal_previews.pop((name, arm), None)
        for item in self.forecasts.values():
            note = item["note"]
            if item["automatic"] and note and (note["object"], note["arm"]) == (name, arm):
                item["resolved"] = True

    def delivery(self, memory, requested, result):
        """Bind each overlay to its own numbers, even if later searches changed the summary."""
        endpoint = self.at_endpoint(memory)
        images, contexts, notes = [], {}, []
        for label, camera, pixels in requested:
            item = self.forecasts.get(label)
            if item is not None:
                stale = item["endpoint"] != endpoint
                replaced = item["route"] is not None and item["route"] is not self.route_advice
                if replaced or item.get("resolved") or (stale and item["automatic"]):
                    continue
                prefix = "Historical, before motion. " if stale else ""
                contexts[label] = dict(forecast=prefix + item["caption"], automatic=item["automatic"])
                if not stale and item["note"]:
                    notes.append(item["note"])
            images.append((label, camera, pixels))
        if "episode_finished" not in result:
            shown = str(result.get("stdout", "")) + str(result.get("value", ""))
            notes.extend(note for note in self.goal_previews.values() if note not in notes)
            visible = [note for note in notes if repr(note) not in shown]
            if visible:
                result["goal_preview"] = deepcopy(visible)
        return images, contexts

    def clear_handoff_hint(self, name, giver):
        """A comparison for another object or arm cannot resolve this suggestion."""
        if (self.handoff_object, self.handoff_giver) == (name, giver):
            self.handoff_object = self.handoff_giver = self.handoff_hint = None

    def note_scope(self, scope, results):
        """Only a single identifiable goal with no usable route counts as stalled."""
        if self.scope is not None and self.scope != scope:
            self.only_blocked = False
        self.scope = scope
        if not results or any(preview_passed(row) or type(row.get("feasible")) is not bool for row in results):
            self.only_blocked = False

    def geometry_changed(self):
        """Earlier routes and collisions no longer describe the current pose/scene."""
        self.diagnostics.clear()
        self.transport_height_checked = False
        self.route_advice = None
        self.detour_checked = False
        self.grasp_attempts.clear()
        self.grasp_context = None
        self.transport_failure = None
        self.transport_passed = False
        self.transport_checks.clear()
        self.transport_solution = None
        self.wrist_option = None
        self.transfer_check = None
        # Keep the cell's conditional handoff advice. Only the route and
        # its timing depend on the old pose.
        self.pace_option = None
        self.explicit_grasp_search = False
        self.blockers.clear()
        self.layout_blockers.clear()
        self.last_failure = None
        self.feasible_route = None
        self.pair_draft = None
        self.feasible_skill = None
        self.withdrawals_checked.clear()
        self.withdrawal = None
        self.slide_setup = None
        self.slide_pause = None
        self.fit_points.clear()
        self.fit_draft = None

    def remaining(self, *, layout=False):
        """Optional alternatives must not take the caller through a search stop."""
        blockers = self.layout_blockers if layout else self.blockers
        if (self.stopped or self.seconds >= self.MAX_SECONDS
                or max(blockers.values(), default=0) >= self.MAX_SAME_BLOCKER):
            return 0
        return self.MAX_CANDIDATES - self.checked

    def before(self, count, *, layout=False):
        if self.stopped:
            raise PreviewSearchStopped()
        blockers = self.layout_blockers if layout else self.blockers
        # A frequent obstacle does not make the caller's next route infeasible.
        # Keep bounding speculative work via remaining() and the per-cell budget.
        if not self.lite_mode and max(blockers.values(), default=0) >= self.MAX_SAME_BLOCKER:
            reason = "repeated_collision"
        elif self.checked + count > self.MAX_CANDIDATES:
            reason = "candidate_limit"
        elif self.seconds >= self.MAX_SECONDS:
            reason = "preview_time_limit"
        else:
            self.checked += count
            return

        self.stopped = {
            "reason": reason, "candidates_checked": self.checked,
            "preview_seconds": round(self.seconds, 2),
            "blockers": [dict(arm=arm, body=body, obstacle=obstacle, count=n)
                         for (arm, body, obstacle), n in blockers.most_common(3)],
            "next": "Change the blocked approach, contact or hand roles, or inspect the obstruction from another view.",
        }
        if self.last_failure:
            self.stopped["last_failure"] = self.last_failure
        if self.feasible_route is not None:
            self.stopped["feasible_route"] = self.feasible_route
            self.stopped["next"] = (
                "A route passed from the current pose. If it fits the intended contact, use its next segment "
                "and check the result. Otherwise change the approach or inspect the obstruction."
            )
        elif self.feasible_skill:
            self.stopped["feasible_skill"] = self.feasible_skill
            self.stopped["next"] = (
                f"A {self.feasible_skill} preview passed. If it meets the goal, continue with that "
                "skill and its contact checks. Otherwise revise the approach."
            )
        elif self.last_failure and self.last_failure.get("predicted_reached") is False:
            self.stopped["next"] = (
                "Adjust the pose or approach to meet both tolerances, then preview again."
            )
        raise PreviewSearchStopped()

    def count_collisions(self, results, *, layout=False):
        blockers = self.layout_blockers if layout else self.blockers
        for result in results:
            if preview_passed(result):
                continue
            collision = result.get("collision") or {}
            key = tuple(collision.get(k) for k in ("arm", "body", "obstacle"))
            if all(isinstance(v, str) and v for v in key):
                blockers[key] += 1

    def note_pace(self, result, source):
        option = result.get("pace_option")
        if (option and preview_passed(result)
                and option["saved_targets"] > (self.pace_option or {}).get("saved_targets", 0)):
            self.pace_option = dict(option, source=source)

    def note_receiver(self, giver, result, **source):
        # A caller may keep only the ordinary feasibility flag, or print
        # nothing. Surface at most one receiving endpoint per Python call.
        previous = self.transfer_check or {}
        check = result.get("transfer_check") if preview_passed(result) else None
        if not check:
            if previous:
                return
            self.transfer_check = dict(next="If handing off, receiver entry needs ≤2 mm error "
                                       "and a clear closing sweep. " + transfer_plan_hint(giver))
            return
        if "preview_number" in previous and (receiver_clear(previous) or not receiver_clear(check)):
            return
        hint = transfer_plan_hint(giver)
        if check.get("path") in ("auto", "joint"):
            hint = (f"To reuse this approach in transfer, specify path={check['path']!r} "
                    "(transfer defaults to 'line'). " + hint)
        self.transfer_check = dict(check, **source, next=hint)

    def receiver_advice(self, printed):
        check = self.transfer_check
        if not check or check["next"] in printed:
            return None
        fields = {k: v for k, v in check.items() if k not in ("next", "preview_number", "source")}
        if fields and repr(fields) in printed:
            return dict(next=check["next"])
        return check

    def record(self, results, routes, submitted, skill):
        self.count_collisions(results)
        for index, result in enumerate(results):
            if not skill and routes[index] and (giver := transfer_giver(routes[index][-1])):
                self.note_receiver(giver, result, preview_number=self.checked - len(results) + index + 1)
            if not skill and self.pair_draft is None and self.feasible_route is None:
                segment = routes[index][0]
                if all("xyz" in segment.get(side, {}) for side in ("left", "right")):
                    self.pair_draft = deepcopy(segment)
            if preview_passed(result):
                if not skill:
                    self.note_pace(result, f"preview {self.checked - len(results) + index + 1}")
                if skill == "withdrawal":
                    # An optional exit has separate, revocable evidence. Never echo
                    # it as a submitted route (or a public skill) on a budget stop.
                    continue
                if skill:
                    self.feasible_skill = skill
                elif self.feasible_route is None:
                    self.feasible_route = deepcopy(routes[index])
                    # Keep the model's mm unit while using validated, serializable poses.
                    for segment, source in zip(self.feasible_route, submitted[index]):
                        for arm in ("left", "right"):
                            for field in ("entry_gap_mm", "gap_mm"):
                                if source[arm].get(field) is not None:
                                    segment[arm].pop("opening", None)
                                    segment[arm][field] = float(source[arm][field])
                                    break
                continue
            self.last_failure = {
                k: deepcopy(result[k]) for k in ("failed_segment", "reason", "collision", "grasp_constraints")
                if k in result
            }
            if result.get("feasible") and result.get("predicted_reached") is False:
                self.last_failure["predicted_reached"] = False
