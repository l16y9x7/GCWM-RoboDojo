"""Compare complete transports to the same rigid-object goal, without moving either hand."""

import math
from copy import deepcopy
from itertools import chain, islice, zip_longest

import numpy as np

from .grasp_geometry import _PAD_HALF_Z_MM, _PAD_X_MM, _number, normalize_grasp
from .gripper import MAX_GAP_MM
from .hosts import robodojo_kinematics as kin
from .hosts.robodojo_scene import box_axes, world_size
from .hosts.robodojo_tools import batch_ik
from .robodojo import MOVE_TOL_MM, _floats
from .transport_search import _coverage, _goal, placement_rank


MODES = ("direct", "transfer", "stage")
GUIDE = ("direct = original hand to goal. transfer = receiver takes the load in air. "
         "stage = set down on the table, withdraw, then regrasp with the other hand.")
INVITE = ("Compare robo.solve_transport(**final_plan, receiver_grasp_zone=zone). "
          "Use a direct preview_transport plan with lift, final placement and retreat. "
          "Optional zone = dict(contacts=[p,q], error_mm=e) at a second grasp site "
          "before pickup (world m). " + GUIDE)


class _TransportResult(dict):
    """Summarize the route catalogue on print, not on indexing or JSON export."""

    def __repr__(self):
        if not self.get("plans"):
            return super().__repr__()
        names = ", ".join(self["plans"])
        return repr({**self, "plans": f"{names}. Full kwargs: result['plans'][mode]."})


def _sites(zone, grasp):
    """Return independent source-frame contact pairs. Never use a guard as a grasp."""
    if zone is None:
        if not grasp or "surface_mm" not in grasp:
            return []
        # A measured strip specifies the same opposing faces from near to far.
        face = grasp["surface_mm"]
        axis = np.asarray(face["along"]) / 1000
        inset = (_PAD_HALF_Z_MM + grasp["error_mm"]) * .001
        if np.linalg.norm(axis) <= 2 * inset:
            return []
        points = np.asarray(grasp["contacts"]) + axis * (1 - inset / np.linalg.norm(axis))
        zone = dict(contacts=points.tolist(), error_mm=grasp["error_mm"], width_mm=grasp["width_mm"])
    if not isinstance(zone, dict):
        raise ValueError("receiver_grasp_zone needs contacts=[p,q] or a measured axis and width_mm")
    if "axis" in zone:
        if (set(zone) != {"axis", "width_mm", "error_mm"}
                or not isinstance(zone["axis"], (tuple, list, np.ndarray)) or len(zone["axis"]) != 2):
            raise ValueError("Use axis=[start,end] of a uniform horizontal section, width_mm, error_mm")
        a, b = (np.array(_floats(p, 3, "axis")) for p in zone["axis"])
        perpendicular = np.cross(b - a, [0, 0, 1])
        length = np.linalg.norm(perpendicular)
        error = _number(zone["error_mm"], "error_mm")
        width = _number(zone["width_mm"], "width_mm")
        if abs(a[2] - b[2]) > 1e-6 or length < 1e-6 or width <= 2 * error or error < 0:
            raise ValueError("Use a measured horizontal section with width_mm > 2 * error_mm")
        inset = (_PAD_HALF_Z_MM + error) * .001 / length
        if inset > .5:
            return []
        half = perpendicular / length * width / 2000
        centers = [a + t*(b-a) for t in dict.fromkeys((inset, 1-inset, .5))]
        if grasp:
            pickup = np.mean(grasp["contacts"], axis=0)
            centers.sort(key=lambda p: -np.linalg.norm(p - pickup))
        return [dict(contacts=[(p-half).tolist(), (p+half).tolist()], width_mm=width, error_mm=error)
                for p in centers]
    if not {"contacts", "error_mm"} <= zone.keys() <= {"contacts", "error_mm", "width_mm"}:
        raise ValueError("Use contacts=[p,q], error_mm and optional width_mm at the second grasp site")
    pair = normalize_grasp({"width_mm": 1., **zone})
    span = math.dist(*pair["contacts"]) * 1000
    if span <= 2 * pair["error_mm"]:
        raise ValueError("Receiver contacts must be distinguishable")
    pair["width_mm"] = max(span, pair["width_mm"]) if "width_mm" in zone else span
    return [pair]


def _wrist(r, pose):
    return kin.requested_orientation(r, *(pose.get(k) for k in ("pitch", "yaw", "roll")))[0]


def _leg(side, xyz, rot, *, touch=None, **kwargs):
    p, y, r = kin.angles(rot)
    cmd = dict(left=dict(hold=True), right=dict(hold=True))
    cmd[side] = dict(xyz=xyz.tolist(), pitch=p, yaw=y, roll=r, **kwargs)
    if touch:
        body, obstacle, start = touch
        cmd["contact"] = dict(arm=side, body=body, obstacle=obstacle, start=start)
    return cmd


def _receiver_rotation(axis, outward, tilt, reverse):
    # The wrist can move around the closing line without changing the two marks.
    jaw = axis / np.linalg.norm(axis)
    down = np.array([0., 0., -1.])
    pointing = down - jaw * (down @ jaw)
    if np.linalg.norm(pointing) < .01:
        pointing = np.array([0., 1., 0.]) - jaw * jaw[1]
    pointing /= np.linalg.norm(pointing)
    if jaw[0] > 0:
        jaw = -jaw
    if reverse:
        jaw = -jaw
    tangent = np.cross(jaw, pointing)
    sign = -1 if tangent @ outward > 0 else 1
    pointing = pointing * math.cos(tilt) + sign * tangent * math.sin(tilt)
    return np.column_stack((pointing, jaw, np.cross(pointing, jaw)))


def _hand(tcp, rotation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = tcp - rotation[:, 0] * kin.TCP_OFFSET
    return pose


def _crowded(give, give_r, take, take_r):
    """Nominal endpoint screen only. Every surviving sweep is checked by the host."""
    a, b = _hand(give, give_r), _hand(take, take_r)
    wrist = np.array([kin.WRIST_RADIUS_M])
    if np.linalg.norm(a[:3, 3] - b[:3, 3]) < 2 * kin.WRIST_RADIUS_M:
        return True
    fingers = kin._hand_boxes((0., 0.))
    return (kin._arm_hits_hand((a[None, :3, 3], wrist), b, fingers)
            or kin._arm_hits_hand((b[None, :3, 3], wrist), a, fingers)
            or kin._hands_overlap(a, fingers, b, fingers))


def _route(context, site, mode, index):
    """Sample both wrists and the support pose. Recompute TCPs from the receiver's offset."""
    plan, source, pickup, gr, goal, turn = context
    giver = plan["arm"]
    peer = "right" if giver == "left" else "left"
    name = plan["name"]
    air = mode == "transfer"
    center = np.asarray(source["center"])
    axes = box_axes(source)
    padded_half = np.asarray(source["size"]) / 2 + source["margin"]
    points = np.asarray(site["contacts"])
    midpoint = points.mean(axis=0)
    gap = math.dist(*points) * 1000
    error = site["error_mm"]
    if gap <= 2 * error or site["width_mm"] + 2 * error > MAX_GAP_MM:
        return
    # Fingers need disjoint pad locations in air. Use the original site only
    # after a supported release. Collisions are always checked along the path.
    base, dest = (np.asarray(kin.BASES[arm][0]) for arm in (giver, peer))
    shared = (base + dest) / 2
    delta = midpoint - pickup
    across = dest - base
    angle = (math.atan2(across[1], across[0]) - math.atan2(delta[1], delta[0])
             if np.linalg.norm(delta[:2]) > .01 else 0.)
    # Prefer keeping the giver's orientation when the two sites are already ordered.
    upright = np.eye(3)
    align = kin._rot_z(angle)
    turns = [upright, align] if delta @ across >= 0 else [align, upright]
    if not air and turn[2, 2] > .99999:
        turns = [turn, upright]
    yaw_change, backoff, tilt, flip = (
        (0, .19, 0, False), (1, .16, 0, True), (0, .24, 55, False),
        (1, .21, 60, True), (0, .16, 65, False), (1, .16, 50, False),
        (0, .27, 60, True), (1, .19, 0, False), (0, .16, 0, True),
        (1, .28, 30, False), (0, .20, 70, True), (1, .22, 72, False),
    )[index]
    swap = turns[yaw_change]
    if not air and index in (2, 3) and np.linalg.norm(gr[:2, 0]) > .01:
        # A tilted wrist pointing back towards its own base often cannot
        # extend into the shared area. Turn the part on the horizontal
        # plane so the giver points across the table at set-down.
        swap = kin._rot_z(math.atan2(across[1], across[0]) - math.atan2(gr[1, 0], gr[0, 0]))
        backoff, tilt = .16, 0
    reach = swap.T @ across
    same = not air and site == plan["approach"][-1][giver].get("grasp")
    recv = gr if same else _receiver_rotation(points[1]-points[0], reach, math.radians(tilt), flip)
    if same and index in (2, 3) and np.linalg.norm(gr[:2, 0]) > .01:
        # Approach the vacated site from the other base. Recalculate the
        # TCP about the measured marks when reversing the direction.
        recv = kin._rot_z(math.pi) @ gr
        same = False
    # For nearby contact sites, opposed sloping wrists can clear each
    # other even when two vertical forearms cannot fit side by side.
    opposing = air and index < 4 and np.linalg.norm(delta) < 2 * kin.WRIST_RADIUS_M
    if opposing:
        heading = math.degrees(math.atan2(across[1], across[0])) - 90
        heading += (-30, 30, 0, 0)[index] * np.sign(across[0])
        swap = kin.orientation(60, heading, 0) @ gr.T
        recv = swap.T @ kin.orientation(60 if index < 3 else 45, heading+180, 0)
    elif air and tilt and index not in (4, 6):
        # Split the angle between pointing axes across both wrists. Only the
        # intermediate pose rotates. Both final frames are still set by turn.
        axis = np.cross(gr[:, 0], recv[:, 0])
        if np.linalg.norm(axis) > 1e-8:
            swap = swap @ kin._axis_angle(axis / np.linalg.norm(axis), -math.radians(tilt/2))
    # Keep a small depth margin where the physical tips would hit the table.
    depth = max(0., _PAD_X_MM[1]-error) * .0005
    offset = pickup - center if same else midpoint - center - recv[:, 0] * depth
    give_offset = swap @ (pickup - center)
    take_offset = swap @ offset
    exchange = shared.copy()
    exchange[0] -= (give_offset[0] + take_offset[0]) / 2
    exchange[1] += backoff
    exchange[2] += world_size(source)[2] / 2
    if opposing:
        # Centre both grasp sites in the common workspace, not the guard.
        exchange = shared + [0., kin.TCP_OFFSET, .13] - (give_offset + swap @ (midpoint-center)) / 2
    elif air:
        exchange[2] += .105 if index % 2 == 0 else .075
    else:
        extent = np.abs(swap @ axes) @ padded_half
        if any(not (bounds[0]+extent[k] <= exchange[k] <= bounds[1]-extent[k])
               for k, bounds in enumerate((kin.TABLE_X, kin.TABLE_Y))):
            return
    give, take = exchange + give_offset, exchange + take_offset
    give_r, take_r = swap @ gr, swap @ recv
    crowded = air and _crowded(give, give_r, take, take_r)
    if same and flip:
        recv = recv @ np.diag([1., -1., -1.])
        take_r = swap @ recv
    placed, end_r = goal + turn @ offset, turn @ recv
    up = np.array([0., 0., .10])
    # Keep the original lift and its support contact. Do not copy speculative
    # destination contacts onto a free flight or an unrelated object.
    first = plan["carry"][0]
    last = plan["carry"][-1]
    carry = [deepcopy(first)]
    if air:
        carry.append(_leg(giver, give, give_r))
    else:
        carry.extend([_leg(giver, give+up, give_r),
                      _leg(giver, give, give_r, path="line", touch=("payload", "table", .7))])
    away = give - give_r[:, 0] * .095
    retreat = [_leg(giver, away, give_r, path="line",
                    touch=("gripper", peer+"_payload" if air else name, 0.))]
    if opposing:
        retreat.append(_leg(giver, pickup+up, gr))
    elif not air:
        # Try a short lateral clearance without turning the wrist. Other
        # samples park the arm farther away for a wider receiving sweep.
        if index % 2 == 0:
            lateral = across / np.linalg.norm(across) * kin.WRIST_RADIUS_M
            retreat.append(_leg(giver, away-lateral, give_r))
        else:
            retreat.append(_leg(giver, base + np.array([0., .24, .175]), gr))
    target = giver+"_payload" if air else name
    grasp = dict(site, contacts=((points-center) @ swap.T + exchange).tolist())
    entry_gap = min(MAX_GAP_MM, site["width_mm"] + 2*error + 12)
    # The fingers enter the near face of the *rotated* load before their
    # centre reaches the grasp. Limit the contact declaration to that part
    # of the final straight segment and only this gripper/object pair.
    reach_depth = (np.abs(axes.T @ recv[:, 0]) @ padded_half + offset @ recv[:, 0]
                   + kin.TIP_OFFSET - kin.TCP_OFFSET + kin.IK_POS_TOL_M)
    run_in = max(kin.TCP_OFFSET if opposing else .085, reach_depth + .025)
    start = min(.85, max(0., 1 - (reach_depth + .010)/run_in))
    approach = [
        _leg(peer, take - take_r[:, 0]*run_in, take_r, gripper=-1, entry_gap_mm=entry_gap),
        _leg(peer, take, take_r, path="line", grasp=grasp, touch=("gripper", target, start)),
    ]
    after = []
    if not air:
        after.append(_leg(peer, take+up, take_r, path="line", touch=("payload", "table", 0.)))
    h = plan["carry"][-2][giver]["xyz"][2] - last[giver]["xyz"][2]
    after.append(_leg(peer, placed + np.array([0., 0., max(.08, h)]), end_r))
    opts = {k: last[giver][k] for k in ("position_tol_mm", "angle_tol_deg", "speed") if k in last[giver]}
    final = _leg(peer, placed, end_r, path="line", **opts)
    if last.get("contact"):
        final["contact"] = dict(last["contact"], arm=peer)
    after.append(final)
    exit_ = [_leg(peer, placed+up, end_r, path="line", touch=("gripper", name, 0.))]
    follow = dict(mode=mode, held_span_mm=gap, approach=approach, carry=after, retreat=exit_)
    return crowded, dict(plan, carry=carry, retreat=retreat, next_approach=follow)


def _context(plan, source, robot):
    arm = plan["arm"]
    pose = plan["approach"][-1][arm]
    if any(pose.get(key) is None for key in ("pitch", "yaw", "roll")):
        wrist = robot._latest_state().arm(arm)
        initial = kin.orientation(wrist.pitch, wrist.yaw, wrist.roll)
    else:
        initial = np.eye(3)
    for leg in plan["approach"]:
        initial = _wrist(initial, leg[arm])
    rotation = initial
    for leg in plan["carry"]:
        rotation = _wrist(rotation, leg[arm])
    turn = rotation @ initial.T
    pickup = np.asarray(pose["xyz"])
    end = plan["carry"][-1][arm]
    goal = np.asarray(end["xyz"]) + turn @ (np.asarray(source["center"]) - pickup)
    return plan, source, pickup, initial, goal, turn


def _candidates(context, sites, mode):
    fallback = []
    for i in range(12):
        for site in sites:
            draft = _route(context, site, mode, i)
            if draft:
                crowded, plan = draft
                if crowded:
                    fallback.append(plan)
                else:
                    yield mode, plan
    # A nominal wrist screen is a sort hint, not a replacement for the real
    # arm envelopes along the path. Keep a baseline even for tight objects.
    for plan in fallback[:1]:
        yield mode, plan


def _terminal_probe(arm, plan, joints):
    """Seed-only placement and exit IK. This cannot certify reach, contact or collision."""
    target = np.eye(4)
    for stage, segment in (("placement", plan["carry"][-1]), ("exit", plan["retreat"][0])):
        pose = segment[arm]
        if "xyz" not in pose or any(pose.get(k) is None for k in ("pitch", "yaw", "roll")):
            return
        target[:3, 3] = pose["xyz"]
        target[:3, :3] = _wrist(target[:3, :3], pose)
        end = kin.solve(arm, target, joints, iterations=32)
        if (not end.ok or end.collides or end.pos_err_m * 1000 > pose.get("position_tol_mm", MOVE_TOL_MM)
                or end.rot_err_deg > pose.get("angle_tol_deg", kin.IK_ROT_TOL_DEG)):
            return stage
        joints = end.q


def _screened(context, sites, mode, peer, robot):
    """Use the same limited sample. A seed miss goes last, never vetoes a full route."""
    candidates = list(islice(_candidates(context, sites, mode), 6))
    if len(candidates) > 1:
        joints = robot._latest_state().arm(peer).joints
        def order(item):
            miss = _terminal_probe(peer, item[1]["next_approach"], joints)
            return {None: 0, "exit": 1, "placement": 2}[miss]
        candidates.sort(key=order)
    yield from candidates


def summary(name, result):
    """A small, detached explanation even when Python only prints a Boolean."""
    modes = {}
    for mode, row in result["options"].items():
        modes[mode] = {k: row[k] for k in ("feasible", "paired_targets", "center_error_mm", "last_failure",
                                           "exchange_geometry_passed") if k in row}
        if mode == result["recommended"] and row.get("grasp_warnings"):
            modes[mode]["grasp_warnings"] = deepcopy(row["grasp_warnings"])
        if row.get("reason"):
            modes[mode]["reason"] = row["reason"][:155]
        if (row.get("receiver_grip") or {}).get("advice"):
            modes[mode]["sweep"] = "Check local width along the finger path."
    return dict(object=name, modes=GUIDE, geometry_only=True, options=modes,
                goal_center_xyz=list(result["goal_center_xyz"]),
                recommended=result["recommended"], next=result["next"])


def compare(robot, plan, *, receiver_grasp_zone, allow_transfer, allow_stage):
    """Compare complete chains. No candidate grants a closure or release."""
    arm, name = plan["arm"], plan["name"]
    if any(type(x) is not bool for x in (allow_transfer, allow_stage)):
        raise ValueError("allow_transfer and allow_stage must be bool")
    plan = deepcopy(plan)
    for key in ("approach", "carry", "retreat"):
        if not plan[key]:
            raise ValueError("Use a full direct plan through final placement and retreat, not a trial lift")
        plan[key] = list(robot._parse_route(plan[key])[1])
        if "xyz" not in plan[key][-1][arm]:
            raise ValueError(f"End {key} with a {arm} pose")
    if len(plan["carry"]) < 2:
        raise ValueError("Include the pickup lift and final placement in carry")
    grasp = plan["approach"][-1][arm].get("grasp")
    if grasp:
        grasp = normalize_grasp(grasp)
        plan["approach"][-1][arm]["grasp"] = grasp
    scene = robot.scene()
    if name not in scene["obstacles"]:
        raise ValueError("Protect the pickup object first")
    context = _context(plan, scene["obstacles"][name], robot)
    goal = context[4]
    options = {mode: dict(checked=0, feasible=None) for mode in MODES}
    output = dict(modes=GUIDE, options=options, recommended=None, geometry_only=True,
                  goal_center_xyz=goal.tolist(), grasp_verified=False, support_verified=False)
    plans = {}
    staged = {}
    budget = robot._ledger.preview_search
    peer = "left" if arm == "right" else "right"
    disabled = {}
    if not allow_stage:
        disabled["stage"] = "disabled"
    if not allow_transfer:
        disabled["transfer"] = "disabled"
    last = plan["carry"][-1]
    if (any(not leg[peer].get("hold") or "xyz" not in leg[arm] for leg in plan["carry"]+plan["retreat"])
            or (last.get("contact") and (last["contact"].get("arm") != arm
                                         or last["contact"].get("body") != "payload"))):
        disabled.update(transfer="paired route or special contact", stage="paired route or special contact")
    if peer in robot._transport_arms() or peer in scene.get("payloads", {}):
        disabled.update(transfer="receiver occupied", stage="receiver occupied")
    zones = _sites(receiver_grasp_zone, grasp)
    if not zones:
        disabled.setdefault("transfer", "Need a second grasp site in the source pose. Supply "
                             "receiver_grasp_zone=dict(contacts=[p,q], error_mm=e).")
    stage_sites = list(zones)
    if grasp and "surface_mm" not in grasp and not grasp.get("fingertip"):
        stage_sites.append(grasp)
    if not stage_sites:
        disabled.setdefault("stage", "Need grasp contacts to plan the second pickup.")
    for mode, why in disabled.items():
        options[mode]["reason"] = why
    extras = [_screened(context, sites, mode, peer, robot) for mode, sites in
              (("transfer", zones), ("stage", stage_sites)) if mode not in disabled]
    paired = (item for pair in zip_longest(*extras) for item in pair if item)
    target_tol = last[arm].get("position_tol_mm", MOVE_TOL_MM)
    with batch_ik(), robot._ledger.memory.transport_trials():
        for mode, candidate in chain([("direct", plan)], paired):
            row = options[mode]
            if row["checked"] >= 6 or (row["feasible"] and row["checked"] >= 3):
                continue
            if budget and budget.remaining(layout=True) <= 0:
                output["budget_limited"] = True
                break
            # A sized waypoint caches its approach fit. Keep only the chosen
            # plan's record, not the speculative attempts or a rejected goal.
            start = len(robot._preapproaches)
            try:
                report = robot.preview_transport(**candidate)
                entries = robot._preapproaches[start:]
            finally:
                del robot._preapproaches[start:]
            row["checked"] += 1
            if mode == "transfer" and any(s["stage"] == "retreat" for s in report.get("stages", ())):
                row["exchange_geometry_passed"] = True
            passed = report.get("feasible") and report.get("predicted_reached")
            if passed and mode != "direct" and not report.get("receiver_transport_checked"):
                passed = False
                report = dict(report, failed_stage="next_carry", reason="Incomplete receiver transport.")
            if passed:
                err = math.dist(report["predicted_box"]["center"], goal) * 1000
                if err > target_tol:
                    passed = False
                    report = dict(report, failed_stage="placement", reason=f"Predicted object offset {err:.2f} mm")
            if passed and placement_rank(round(err, 3), report["paired_targets"]) < placement_rank(
                    row.get("center_error_mm"), row.get("paired_targets", math.inf)):
                options[mode] = dict(feasible=True, checked=row["checked"],
                                     paired_targets=report["paired_targets"], center_error_mm=round(err, 3))
                if mode == "transfer":
                    options[mode]["exchange_geometry_passed"] = True
                for field in ("transfer_contact", "grasp_warnings", "receiver_grip", "sweep_warning"):
                    if field in report:
                        options[mode][field] = report[field]
                plans[mode] = candidate
                staged[mode] = entries
            elif not passed and not row["feasible"]:
                progress = len(report.get("stages", ())), report.get("failed_segment", 0)
                if progress >= row.get("_progress", (0, 0)):
                    row.update(feasible=False, _progress=progress, last_failure=report.get("failed_stage"),
                               reason=report.get("reason"))
                    if "failed_segment" in report:
                        row["failed_segment"] = report["failed_segment"]
                    else:
                        row.pop("failed_segment", None)
                    row.pop("collision", None)
                    if report.get("collision"):
                        row["collision"] = report["collision"]
            if mode == "direct" and report.get("failed_stage") in ("approach", "close"):
                for other in MODES[1:]:
                    options[other].setdefault("reason", "Shared pickup failed.")
                break
    for row in options.values():
        row.pop("_progress", None)
        if not row["checked"]:
            row.setdefault("reason", "Preview budget exhausted." if output.get("budget_limited")
                           else "No compatible contact pair in sampled sites.")
    best = min(plans, key=lambda k: placement_rank(options[k]["center_error_mm"],
                                                   options[k]["paired_targets"]), default=None)
    if best:
        robot._preapproaches.extend(staged[best])
    if robot._lite_mode and budget and options["direct"]["checked"]:
        # The direct plan describes the final object goal in all three modes.
        # Keep a failed comparison as evidence only.
        focus = robot._ledger._current_preview_scope()
        memory = robot._ledger.memory
        if memory._current is not None and budget.scope == focus:
            direct = dict(plan, object_name=name)
            if best:
                memory.remember_transport(direct, memory.boxes.get(name))
            chosen = dict(plans[best], object_name=name) if best else direct
            key, _ = _goal(chosen, memory.boxes.get(name), robot._last_state)
            scope = _coverage(chosen)
            row = options[best or "direct"]
            evidence = dict(failed_stage=row.get("last_failure"))
            if "failed_segment" in row:
                evidence["failed_segment"] = row["failed_segment"]
            if hit := row.get("collision"):
                evidence["obstacle"] = hit.get("obstacle")
            memory.note_delivery(chosen, (focus, name, arm, key, scope), scope, evidence, bool(best))
    if "transfer" in plans and "stage" in plans:
        output["transfer_saves_targets_vs_stage"] = (options["stage"]["paired_targets"]
                                                    - options["transfer"]["paired_targets"])
    advice = ("No complete route found in this sample. Compare another grasp or layout at the same goal."
              if not best else "plans[recommended] prioritizes center accuracy, then cost within IK precision. "
              "Verify grip, support and placement.")
    if "transfer" in plans:
        advice += " For air exchange use robo.transfer, verify receiver before release and update payload."
    output.update(recommended=best, next_move=deepcopy(plans[best]["approach"][0]) if best else None,
                  next=advice,
                  plans=plans)
    return _TransportResult(output) if robot._lite_mode else output
