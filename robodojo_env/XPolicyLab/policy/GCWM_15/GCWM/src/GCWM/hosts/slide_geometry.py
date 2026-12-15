"""Geometry of an object translated on its support during a Slide stroke."""

import numpy as np

from . import robodojo_kinematics as kin


def finger_gaps(arm, q, span, box, *, joint_feedback):
    """Signed gap per finger in metres, without the object's safety margin."""
    fingers = tuple(v[4:] for v in kin._hand_boxes(span, joint_feedback=joint_feedback))
    target = (np.array([box["center"]]), np.array([box["size"]]) / 2)
    gaps = kin._box_gaps(kin.fk(arm, q), fingers, np.eye(4), target)
    return gaps.reshape(2, -1).min(axis=1)


def finger_gap(arm, q, span, box, *, joint_feedback):
    """Closest signed finger gap in metres. Exclude the object's safety margin."""
    return float(finger_gaps(arm, q, span, box, joint_feedback=joint_feedback).min())


def long_contact_entry(arm, start, targets, span, box, limit, *, joint_feedback):
    """Detect an extended push hidden in the contact portion of a level approach.

    The declared contact fraction says when contact is allowed, not when the
    fingers actually reach the box. Check the remaining travel at the latter.
    """
    if not targets:
        return False
    initial = kin.fk(arm, start[arm])
    finish = kin.tcp(kin.fk(arm, targets[-1][arm]))
    direction = finish[:2] - kin.tcp(initial)[:2]
    length = np.linalg.norm(direction)
    if length <= limit:
        return False
    direction /= length
    fingers = tuple(v[4:] for v in kin._hand_boxes(span, joint_feedback=joint_feedback))
    target = (np.array([box["center"]]), np.array([box["size"]]) / 2)
    q = np.asarray(start[arm])
    previous = kin._box_gaps(initial, fingers, np.eye(4), target)
    for step in targets:
        end = np.asarray(step[arm])
        for sample in ((q + end) / 2, end):
            pose = kin.fk(arm, sample)
            remaining = (finish[:2] - kin.tcp(pose)[:2]) @ direction
            gaps = kin._box_gaps(pose, fingers, np.eye(4), target)
            # Exiting an existing contact or skimming along a face is not
            # penetration. Ignore tiny changes around a tangent.
            if remaining > limit and np.any((gaps < -kin.IK_POS_TOL_M) & (gaps < previous - 1e-6)):
                return True
            previous = gaps
        q = end
    return False


def _protected_hand(arm, q, span, box, joint_feedback):
    """Keep the palm, camera, wrist and any finger not already at the edge."""
    boxes = kin._hand_boxes(span, joint_feedback=joint_feedback)
    # A possible later gripper position cannot grant contact at the start.
    gaps = finger_gaps(arm, q, (span[0], span[0]), box, joint_feedback=joint_feedback)
    contact = gaps <= 0
    if not contact.any() and gaps.min() <= kin.IK_POS_TOL_M:
        contact[gaps.argmin()] = True
    sections = (len(boxes[0]) - 4) // 2
    keep = np.r_[np.ones(4, dtype=bool), np.repeat(~contact, sections)]
    return tuple(v[keep] for v in boxes)


def sweep_issue(arm, box, start, targets, spans, scene, *, joint_feedback, delta_xy=None):
    """Check the moving box against both arms on the same joint timeline.

    Follow the working TCP in XY. Layout comparisons can specify a hypothetical
    final shift, in which case distribute the endpoint correction over the path.
    The caller separately checks static obstacles, the table and hand motion.
    """
    other = "left" if arm == "right" else "right"
    working = _protected_hand(arm, start[arm], spans[arm], box, joint_feedback)
    hand = kin._hand_boxes(spans[other], joint_feedback=joint_feedback)
    # Reuse the payload transform and its larger rotational travel bound.
    loads = kin._SceneSweep({"payloads": scene.get("payloads", {})}, None, None, {})
    payload = loads.loads.get(other)
    center = np.array([box["center"]], dtype=float)
    half = np.array([box["size"]]) / 2 + box["margin"]
    world = np.eye(4)

    def tcp_xy(q):
        return kin.tcp(kin.fk(arm, q))[:2]

    origin = tcp_xy(start[arm])
    correction = np.zeros(2)
    if delta_xy is not None:
        correction = np.asarray(delta_xy) - (tcp_xy(targets[-1][arm]) - origin)
    extra_travel = np.linalg.norm(correction) / len(targets)

    def geometry(side, q):
        chain = kin.frames(side, q)
        return chain[-1], kin._arm_envelope(side, chain)

    def interval(a, b, da, db, progress, duration, bound, fixed):
        # Half the bound covers relative motion from this midpoint to either
        # end, even when the arm rotates or the two hands travel oppositely.
        am, bm = a + da / 2, b + db / 2
        t = progress + duration / 2
        working_pose, working_links = geometry(arm, am)
        current = center.copy()
        current[0, :2] += kin.tcp(working_pose)[:2] - origin + correction * t
        part = current, half
        pose, links = fixed or geometry(other, bm)
        gaps = {
            (arm, "arm"): kin._link_gaps(working_links, world, part)[0],
            (arm, "gripper"): kin._box_gaps(working_pose, working, world, part).min(),
            (other, "arm"): kin._link_gaps(links, world, part)[0],
            (other, "gripper"): kin._box_gaps(pose, hand, world, part).min(),
        }
        if payload:
            load_pose = loads.load_pose(other, pose)
            gaps[other, "payload"] = kin._box_gaps(load_pose, payload, world, part)[0, 0]
        side, body = min(gaps, key=gaps.get)
        gap = gaps[side, body]
        radius = bound / 2
        if gap > radius:
            return None
        if gap > 0 and radius > .0005:
            args = (da / 2, db / 2)
            return (interval(a, b, *args, progress, duration / 2, radius, fixed)
                    or interval(am, bm, *args, t, duration / 2, radius, fixed))
        name = next((n for n, obj in scene["obstacles"].items() if obj is box), "sliding object")
        clearance = float(gap if gap <= 0 else gap - radius) * 1000
        issue = kin.SceneConflict(
            f"Slide of {name!r} may hit {side} {body} at {t:.1%} of the stroke")
        issue.details = dict(arm=side, body=body, obstacle=name, path_progress=round(t, 5),
                             clearance_mm=round(clearance, 3), sliding=True)
        return issue

    a, b = np.asarray(start[arm]), np.asarray(start[other])
    for i, target in enumerate(targets):
        u, v = np.asarray(target[arm]), np.asarray(target[other])
        da, db = u - a, v - b
        # The object follows the TCP. A link of the same arm can still move
        # toward it, so include the faster of the two robot envelopes as well.
        travel = kin._REACH @ abs(da)
        bound = travel + extra_travel + max(travel, loads.reach[other] @ abs(db))
        fixed = geometry(other, b) if not np.any(db) else None
        issue = interval(a, b, da, db, i / len(targets), 1 / len(targets), bound, fixed)
        if issue:
            return issue
        a, b = u, v
    return None
