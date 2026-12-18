"""Frame-local alternatives for direct insertion. None of these grant motion."""

from dataclasses import dataclass, field

from .contact import InsertionCorridor


@dataclass
class InsertOptions:
    """One hand, one stationary grasp, one endpoint. Never carry permissions here."""

    stamp: tuple
    points: dict = field(default_factory=dict)
    active: str | None = None
    preview: InsertionCorridor | None = None
    missed_marks: set = field(default_factory=set)
    # An abandoned preview may still guard ordinary motion. Its virtual entry
    # must not be the target of a new feature's first visual check.
    detached: bool = False

    def select(self, feature):
        self.active = feature
        self.preview = None
        self.detached = True

    def repeated_miss(self, evidence, path):
        """Names are interchangeable only in a single, unpaired entry test."""
        rays = tuple(sorted((evidence.sources[k], rc) for k, rc in evidence.marks.items()))
        key = (tuple(path.entry), tuple(path.local_tip), path.tolerance, rays)
        seen = key in self.missed_marks
        self.missed_marks.add(key)
        return seen


def options(robot, arm, state):
    wrist = state.arm(arm)
    hold = robot._ledger.memory._holds.get(arm) or {}
    stamp = (state.step, robot._grasp_epoch(), hold.get("cycle"), wrist.gripper,
             tuple(wrist.tcp_pos), tuple(wrist.eef_quat))
    item = robot._insert_options.get(arm)
    if item is None or item.stamp != stamp:
        item = robot._insert_options[arm] = InsertOptions(stamp)
    return item


def can_switch(robot, arm):
    """Only switch a draft, never a physical fit, paired registration or a disputed hold."""
    if not robot._lite_mode or any(arm in group for group in (
        robot._insert_pairs, robot._alignment, robot._pair_references, robot._slipped_grasps,
        robot._release_supports, robot._pending_open, robot._withdrawals, robot._disputed_holds,
        robot._seat_disputes,
    )):
        return False
    check = robot._grasp_checks.get(arm)
    if check and check.releasing:
        return False
    old = robot._held_points.get(arm)
    if old is None:
        return True
    item = options(robot, arm, robot._latest_state())
    return not old.recheck and item.points.get(item.active) is old


def can_recheck_depth(robot, arm, wrist, old, new):
    """Allow a fresh check of the same opening, including a continuation in place."""
    if not old.same_entry(new):
        return False
    if any(arm in group for group in (robot._disputed_holds, robot._pending_open,
                                      robot._withdrawals, robot._seat_disputes)):
        return False
    registration = robot._held_points.get(arm)
    if registration and registration.recheck:
        return False
    seat = robot._release_supports.get(arm)
    return not seat or not seat.pose_issue(wrist, registration)
