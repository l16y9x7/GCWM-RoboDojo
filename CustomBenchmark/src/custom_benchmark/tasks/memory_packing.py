"""Memory and packing tasks with private goals and sampled sequence checks.

Scene coordinates are metres relative to the tabletop. Preview goals/order are
private evaluator metadata; only the preview scene/card may reveal them to a
policy. The first attempted action acknowledges preview and is not executed.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import math
import random

import numpy as np

from .common import SceneSpec
from .tableware_relations import rotation_matrix


TASK_IDS = ("restore_compartment_positions", "remembered_order_sorting", "partition_pack_close_box")
COLORS = {
    "red": [.78, .09, .08], "blue": [.06, .29, .85], "yellow": [.95, .75, .08],
    "green": [.12, .66, .22], "orange": [.98, .35, .06], "purple": [.58, .14, .75],
    "cyan": [.05, .75, .77], "gray": [.54, .57, .62], "white": [.87, .88, .89],
}


def _box(size, position=(0, 0, 0), color="gray", collision=True):
    return dict(type="box", size=list(size), position=list(position),
                color=COLORS[color] if isinstance(color, str) else list(color), collision=collision)


def _cylinder(radius, height, position=(0, 0, 0), color="gray", collision=True):
    return dict(type="cylinder", radius=radius, height=height, axis="Z", position=list(position),
                color=COLORS[color] if isinstance(color, str) else list(color), collision=collision)


def _object(position, parts, *, dynamic=True, mass=.05, quaternion=None):
    return dict(position=list(position), quaternion=list(quaternion or [1, 0, 0, 0]),
                parts=parts, dynamic=dynamic, mass=mass)


def _tray(width, depth, height=.05, *, color="gray", partitions=False, floor=.008, wall=.008):
    parts = [_box([width, depth, floor], [0, 0, floor / 2], color)]
    for x in (-1, 1):
        parts.append(_box([wall, depth, height], [x * (width - wall) / 2, 0, height / 2], color))
    for y in (-1, 1):
        parts.append(_box([width - 2 * wall, wall, height], [0, y * (depth - wall) / 2, height / 2], color))
    if partitions:
        parts.extend([_box([wall, depth - 2 * wall, height], [0, 0, height / 2], color),
                      _box([width - 2 * wall, wall, height], [0, 0, height / 2], color)])
    return parts


def _token(index, scale=1., *, collision=True):
    names = list(COLORS)[:7]
    color = names[index]
    if index % 2:
        height, radius = .043 * scale, .021 * scale
        parts = [_cylinder(radius, height, [0, 0, height / 2], color, collision)]
        description = color + " cylinder"
    else:
        size = np.array([.042, .042, .038]) * scale
        parts = [_box(size.tolist(), [0, 0, size[2] / 2], color, collision)]
        description = color + " block"
    return parts, description


def _rng(task, seed, layout):
    if type(seed) is not int or seed not in (0, 1, 2) or type(layout) is not int or layout not in (0, 1, 2):
        raise ValueError("Memory/packing tasks provide seeds 0..2 and layouts 0..2")
    return random.Random(f"custom10:{task}:{seed}:{layout}")


def _restore(seed, layout):
    task = TASK_IDS[0]
    rng = _rng(task, seed, layout)
    center = [rng.uniform(-.035, .035), .105 + .01 * layout, 0]
    objects = {"memory_tray": _object(center, _tray(.38, .30, .052, partitions=True), dynamic=False)}
    cells = [(x, y) for y in (-.073, .073) for x in (-.093, .093)]
    rng.shuffle(cells)
    shuffled = list(range(4))
    rng.shuffle(shuffled)
    goals, execution_poses = {}, {}
    for i in range(4):
        label = f"item_{i}"
        parts, _ = _token(i)
        position = [center[0] + cells[i][0], center[1] + cells[i][1], .010]
        objects[label] = _object(position, parts)
        goals[label] = list(cells[i])
        execution_poses[label] = {"position": [-.30 + .20 * shuffled[i], -.235 + rng.uniform(-.02, .02), .002],
                                  "quaternion": [1, 0, 0, 0]}
    instruction = (
        "Return the four colored objects to the same compartments of the gray 2 by 2 tray that you memorized. "
        "The original arrangement is now hidden; no goal mapping is repeated. Each object must rest fully inside "
        "its original compartment on the tray floor. Leave all four objects released and both grippers open; "
        "allow at least 0.3 seconds of quiet physical observations. Left/right and front/back are from the robot's side."
    )
    preview = (
        "PREVIEW ONLY: memorize which colored object occupies each of the four tray compartments. "
        "Do not manipulate anything yet. Submit one harmless joint/hold action when ready; that first action is "
        "an acknowledgement only and will not move the robot. The environment will then move and shuffle all "
        "four objects onto the table. Restore the memorized arrangement from the new observation."
    )
    metadata = dict(kind="restore", tray="memory_tray", labels=[f"item_{i}" for i in range(4)],
                    goals=goals, cell_half=[.081, .061], floor=.008,
                    scoring="20 points per correct released object, 20 for the complete stable arrangement")
    return SceneSpec(task_id=task, objects=objects, instruction=instruction, metadata=metadata,
                     step_limit=1600, preview_instruction=preview, execution_poses=execution_poses)


def _order(seed, layout):
    task = TASK_IDS[1]
    rng = _rng(task, seed, layout)
    count = 3 + layout
    objects = {
        "basket_blue": _object([-.26, .105, 0], _tray(.205, .205, .055, color="blue"), dynamic=False),
        "basket_orange": _object([.26, .105, 0], _tray(.205, .205, .055, color="orange"), dynamic=False),
    }
    labels = [f"parcel_{i}" for i in range(count + 2)]
    positions = [[-.30 + .10 * i, -.22 - .075 * (i % 2), .002] for i in range(count + 2)]
    rng.shuffle(positions)
    descriptions = {}
    for i, label in enumerate(labels):
        parts, description = _token(i)
        objects[label] = _object(positions[i], parts)
        descriptions[label] = description
    targets = labels[:count]
    rng.shuffle(targets)
    destinations = ["basket_blue" if (i + seed + layout) % 2 else "basket_orange" for i in range(count)]
    # A flat, physical card visible in RGB: rows contain miniature object icons,
    # an arrow, and the destination basket color. Row 1 is farthest from robot.
    card = [_box([.305, .20, .004], [0, 0, .002], "white", False)]
    for row, (label, destination) in enumerate(zip(targets, destinations)):
        y = .076 - row * (.152 / max(1, count - 1))
        i = int(label.rsplit("_", 1)[1])
        parts, _ = _token(i, .48, collision=False)
        for part in parts:
            part["position"] = (np.asarray(part["position"]) + [-.059, y, .004]).tolist()
            card.append(part)
        card.append(_box([.034, .003, .003], [.001, y, .007], [0.12, .12, .12], False))
        arrow = _box([.010, .010, .003], [.015, y, .007], [.12, .12, .12], False)
        arrow["quaternion"] = [math.cos(math.pi / 8), 0, 0, math.sin(math.pi / 8)]
        card.append(arrow)
        card.append(_box([.048, .025, .005], [.064, y, .007], destination.split("_")[1], False))
        for dot in range(row + 1):
            card.append(_cylinder(.0016, .003, [-.136 + dot * .006, y, .007], [.12, .12, .12], False))
    objects["order_card"] = _object([0, .325, .003], card, dynamic=False)
    metadata = dict(kind="order", order=targets, destinations=dict(zip(targets, destinations)),
                    distractors=labels[count:], labels=labels, descriptions=descriptions,
                    basket_half=[.090, .090], floor=.008,
                    scoring="80 points proportional to correctly completed order entries, 20 for a violation-free final state")
    preview = (
        "PREVIEW ONLY: memorize the order on the white card. Read rows from the far edge of the table toward "
        "the robot. Each row shows an object icon on the left and its destination basket color on the right; "
        "black dots number the rows. No manipulation is allowed now. Submit one harmless joint/hold action "
        "when ready; it is an acknowledgement only and will not be executed. The card then disappears."
    )
    instruction = (
        "The order card is hidden. Pick and place the memorized objects in its exact order into the blue or "
        "orange basket specified for each row. Do not pick the next object until the previous object has been "
        "released inside its basket. Each order object is used exactly once. Leave non-order objects in their "
        "original tabletop positions; do not move or re-pick completed entries. Finish with every ordered "
        "object resting inside its basket, both grippers open, and at least 0.3 seconds of quiet observations."
    )
    return SceneSpec(task_id=task, objects=objects, instruction=instruction, metadata=metadata,
                     step_limit=1800, preview_instruction=preview,
                     execution_poses={"order_card": {"position": [0, 0, -2], "quaternion": [1, 0, 0, 0]}})


def _packing(seed, layout):
    task = TASK_IDS[2]
    rng = _rng(task, seed, layout)
    center = [-.205 + rng.uniform(-.02, .02), .10 + .015 * layout, .002]
    width, depth, height, floor = .324, .214, .075, .008
    box = _tray(width, depth, height, color="gray", floor=floor)
    # Each divider has two real side guides: the gap is 8mm for a 6mm panel.
    for x in (-.052, .052):
        for sign in (-1, 1):
            for side in (-1, 1):
                box.append(_box([.008, .014, .060], [x + sign * .008, side * .093, .038], "gray"))
    # Permanent colored rim marks identify the three categories, not the hidden
    # memory task goals. The task instruction explains left-to-right matching.
    for x, color in zip((-.104, 0, .104), ("red", "blue", "yellow")):
        box.append(_box([.035, .008, .004], [x, -.103, .077], color, False))
    lid = [_box([.344, .234, .008], [0, 0, .004], "gray"),
           _box([.045, .035, .025], [0, 0, .0205], "gray")]
    # A slip-over skirt retains the removable lid during upright transportation.
    for x in (-1, 1):
        lid.append(_box([.008, .234, .018], [x * .168, 0, -.009], "gray"))
    for y in (-1, 1):
        lid.append(_box([.328, .008, .018], [0, y * .113, -.009], "gray"))
    objects = {
        "pack_box": _object(center, box, mass=.30),
        "pack_lid": _object([center[0], center[1], center[2] + height + .001], lid, mass=.12),
        "shipping_zone": _object([.30, -.075, 0], [_box([.38, .275, .001], [0, 0, .0005], "green", False)], dynamic=False),
    }
    divider_goals = {}
    for i, x in enumerate((-.052, .052)):
        label = f"divider_{i}"
        # Laid flat for an accessible grasp. The target is upright in the guides.
        objects[label] = _object([.17 + .15 * i, .22, .005],
                                 [_box([.006, .194, .060], [0, 0, .030], "gray")],
                                 mass=.045, quaternion=[math.sqrt(.5), 0, math.sqrt(.5), 0])
        divider_goals[label] = [x, 0, floor]
    part_goals = {}
    for i, x in enumerate((-.104, 0, .104)):
        label = f"part_{i}"
        parts, _ = _token(i)
        objects[label] = _object([-.15 + .15 * i, -.24 + rng.uniform(-.015, .015), .002], parts)
        part_goals[label] = [x, 0, floor]
    metadata = dict(kind="packing", box="pack_box", lid="pack_lid", dividers=divider_goals,
                    parts=part_goals, floor=floor, box_height=height, cell_half=[.045, .085],
                    shipping_half=[.185, .132],
                    scoring="10 opening, 20 divider installation, 30 correct parts, 15 closed lid, 25 stable delivery")
    instruction = (
        "Prepare and ship the gray compartment box. First lift off its lid and set the lid aside. Insert both "
        "gray divider panels vertically into the paired wall guides to form three compartments. Put the red "
        "block into the left compartment, blue cylinder into the middle, and yellow block into the right, "
        "matching the colored front-rim marks. Left/right refer to the box's marked front edge. Each part "
        "must rest on the floor and fit below the rim. Seat the lid fully with its skirt around the box, then "
        "carry the closed upright box into the green shipping rectangle. Keep both dividers and all three "
        "parts inside their compartments throughout transport. Do not ship before closing, lose contents, "
        "trap parts under the lid, or leave the box held. Release everything, fully open both grippers, and "
        "provide at least 0.3 seconds of quiet observations."
    )
    return SceneSpec(task_id=task, objects=objects, instruction=instruction, metadata=metadata, step_limit=2400)


def build_task(task_id, seed, layout_id):
    builders = dict(zip(TASK_IDS, (_restore, _order, _packing)))
    try:
        builder = builders[task_id]
    except KeyError as exc:
        raise ValueError(f"Unsupported memory/packing task: {task_id}") from exc
    return builder(seed, layout_id)


def _pos(state):
    value = np.asarray(state.position, float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Invalid body position")
    return value


def _rotation(state):
    return rotation_matrix(state.quaternion)


def _vertices(state):
    vertices = np.asarray(state.local_vertices, float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("Missing body geometry")
    return vertices


def _quiet(state):
    v, w = np.asarray(state.linear_velocity, float), np.asarray(state.angular_velocity, float)
    return (v.shape == (3,) and w.shape == (3,) and np.isfinite(v).all() and np.isfinite(w).all()
            and np.linalg.norm(v) <= .02 and np.linalg.norm(w) <= .18)


def _relative_bounds(item, support):
    rotation = _rotation(support)
    points = (_vertices(item) @ _rotation(item).T + _pos(item) - _pos(support)) @ rotation
    return points.min(axis=0), points.max(axis=0)


def _inside(item, support, support_label, center_xy, half_xy, floor=.008, ceiling=None):
    low, high = _relative_bounds(item, support)
    center, half = np.asarray(center_xy), np.asarray(half_xy)
    return bool(item.released and _quiet(item) and support_label in item.contacts
                and np.all(low[:2] >= center - half) and np.all(high[:2] <= center + half)
                and abs(low[2] - floor) <= .007
                and (ceiling is None or high[2] <= ceiling)
                and _rotation(item)[2, 2] >= math.cos(math.radians(12)))


def _unchanged(state, original, tolerance=.012):
    r0 = rotation_matrix(original.get("quaternion", [1, 0, 0, 0]))
    cosine = np.clip((np.trace(r0.T @ _rotation(state)) - 1) / 2, -1., 1.)
    return bool(np.linalg.norm(_pos(state) - original["position"]) <= tolerance
                and cosine >= math.cos(math.radians(8)) and state.released)


def _near_relative(item, support, position, tolerance=.007, angle=8):
    local = (_pos(item) - _pos(support)) @ _rotation(support)
    rotation = _rotation(support).T @ _rotation(item)
    cosine = np.clip((np.trace(rotation) - 1) / 2, -1., 1.)
    return bool(np.linalg.norm(local - position) <= tolerance and cosine >= math.cos(math.radians(angle)))


def _match_dividers(states, box, box_label, goals, *, tolerance=.007, angle=8, settled=True):
    """Match identical panels to distinct slots, independent of hidden body IDs.

    The unmarked cuboids also permit 180-degree flips. Compare geometric
    centres and unsigned axes rather than their bottom-origin pose alone.
    """
    labels = tuple(goals)
    candidates = {}
    for label in labels:
        item = states[label]
        vertices = _vertices(item)
        centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        rotation = _rotation(box).T @ _rotation(item)
        local_centre = (_pos(item) + _rotation(item) @ centre - _pos(box)) @ _rotation(box)
        orientation_ok = np.all(np.abs(np.diag(rotation)) >= math.cos(math.radians(angle)))
        supported = (not settled or (item.released and _quiet(item) and box_label in item.contacts))
        candidates[label] = {
            slot: bool(orientation_ok and supported
                       and np.linalg.norm(local_centre - (np.asarray(goal) + centre)) <= tolerance)
            for slot, goal in goals.items()
        }
    matchings = ({label: candidates[label][slot] for label, slot in zip(labels, slots)}
                 for slots in permutations(labels))
    return max(matchings, key=lambda matching: sum(matching.values()))


def _result(checks, reasons, *, score=None, metrics=None):
    checks = {key: bool(value) for key, value in checks.items()}
    complete = bool(checks) and all(checks.values())
    return dict(complete=complete, checks=checks, score=float(score if score is not None else 100 * complete),
                reasons=list(reasons), metrics=metrics or {})


class MemoryPackingEvaluator:
    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        self.last_time = None
        self.violations = []
        self.completed = []
        self.opened = self.dividers_seen = self.packed_seen = self.sealed = self.transport_started = False

    def _violation(self, message):
        if message not in self.violations:
            self.violations.append(message)

    def evaluate(self, states, ctx):
        if ctx.phase != "execution":
            return _result({"execution_phase": False}, ["preview_only: manipulation and scoring are disabled"], score=0)
        try:
            if not np.isfinite(ctx.physics_time):
                raise ValueError("Invalid physical time")
            if self.last_time is not None and ctx.physics_time < self.last_time:
                self.reset()
            fresh = self.last_time != ctx.physics_time
            self.last_time = ctx.physics_time
            for label, obj in self.spec.objects.items():
                if obj.get("dynamic", True):
                    _pos(states[label]); _rotation(states[label]); _vertices(states[label])
            kind = self.spec.metadata["kind"]
            if kind == "restore":
                return self._restore(states, ctx)
            if kind == "order":
                return self._order(states, ctx, fresh)
            return self._packing(states, ctx, fresh)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return _result({"valid_scene_state": False}, [f"scene_state_unavailable: {exc}"], score=0)

    def _restore(self, states, ctx):
        m = self.spec.metadata
        tray = states[m["tray"]]
        checks = {label: _inside(states[label], tray, m["tray"], goal, m["cell_half"], m["floor"])
                  for label, goal in m["goals"].items()}
        count = sum(checks.values())
        checks["grippers_open"] = ctx.grippers_open
        reasons = [f"{key}: must be released in its memorized compartment" for key, ok in checks.items() if not ok]
        return _result(checks, reasons, score=20 * count + 20 * all(checks.values()))

    def _order(self, states, ctx, fresh):
        m = self.spec.metadata
        locations = {}
        for label in m["labels"]:
            locations[label] = [basket for basket in ("basket_blue", "basket_orange")
                                if _inside(states[label], states[basket], basket, [0, 0], m["basket_half"], m["floor"])]
        if fresh:
            expected = m["order"][len(self.completed)] if len(self.completed) < len(m["order"]) else None
            for label in m["distractors"]:
                if not _unchanged(states[label], self.spec.objects[label]):
                    self._violation(label + ": non-order item moved")
            for label in m["order"]:
                destination = m["destinations"][label]
                if locations[label] and locations[label] != [destination]:
                    self._violation(label + ": wrong basket")
                if label in self.completed:
                    if locations[label] != [destination]:
                        self._violation(label + ": completed entry removed or repeated")
                elif label != expected and not _unchanged(states[label], self.spec.objects[label], .018):
                    self._violation(label + ": taken out of order")
            if expected is not None and locations[expected] == [m["destinations"][expected]]:
                self.completed.append(expected)
        checks = {label: label in self.completed and locations[label] == [m["destinations"][label]] for label in m["order"]}
        checks.update(sequence_valid=not self.violations, grippers_open=ctx.grippers_open,
                      distractors_unchanged=all(_unchanged(states[label], self.spec.objects[label]) for label in m["distractors"]))
        score = 80 * len(self.completed) / len(m["order"]) + 20 * all(checks.values())
        reasons = list(self.violations)
        if len(self.completed) < len(m["order"]):
            reasons.append("order incomplete")
        return _result(checks, reasons, score=score, metrics={"completed_entries":len(self.completed), "total_entries":len(m["order"])})

    def _packing(self, states, ctx, fresh):
        m = self.spec.metadata
        box, lid = states[m["box"]], states[m["lid"]]
        local_lid = (_pos(lid) - _pos(box)) @ _rotation(box)
        lid_clear = np.linalg.norm(local_lid[:2]) > .24 or local_lid[2] > m["box_height"] + .09
        dividers = _match_dividers(states, box, m["box"], m["dividers"])
        parts = {label: _inside(states[label], box, m["box"], goal[:2], m["cell_half"],
                               m["floor"], m["box_height"] - .006) for label, goal in m["parts"].items()}
        closed = (_near_relative(lid, box, [0,0,m["box_height"]], tolerance=.008)
                  and lid.released and _quiet(lid) and m["box"] in lid.contacts)
        # Transport is allowed to have velocity and changing support impulses.
        # Monitor containment and relative assembly geometry during motion;
        # require quiet/released/contact evidence only for final scoring.
        contained = {}
        for label, goal in m["parts"].items():
            low, high = _relative_bounds(states[label], box)
            contained[label] = bool(np.all(low[:2] >= np.asarray(goal[:2]) - m["cell_half"])
                                    and np.all(high[:2] <= np.asarray(goal[:2]) + m["cell_half"])
                                    and low[2] >= m["floor"] - .012 and high[2] <= m["box_height"] + .006)
        retained_dividers = all(_match_dividers(states, box, m["box"], m["dividers"],
                                               tolerance=.012, angle=12, settled=False).values())
        retained_lid = _near_relative(lid, box, [0,0,m["box_height"]], tolerance=.015, angle=12)
        moved = np.linalg.norm(_pos(box) - self.spec.objects[m["box"]]["position"]) > .045
        if fresh:
            if any(parts.values()) and not self.dividers_seen:
                self._violation("parts packed before divider installation was observed")
            if lid_clear:
                self.opened = True
            if self.opened and lid_clear and all(dividers.values()):
                self.dividers_seen = True
            if self.dividers_seen and lid_clear and all(dividers.values()) and all(parts.values()):
                self.packed_seen = True
            if self.packed_seen and all(dividers.values()) and all(parts.values()) and closed and not moved:
                self.sealed = True
            if moved:
                self.transport_started = True
                if not self.sealed:
                    self._violation("box transported before the packing and closing sequence was completed")
            if self.transport_started and (not all(contained.values()) or not retained_dividers or not retained_lid):
                self._violation("contents, dividers, or lid lost during transport")
        low, high = _relative_bounds(box, states["shipping_zone"])
        shipping = bool(np.all(low[:2] >= -np.asarray(m["shipping_half"]))
                        and np.all(high[:2] <= m["shipping_half"]) and "table" in box.contacts
                        and box.released and _quiet(box) and _rotation(box)[2,2] >= math.cos(math.radians(8))
                        and abs(low[2]) <= .009)
        checks = dict(opened=self.opened, dividers=self.dividers_seen and all(dividers.values()),
                      packed=self.packed_seen and all(parts.values()), closed=self.sealed and closed,
                      shipping=shipping, transport_valid=not self.violations, grippers_open=ctx.grippers_open)
        score = (10 * self.opened + 20 * checks["dividers"] + 10 * sum(parts.values()) * self.dividers_seen
                 + 15 * checks["closed"] + 25 * all(checks.values()))
        reasons = list(self.violations) + [key + ": incomplete" for key, ok in checks.items() if not ok]
        return _result(checks, reasons, score=score,
                       metrics={"dividers": dividers, "parts": parts, "lid_clear":bool(lid_clear)})


def make_evaluator(spec):
    return MemoryPackingEvaluator(spec)


def _pose(position, quaternion=(1,0,0,0)):
    return dict(position=list(position), quaternion=list(quaternion))


def _goal_poses(spec):
    m = spec.metadata
    if m["kind"] == "restore":
        center = spec.objects[m["tray"]]["position"]
        return {label: _pose([center[0]+goal[0],center[1]+goal[1],center[2]+m["floor"]+.001]) for label,goal in m["goals"].items()}
    if m["kind"] == "order":
        counts = {"basket_blue":0,"basket_orange":0}
        poses = {}
        for label in m["order"]:
            basket = m["destinations"][label]
            center = spec.objects[basket]["position"]
            i=counts[basket];counts[basket]+=1
            x,y = [(-.044,-.044),(.044,-.044),(0,.044)][i]
            poses[label]=_pose([center[0]+x,center[1]+y,m["floor"]+.001])
        return poses
    center=np.asarray(spec.objects[m["box"]]["position"])
    return {label:_pose(center+goal+[0,0,.001]) for label,goal in {**m["dividers"],**m["parts"]}.items()}


def validation_cases(spec):
    """Synthetic fixtures for environment/score validation, never policy success."""
    m = spec.metadata
    if m["kind"] == "restore":
        goals=_goal_poses(spec)
        wrong=deepcopy(goals)
        a,b=list(goals)[:2];wrong[a],wrong[b]=wrong[b],wrong[a]
        return [dict(name="initial_execution_unsolved", sequence=[dict(poses=spec.execution_poses,phase="execution",repeat=3)],expect_complete=False),
                dict(name="all_original_compartments",sequence=[dict(poses=goals,phase="execution",repeat=3)],expect_complete=True),
                dict(name="swapped_compartments_rejected",sequence=[dict(poses=wrong,phase="execution",repeat=3)],expect_complete=False)]
    if m["kind"] == "order":
        goals=_goal_poses(spec)
        ordered=[dict(poses={label:goals[label]},phase="execution",repeat=3) for label in m["order"]]
        reversed_order=[dict(poses={label:goals[label]},phase="execution",repeat=3) for label in reversed(m["order"])]
        wrong_label=m["order"][0];wrong_basket=next(b for b in ["basket_blue","basket_orange"] if b!=m["destinations"][wrong_label])
        center=spec.objects[wrong_basket]["position"]
        return [dict(name="initial_execution_unsolved",sequence=[dict(poses=spec.execution_poses,phase="execution",repeat=3)],expect_complete=False),
                dict(name="correct_order_and_baskets",sequence=ordered,expect_complete=True),
                dict(name="reverse_order_rejected",sequence=reversed_order,expect_complete=False),
                dict(name="wrong_basket_rejected",sequence=[dict(poses={wrong_label:_pose([center[0],center[1],m["floor"]+.001])},phase="execution",repeat=3)],expect_complete=False)]
    goals=_goal_poses(spec)
    box=np.asarray(spec.objects[m["box"]]["position"])
    lid_open=_pose([-.44,-.21,.020])
    lid_closed=_pose(box+[0,0,m["box_height"]+.001])
    dividers={label:goals[label] for label in m["dividers"]}
    parts={label:goals[label] for label in m["parts"]}
    shipping=np.asarray(spec.objects['shipping_zone']['position'])+[0,0,.002]
    delta=shipping-box
    delivered={label:_pose(np.asarray(pose['position'])+delta) for label,pose in {**goals,m["lid"]:lid_closed}.items()}
    delivered[m["box"]]=_pose(shipping)
    sequence=[dict(poses={m['lid']:lid_open},phase='execution',repeat=3),
              dict(poses=dividers,phase='execution',repeat=3),dict(poses=parts,phase='execution',repeat=3),
              dict(poses={m['lid']:lid_closed},phase='execution',repeat=3),dict(poses=delivered,phase='execution',repeat=3)]
    lost=deepcopy(delivered);lost['part_0']=_pose([-.4,-.3,.002])
    swapped=deepcopy(sequence)
    first,second=m['dividers']
    for stage in swapped:
        if first in stage['poses'] and second in stage['poses']:
            stage['poses'][first],stage['poses'][second]=stage['poses'][second],stage['poses'][first]
    return [dict(name='initial_closed_box_unsolved',sequence=[dict(poses={},phase='execution',repeat=3)],expect_complete=False),
            dict(name='open_partition_pack_close_deliver',sequence=sequence,expect_complete=True),
            dict(name='skip_assembly_sequence_rejected',sequence=[dict(poses=delivered,phase='execution',repeat=3)],expect_complete=False),
            dict(name='lost_content_rejected',sequence=sequence[:-1]+[dict(poses=lost,phase='execution',repeat=3)],expect_complete=False),
            dict(name='interchanged_dividers_deliver',sequence=swapped,expect_complete=True)]
