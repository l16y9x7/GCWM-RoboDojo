"""Memory and packing tasks with private goals.

Scene coordinates are metres relative to the tabletop. Preview goals/order are
private evaluator metadata; only the preview scene/card may reveal them to a
policy. The preview lasts three seconds before the execution scene is revealed.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
import math
import random

import numpy as np

from .prompts import TASK_PROMPTS, public_prompt
from .common import SceneSpec
from .tableware_relations import rotation_matrix


TASK_IDS = ("restore_compartment_positions", "remembered_order_sorting", "partition_pack_close_box")
PACKING_SCORING_VERSION = "partition_pack_close_box.v2"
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
    # This item is never in a tray compartment, either before or after the shuffle.
    extra, _ = _token(4)
    objects["unmatched"] = _object([.30, -.10, .002], extra)
    preview = public_prompt(task)
    instruction = "Now restore the memorized tray arrangement. Leave unmatched objects on the table."
    metadata = dict(kind="restore", tray="memory_tray", labels=[f"item_{i}" for i in range(4)],
                    goals=goals, distractors=["unmatched"], cell_half=[.081, .061], floor=.008,
                    scoring="20 points per correct released object, 20 for the complete stable arrangement")
    return SceneSpec(task_id=task, objects=objects, instruction=instruction+"\n\n## Scoring\n\n"+TASK_PROMPTS[task][1], metadata=metadata,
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
    objects["order_card"] = _object([0, .325, .003], card, dynamic=False)
    metadata = dict(kind="order", order=targets, destinations=dict(zip(targets, destinations)),
                    distractors=labels[count:], labels=labels, descriptions=descriptions,
                    basket_half=[.090, .090], floor=.008,
                    scoring="100 for correct sorting, 0 otherwise")
    preview = public_prompt(task)
    instruction = "Now place each matched object in the tray you memorized for it. Leave unmatched objects on the table."
    return SceneSpec(task_id=task, objects=objects, instruction=instruction+"\n\n## Scoring\n\n"+TASK_PROMPTS[task][1], metadata=metadata,
                     step_limit=1800, preview_instruction=preview,
                     execution_poses={"order_card": {"position": [0, 0, -2], "quaternion": [1, 0, 0, 0]}})


def _packing(seed, layout):
    task = TASK_IDS[2]
    rng = _rng(task, seed, layout)
    center = [-.205 + rng.uniform(-.02, .02), .10 + .015 * layout, .002]
    width, depth, height, floor = .324, .214, .075, .008
    box = _tray(width, depth, height, color="gray", floor=floor)
    # Local (distance from slot center, height above floor). Each rail is one
    # convex collider. The top 12 mm opens from an 8 mm slot to a 16 mm mouth.
    guide_profile = [(.004, 0), (.012, 0), (.012, .060), (.008, .060), (.004, .048)]
    for x in (-.052, .052):
        for sign in (-1, 1):
            for side in (-1, 1):
                box.append(dict(type="convex", position=[x, side * .093, floor],
                                vertices=[[sign * dx, dy, z] for dx, z in guide_profile
                                          for dy in (-.007, .007)],
                                color=COLORS["gray"], collision=True))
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
    # The three unmarked tokens can stand on either end. This is a private task
    # property, independent of the shape used for a token in other tasks.
    metadata = dict(kind="packing", box="pack_box", lid="pack_lid", dividers=divider_goals,
                    equivalent_ends=["part_0", "part_1", "part_2"],
                    parts=part_goals, floor=floor, box_height=height, cell_half=[.045, .085],
                    scoring="10 per divider and 10 per packed item; 100 for the complete released and stable box")
    instruction = public_prompt(task)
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


def _speed(value):
    vector = np.asarray(value, float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        return None
    speed = float(np.linalg.norm(vector))
    return speed if math.isfinite(speed) else None


def _quiet(state, detail=None):
    v, w = _speed(state.linear_velocity), _speed(state.angular_velocity)
    if detail is not None:
        detail.update(linear_speed_m_s=v, angular_speed_rad_s=w,
                      max_linear_speed_m_s=.02, max_angular_speed_rad_s=.18)
    return v is not None and w is not None and v <= .02 and w <= .18


def _relative_bounds(item, support):
    rotation = _rotation(support)
    points = (_vertices(item) @ _rotation(item).T + _pos(item) - _pos(support)) @ rotation
    return points.min(axis=0), points.max(axis=0)


def _placement(item, support_label, criteria, detail):
    criteria.update(released=bool(item.released), support_contact=support_label in item.contacts,
                    quiet=_quiet(item, detail))
    if detail is not None:
        detail.update(destination=support_label, contacts=sorted(item.contacts), criteria=criteria,
                      failed_criteria=[key for key, passed in criteria.items() if not passed])
    return all(criteria.values())


def _inside(item, support, support_label, center_xy, half_xy, floor=.008, ceiling=None, *,
            require_upright=True, equivalent_ends=False, detail=None):
    low, high = _relative_bounds(item, support)
    center, half = np.asarray(center_xy), np.asarray(half_xy)
    lower, upper = center - half, center + half
    criteria = dict(inside_xy=bool(np.all(low[:2] >= lower) and np.all(high[:2] <= upper)),
                    on_floor=bool(abs(low[2] - floor) <= .007))
    if ceiling is not None:
        criteria["below_ceiling"] = bool(high[2] <= ceiling)
    up = float(_rotation(item)[2, 2])
    alignment = abs(up) if equivalent_ends else up
    if require_upright:
        criteria["upright"] = alignment >= math.cos(math.radians(12))
    if detail is not None:
        detail.update(tray_relative_lower_m=low.tolist(), tray_relative_upper_m=high.tolist(),
                      allowed_lower_xy_m=lower.tolist(), allowed_upper_xy_m=upper.tolist(),
                      minimum_xy_clearance_m=float(np.minimum(low[:2]-lower, upper-high[:2]).min()),
                      floor_height_error_m=float(low[2]-floor), floor_tolerance_m=.007,
                      tilt_degrees=math.degrees(math.acos(max(-1., min(1., alignment)))),
                      max_tilt_degrees=12 if require_upright else None)
        if ceiling is not None:
            detail.update(floor_m=floor, ceiling_m=ceiling, equivalent_ends=equivalent_ends,
                          up_dot=up, quaternion_wxyz=np.asarray(item.quaternion, float).tolist())
    return _placement(item, support_label, criteria, detail)


def _on_table(item, detail=None):
    return _placement(item, "table", {}, detail)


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


def _result(checks, reasons, *, partial=0, metrics=None):
    checks = {key: bool(value) for key, value in checks.items()}
    complete = bool(checks) and all(checks.values())
    return dict(complete=complete, checks=checks, score=float(100 if complete else partial), progress_score=float(partial),
                completion_bonus=float(100-partial) if complete else 0.,
                reasons=list(reasons), metrics=metrics or {})


class MemoryPackingEvaluator:
    def __init__(self, spec):
        self.spec = spec
        self.item_info = {}
        if spec.metadata["kind"] in ("restore", "order"):
            colors = {tuple(rgb): name for name, rgb in COLORS.items()}
            for label in dict.fromkeys([*spec.metadata["labels"], *spec.metadata["distractors"]]):
                part = spec.objects[label]["parts"][0]
                self.item_info[label] = dict(shape=part["type"], color=colors.get(tuple(part["color"])))

    def evaluate(self, states, ctx):
        if ctx.phase != "execution":
            return _result({"execution_phase": False}, ["preview_only: manipulation and scoring are disabled"])
        try:
            if not np.isfinite(ctx.physics_time):
                raise ValueError("Invalid physical time")
            for label, obj in self.spec.objects.items():
                if obj.get("dynamic", True):
                    _pos(states[label]); _rotation(states[label]); _vertices(states[label])
            kind = self.spec.metadata["kind"]
            if kind == "restore":
                return self._restore(states, ctx)
            if kind == "order":
                return self._order(states, ctx)
            return self._packing(states, ctx)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return _result({"valid_scene_state": False}, [f"scene_state_unavailable: {exc}"])

    def _memory_result(self, states, checks, details, *, points_per_item):
        # Private scoring diagnostics only. Evaluate every distractor even if one fails.
        count = sum(checks.values())
        total = len(checks)
        unmatched = [_on_table(states[label], details[label])
                     for label in self.spec.metadata["distractors"]]
        checks["unmatched_on_table"] = all(unmatched)
        return _result(checks, [key for key, ok in checks.items() if not ok],
                       partial=points_per_item*count,
                       metrics={"correct_items": count, "total_items": total, "items": details})

    def _restore(self, states, ctx):
        m = self.spec.metadata
        tray = states[m["tray"]]
        details = {label: info.copy() for label, info in self.item_info.items()}
        checks = {label: _inside(states[label], tray, m["tray"], goal, m["cell_half"], m["floor"],
                                 require_upright=self.item_info[label]["shape"] != "box",
                                 detail=details[label])
                  for label, goal in m["goals"].items()}
        return self._memory_result(states, checks, details, points_per_item=20)

    def _order(self, states, ctx):
        m = self.spec.metadata
        details = {label: info.copy() for label, info in self.item_info.items()}
        checks = {label: _inside(states[label], states[basket], basket, [0, 0], m["basket_half"],
                                 m["floor"], require_upright=False, detail=details[label])
                  for label, basket in m["destinations"].items()}
        return self._memory_result(states, checks, details, points_per_item=0)

    def _packing(self, states, ctx):
        m = self.spec.metadata
        box, lid = states[m["box"]], states[m["lid"]]
        dividers = _match_dividers(states, box, m["box"], m["dividers"])
        details = {label: {} for label in m["parts"]}
        parts = {label: _inside(states[label], box, m["box"], goal[:2], m["cell_half"],
                               m["floor"], m["box_height"] - .006,
                               equivalent_ends=label in m.get("equivalent_ends", ()), detail=details[label])
                 for label, goal in m["parts"].items()}
        closed = (_near_relative(lid, box, [0,0,m["box_height"]], tolerance=.008)
                  and lid.released and _quiet(lid) and m["box"] in lid.contacts)
        checks = dict(dividers=all(dividers.values()), packed=all(parts.values()), closed=closed,
                      box_supported=_on_table(box), grippers_open=ctx.grippers_open)
        return _result(checks, [key for key, ok in checks.items() if not ok],
                       partial=10*(sum(dividers.values())+sum(parts.values())),
                       metrics={"scoring_version": PACKING_SCORING_VERSION, "dividers": dividers,
                                "parts": parts, "items": details})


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
                dict(name="reverse_order_correct_final_sort",sequence=reversed_order,expect_complete=True),
                dict(name="wrong_basket_rejected",sequence=[dict(poses={wrong_label:_pose([center[0],center[1],m["floor"]+.001])},phase="execution",repeat=3)],expect_complete=False)]
    goals=_goal_poses(spec)
    box=np.asarray(spec.objects[m["box"]]["position"])
    lid_open=_pose([-.44,-.21,.020])
    lid_closed=_pose(box+[0,0,m["box_height"]+.001])
    dividers={label:goals[label] for label in m["dividers"]}
    parts={label:goals[label] for label in m["parts"]}
    sequence=[dict(poses={m['lid']:lid_open},phase='execution',repeat=3),
              dict(poses=dividers,phase='execution',repeat=3),dict(poses=parts,phase='execution',repeat=3),
              dict(poses={m['lid']:lid_closed},phase='execution',repeat=3)]
    swapped=deepcopy(sequence)
    first,second=m['dividers']
    for stage in swapped:
        if first in stage['poses'] and second in stage['poses']:
            stage['poses'][first],stage['poses'][second]=stage['poses'][second],stage['poses'][first]
    return [dict(name='initial_closed_box_unsolved',sequence=[dict(poses={},phase='execution',repeat=3)],expect_complete=False),
            dict(name='open_partition_pack_close',sequence=sequence,expect_complete=True),
            dict(name='unsealed_packed_box',sequence=sequence[:-1],expect_complete=False),
            dict(name='interchanged_dividers',sequence=swapped,expect_complete=True)]
