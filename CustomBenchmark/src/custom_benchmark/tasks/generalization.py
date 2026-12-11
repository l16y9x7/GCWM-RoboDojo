"""Container matching, rack retrieval and comparative sorting task definitions.

All dimensions and poses are metres in a frame centred on the tabletop.  The
geometry is a set of separate collision primitives: cavities are not convex
hulls.  The returned metadata belongs to the evaluator, never policy input.
"""
from __future__ import annotations

import math
import random
from typing import Mapping

import numpy as np

from .prompts import public_prompt
from .common import SceneSpec, rotation_matrix


TASK_IDS = (
    "match_containers_and_lids",
    "retrieve_from_storage_rack",
    "sort_by_comparative_conditions",
)
COLORS = {
    "red": [0.78, 0.12, 0.12], "blue": [0.12, 0.29, 0.82],
    "green": [0.12, 0.65, 0.25], "yellow": [0.93, 0.72, 0.12],
    "purple": [0.56, 0.18, 0.72], "orange": [0.96, 0.42, 0.08],
    "white": [0.84, 0.84, 0.82], "grey": [0.42, 0.46, 0.50],
}


def _box(size, position=(0, 0, 0), color="grey", *, collision=True):
    return {"type": "box", "size": list(size), "position": list(position),
            "color": COLORS[color] if isinstance(color, str) else list(color),
            "collision": collision}


def _body(position, parts, *, dynamic=True, mass=0.08, yaw=0.0):
    return {"position": list(position), "quaternion": [math.cos(yaw/2), 0, 0, math.sin(yaw/2)],
            "parts": parts, "dynamic": dynamic, "mass": mass}


def _open_box(width, depth, height, *, wall=0.006, floor=0.008, color="grey"):
    """Open, genuinely hollow box, with no collider across its mouth."""
    return [
        _box([width, depth, floor], [0, 0, floor/2], color),
        _box([wall, depth, height-floor], [-(width-wall)/2, 0, (height+floor)/2], color),
        _box([wall, depth, height-floor], [(width-wall)/2, 0, (height+floor)/2], color),
        _box([width-2*wall, wall, height-floor], [0, -(depth-wall)/2, (height+floor)/2], color),
        _box([width-2*wall, wall, height-floor], [0, (depth-wall)/2, (height+floor)/2], color),
    ]


def _lid(width, depth, *, wall=0.006, color="white"):
    # A 12 mm deep rectangular locating skirt fits inside the container mouth.
    # The wider cap rests on the rim; the grasp bar is independent of the skirt.
    plug_w, plug_d, skirt, insertion = width-2*wall-0.004, depth-2*wall-0.004, 0.003, 0.012
    return [
        _box([width+0.004, depth+0.004, 0.008], [0, 0, insertion+0.004], color),
        _box([skirt, plug_d, insertion], [-(plug_w-skirt)/2, 0, insertion/2], color),
        _box([skirt, plug_d, insertion], [(plug_w-skirt)/2, 0, insertion/2], color),
        _box([plug_w-2*skirt, skirt, insertion], [0, -(plug_d-skirt)/2, insertion/2], color),
        _box([plug_w-2*skirt, skirt, insertion], [0, (plug_d-skirt)/2, insertion/2], color),
        _box([0.036, 0.020, 0.018], [0, 0, insertion+0.008+0.009], color),
    ]


def _cargo(width, depth, height, color, shape="block"):
    if shape == "cylinder":
        return [{"type": "cylinder", "radius": width/2, "height": height, "axis": "Z",
                 "position": [0, 0, height/2], "color": COLORS[color], "collision": True}]
    return [_box([width, depth, height], [0, 0, height/2], color)]


def _rng(task_id, seed, layout_id):
    if type(seed) is not int or type(layout_id) is not int or seed < 0 or layout_id < 0:
        raise ValueError("Task seeds and layouts must be nonnegative integers")
    return random.Random(f"custom10:{task_id}:{seed}:{layout_id}")


def build_task(task_id: str, seed: int, layout_id: int) -> SceneSpec:
    if task_id not in TASK_IDS:
        raise ValueError(f"Unsupported generalization task: {task_id}")
    return {TASK_IDS[0]: _matching, TASK_IDS[1]: _rack, TASK_IDS[2]: _comparative}[task_id](seed, layout_id)


def _matching(seed, layout_id):
    task_id = TASK_IDS[0]
    rng = _rng(task_id, seed, layout_id)
    factor = rng.uniform(0.94, 1.04)
    sizes = [(0.112*factor, 0.112*factor, 0.065),
             (0.147*factor, 0.090*factor, 0.070),
             (0.100*factor, 0.158*factor, 0.075)]
    container_colors = rng.sample(["red", "green", "blue", "yellow", "purple", "orange"], 3)
    lid_colors = rng.sample(["red", "green", "blue", "yellow", "purple", "orange"], 3)
    lid_x = [-0.28, 0, 0.28]
    rng.shuffle(lid_x)
    objects, pairs = {}, []
    for i, (width, depth, height) in enumerate(sizes):
        name, lid = f"container_{i}", f"lid_{i}"
        pos = [-0.28+0.28*i+rng.uniform(-0.012, 0.012), 0.12+rng.uniform(-0.018, 0.018), 0.002]
        yaw = rng.uniform(-0.23, 0.23)
        objects[name] = _body(pos, _open_box(width, depth, height, color=container_colors[i]), mass=0.15, yaw=yaw)
        objects[lid] = _body([lid_x[i], -0.20+rng.uniform(-0.012, 0.012), 0.002],
                             _lid(width, depth, color=lid_colors[i]), mass=0.055, yaw=rng.uniform(-0.8, 0.8))
        pairs.append({"container": name, "lid": lid, "height": height,
                      "width": width, "depth": depth, "insertion": 0.012})
    for i, size in enumerate(((0.075, 0.075), (0.177, 0.075))):
        objects[f"distractor_lid_{i}"] = _body([(-1 if i == 0 else 1)*0.47, -0.02, 0.002],
                                               _lid(*size, color="grey"), mass=0.055)
    instruction = public_prompt(task_id)
    return SceneSpec(task_id=task_id, objects=objects, instruction=instruction, step_limit=1600,
                     metadata={"pairs": pairs, "protected": ["distractor_lid_0", "distractor_lid_1"],
                               "seed": seed, "layout_id": layout_id, "wall": 0.006})


def _rack(seed, layout_id):
    task_id = TASK_IDS[1]
    rng = _rng(task_id, seed, layout_id)
    cell_w, depth, spacing = rng.uniform(0.138, 0.148), rng.uniform(0.16, 0.18), rng.uniform(0.126, 0.140)
    width, thick, height = cell_w*3+0.012, 0.008, spacing*2+0.012
    parts = [_box([width, depth, thick], [0, 0, thick/2], "white"),
             _box([width, depth, thick], [0, 0, spacing+thick/2], "white"),
             _box([width, depth, thick], [0, 0, height-thick/2], "white"),
             _box([width, thick, height], [0, (depth-thick)/2, height/2], "white")]
    for x in (-width/2+thick/2, -cell_w/2, cell_w/2, width/2-thick/2):
        parts.append(_box([thick, depth, height], [x, 0, height/2], "white"))
    rack_pos = [rng.uniform(-0.025, 0.025), 0.15, 0]
    objects = {
        "rack": _body(rack_pos, parts, dynamic=False, mass=3),
        "receiving_tray": _body([0.03, -0.23, 0], _open_box(0.28, 0.18, 0.032, color="blue"), dynamic=False),
    }
    cells = [(row, col) for row in range(2) for col in range(3)]
    rng.shuffle(cells)
    colors = rng.sample(["red", "green", "yellow", "purple", "orange"], 5)
    target_index = (seed+layout_id) % 5
    initial, cargo_names = {}, []
    for i, ((row, col), color) in enumerate(zip(cells, colors)):
        name = f"rack_item_{i}"
        size = rng.uniform(0.041, 0.049)
        cargo_height = rng.uniform(0.050, 0.066)
        shape = "cylinder" if (i+seed) % 2 else "block"
        pos = [rack_pos[0]+(col-1)*cell_w, rack_pos[1]-0.018, thick+row*spacing+0.001]
        objects[name] = _body(pos, _cargo(size, size, cargo_height, color, shape), mass=0.065)
        initial[name] = {"row": row, "col": col, "color": color, "shape": shape, "floor": thick+row*spacing}
        cargo_names.append(name)
    target = f"rack_item_{target_index}"
    entry = initial[target]
    location = ("upper" if entry["row"] else "lower") + " " + ("left", "middle", "right")[entry["col"]]
    instruction = public_prompt(task_id, color=entry["color"], shape=entry["shape"], location=location)
    return SceneSpec(task_id=task_id, objects=objects, instruction=instruction, step_limit=1000,
                     metadata={"target": target, "protected": [n for n in cargo_names if n != target],
                               "initial": initial, "tray": "receiving_tray", "tray_inner": [0.268, 0.168],
                               "tray_floor": 0.008, "seed": seed, "layout_id": layout_id})


def _comparative(seed, layout_id):
    task_id = TASK_IDS[2]
    rng = _rng(task_id, seed, layout_id)
    reference_height = rng.uniform(0.080, 0.094)
    reference_width = rng.uniform(0.060, 0.070)
    objects = {
        "source_tray": _body([-0.28, 0.13, 0], _open_box(0.26, 0.24, 0.026, color="grey"), dynamic=False),
        "zone_a": _body([-0.28, -0.23, 0], _open_box(0.26, 0.17, 0.026, color="red"), dynamic=False),
        "zone_b": _body([0.24, -0.23, 0], _open_box(0.26, 0.17, 0.026, color="blue"), dynamic=False),
        "reference_cup": _body([0.22, 0.28, 0.002], _open_box(reference_width, reference_width, reference_height,
                                                           wall=0.004, floor=0.006, color="white"), mass=0.09),
    }
    # Every variant includes each height/initial-containment conjunction.
    fractions = [0.58, 1.30, 0.72, 1.48, 0.62, 1.25]
    positions = [[-0.34, 0.09], [-0.22, 0.09], [-0.28, 0.20], [0.04, 0.08], [0.21, 0.08], [0.39, 0.08]]
    colors = rng.sample(["green", "purple", "yellow", "orange", "blue", "red"], 6)
    outside_taller = (seed+layout_id) % 2 == 0
    assignments, initial = {}, {}
    for i, fraction in enumerate(fractions):
        name = f"sort_item_{i}"
        inside = i < 3
        height = reference_height*fraction
        width = rng.uniform(0.038, 0.046)
        pos = [positions[i][0]+rng.uniform(-0.004, 0.004), positions[i][1], 0.009 if inside else 0.001]
        shape = "cylinder" if (i+layout_id) % 2 else "block"
        objects[name] = _body(pos, _cargo(width, width, height, colors[i], shape), mass=0.055)
        taller = height > reference_height
        if not inside and taller == outside_taller:
            assignments[name] = "zone_a"
        elif inside and taller != outside_taller:
            assignments[name] = "zone_b"
        initial[name] = {"inside_source": inside, "height": height, "color": colors[i], "shape": shape}
    protected = [name for name in initial if name not in assignments]+["reference_cup"]
    high_a, high_b = ("taller", "shorter") if outside_taller else ("shorter", "taller")
    instruction = public_prompt(task_id, outside_height=high_a, inside_height=high_b)
    return SceneSpec(task_id=task_id, objects=objects, instruction=instruction, step_limit=1600,
                     metadata={"assignments": assignments, "initial": initial, "protected": protected,
                               "reference_height": reference_height, "outside_taller": outside_taller,
                               "tray_inner": [0.248, 0.158], "tray_floor": 0.008,
                               "seed": seed, "layout_id": layout_id})


def _position(state):
    value = np.asarray(state.position, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Invalid body position")
    return value


def _rotation(state):
    return rotation_matrix(state.quaternion)


def _quiet(state):
    linear, angular = np.asarray(state.linear_velocity, dtype=float), np.asarray(state.angular_velocity, dtype=float)
    if linear.shape != (3,) or angular.shape != (3,) or not np.isfinite(linear).all() or not np.isfinite(angular).all():
        return False
    return bool(np.linalg.norm(linear) <= 0.015 and np.linalg.norm(angular) <= 0.15)


def _upright(state, degrees=10):
    return bool(_rotation(state)[2, 2] >= math.cos(math.radians(degrees)))


def _world_vertices(state):
    vertices = np.asarray(state.local_vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("Missing collision geometry")
    return vertices @ _rotation(state).T + _position(state)


def _on(state, support):
    return bool(state.released and support in state.contacts and _quiet(state) and _upright(state))


def _table_supported(state):
    return bool(_on(state, 'table') and abs(float(_world_vertices(state)[:, 2].min())) <= 0.005)


def _relative_vertices(state, support):
    return (_world_vertices(state)-_position(support)) @ _rotation(support)


def _delivered(state, tray, tray_name, inner, floor, metrics, *, upright, wall_margin_m):
    vertices = _relative_vertices(state, tray)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    half = np.asarray(inner)/2
    wall_clearance = float(np.min(np.minimum(lo[:2]+half, half-hi[:2])))
    clearance = wall_clearance - wall_margin_m
    criteria = {
        'released': bool(state.released), 'support_contact': tray_name in state.contacts,
        'quiet': _quiet(state), 'tray_upright': _upright(tray),
        'inside_xy': clearance >= -1e-12,  # Roundoff at exact wall contact.
        'on_floor': abs(float(lo[2])-floor) <= 0.005,
    }
    if upright is not None:
        criteria['upright'] = upright
    if metrics is not None:
        def speed(value):
            value = np.asarray(value, dtype=float)
            return float(np.linalg.norm(value)) if value.shape == (3,) and np.isfinite(value).all() else None

        metrics.update({
            'destination': tray_name, 'criteria': criteria,
            'failed_criteria': [key for key, passed in criteria.items() if not passed],
            'contacts': sorted(state.contacts),
            'tray_relative_lower_m': lo.tolist(), 'tray_relative_upper_m': hi.tolist(),
            'minimum_xy_clearance_m': clearance,
            'wall_clearance_m': wall_clearance, 'required_wall_margin_m': wall_margin_m,
            'floor_height_error_m': float(lo[2]-floor),
            'tilt_degrees': math.degrees(math.acos(float(np.clip(_rotation(state)[2, 2], -1, 1)))),
            'linear_speed_m_s': speed(state.linear_velocity),
            'angular_speed_rad_s': speed(state.angular_velocity),
        })
    return bool(all(criteria.values()))


def _unchanged(state, initial, support, detail=None):
    initial_pos = np.asarray(initial['position'])
    initial_rot = rotation_matrix(initial.get('quaternion', [1, 0, 0, 0]))
    angular = math.acos(float(np.clip((np.trace(initial_rot.T @ _rotation(state))-1)/2, -1, 1)))
    displacement = float(np.linalg.norm(_position(state)-initial_pos))
    if detail is not None:
        detail.update(displacement_m=displacement, rotation_deg=math.degrees(angular),
                      contacts=sorted(state.contacts), support_contact=support in state.contacts,
                      released=bool(state.released), quiet=_quiet(state), upright=_upright(state))
    return bool(displacement <= 0.020 and angular <= math.radians(15) and _on(state, support))


def _separate(labels, states, margin=0.003):
    for index, name in enumerate(labels):
        first = _world_vertices(states[name])
        for other in labels[index+1:]:
            second = _world_vertices(states[other])
            gap = np.maximum(first.min(axis=0)-second.max(axis=0), second.min(axis=0)-first.max(axis=0))
            if max(gap[:2]) < margin:
                return False
    return True


class GeneralizationEvaluator:
    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        self.protected_violations = set()

    def _protected(self, states, name, support, detail=None):
        state = states[name]
        initial = self.spec.objects[name]
        # Taking an unrelated item away and restoring it is still a violation.
        # Do not latch transient contact/velocity noise during initial settling.
        if np.linalg.norm(_position(state)-np.asarray(initial['position'])) > 0.020 or not state.released:
            self.protected_violations.add(name)
        unchanged = _unchanged(state, initial, support, detail)
        preserved = name not in self.protected_violations and unchanged
        if detail is not None:
            detail.update(ever_displaced_or_held=name in self.protected_violations, preserved=preserved)
        return preserved

    def evaluate(self, states: Mapping, ctx):
        checks, metrics = {}, {}
        try:
            if ctx.phase != 'execution':
                return {'complete':False,'checks':{},'score':0.0,'reasons':['execution_not_started'],'metrics':{}}
            missing = set(self.spec.objects)-set(states)
            if missing:
                raise ValueError('Missing bodies: '+', '.join(sorted(missing)))
            # Validate geometry/state before any partial score can be issued.
            for name, state in states.items():
                if name in self.spec.objects:
                    _world_vertices(state)
            if self.spec.task_id == TASK_IDS[0]:
                score = self._matching(states, checks, metrics)
            elif self.spec.task_id == TASK_IDS[1]:
                score = self._rack(states, checks, metrics)
            else:
                score = self._comparative(states, checks, metrics)
            if self.spec.task_id != 'retrieve_from_storage_rack':
                checks['grippers_open'] = bool(ctx.grippers_open)
            complete = bool(checks and all(checks.values()))
            partial = float(score)
            if complete:
                score = 100.0
            return {'complete':complete,'checks':checks,'score':float(score),'progress_score':partial,'completion_bonus':float(score)-partial,
                    'reasons':[name+' not satisfied' for name, ok in checks.items() if not ok], 'metrics':metrics}
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            return {'complete':False,'checks':{},'score':0.0,'reasons':['invalid_state: '+str(exc)],'metrics':{}}

    def _matching(self, states, checks, metrics):
        for pair in self.spec.metadata['pairs']:
            lid, container = states[pair['lid']], states[pair['container']]
            relative = _rotation(container).T @ (_position(lid)-_position(container))
            relative_rotation = _rotation(container).T @ _rotation(lid)
            # Rectangles accept 180-degree symmetry; square accepts quarter turns.
            yaw = abs(math.atan2(relative_rotation[1, 0], relative_rotation[0, 0]))
            period = math.pi/2 if abs(pair['width']-pair['depth']) < 1e-6 else math.pi
            yaw_error = abs((yaw+period/2) % period-period/2)
            expected_z = pair['height']-pair['insertion']
            seated = (np.linalg.norm(relative[:2]) <= 0.0045 and abs(relative[2]-expected_z) <= 0.005
                      and relative_rotation[2, 2] >= math.cos(math.radians(6)) and yaw_error <= math.radians(5))
            checks[pair['lid']+'_seated'] = bool(seated and _on(lid, pair['container']) and _table_supported(container))
            metrics[pair['lid']] = {'xy_error_m':float(np.linalg.norm(relative[:2])),
                                    'height_error_m':float(relative[2]-expected_z), 'yaw_error_deg':math.degrees(yaw_error)}
        checks['distractors_undisturbed'] = all([self._protected(states, name, 'table')
                                               for name in self.spec.metadata['protected']])
        return 25.0*sum(checks[p['lid']+'_seated'] for p in self.spec.metadata['pairs'])

    def _rack(self, states, checks, metrics):
        meta = self.spec.metadata
        metrics['delivery'] = {}
        target = states[meta['target']]
        # A block may rest on any face. Containment still uses its rotated vertices.
        shape = meta['initial'][meta['target']]['shape']
        checks['target_delivered'] = _delivered(target, states[meta['tray']], meta['tray'], meta['tray_inner'],
                                               meta['tray_floor'], metrics['delivery'],
                                               upright=None if shape == 'block' else _upright(target),
                                               wall_margin_m=.004)
        # Visit every neighbor on every substep so a prior disturbance remains recorded.
        neighbors = metrics['neighbors'] = {}
        for name in meta['protected']:
            neighbors[name] = {}
            self._protected(states, name, 'rack', neighbors[name])
        checks['neighbors_preserved'] = all(item['preserved'] for item in neighbors.values())
        metrics['target'] = meta['target']
        return 50.0*checks['target_delivered']+25.0*checks['neighbors_preserved']

    def _comparative(self, states, checks, metrics):
        meta = self.spec.metadata
        metrics['deliveries'] = {}
        for name, zone in meta['assignments'].items():
            detail = metrics['deliveries'][name] = {}
            state = states[name]
            upright = None
            if meta['initial'][name]['shape'] == 'cylinder':
                # Both circular ends can support a standing cylinder.
                upright = bool(abs(_rotation(state)[2, 2]) >= math.cos(math.radians(10)))
            checks[name+'_sorted'] = _delivered(state, states[zone], zone, meta['tray_inner'],
                                                meta['tray_floor'], detail, upright=upright, wall_margin_m=0.)
        for zone in ('zone_a','zone_b'):
            names = [name for name,destination in meta['assignments'].items() if destination==zone]
            checks[zone+'_items_separate'] = _separate(names,states)
        checks['non_targets_preserved'] = all([
            self._protected(states,name,'source_tray' if meta['initial'].get(name,{}).get('inside_source') else 'table')
            for name in meta['protected']])
        metrics['selected_count'] = len(meta['assignments'])
        metrics['reference_height_m'] = meta['reference_height']
        return 60.0*sum(checks[name+'_sorted'] for name in meta['assignments'])/len(meta['assignments'])


def make_evaluator(spec):
    if spec.task_id not in TASK_IDS:
        raise ValueError(f'Unsupported task: {spec.task_id}')
    return GeneralizationEvaluator(spec)


def _pose(position, quaternion=None):
    return {'position':list(position),'quaternion':list(quaternion or [1,0,0,0])}


def solved_poses(spec):
    """Synthetic placements for environment validation, never a policy oracle."""
    poses = {}
    if spec.task_id == TASK_IDS[0]:
        for pair in spec.metadata['pairs']:
            container=spec.objects[pair['container']]
            z=pair['height']-pair['insertion']
            relative=rotation_matrix(container['quaternion']) @ np.array([0,0,z])
            poses[pair['lid']]=_pose(np.asarray(container['position'])+relative,container['quaternion'])
    elif spec.task_id == TASK_IDS[1]:
        tray=spec.objects[spec.metadata['tray']]
        poses[spec.metadata['target']]=_pose(np.asarray(tray['position'])+[0,0,spec.metadata['tray_floor']+0.001])
    else:
        for zone in ('zone_a','zone_b'):
            names=[name for name,destination in spec.metadata['assignments'].items() if destination==zone]
            for index,name in enumerate(names):
                x=(index-(len(names)-1)/2)*0.09
                # The parked grippers overhang the front trays' centre line.
                # Use their rear interior for physics fixtures so tall cargo is
                # released clear of the robot; assets and scoring stay unchanged.
                poses[name]=_pose(np.asarray(spec.objects[zone]['position'])+[x,0.04,spec.metadata['tray_floor']+0.001])
    return poses


def validation_cases(spec):
    good=solved_poses(spec)
    cases=[{'name':'initial_unsolved','sequence':[{'poses':{},'phase':'execution','repeat':3}],'expect_complete':False},
           {'name':'correct_released_arrangement','sequence':[{'poses':good,'phase':'execution','repeat':3}],'expect_complete':True}]
    if spec.task_id == TASK_IDS[0]:
        wrong={name:dict(pose) for name,pose in good.items()}
        wrong['lid_1'],wrong['lid_2']=wrong['lid_2'],wrong['lid_1']
        cases.append({'name':'wrong_matching_lids','sequence':[{'poses':wrong,'phase':'execution','repeat':3}],'expect_complete':False})
    elif spec.task_id == TASK_IDS[1]:
        wrong={name:dict(pose) for name,pose in good.items()}
        protected=spec.metadata['protected'][0]
        wrong[protected]=_pose([0.40,-0.23,0.002])
        cases.append({'name':'neighbor_removed','sequence':[{'poses':wrong,'phase':'execution','repeat':3}],'expect_complete':False})
    else:
        wrong={name:dict(pose) for name,pose in good.items()}
        selected=next(iter(spec.metadata['assignments']))
        wrong[selected]=_pose([0.45,-0.02,0.002])
        cases.append({'name':'selected_object_omitted','sequence':[{'poses':wrong,'phase':'execution','repeat':3}],'expect_complete':False})
        changed={name:dict(pose) for name,pose in good.items()}
        non_target=next(name for name in spec.metadata['protected'] if name!='reference_cup')
        changed[non_target]=_pose([0.45,0.27,0.002])
        cases.append({'name':'non_target_moved','sequence':[{'poses':changed,'phase':'execution','repeat':3}],'expect_complete':False})
    return cases
