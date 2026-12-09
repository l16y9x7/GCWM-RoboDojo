"""Pure task geometry contracts; private evaluator state never enters observations.

All positions are metres relative to the centre of the table's top surface.
Quaternion order is wxyz. Contacts name actual PhysX contact counterparts.
"""
from dataclasses import dataclass, field
from itertools import product
import math
import numpy as np
from .tableware_relations import rotation_matrix


@dataclass
class SceneSpec:
    task_id: str
    objects: dict
    instruction: str
    metadata: dict = field(default_factory=dict)
    step_limit: int = 1200
    preview_instruction: str | None = None
    execution_poses: dict = field(default_factory=dict)


@dataclass
class BodyState:
    position: np.ndarray
    quaternion: np.ndarray
    local_vertices: np.ndarray
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    contacts: frozenset = field(default_factory=frozenset)
    released: bool = True


@dataclass
class EvalContext:
    physics_time: float
    phase: str = 'execution'
    grippers_open: bool = True


def box_part(size, position=(0,0,0), color=(0.55,0.55,0.55), **kwargs):
    return dict(type='box',size=list(size),position=list(position),color=list(color),**kwargs)


def cylinder_part(radius, height, position=(0,0,0), color=(0.55,0.55,0.55), **kwargs):
    return dict(type='cylinder',radius=float(radius),height=float(height),position=list(position),color=list(color),**kwargs)


def sphere_part(radius, position=(0,0,0), color=(0.55,0.55,0.55), **kwargs):
    return dict(type='sphere',radius=float(radius),position=list(position),color=list(color),**kwargs)


def box_vertices(size, position=(0,0,0)):
    return np.asarray(list(product((-0.5,0.5),repeat=3))) * np.asarray(size) + np.asarray(position)


def part_vertices(part):
    kind=part['type']
    if kind=='box':
        vertices=box_vertices(part['size'])
    elif kind=='convex':
        vertices=np.asarray(part['vertices'],dtype=float)
        if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<4:
            raise ValueError('A convex part needs at least four 3D vertices')
    elif kind=='cylinder':
        r,h=float(part['radius']),float(part['height'])
        vertices=np.asarray([[r*math.cos(a),r*math.sin(a),z] for a in np.linspace(0,2*math.pi,32,endpoint=False) for z in (-h/2,h/2)])
        axis=part.get('axis','Z').upper()
        if axis=='X':vertices=vertices[:,[2,0,1]]
        elif axis=='Y':vertices=vertices[:,[0,2,1]]
        elif axis!='Z':raise ValueError('Invalid cylinder axis')
    elif kind=='sphere':
        r=float(part['radius'])
        vertices=np.asarray([[r*math.sin(t)*math.cos(a),r*math.sin(t)*math.sin(a),r*math.cos(t)]
                             for t in np.linspace(0,math.pi,17) for a in np.linspace(0,2*math.pi,32,endpoint=False)])
    else:raise ValueError('Unsupported primitive '+str(kind))
    return vertices@rotation_matrix(part.get('quaternion',[1,0,0,0])).T+np.asarray(part.get('position',[0,0,0]))


def object_vertices(obj, *, collision_only=True):
    parts=[p for p in obj['parts'] if not collision_only or p.get('collision',True)]
    if not parts:parts=obj['parts']  # visual-only objects are not evaluated as contacts
    return np.concatenate([part_vertices(p) for p in parts])


def state_from_spec(obj, *, contacts=(), released=True, position=None, quaternion=None):
    return BodyState(np.asarray(obj['position'] if position is None else position,dtype=float),
                     np.asarray(obj.get('quaternion',[1,0,0,0]) if quaternion is None else quaternion,dtype=float),
                     object_vertices(obj),contacts=frozenset(contacts),released=released)


def bounds(state):
    points=np.asarray(state.local_vertices)@rotation_matrix(state.quaternion).T+np.asarray(state.position)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Invalid body geometry')
    return np.stack([points.min(axis=0),points.max(axis=0)])


def quiet(state, linear=0.02, angular=0.2):
    lv,av=np.asarray(state.linear_velocity),np.asarray(state.angular_velocity)
    return bool(np.isfinite(lv).all() and np.isfinite(av).all() and np.linalg.norm(lv)<=linear and np.linalg.norm(av)<=angular)


def upright(state, degrees=10):
    return bool(rotation_matrix(state.quaternion)[2,2]>=math.cos(math.radians(degrees)))


def supported_on(state, support='table'):
    return bool(state.released and support in state.contacts)


def inside_xy(state, region, margin=0.0):
    box=bounds(state)
    area=bounds(region) if isinstance(region,BodyState) else np.asarray(region)
    return bool(np.all(box[0,:2]>=area[0,:2]+margin) and np.all(box[1,:2]<=area[1,:2]-margin))


def pose_near(state, position, quaternion=None, position_tolerance=0.015, angle_degrees=10):
    if np.linalg.norm(np.asarray(state.position)-position)>position_tolerance:return False
    if quaternion is None:return True
    r=rotation_matrix(state.quaternion).T@rotation_matrix(quaternion)
    return bool((np.trace(r)-1)/2>=math.cos(math.radians(angle_degrees)))


def validate_spec(spec):
    if not spec.objects or not spec.instruction:raise ValueError('Empty task specification')
    for name,obj in spec.objects.items():
        if not name.replace('_','').isalnum():raise ValueError('Invalid object label')
        p=np.asarray(obj['position'])
        if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Invalid position '+name)
        rotation_matrix(obj.get('quaternion',[1,0,0,0]))
        if not obj.get('parts'):raise ValueError('Empty object '+name)
        for part in obj['parts']:
            if part['type']=='box' and (len(part['size'])!=3 or min(part['size'])<=0):raise ValueError('Invalid box')
            if part['type'] in ('sphere','cylinder') and part['radius']<=0:raise ValueError('Invalid radius')
            if part['type']=='cylinder' and part['height']<=0:raise ValueError('Invalid cylinder')
            if not np.isfinite(part_vertices(part)).all():raise ValueError('Invalid primitive')
    return spec
