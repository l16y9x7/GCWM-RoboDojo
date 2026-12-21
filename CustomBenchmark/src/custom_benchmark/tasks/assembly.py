"""Physical assembly tasks with open compound geometry and private state scoring.

Every hole/channel is made from separate solid colliders; no filled convex hull,
pose snapping, teleporting controller or hidden fixed joint completes an assembly.
Positions use the table-surface frame, as defined in ``common``.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import random
import numpy as np

from .prompts import public_prompt
from .common import SceneSpec, box_part, part_vertices, quiet, rotation_matrix, upright, validate_spec


TASKS = ("insert_slider_into_rail", "connect_plates_with_pin", "assemble_two_level_shelf")
IDENTITY = [1.0, 0.0, 0.0, 0.0]
BLUE = (0.16, 0.43, 0.78)
ORANGE = (0.94, 0.47, 0.13)
GRAY = (0.47, 0.52, 0.57)
GREEN = (0.20, 0.68, 0.39)
RED = (0.84, 0.20, 0.23)
RAIL_LIP_THICKNESS = .012

# Capture once when the worker loads this task module, not from a later checkout.
try:
    TASK_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if __file__.endswith(".py") else None
except OSError:
    TASK_SOURCE_SHA256 = None


def _yaw(degrees):
    radians = math.radians(degrees) / 2
    return [math.cos(radians), 0.0, 0.0, math.sin(radians)]


def _obj(parts, position, *, quaternion=None, mass=0.08, dynamic=True):
    return dict(parts=parts, position=list(position), quaternion=quaternion or IDENTITY.copy(),
                mass=mass, dynamic=dynamic)


def _ring(outer, opening, bottom, height, color):
    """Four rectangular solids surrounding a genuinely empty rectangular hole."""
    x, y = outer
    ix, iy = opening
    if min(x-ix, y-iy, height) <= 0:
        raise ValueError("Ring opening must fit strictly within its outer dimensions")
    z = bottom + height/2
    return [box_part(((x-ix)/2, y, height), (sign*(x+ix)/4, 0, z), color) for sign in (-1,1)] + [
        box_part((ix, (y-iy)/2, height), (0, sign*(y+iy)/4, z), color) for sign in (-1,1)]


def _panel_with_holes(size, holes, opening, color):
    """Partition a plate into nonoverlapping boxes while leaving all holes open."""
    width, depth, height = size
    xs = sorted(set([-width/2, width/2] + [x+s*opening/2 for x,y in holes for s in (-1,1)]))
    ys = sorted(set([-depth/2, depth/2] + [y+s*opening/2 for x,y in holes for s in (-1,1)]))
    parts=[]
    for x0,x1 in zip(xs,xs[1:]):
        for y0,y1 in zip(ys,ys[1:]):
            cx,cy=(x0+x1)/2,(y0+y1)/2
            if any(abs(cx-x)<opening/2 and abs(cy-y)<opening/2 for x,y in holes):
                continue
            parts.append(box_part((x1-x0,y1-y0,height),(cx,cy,height/2),color))
    return parts


def _world(origin, quaternion, point):
    return (np.asarray(origin)+rotation_matrix(quaternion)@np.asarray(point)).tolist()


def _pose(position, quaternion=IDENTITY):
    return dict(position=list(position), quaternion=list(quaternion))


def _build_rail(seed, layout_id, rng):
    length = (0.25, 0.27, 0.29)[seed % 3]
    rail_pos = [rng.uniform(-0.065,0.065), rng.uniform(0.04,0.085), 0]
    orientation = _yaw((-12,0,12)[layout_id % 3])
    # A flat approach apron supports the flange before it crosses the end gate.
    rail_parts = [box_part((.090,length+.08,.010),(0,-.04,.005),GRAY)]
    rail_parts += [box_part((.011,length,.050),(s*.0395,0,.035),GRAY) for s in (-1,1)]
    # The 34 mm top opening cannot admit the slider's 56 mm lower flange.
    rail_parts += [box_part((.017,length,RAIL_LIP_THICKNESS),(s*.0255,0,.040),BLUE) for s in (-1,1)]
    rail_parts += [box_part((.090,.012,.060),(0,length/2,.030),BLUE)]
    slider_parts = [box_part((.056,.052,.016),(0,0,.008),ORANGE),
                    box_part((.024,.035,.054),(0,0,.043),ORANGE)]
    entry = -length/2
    terminal = length/2-.006-.026-.003
    objects = {
        'rail':_obj(rail_parts,rail_pos,quaternion=orientation,dynamic=False,mass=.5),
        'slider':_obj(slider_parts,[rng.uniform(-.28,-.22),rng.uniform(-.19,-.13),.002],
                      quaternion=_yaw(rng.uniform(-45,45)),mass=.065),
    }
    return SceneSpec(TASKS[0],objects,public_prompt(TASKS[0]),
        dict(seed=seed,layout_id=layout_id,rail_length=length,entry_y=entry,terminal_y=terminal,
             slider_width=.056,channel_width=.068,top_opening=.034,flange_height=.016,
             floor_z=.010,lip_bottom_z=.034,assembly_kind='rail'),step_limit=1200)


def _build_pin(seed, layout_id, rng):
    # Blue lower plate has feet, leaving clearance for the pin below both holes.
    opening = (.027,.028,.029)[seed % 3]
    lower = _ring((.135,.115),(opening,opening),.025,.014,BLUE)
    lower += [box_part((.020,.020,.025),(x,y,.0125),BLUE)
              for x in (-.050,.050) for y in (-.040,.040)]
    upper = _ring((.135,.115),(opening,opening),0,.014,ORANGE)
    shaft_length=.048
    pin=[box_part((.018,.018,shaft_length),(0,0,-shaft_length/2),GRAY),
         box_part((.040,.040,.012),(0,0,0),GREEN)]
    objects={
        'lower_plate':_obj(lower,[-.15+rng.uniform(-.02,.02),.10,.002],quaternion=_yaw(rng.uniform(-10,10)),mass=.20),
        'upper_plate':_obj(upper,[.18,.10,.002],quaternion=_yaw(rng.uniform(-35,35)),mass=.12),
        # Store upright on its shaft tip; the green head remains easy to grasp.
        'pin':_obj(pin,[rng.uniform(-.04,.04),-.18,shaft_length+.002],quaternion=_yaw(rng.uniform(-40,40)),mass=.035),
    }
    return SceneSpec(TASKS[1],objects,public_prompt(TASKS[1]),
        dict(seed=seed,layout_id=layout_id,hole_width=opening,shaft_width=.018,shaft_length=shaft_length,
             lower_panel_bottom=.025,lower_panel_top=.039,upper_thickness=.014,head_half_height=.006,
             assembly_kind='pin'),step_limit=1400)


def _build_shelf(seed,layout_id,rng):
    holes=[[-.075,-.055],[-.075,.055],[.075,-.055],[.075,.055]]
    base_parts=[box_part((.21,.17,.018),(0,0,.009),BLUE)]
    for x,y in holes:
        base_parts += [{**p,'position':[p['position'][0]+x,p['position'][1]+y,p['position'][2]]}
                       for p in _ring((.044,.044),(.022,.022),.018,.032,BLUE)]
    post_parts=[box_part((.020,.020,.035),(0,0,.0175),ORANGE),
                box_part((.034,.034,.140),(0,0,.105),ORANGE),
                box_part((.020,.020,.040),(0,0,.195),ORANGE)]
    panel_parts=_panel_with_holes((.21,.17,.018),holes,.027,GRAY)
    base_pos=[rng.uniform(-.02,.02),.15+rng.uniform(-.01,.01),.002]
    base_q=_yaw((-8,0,8)[layout_id%3])
    objects={'base':_obj(base_parts,base_pos,quaternion=base_q,mass=.40),
             'upper_panel':_obj(panel_parts,[-.30,.16,.002],quaternion=_yaw(rng.uniform(-8,8)),mass=.22)}
    for i,(x,y) in enumerate(holes):
        objects[f'post_{i}']=_obj(deepcopy(post_parts),[.26+.105*(i%2),.04+.12*(i//2),.002],
                                  quaternion=_yaw(rng.uniform(-15,15)),mass=.07)
    return SceneSpec(TASKS[2],objects,public_prompt(TASKS[2]),
        dict(seed=seed,layout_id=layout_id,sockets=holes,base_floor=.018,post_shoulder=.175,
             panel_thickness=.018,assembly_kind='shelf'),step_limit=2600)


def build_task(task_id,seed,layout_id):
    if task_id not in TASKS:
        raise ValueError('Unknown assembly task: '+task_id)
    if type(seed) is not int or seed not in (0,1,2) or type(layout_id) is not int or layout_id<0:
        raise ValueError('Expected seed 0/1/2 and a nonnegative integer layout')
    rng=random.Random(f'custom10:{task_id}:{seed}:{layout_id}:v1')
    builder={TASKS[0]:_build_rail,TASKS[1]:_build_pin,TASKS[2]:_build_shelf}[task_id]
    return validate_spec(builder(seed,layout_id,rng))


def _relative(body,frame):
    r=rotation_matrix(frame.quaternion)
    return r.T@(np.asarray(body.position)-np.asarray(frame.position)),r.T@rotation_matrix(body.quaternion)


def _aligned(rotation,degrees=8,symmetry=1):
    # Geometrically identical rotations cannot be distinguished by the policy
    # and must not become hidden orientation targets (square pegs/caps, etc.).
    threshold=1+2*math.cos(math.radians(degrees))
    return any(np.trace(rotation@rotation_matrix(_yaw(-360*i/symmetry)))>=threshold
               for i in range(symmetry))


def _resting(body,support):
    return bool(body.released and support in body.contacts and quiet(body))


def _result(checks,partial_score,reasons,metrics=None):
    checks={key:bool(value) for key,value in checks.items()}
    return dict(complete=all(checks.values()),checks=checks,
                score=100.0 if all(checks.values()) else float(partial_score), progress_score=float(partial_score),
                completion_bonus=float(100-partial_score) if all(checks.values()) else 0.,
                reasons=[reason for key,reason in reasons.items() if not checks.get(key)],metrics=metrics or {})


class RailEvaluator:
    def __init__(self,spec):
        self.spec=spec
        flange,handle=spec.objects['slider']['parts']
        self.flange=part_vertices(flange)
        # Each pair spans one vertical edge of the handle box.
        self.handle_edges=part_vertices(handle).reshape(4,2,3)
        self.reset()

    def reset(self):
        self.previous=None
        self.last_time=None
        self.entered=False
        self.in_track_from_front=False

    def _gate_geometry(self,p,r):
        m=self.spec.metadata
        flange=self.flange@r.T+p
        tolerance=.0005  # half a millimetre for physics contact and pose noise
        if (r[2,2]<=0 or abs(r[1,1])<abs(r[0,1])
                or np.max(np.abs(flange[:,0]))>m['channel_width']/2+tolerance
                or flange[:,2].min()<m['floor_z']-tolerance
                or flange[:,2].max()>m['lip_bottom_z']+tolerance):
            return flange,False
        # Only the handle section at the retaining lips has to fit the top slot.
        edges=self.handle_edges@r.T+p
        bottom,delta=edges[:,0],edges[:,1]-edges[:,0]
        heights=np.array([m['lip_bottom_z'],m['lip_bottom_z']+RAIL_LIP_THICKNESS])
        fraction=np.clip((heights-bottom[:,2,None])/delta[:,2,None],0,1)
        handle_x=bottom[:,0,None]+fraction*delta[:,0,None]
        return flange,bool(np.max(np.abs(handle_x))<=m['top_opening']/2+tolerance)

    def evaluate(self,states,ctx):
        m=self.spec.metadata
        if ctx.phase!='execution':
            self.reset()
            return dict(complete=False,checks={},score=0.,reasons=['execution phase not started'])
        try:
            rail,slider=states['rail'],states['slider']
            p,r=_relative(slider,rail)
            flange,fits=self._gate_geometry(p,r)
            if self.last_time is not None and ctx.physics_time<self.last_time:
                self.reset()
            if self.last_time!=ctx.physics_time:
                if self.previous is not None:
                    prev,prev_q=self.previous
                    advance=p[1]-prev[1]
                    if fits and prev[1]<m['entry_y']<=p[1] and advance<=.08:
                        fraction=(m['entry_y']-prev[1])/advance
                        q=slider.quaternion
                        if np.dot(prev_q,q)<0:
                            q=-q
                        gate_r=rotation_matrix(rail.quaternion).T@rotation_matrix(prev_q+fraction*(q-prev_q))
                        _,passed=self._gate_geometry(prev+fraction*(p-prev),gate_r)
                        if passed:
                            self.entered=True
                            self.in_track_from_front=True
                # The entry milestone is historical. Only a physical exit
                # invalidates the front-entry path used for final seating.
                if (flange[:,1].max()<m['entry_y'] or flange[:,1].min()>m['rail_length']/2
                        or flange[:,0].min()>m['channel_width']/2 or flange[:,0].max()<-m['channel_width']/2
                        or flange[:,2].min()>m['lip_bottom_z']+RAIL_LIP_THICKNESS
                        or flange[:,2].max()<m['floor_z']):
                    self.in_track_from_front=False
                self.previous=(p.copy(),np.array(slider.quaternion,copy=True))
                self.last_time=ctx.physics_time
            inside=fits and flange[:,1].min()>=m['entry_y']-.0005 and p[1]<=m['terminal_y']+.008
            terminal=inside and abs(p[1]-m['terminal_y'])<=.010
            on_floor=abs(flange[:,2].min()-m['floor_z'])<=.005
            supported=on_floor and _resting(slider,'rail') and upright(rail) and ctx.grippers_open
            checks={'entered_from_end':self.entered,'current_entry_from_end':self.in_track_from_front,'inside_channel':inside,
                    'at_rear_stop':terminal,'released_supported':supported}
            return _result(checks,30 if self.entered else 0,
                dict(entered_from_end='slider has not crossed the open end while aligned inside the channel',
                     current_entry_from_end='current placement needs a continuous path from the open front end',
                     inside_channel='slider flange or heading is outside the retained channel',
                     at_rear_stop='slider has not reached the rear positioning zone',
                     released_supported='slider must be quiet, released, supported by rail and grippers open'),
                {'slider_in_rail_frame':p.tolist(),'entry_observed':self.entered})
        except (KeyError,ValueError,TypeError,AttributeError) as exc:
            return dict(complete=False,checks={},score=0.,reasons=['invalid assembly state: '+str(exc)])


class PinEvaluator:
    # Allow small solver penetration at contact. A positive air gap is optional.
    wall_tolerance=.0005

    def __init__(self,spec):
        self.spec=spec
        shaft,head=spec.objects['pin']['parts']
        self.tip=part_vertices(shaft).reshape(4,2,3)[:,0]
        self.head_base=part_vertices(head).reshape(4,2,3)[:,0]

    def evaluate(self,states,ctx):
        try:
            a,b,pin=(states[name] for name in ('lower_plate','upper_plate','pin'))
            m=self.spec.metadata
            pb,rb=_relative(b,a)
            pp,rp=_relative(pin,a)
            alignment=bool(np.linalg.norm(pb[:2])<=.004 and abs(pb[2]-m['lower_panel_top'])<=.003
                           and _aligned(rb,8,2) and upright(a))
            # Intersect all four longitudinal edges with both faces. For straight
            # edges in a square bore these endpoints bound the full passage.
            holes={}
            intervals=[]
            for name,plate,lo,hi in (('lower_plate',a,m['lower_panel_bottom'],m['lower_panel_top']),
                                     ('upper_plate',b,0,m['upper_thickness'])):
                center,rot=_relative(pin,plate)
                direction=rot[:,2]
                detail=holes[name]=dict(axis_cosine=float(direction[2]),passes=False)
                if direction[2]<=math.cos(math.radians(7)):
                    continue
                faces=np.array([lo,hi])
                intervals.extend(((faces-center[2])/direction[2]).tolist())
                edges=center+self.tip[:,:2]@rot[:,:2].T
                along=(faces[:,None]-edges[:,2])/direction[2]
                xy=edges[:,:2]+along[:,:,None]*direction[:2]
                gaps=m['hole_width']/2-np.max(np.abs(xy),axis=(1,2))
                spans=bool(np.min(along)>=-m['shaft_length'] and np.max(along)<=0)
                detail.update(face_clearance_m=gaps.tolist(),full_depth=spans,
                              passes=bool(spans and np.min(gaps)>=-self.wall_tolerance-1e-12))
            tip_below=float(m['lower_panel_bottom']-np.max(pp[2]+self.tip@rp[2]))
            tip_height=float(np.min(pin.position[2]+self.tip@rotation_matrix(pin.quaternion)[2]))
            pc,rc=_relative(pin,b)
            head_gap=float(np.min(pc[2]+self.head_base@rc[2])-m['upper_thickness'])
            head_contact='upper_plate' in pin.contacts
            seated=head_contact and abs(head_gap)<=.003
            clear=all(h['passes'] for h in holes.values())
            support=bool(_resting(a,'table') and _resting(b,'lower_plate') and _resting(pin,'upper_plate')
                         and ctx.grippers_open and ctx.phase=='execution')
            return _result({'holes_aligned':alignment,'through_both_plates':clear,'head_seated':seated,
                            'tip_protrudes':tip_below>0,'tip_clear_of_table':tip_height>0 and 'table' not in pin.contacts,
                            'released_supported':support},
                0,
                dict(holes_aligned='plate holes must be coaxial with the upper plate resting flat on the lower',
                     through_both_plates='the pin shaft must pass cleanly through both complete hole depths',
                     head_seated='the pin head must rest on the upper plate',
                     tip_protrudes='the whole pin tip must extend below the lower hole',
                     tip_clear_of_table='the pin tip must clear the table',
                     released_supported='all parts must have physical support, be quiet and released'),
                {'upper_in_lower_frame':pb.tolist(),'pin_in_lower_frame':pp.tolist(),'shaft_face_parameters':intervals,
                 'holes':holes,'wall_tolerance_m':self.wall_tolerance,'head_gap_m':head_gap,
                 'upper_contact':head_contact,'tip_protrusion_m':tip_below,'tip_table_clearance_m':tip_height,
                 'contacts':{name:sorted(states[name].contacts) for name in ('lower_plate','upper_plate','pin')}})
        except (KeyError,ValueError,TypeError,AttributeError) as exc:
            return dict(complete=False,checks={},score=0.,reasons=['invalid assembly state: '+str(exc)])


class ShelfEvaluator:
    def __init__(self,spec):self.spec=spec

    def evaluate(self,states,ctx):
        try:
            base,panel=states['base'],states['upper_panel']
            m=self.spec.metadata
            panel_p,panel_r=_relative(panel,base)
            shelf_z=m['base_floor']+m['post_shoulder']
            base_ok=bool(_resting(base,'table') and upright(base))
            posts_ok=[]
            socket_assignments=[]
            sockets=np.asarray(m['sockets'])
            # Posts and caps are visually interchangeable: judge a one-to-one
            # physical fit, never a hidden object-index-to-socket assignment.
            for i in range(4):
                post=states[f'post_{i}']
                p,r=_relative(post,base)
                socket=int(np.argmin(np.linalg.norm(sockets-p[:2],axis=1)))
                socket_assignments.append(socket)
                posts_ok.append(bool(np.linalg.norm(p[:2]-sockets[socket])<=.003 and abs(p[2]-m['base_floor'])<=.003
                                     and _aligned(r,7,4) and _resting(post,'base')))
            seated = {socket for socket, ok in zip(socket_assignments, posts_ok) if ok}
            posts_complete = len(seated) == 4
            panel_ok=bool(np.linalg.norm(panel_p[:2])<=.003 and abs(panel_p[2]-shelf_z)<=.003
                          and _aligned(panel_r,7,2) and panel.released and quiet(panel)
                          and {f'post_{i}' for i in range(4)}.issubset(panel.contacts) and posts_complete)
            checks={'base_supported':base_ok, 'all_posts_seated':posts_complete, 'upper_panel_seated':panel_ok,
                    'released_complete':ctx.phase=='execution' and ctx.grippers_open}
            return _result(checks,10*len(seated),
                dict(base_supported='base must rest upright on the table',
                     all_posts_seated='seat one post in each socket',
                     upper_panel_seated='place the panel over all four pegs onto their shoulders',
                     released_complete='release the assembly and open both grippers'),
                {'post_checks':posts_ok,'socket_assignments':socket_assignments,
                 'upper_panel_in_base_frame':panel_p.tolist()})
        except (KeyError,ValueError,TypeError,AttributeError) as exc:
            return dict(complete=False,checks={},score=0.,reasons=['invalid assembly state: '+str(exc)])


def make_evaluator(spec):
    return {TASKS[0]:RailEvaluator,TASKS[1]:PinEvaluator,TASKS[2]:ShelfEvaluator}[spec.task_id](spec)


def solution_poses(spec):
    """Private fixture targets for physics validation, never an observation field."""
    m=spec.metadata
    if spec.task_id==TASKS[0]:
        rail=spec.objects['rail']
        return {'slider':_pose(_world(rail['position'],rail['quaternion'],[0,m['terminal_y'],m['floor_z']]),rail['quaternion'])}
    if spec.task_id==TASKS[1]:
        a=spec.objects['lower_plate'];pos=list(a['position']);pos[2]=0
        q=a['quaternion']
        return {'lower_plate':_pose(pos,q),
                'upper_plate':_pose(_world(pos,q,[0,0,m['lower_panel_top']]),q),
                'pin':_pose(_world(pos,q,[0,0,m['lower_panel_top']+m['upper_thickness']+m['head_half_height']]),q)}
    if spec.task_id==TASKS[2]:
        base=spec.objects['base'];pos=list(base['position']);pos[2]=0;q=base['quaternion']
        shelf_z=m['base_floor']+m['post_shoulder']
        poses={'base':_pose(pos,q),'upper_panel':_pose(_world(pos,q,[0,0,shelf_z]),q)}
        for i,(x,y) in enumerate(m['sockets']):
            poses[f'post_{i}']=_pose(_world(pos,q,[x,y,m['base_floor']]),q)
        return poses
    raise ValueError(spec.task_id)


def validation_cases(spec):
    solved=solution_poses(spec)
    if spec.task_id==TASKS[0]:
        rail=spec.objects['rail'];m=spec.metadata
        ys=[m['entry_y']-.04,m['entry_y']-.01,m['entry_y']+.025,0,.06,m['terminal_y']]
        sequence=[dict(poses={'slider':_pose(_world(rail['position'],rail['quaternion'],[0,y,m['floor_z']]),rail['quaternion'])},
                       phase='execution',repeat=3) for y in ys]
        return [dict(name='entered_and_seated',sequence=sequence,expect_complete=True),
                dict(name='teleported_from_above_rejected',sequence=[dict(poses=solved,phase='execution',repeat=3)],expect_complete=False)]
    if spec.task_id==TASKS[1]:
        wrong=deepcopy(solved)
        # Move the upper plate completely away; gravity must not resolve the
        # counterexample into an aligned two-plate assembly.
        lower=solved['lower_plate']
        wrong['upper_plate']=_pose(_world(lower['position'],lower['quaternion'],[.20,0,0]),lower['quaternion'])
        wrong['pin']=_pose(_world(lower['position'],lower['quaternion'],[0,0,spec.metadata['shaft_length']]),lower['quaternion'])
        # A raised but aligned pin simply drops into the holes. Instead leave
        # its shaft tip supported on solid material beside the upper hole.
        rim=deepcopy(solved)
        upper=solved['upper_plate']
        rim['pin']=_pose(_world(upper['position'],upper['quaternion'],
                               [.040,0,spec.metadata['upper_thickness']+spec.metadata['shaft_length']]),upper['quaternion'])
        return [dict(name='pin_through_both_plates',sequence=[dict(poses=solved,phase='execution',repeat=4)],expect_complete=True),
                dict(name='one_plate_only_rejected',sequence=[dict(poses=wrong,phase='execution',repeat=3)],expect_complete=False),
                dict(name='pin_resting_on_rim_rejected',sequence=[dict(poses=rim,phase='execution',repeat=3)],expect_complete=False)]
    posts={name:pose for name,pose in solved.items() if name!='upper_panel'}
    panel=deepcopy(solved['upper_panel'])
    panel['position'][2]+=.0015
    return [dict(name='four_posts_and_panel',sequence=[dict(poses=posts,phase='execution',repeat=5),
                 dict(poses={'upper_panel':panel},phase='execution',repeat=5)],expect_complete=True),
            dict(name='posts_without_panel',sequence=[dict(poses=posts,phase='execution',repeat=5)],expect_complete=False)]
