"""Physical assembly tasks with open compound geometry and private state scoring.

Every hole/channel is made from separate solid colliders; no filled convex hull,
pose snapping, teleporting controller or hidden fixed joint completes an assembly.
Positions use the table-surface frame, as defined in ``common``.
"""
from __future__ import annotations

from copy import deepcopy
import math
import random
import numpy as np

from .common import SceneSpec, box_part, quiet, rotation_matrix, upright, validate_spec


TASKS = ("insert_slider_into_rail", "connect_plates_with_pin", "assemble_two_level_shelf")
IDENTITY = [1.0, 0.0, 0.0, 0.0]
BLUE = (0.16, 0.43, 0.78)
ORANGE = (0.94, 0.47, 0.13)
GRAY = (0.47, 0.52, 0.57)
GREEN = (0.20, 0.68, 0.39)
RED = (0.84, 0.20, 0.23)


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
    rail_parts += [box_part((.017,length,.012),(s*.0255,0,.040),BLUE) for s in (-1,1)]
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
    return SceneSpec(TASKS[0],objects,
        "Insert the orange flanged slider through the OPEN FRONT END of the blue guide rail, "
        "then slide it along the channel to the rear stop. The rail's narrow top slot retains the "
        "wide lower flange: do not try to drop the slider in from above. Keep its long axis aligned "
        "with the rail and its handle upright. Seat the flange on the channel floor, release it at "
        "the rear stop, open both grippers, and hold still. Entry, constrained travel, final depth "
        "and released physical support are all checked; touching the outside or resting on top is not success.",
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
    return SceneSpec(TASKS[1],objects,
        "Connect the blue lower plate and orange upper plate with the green-headed square pin. "
        "Keep the blue plate's feet on the table, place the orange plate flat on the blue plate, "
        "and align their square through-holes. Insert the pin vertically through BOTH holes until "
        "the green head rests on the orange plate. The pin tip must protrude below the blue plate's "
        "hole but stay clear of the table. Both plates are movable. Do not leave the pin through just "
        "one plate, angled against a rim, or floating above the joint. Release all parts, open both "
        "grippers and wait for a stable assembly.",
        dict(seed=seed,layout_id=layout_id,hole_width=opening,shaft_width=.018,shaft_length=shaft_length,
             lower_panel_bottom=.025,lower_panel_top=.039,upper_thickness=.014,head_half_height=.006,
             assembly_kind='pin'),step_limit=1400)


def _build_shelf(seed,layout_id,rng):
    holes=[[-.075,-.055],[-.075,.055],[.075,-.055],[.075,.055]]
    base_parts=[box_part((.21,.17,.018),(0,0,.009),BLUE)]
    for x,y in holes:
        base_parts += [{**p,'position':[p['position'][0]+x,p['position'][1]+y,p['position'][2]]}
                       for p in _ring((.044,.044),(.026,.026),.018,.032,BLUE)]
    post_parts=[box_part((.020,.020,.035),(0,0,.0175),ORANGE),
                box_part((.034,.034,.140),(0,0,.105),ORANGE),
                box_part((.020,.020,.040),(0,0,.195),ORANGE)]
    panel_parts=_panel_with_holes((.21,.17,.018),holes,.027,GRAY)
    # The exposed post is 22 mm above the panel. A 20 mm cap cavity leaves
    # 2 mm below the skirt when its roof seats on the post tip. Making these
    # lengths equal gave two competing coplanar supports (panel and tip),
    # causing persistent contact-solver angular jitter in the assembled shelf.
    # The cap still surrounds 20 mm of peg; only the post carries its weight.
    cap_roof=.020
    cap_parts=_ring((.040,.040),(.024,.024),0,cap_roof,GREEN)
    cap_parts += [box_part((.040,.040,.008),(0,0,cap_roof+.004),GREEN)]
    base_pos=[rng.uniform(-.02,.02),.15+rng.uniform(-.01,.01),.002]
    base_q=_yaw((-8,0,8)[layout_id%3])
    objects={'base':_obj(base_parts,base_pos,quaternion=base_q,mass=.40),
             'upper_panel':_obj(panel_parts,[-.30,.16,.002],quaternion=_yaw(rng.uniform(-8,8)),mass=.22),
             'lower_load':_obj([box_part((.038,.038,.038),color=RED)],[-.10,-.17,.021],mass=.045),
             'upper_load':_obj([box_part((.036,.036,.036),color=(.82,.70,.12))],[.055,-.17,.020],mass=.04)}
    for i,(x,y) in enumerate(holes):
        objects[f'post_{i}']=_obj(deepcopy(post_parts),[.26+.105*(i%2),.04+.12*(i//2),.002],
                                  quaternion=_yaw(rng.uniform(-15,15)),mass=.07)
        objects[f'cap_{i}']=_obj(deepcopy(cap_parts),[-.43+.075*i,-.13,.002],mass=.025)
    return SceneSpec(TASKS[2],objects,
        "Assemble the two-level shelf from the blue base, four orange posts, grey upper panel and "
        "four green retaining caps. Insert each post's narrow lower peg into one base socket until "
        "seated. Lower the grey panel over all four top pegs so it rests on the post shoulders, then "
        "seat one green cap over each exposed top peg. The sockets and caps are physical slip-fit "
        "connections; nothing snaps or welds automatically. Put the RED block on the lower tier "
        "inside the posts and the YELLOW block on the upper tier. Every post and cap is required. "
        "Keep the base on the table and the shelf upright; release all pieces, open both grippers, "
        "and wait for both loaded tiers to be stable. A panel balanced on fewer posts, a missing cap "
        "or a block held above a tier does not complete the task.",
        dict(seed=seed,layout_id=layout_id,sockets=holes,base_floor=.018,post_shoulder=.175,
             post_tip=.215,panel_thickness=.018,cap_roof=cap_roof,assembly_kind='shelf'),step_limit=2600)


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


def _result(checks,weights,reasons,metrics=None):
    checks={key:bool(value) for key,value in checks.items()}
    return dict(complete=all(checks.values()),checks=checks,
                score=float(sum(weights.get(key,0) for key,value in checks.items() if value)),
                reasons=[reason for key,reason in reasons.items() if not checks.get(key)],metrics=metrics or {})


class RailEvaluator:
    def __init__(self,spec):
        self.spec=spec
        self.reset()

    def reset(self):
        self.previous=None
        self.last_time=None
        self.entered=False

    def evaluate(self,states,ctx):
        m=self.spec.metadata
        if ctx.phase!='execution':
            self.reset()
            return dict(complete=False,checks={},score=0.,reasons=['execution phase not started'])
        try:
            rail,slider=states['rail'],states['slider']
            p,r=_relative(slider,rail)
            aligned=_aligned(r,8,2) and abs(p[0])<=.006 and abs(p[2]-m['floor_z'])<=.005
            if self.last_time is not None and ctx.physics_time<self.last_time:
                self.reset()
            if self.last_time!=ctx.physics_time:
                if self.previous is not None:
                    prev,prev_aligned=self.previous
                    crossed=prev[1]<m['entry_y']<=p[1]
                    # Require an observed, aligned end crossing, not appearance at the goal.
                    if crossed and aligned and prev_aligned and 0<float(p[1]-prev[1])<=.08:
                        self.entered=True
                    if p[1]<m['entry_y']-.030 or not aligned:
                        self.entered=False
                self.previous=(p.copy(),aligned)
                self.last_time=ctx.physics_time
            inside=aligned and m['entry_y']+.026<=p[1]<=m['terminal_y']+.008
            terminal=inside and abs(p[1]-m['terminal_y'])<=.010
            supported=_resting(slider,'rail') and upright(rail) and ctx.grippers_open
            checks={'entered_from_end':self.entered,'inside_channel':inside,
                    'at_rear_stop':terminal,'released_supported':supported}
            return _result(checks,dict(entered_from_end=25,inside_channel=25,at_rear_stop=25,released_supported=25),
                dict(entered_from_end='slider has not crossed the open end while aligned inside the channel',
                     inside_channel='slider flange or heading is outside the retained channel',
                     at_rear_stop='slider has not reached the rear positioning zone',
                     released_supported='slider must be quiet, released, supported by rail and grippers open'),
                {'slider_in_rail_frame':p.tolist(),'entry_observed':self.entered})
        except (KeyError,ValueError,TypeError,AttributeError) as exc:
            return dict(complete=False,checks={},score=0.,reasons=['invalid assembly state: '+str(exc)])


class PinEvaluator:
    def __init__(self,spec):self.spec=spec

    def evaluate(self,states,ctx):
        try:
            a,b,pin=(states[name] for name in ('lower_plate','upper_plate','pin'))
            m=self.spec.metadata
            pb,rb=_relative(b,a)
            pp,rp=_relative(pin,a)
            alignment=bool(np.linalg.norm(pb[:2])<=.004 and abs(pb[2]-m['lower_panel_top'])<=.003
                           and _aligned(rb,8,2) and upright(a))
            # Test every shaft corner at each plate face in each hole's frame.
            clear=True
            intervals=[]
            for plate,lo,hi in ((a,m['lower_panel_bottom'],m['lower_panel_top']),
                                (b,0,m['upper_thickness'])):
                center,rot=_relative(pin,plate)
                direction=rot[:,2]
                if direction[2]<=math.cos(math.radians(7)):
                    clear=False
                    continue
                half=m['shaft_width']/2
                for z in (lo,hi):
                    along=(z-center[2])/direction[2]
                    intervals.append(float(along))
                    if not -m['shaft_length']+.002<=along<=.001:
                        clear=False
                    corners=np.asarray([center+direction*along+rot@np.array([sx*half,sy*half,0])
                                        for sx in (-1,1) for sy in (-1,1)])
                    if np.max(np.abs(corners[:,:2]))>m['hole_width']/2-.0005:
                        clear=False
            head_bottom=pp[2]-m['head_half_height']
            target_top=pb[2]+m['upper_thickness']
            depth=bool(clear and abs(head_bottom-target_top)<=.003 and pp[2]-m['shaft_length']>=.004)
            support=bool(_resting(a,'table') and _resting(b,'lower_plate') and _resting(pin,'upper_plate')
                         and ctx.grippers_open and ctx.phase=='execution')
            return _result({'holes_aligned':alignment,'through_both_plates':clear,'head_seated':depth,'released_supported':support},
                dict(holes_aligned=30,through_both_plates=35,head_seated=20,released_supported=15),
                dict(holes_aligned='plate holes must be coaxial with the upper plate resting flat on the lower',
                     through_both_plates='the pin shaft must pass cleanly through both complete hole depths',
                     head_seated='the pin head must seat on the upper plate with the tip clear of the table',
                     released_supported='all parts must have physical support, be quiet and released'),
                {'upper_in_lower_frame':pb.tolist(),'pin_in_lower_frame':pp.tolist(),'shaft_face_parameters':intervals})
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
            caps_ok=[]
            cap_details=[]
            socket_assignments=[]
            cap_assignments=[]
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
            for i in range(4):
                cap=states[f'cap_{i}']
                nearest=min(range(4),key=lambda j:float(np.linalg.norm(
                    np.asarray(cap.position)[:2]-np.asarray(states[f'post_{j}'].position)[:2])))
                cap_assignments.append(nearest)
                post=states[f'post_{nearest}']
                cp,cr=_relative(cap,post)
                cap_z=m['post_tip']-m['cap_roof']
                xy_error=float(np.linalg.norm(cp[:2]))
                z_error=float(cp[2]-cap_z)
                aligned=_aligned(cr,8,4)
                resting=_resting(cap,f'post_{nearest}')
                caps_ok.append(bool(xy_error<=.0025 and abs(z_error)<=.003 and aligned and resting))
                cap_details.append({'cap':f'cap_{i}','post':f'post_{nearest}',
                    'position_in_post_frame':cp.tolist(),'xy_error_m':xy_error,'height_error_m':z_error,
                    'orientation_ok':bool(aligned),'post_contact':f'post_{nearest}' in cap.contacts,
                    'panel_contact':'upper_panel' in cap.contacts,'released':bool(cap.released),'quiet':quiet(cap),
                    'linear_speed_m_s':float(np.linalg.norm(cap.linear_velocity)),
                    'angular_speed_rad_s':float(np.linalg.norm(cap.angular_velocity))})
            posts_complete=all(posts_ok) and len(set(socket_assignments))==4
            caps_complete=all(caps_ok) and len(set(cap_assignments))==4
            panel_ok=bool(np.linalg.norm(panel_p[:2])<=.003 and abs(panel_p[2]-shelf_z)<=.003
                          and _aligned(panel_r,7,2) and panel.released and quiet(panel)
                          and len(set(panel.contacts)&{f'post_{i}' for i in range(4)})>=3 and posts_complete)
            load_ok=[]
            for name,support,z in [('lower_load','base',m['base_floor']+.019),
                                   ('upper_load','upper_panel',shelf_z+m['panel_thickness']+.018)]:
                load=states[name]
                p,r=_relative(load,base)
                load_ok.append(bool(abs(p[0])<=.040 and abs(p[1])<=.024 and abs(p[2]-z)<=.004
                                    and _aligned(r,12,4) and _resting(load,support)))
            checks={'base_supported':base_ok,'all_posts_seated':posts_complete,'upper_panel_seated':panel_ok,
                    'all_caps_seated':caps_complete,'lower_load_placed':load_ok[0],
                    'upper_load_placed':load_ok[1],'released_complete':bool(ctx.phase=='execution' and ctx.grippers_open
                       and all(s.released and quiet(s) for s in states.values()))}
            return _result(checks,dict(base_supported=5,all_posts_seated=25,upper_panel_seated=20,all_caps_seated=20,
                                      lower_load_placed=10,upper_load_placed=10,released_complete=10),
                dict(base_supported='base must remain upright and supported on the table',
                     all_posts_seated='each of the four posts must be seated upright in its base socket',
                     upper_panel_seated='upper panel must fit over all four pegs and rest on their shoulders',
                     all_caps_seated='each top peg must carry a seated retaining cap',
                     lower_load_placed='red block must rest on the lower tier inside the posts',
                     upper_load_placed='yellow block must rest on the upper tier inside the posts',
                     released_complete='all parts must be quiet and released with both grippers open'),
                {'post_checks':posts_ok,'cap_checks':caps_ok,'socket_assignments':socket_assignments,
                 'cap_assignments':cap_assignments,'cap_details':cap_details,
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
        poses={'base':_pose(pos,q),'upper_panel':_pose(_world(pos,q,[0,0,shelf_z]),q),
               'lower_load':_pose(_world(pos,q,[0,0,m['base_floor']+.019]),q),
               'upper_load':_pose(_world(pos,q,[0,0,shelf_z+m['panel_thickness']+.018]),q)}
        for i,(x,y) in enumerate(m['sockets']):
            poses[f'post_{i}']=_pose(_world(pos,q,[x,y,m['base_floor']]),q)
            poses[f'cap_{i}']=_pose(_world(pos,q,[x,y,m['base_floor']+m['post_tip']-m['cap_roof']]),q)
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
    missing=deepcopy(solved);missing['cap_0']=_pose(spec.objects['cap_0']['position'])
    # A floating block directly over its target becomes correct after falling.
    # Place it on the tabletop outside the shelf footprint instead.
    wrong_tier=deepcopy(solved)
    base=solved['base']
    wrong_tier['upper_load']=_pose(_world(base['position'],base['quaternion'],[.24,0,.018]),base['quaternion'])
    # Let each support settle before adding the next layer. Simultaneously
    # teleporting all twelve bodies to exactly touching surfaces starts an
    # artificial multi-body impact through the post/panel/cap stack. Small
    # clearances let gravity establish contacts;
    # no actor is fixed in place and the evaluator's tolerances are unchanged.
    def layer(names,clearance=0):
        poses={name:deepcopy(solved[name]) for name in names}
        for pose in poses.values():pose['position'][2]+=clearance
        return dict(poses=poses,phase='execution',repeat=5)
    assembly_sequence=[layer(['base',*(f'post_{i}' for i in range(4))]),
                       layer(['upper_panel'],.0015),
                       layer([f'cap_{i}' for i in range(4)],.0018),
                       layer(['lower_load','upper_load'],.001)]
    return [dict(name='complete_loaded_shelf',sequence=assembly_sequence,expect_complete=True),
            dict(name='missing_cap_rejected',sequence=[dict(poses=missing,phase='execution',repeat=3)],expect_complete=False),
            dict(name='upper_load_left_on_table_rejected',sequence=[dict(poses=wrong_tier,phase='execution',repeat=3)],expect_complete=False)]
