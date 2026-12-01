"""Restore native state or reconstruct a fixed layout from executed actions."""
from functools import partial

def translated_instances(objects, saved):
    def split(name):
        asset, sep, suffix = name.rpartition("_")
        return (asset, int(suffix)) if sep and suffix.isascii() and suffix.isdigit() else None

    live = {name: split(name) for name in objects}
    old = {name: split(name) for name in saved}
    if not live or len(live) != len(old) or None in live.values() or None in old.values():
        return {}
    offset = min(x[1] for x in old.values()) - min(x[1] for x in live.values())
    mapping = {name: f"{asset}_{number + offset}" for name, (asset, number) in live.items()}
    if (set(mapping.values()) == set(saved) and
            all(objects[name][0] == saved[target]["kind"] for name, target in mapping.items())):
        return mapping
    return {}


def restore(env, slot, data, *, after_replay=False):
    import numpy as np
    import torch
    from .command_state import capture
    from .command_state import station_bodies

    paths = getattr(env, '_station_physics_paths', ())
    if len(paths) != env.num_envs or len(set(paths)) != len(paths):
        raise ValueError('Command restore requires independently stepped physics scenes')
    if env.take_action_cnt[slot] != (data["action_step"] if after_replay else 0):
        raise ValueError('Restore did not start at the expected action boundary')
    lm = env.scene_manager.layout_manager
    saved = data['objects']
    objects = {}
    for kind in ('Rigid', 'Geometry', 'Dynamic', 'Articulation', 'Garment', 'Fluid'):
        for row in lm.get_layout_records(slot, kind):
            name = row['inst_name']
            objects[name] = (kind, lm.get_scene_object(slot, name))
    # The native loader allocates one sequential instance number across the world.
    # A pooled scene can begin at a different number. Match a whole layout only
    # when a single translation preserves every asset, instance gap and kind.
    mapping = translated_instances(objects, saved)
    remaining = set(saved) - set(mapping.values())
    for name in objects:
        if name not in mapping and name in remaining:
            mapping[name] = name
            remaining.remove(name)
    for name, (kind, _) in objects.items():
        if name in mapping:
            continue
        matches = [key for key in remaining if saved[key]['kind'] == kind
                   and key.rsplit('_', 1)[0] == name.rsplit('_', 1)[0]]
        if len(matches) != 1:
            raise ValueError(f'Cannot identify {name} uniquely in snapshot')
        mapping[name] = matches[0]
        remaining.remove(matches[0])
    if remaining:
        raise ValueError(f'Unmatched snapshot objects: {sorted(remaining)}')
    def array(value, shape):
        a = np.asarray(value, dtype=np.float32)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid state vector, expected {shape}')
        return a
    origin = env.sim.unwrapped.scene.env_origins[slot].detach().cpu().numpy()
    offset = origin - array(data['env_origin'], (3,))
    writes = []
    checks = []
    def quat(value):
        q = array(value, (4,))
        if abs(float(np.linalg.norm(q))-1) > 1e-3:
            raise ValueError('Invalid orientation quaternion')
        return q
    def like(value, current):
        if torch.is_tensor(current):
            return torch.as_tensor(value,dtype=current.dtype,device=current.device)
        return value
    for name, (kind, obj) in objects.items():
        state = saved[mapping[name]]
        if kind != state['kind'] or kind not in ('Rigid', 'Geometry', 'Fluid'):
            raise ValueError(f'Cannot restore full {kind} state from this snapshot: {name}')
        if kind=='Fluid':
            from pxr import Vt
            count=len(obj.get_particle_positions()[0])
            if not count:
                raise ValueError(f'Empty live particle system: {name}')
            for field,attr in [('particle_positions_local',obj.point_instancer.GetPositionsAttr()),
                               ('particle_velocities_local',obj.point_instancer.GetVelocitiesAttr())]:
                values=array(state[field],(count,3))
                writes.append(partial(attr.Set, Vt.Vec3fArray.FromNumpy(values)))
                checks.append((name,field,values))
            continue
        pos, rot = state['world_pose']
        pos, rot = array(pos,(3,))+offset, quat(rot)
        live_pos,live_rot=obj.get_world_pose()
        writes.append(partial(obj.set_world_pose, position=like(pos,live_pos), orientation=like(rot,live_rot)))
        checks.append((name, 'world_pose', (pos,rot)))
        for field in ('linear_velocity','angular_velocity'):
            if kind=='Rigid' or field in state:
                v=array(state[field],(3,))
                current=getattr(obj,'get_'+field)()
                writes.append(partial(getattr(obj,'set_'+field),velocity=like(v,current)))
                checks.append((name,field,v))
    bodies=list(station_bodies(env,slot))
    if len(bodies)!=len(data['robots']):
        raise ValueError('Robot count differs from saved station')
    expected=[]
    for (robot,idx),state in zip(bodies,data['robots']):
        if list(robot.joint_names)!=state['joint_names']:
            raise ValueError('Robot joint order differs from snapshot')
        device=robot.device
        ids=torch.tensor([idx],device=device,dtype=torch.long)
        count=len(robot.joint_names)
        def tensor(field, n=count):
            return torch.as_tensor(array(state[field],(n,)),device=device).reshape(1,n)
        root=tensor('root_state_world',13).clone()
        quat(state['root_state_world'][3:7])
        root[0,:3]+=torch.as_tensor(offset,device=device)
        pos,vel=tensor('joint_positions'),tensor('joint_velocities')
        pt,vt=tensor('position_targets'),tensor('velocity_targets')
        writes.extend([partial(robot.write_root_state_to_sim,root_state=root,env_ids=ids),
                       partial(robot.write_joint_state_to_sim,position=pos,velocity=vel,env_ids=ids),
                       partial(robot.set_joint_position_target,target=pt,env_ids=ids),
                       partial(robot.set_joint_velocity_target,target=vt,env_ids=ids)])
        expected.append((root[0].cpu().numpy(),state))
    support=getattr(env.robot_manager,'station_support',{}).get(slot)
    if support:
        raise ValueError('Snapshot lacks support-arm command queue state')
    for write in writes:
        if write() is False:
            raise ValueError('Physics state write failed')
    import omni.physx
    sim = env.sim.sim
    sim.physics_sim_view.flush()
    sim.physics_sim_view.update_articulations_kinematic()
    omni.physx.get_physx_interface().update_transformations(True, True, False, False)
    sim.forward()
    env.robot_manager.control_manager.prev_control[slot]=data['control'].copy()
    env._batch_physics_steps[slot]=data['physics_step']
    env.take_action_cnt[slot]=data['action_step']
    # Read from the live physics objects before the next policy observation.
    actual=capture(env,slot,data['command'])
    def check(a,b,name,quaternion=False):
        a,b=np.asarray(a),np.asarray(b)
        if quaternion and np.dot(a,b)<0:b=-b
        if not np.allclose(a,b,rtol=1e-5,atol=2e-5):
            raise ValueError(f'Restored physics readback differs: {name} (max {np.max(np.abs(a-b))})')
    for name,field,value in checks:
        got=actual['objects'][name][field]
        if field=='world_pose':
            check(got[0],value[0],name);check(got[1],value[1],name,True)
        else:check(got,value,name+'.'+field)
    for got,(root,state) in zip(actual['robots'],expected):
        a=got['root_state_world'];check(a[:3],root[:3],'root position')
        check(a[3:7],root[3:7],'root orientation',True);check(a[7:],root[7:],'root velocity')
        for k in ('joint_positions','joint_velocities','position_targets','velocity_targets'):
            check(got[k],state[k],k)
    return dict(method='physical',objects=len(objects),robots=len(bodies),physics_step=actual['physics_step'],
                action_step=data['action_step'],source_slot=data['slot'])

def replay_command(env, slot, saved, layout_sha256, *, restore_boundary=False):
    """Reconstruct task-local history through the simulator's native action path."""
    import numpy as np
    from .command_state import capture
    paths=getattr(env, '_station_physics_paths', ())
    if len(paths)!=env.num_envs or len(set(paths))!=env.num_envs or env.take_action_cnt[slot]:
        raise ValueError('Replay requires a fresh, independently stepped station')
    actions=saved['actions']
    if saved['layout_sha256']!=layout_sha256 or not isinstance(actions,list) or len(actions)!=saved['action_step']:
        raise ValueError('Snapshot layout hash or action history is inconsistent')
    for action in actions:
        env.validate_action_dict(action)
        env.get_action_type(action)
    for action in actions:
        if env.end_flag[slot]:
            raise ValueError("Episode ended before the requested command boundary")
        env.take_action_batch([action], env_idx_list=[slot])
    if env.take_action_cnt[slot] != saved["action_step"]:
        raise ValueError("Replay action count differs from the command boundary")
    if restore_boundary:
        # Task-local reward and controller history has now advanced. Commit the
        # archived physical values and read them back before policy inference.
        return restore(env, slot, saved, after_replay=True)
    if saved["schema"] == "action-prefix-v1":
        return dict(method="action_replay", action_step=saved["action_step"],
                    physics_step=env._batch_physics_steps[slot])
    actual=capture(env,slot,saved['command'])
    offset=np.asarray(actual['env_origin'])-saved['env_origin']
    def check(a,b,label):
        if isinstance(b,dict):
            if set(a)!=set(b):raise ValueError('Snapshot fields differ: '+label)
            for key in b:check(a[key],b[key],label+'/'+key)
        elif isinstance(b,str) or isinstance(b,list) and b and isinstance(b[0],str):
            if a!=b:raise ValueError('Snapshot identity differs: '+label)
        else:
            x,y=np.asarray(a),np.asarray(b)
            if x.shape!=y.shape:raise ValueError('Snapshot dimensions differ: '+label)
            if label.endswith('/orientation') and np.dot(x,y)<0:y=-y
            if not np.allclose(x,y,rtol=1e-6,atol=2e-5):
                raise ValueError(f'Replay diverged at {label}, max difference {np.max(np.abs(x-y)):.6g}')
    check(env.take_action_cnt[slot],saved['action_step'],'action step')
    check(actual['physics_step'],saved['physics_step'],'physics step')
    check(actual['control'],saved['control'],'controller')
    if len(actual['robots'])!=len(saved['robots']):raise ValueError('Snapshot robot count differs')
    def root_state(a,b,label):
        check(a[:3],np.asarray(b[:3])+offset,label+'/position')
        check(a[3:7],b[3:7],label+'/orientation')
        check(a[7:],b[7:],label+'/velocity')
    for a,b in zip(actual['robots'],saved['robots']):
        root_state(a['root_state_world'],b['root_state_world'],'robot')
        for key in b.keys()-{'root_state_world'}:check(a[key],b[key],key)
    # Match layout order within an asset type even if the destination slot's USD suffix changed.
    def by_asset(objects):
        grouped={}
        for name,state in objects.items():
            grouped.setdefault((state['kind'],name.rsplit('_',1)[0]),[]).append(state)
        return grouped
    src,dst=by_asset(saved['objects']),by_asset(actual['objects'])
    if src.keys()!=dst.keys():raise ValueError('Snapshot assets differ')
    for asset,items in src.items():
        if len(dst[asset])!=len(items):raise ValueError(f'Instance count differs: {asset}')
        for a,b in zip(dst[asset],items):
            if a.keys()!=b.keys():raise ValueError(f'State fields differ: {asset}')
            for key,val in b.items():
                if key=='world_pose':
                    check(a[key][0],np.asarray(val[0])+offset,str(asset)+'/position')
                    check(a[key][1],val[1],str(asset)+'/orientation')
                elif key=='vertices_world':check(a[key],np.asarray(val)+offset,key)
                elif key=='state' and 'root_pose' in val:
                    root_state(a[key]['root_pose'],val['root_pose'],str(asset))
                else:check(a[key],val,key)
    return dict(method='verified_action_replay',objects=len(actual['objects']),robots=len(actual['robots']),
                physics_step=actual['physics_step'],action_step=saved['action_step'],source_slot=saved['slot'])
