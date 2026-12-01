"""CPU-only experimental tensor-handle rebind, without resetting or advancing physics."""

def structural_fence(env, emit, flush):
    """Commit PhysX edits; rendering belongs to observation/camera scheduling.

    Diagnostics may explicitly restore the previous inline render fence for A/B
    measurement. Production keeps both PhysX flushes and all handle checks.
    """
    from time import perf_counter
    before=env.sim.sim.current_time
    started=perf_counter()
    flush()
    emit('tensor_rebind_phase',phase='flush_changes',seconds=perf_counter()-started)
    deferred=getattr(env,'_diagnostic_defer_rebind_render',True)
    started=perf_counter()
    if not deferred:
        env.render()
    emit('tensor_rebind_phase',phase='render_deferred' if deferred else 'render_fence',
         seconds=perf_counter()-started)
    if env.sim.sim.current_time!=before:raise RuntimeError('Structural fence advanced physics')

def prepare(env):
    if str(env.device)!="cpu":raise RuntimeError("Tensor rebind diagnostic is CPU-only")
    rows=[];seen=set()
    def add(owner,field):
        view=getattr(owner,field,None)
        if view is None or id(view) in seen:return
        kind=type(view).__name__
        if kind not in ("ArticulationView","RigidBodyView"):return
        paths=list(view.prim_paths)
        rows.append((owner,field,kind,paths,int(view.count)))
        seen.add(id(view))
    for key in env.robot_manager.robot_key:add(key,"_root_physx_view")
    # Layout loading can change ownership before RobotManager.reset populates
    # robot_key. Isaac Lab already uses these articulations on its first step.
    for articulation in env.sim.unwrapped.scene.articulations.values():
        add(articulation,"_root_physx_view")
    sm=env.scene_manager
    for field in ("_rigid_and_dynamic_objects","_articulation_objects","_geometry_objects","_grounds","_rooms","_tables"):
        for cell in getattr(sm,field):
            objects=cell.values() if isinstance(cell,dict) else cell if isinstance(cell,list) else [cell]
            for obj in objects:
                if obj is None:continue
                for name in ("_articulation_view","_rigid_prim_view"):
                    owner=getattr(obj,name,None)
                    if owner is not None:add(owner,"_physics_view")
    return rows

def rebind(env,rows,emit):
    from time import perf_counter
    import weakref
    import omni.physics.tensors as tensors
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import get_current_stage_id
    before=env.sim.sim.current_time
    # USD notices and PhysX actor changes are buffered independently. Rendering
    # alone is not a physics structural fence; consume edits before tensor views.
    import omni.physx
    structural_fence(env,emit,omni.physx.get_physx_simulation_interface().flush_changes)
    if env.sim.sim.current_time!=before:raise RuntimeError("Render advanced physics")
    started=perf_counter()
    views={}
    for backend in set(("torch",SimulationManager.get_backend(),"warp")):
        v=tensors.create_simulation_view(backend,stage_id=get_current_stage_id())
        v.set_subspace_roots("/")
        if not v.is_valid:raise RuntimeError("Fresh tensor simulation view is invalid")
        views[backend]=v
    emit('tensor_rebind_phase',phase='create_simulation_views',seconds=perf_counter()-started)
    started=perf_counter()
    new=views[SimulationManager.get_backend()]
    SimulationManager._physics_sim_view=new
    SimulationManager._physics_sim_view__warp=views["warp"]
    changes=[]
    for owner,field,kind,paths,count in rows:
        alive=[p for p in paths if env.stage.GetPrimAtPath(p).IsValid()]
        if not alive:continue
        if alive!=paths:raise RuntimeError("View partially deleted; cannot preserve row mapping")
        backend="torch" if field=="_root_physx_view" else getattr(owner,"_backend",SimulationManager.get_backend())
        v=views[backend]
        rebuilt=(v.create_articulation_view(paths) if kind=="ArticulationView" else v.create_rigid_body_view(paths))
        if list(rebuilt.prim_paths)!=paths or int(rebuilt.count)!=count:
            raise RuntimeError("Tensor row ordering changed")
        setattr(owner,field,rebuilt)
        if hasattr(owner,"_metadata") and kind=="ArticulationView":owner._metadata=rebuilt.shared_metatype
        if field=="_root_physx_view":
            owner.data._root_physx_view=weakref.proxy(rebuilt)
            owner.data._physics_sim_view=views["torch"]
            for value in vars(owner.data).values():
                if hasattr(value,"timestamp"):value.timestamp=-1.0
        changes.append(dict(kind=kind,paths=paths,count=count))
    # Drop stale shared-view references retained by surviving wrappers.
    env.camera_manager.physics_sim_view=new
    for owner,field,kind,paths,count in rows:
        if hasattr(owner,"_physics_sim_view"):owner._physics_sim_view=new
    sm=env.scene_manager
    for field in ("_rigid_and_dynamic_objects","_articulation_objects","_geometry_objects","_grounds","_rooms","_tables"):
        for cell in getattr(sm,field):
            objects=cell.values() if isinstance(cell,dict) else cell if isinstance(cell,list) else [cell]
            for obj in objects:
                if obj is not None and hasattr(obj,"physics_sim_view"):obj.physics_sim_view=new
    env._mixed_live_simulation_views=views
    emit('tensor_rebind_phase',phase='rebind_handles',seconds=perf_counter()-started)
    if env.sim.sim.current_time!=before:raise RuntimeError("Rebind advanced physics")
    emit("scene_tensor_views_rebound",views=changes,physics_time=float(before),reset=False,physics_changes_flushed=True,
         tensor_devices={k:int(v.device_ordinal) for k,v in views.items()})
    return changes
