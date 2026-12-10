"""Rebind tensor handles once after assigning USD owners during construction."""


def _objects(env):
    sm = env.scene_manager
    for field in (
        "_rigid_and_dynamic_objects",
        "_articulation_objects",
        "_geometry_objects",
        "_grounds",
        "_rooms",
        "_tables",
    ):
        for cell in getattr(sm, field):
            objects = (
                cell.values()
                if isinstance(cell, dict)
                else cell
                if isinstance(cell, list)
                else [cell]
            )
            for obj in objects:
                if obj is None:
                    continue
                yield obj


def prepare(env):
    if str(env.device) != "cpu":
        raise RuntimeError("Tensor rebind diagnostic is CPU-only")
    rows = []
    seen = set()

    def add(owner, field):
        view = getattr(owner, field, None)
        if view is None or id(view) in seen:
            return
        kind = type(view).__name__
        if kind not in ("ArticulationView", "RigidBodyView"):
            return
        paths = list(view.prim_paths)
        rows.append((owner, field, kind, paths, int(view.count)))
        seen.add(id(view))

    for key in env.robot_manager.robot_key:
        add(key, "_root_physx_view")
    # Layout loading can change ownership before RobotManager.reset populates
    # robot_key. Isaac Lab already uses these articulations on its first step.
    for articulation in env.sim.unwrapped.scene.articulations.values():
        add(articulation, "_root_physx_view")
    for obj in _objects(env):
        for name in ("_articulation_view", "_rigid_prim_view"):
            owner = getattr(obj, name, None)
            if owner is not None:
                add(owner, "_physics_view")
    return rows


def rebind(env, rows):
    import weakref

    import omni.physics.tensors as tensors
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import get_current_stage_id

    before = env.sim.sim.current_time
    # USD notices and PhysX actor changes are buffered independently. Rendering
    # alone is not a physics structural fence; consume edits before tensor views.
    import omni.physx

    omni.physx.get_physx_simulation_interface().flush_changes()
    if env.sim.sim.current_time != before:
        raise RuntimeError("PhysX flush advanced physics")
    views = {}
    for backend in set(("torch", SimulationManager.get_backend(), "warp")):
        v = tensors.create_simulation_view(backend, stage_id=get_current_stage_id())
        v.set_subspace_roots("/")
        if not v.is_valid:
            raise RuntimeError("Fresh tensor simulation view is invalid")
        views[backend] = v
    new = views[SimulationManager.get_backend()]
    SimulationManager._physics_sim_view = new
    SimulationManager._physics_sim_view__warp = views["warp"]
    for owner, field, kind, paths, count in rows:
        alive = [p for p in paths if env.stage.GetPrimAtPath(p).IsValid()]
        if not alive:
            continue
        if alive != paths:
            raise RuntimeError("View partially deleted; cannot preserve row mapping")
        backend = (
            "torch"
            if field == "_root_physx_view"
            else getattr(owner, "_backend", SimulationManager.get_backend())
        )
        v = views[backend]
        rebuilt = (
            v.create_articulation_view(paths)
            if kind == "ArticulationView"
            else v.create_rigid_body_view(paths)
        )
        if list(rebuilt.prim_paths) != paths or int(rebuilt.count) != count:
            raise RuntimeError("Tensor row ordering changed")
        setattr(owner, field, rebuilt)
        if hasattr(owner, "_metadata") and kind == "ArticulationView":
            owner._metadata = rebuilt.shared_metatype
        if field == "_root_physx_view":
            owner.data._root_physx_view = weakref.proxy(rebuilt)
            owner.data._physics_sim_view = views["torch"]
            for value in vars(owner.data).values():
                if hasattr(value, "timestamp"):
                    value.timestamp = -1.0
    # Drop stale shared-view references retained by surviving wrappers.
    env.camera_manager.physics_sim_view = new
    for owner, *_ in rows:
        if hasattr(owner, "_physics_sim_view"):
            owner._physics_sim_view = new
    for obj in _objects(env):
        if hasattr(obj, "physics_sim_view"):
            obj.physics_sim_view = new
    env._mixed_live_simulation_views = views
    if env.sim.sim.current_time != before:
        raise RuntimeError("Rebind advanced physics")
