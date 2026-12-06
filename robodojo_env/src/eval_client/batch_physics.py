"""Per-station PhysX scenes for the lifetime of one batch world."""
from contextlib import ExitStack, contextmanager
from functools import wraps


@contextmanager
def _articulation_kit_updates():
    """Keep Kit's update inside native articulation setup from stepping all scenes."""
    import carb.settings
    from env.scene_manager.objects.articulation import ArticulationObject

    settings = carb.settings.get_settings()
    key = "/app/player/playSimulations"

    def without_global_step(method):
        @wraps(method)
        def wrapped(*args, **kwargs):
            previous = settings.get_as_bool(key)
            settings.set_bool(key, False)
            try:
                return method(*args, **kwargs)
            finally:
                settings.set_bool(key, previous)
        return wrapped

    with ExitStack() as cleanup:
        for name in ("initialize", "apply_saved_pose", "relocate_offscreen"):
            method = getattr(ArticulationObject, name)
            setattr(ArticulationObject, name, without_global_step(method))
            cleanup.callback(setattr, ArticulationObject, name, method)
        yield


class _SceneSteps:
    """Adapt the global Isaac startup calls to sequential PhysX scene steps."""

    def __init__(self, interface, simulation, physics, scenes):
        self.interface = interface
        self.simulation = simulation
        self.physics = physics
        self.scenes = scenes
        self.fetched = False

    def __getattr__(self, name):
        return getattr(self.interface, name)

    def simulate(self, dt, current_time):
        if not self.scenes:
            raise RuntimeError("Physics scenes must exist before the first simulation step")
        for scene in self.scenes:
            self.simulation.simulate_scene(scene, dt, current_time)
            self.simulation.fetch_results_scene(scene)
        self.physics.update_transformations(True, True, False, False)
        self.fetched = True

    update_simulation = simulate

    def fetch_results(self):
        if not self.fetched:
            return self.simulation.fetch_results()
        self.fetched = False


def advance_stations(interface, scenes, clocks, slots, dt, after_fetch=None):
    for slot in slots:
        interface.simulate_scene(scenes[slot], dt, clocks[slot] * dt)
        interface.fetch_results_scene(scenes[slot])
        clocks[slot] += 1
        if after_fetch is not None:
            after_fetch(slot)


def install(env, emit):
    from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics
    import omni.physx
    import omni.usd

    previous_setup = env._post_setup_scene
    native_step = env.step
    native_sim_step = env.sim_step
    scenes = []
    paths = []
    clocks = []
    active = ()
    initializing = False
    startup_context = None
    original_simulation = None

    def setup(sim):
        nonlocal startup_context, original_simulation
        # The outer environment survives env.close(); its constructor cached the first stage.
        env.stage = omni.usd.get_context().get_stage()
        result = previous_setup(sim)
        stage = env.stage
        # The native robot manager has spawned the hardware for this world.
        originals = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(originals) != 1:
            raise RuntimeError("Expected one initial physics scene per new batch world")
        template = originals[0]
        # The RoboDojo template reserves contact and pair buffers for the entire
        # batch. Divide those reservations across scenes, bounded by each USD
        # schema default, before cloning the template for individual stations.
        if env.num_envs > 1:
            for name in ("gpuMaxRigidContactCount", "gpuMaxRigidPatchCount",
                         "gpuFoundLostPairsCapacity", "gpuFoundLostAggregatePairsCapacity",
                         "gpuTotalAggregatePairsCapacity"):
                attr = template.GetAttribute("physxScene:" + name)
                if attr and attr.HasAuthoredValueOpinion():
                    configured = attr.Get()
                    fallback = template.GetPrimDefinition().GetSchemaAttributeSpec(attr.GetName()).default
                    if fallback is not None and configured > fallback:
                        attr.Set(max(fallback, (configured + env.num_envs - 1) // env.num_envs))
        scenes.clear()
        clocks.clear()
        for slot in range(env.num_envs):
            prim = template
            if slot:
                prim = UsdPhysics.Scene.Define(stage, f"/World/BatchPhysicsScene{slot}").GetPrim()
                for schema in template.GetAppliedSchemas():
                    prim.AddAppliedSchema(schema)
                for attr in template.GetAttributes():
                    if attr.HasAuthoredValueOpinion() and attr.Get() is not None:
                        prim.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom()).Set(attr.Get())
            paths.append(prim.GetPath())
            scenes.append(PhysicsSchemaTools.sdfPathToInt(prim.GetPath()))
            clocks.append(0)
        for slot in range(env.num_envs):
            configure_station(stage, slot)
        bind_owners(stage)
        startup_context = sim.sim.get_physics_context()
        original_simulation = startup_context._physx_sim_interface
        startup_context._physx_sim_interface = _SceneSteps(
            original_simulation, original_simulation, omni.physx.get_physx_interface(), scenes
        )
        # reload_envs creates and initializes all layout wrappers before calling
        # this first settle step. Ownership changes invalidate tensor views.
        native_settle = env.scene_manager.sim.sim_step
        def first_settle(*args, **kwargs):
            env.scene_manager.sim.sim_step = native_settle
            from .view_rebind import prepare, rebind
            rows = prepare(env)
            if bind_owners(env.stage):
                rebind(env, rows, emit)
            return native_settle(*args, **kwargs)
        env.scene_manager.sim.sim_step = first_settle
        return result

    def configure_station(stage, slot):
        if getattr(env, "inbox", None) is None or env.station_items[slot] is None:
            return
        settings = env.inbox.config(env.station_items[slot])
        scene = PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(paths[slot]))
        scene.CreateEnableStabilizationAttr().Set(settings.get("data_source") == "teleop")
        root = stage.GetPrimAtPath(env.scene_manager.env_roots[slot])
        for robot in root.GetChildren():
            if not robot.GetName().startswith("robot"):
                continue
            for body in Usd.PrimRange(robot):
                if body.HasAPI(UsdPhysics.ArticulationRootAPI):
                    api = PhysxSchema.PhysxArticulationAPI.Apply(body)
                    api.CreateEnabledSelfCollisionsAttr().Set(settings.get("robot_self_collision", True))

    def bind_owners(stage, slots=None):
        changed = False
        for slot in (range(len(paths)) if slots is None else slots):
            path = paths[slot]
            count = 0
            for prefix in ("/World/envs", "/Particle_Attribute"):
                root = stage.GetPrimAtPath(f"{prefix}/env_{slot}")
                if not root.IsValid():
                    continue
                for body in Usd.PrimRange(root):
                    schemas = [api for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI) if body.HasAPI(api)]
                    if body.IsA(PhysxSchema.PhysxParticleSystem):
                        schemas.append(PhysxSchema.PhysxParticleSystem)
                    for api in schemas:
                        owner = api(body).CreateSimulationOwnerRel()
                        if owner.GetTargets() != [path]:
                            if not owner.SetTargets([path]):
                                raise RuntimeError(f"Unable to assign physics owner for {body.GetPath()}")
                            changed = True
                        count += 1
            if not count:
                raise RuntimeError(f"No physics objects in station {slot}")
            emit("batch_physics_scene", slot=slot, path=str(path), owners=count)
        return changed

    def step(env_idx_list, *args, **kwargs):
        nonlocal active
        active = tuple(env_idx_list)
        try:
            return native_step(env_idx_list, *args, **kwargs)
        finally:
            active = ()

    def simulate(render=True):
        if initializing:
            return native_sim_step(render=render)
        if not active or len(scenes) != env.num_envs:
            raise RuntimeError("Unscheduled batch physics step")
        ctx = env.sim.unwrapped
        interface = omni.physx.get_physx_simulation_interface()
        dt = ctx.physics_dt
        stations = getattr(env, "station_tasks", None)
        if stations is not None:
            for slot in active:
                task = stations[slot]
                if task is not None and task.contact_monitor is not None:
                    task.contact_monitor.capture_pre_step()
        elif getattr(env, "contact_monitor", None) is not None:
            env.contact_monitor.capture_pre_step()

        def sample_station(slot):
            task = stations[slot]
            if task is not None and task.monitor_clock.post_physics_step_callback is not None:
                task.monitor_clock.post_physics_step_callback()

        for _ in range(ctx.cfg.decimation):
            ctx.scene.write_data_to_sim()
            # PhysX contact reports belong to the scene most recently fetched.
            # Read them before advancing a different workstation.
            advance_stations(interface, scenes, clocks, active, dt, sample_station if stations is not None else None)
            omni.physx.get_physx_interface().update_transformations(True, True, False, False)
            ctx.scene.update(dt=dt)
            if stations is None and ctx.post_physics_step_callback is not None:
                ctx.post_physics_step_callback()
        if render:
            env.render()

    @contextmanager
    def spawning():
        from env.scene_manager.objects import rigid
        original_reference = rigid.add_reference_to_stage
        def owned_reference(usd_path, prim_path, *args, **kwargs):
            prim = original_reference(usd_path, prim_path, *args, **kwargs)
            parts = str(prim_path).split("/")
            if len(parts) >= 5 and parts[1:3] == ["World", "envs"]:
                scene = paths[int(parts[3].removeprefix("env_"))]
                for child in Usd.PrimRange(prim):
                    if child == prim or child.HasAPI(UsdPhysics.RigidBodyAPI) or child.HasAPI(UsdPhysics.CollisionAPI):
                        rel = child.CreateRelationship("physics:simulationOwner", custom=False)
                        if rel.GetTargets() != [scene] and not rel.SetTargets([scene]):
                            raise RuntimeError(f"Failed to bind {child.GetPath()}")
            return prim
        with ExitStack() as cleanup:
            rigid.add_reference_to_stage = owned_reference
            cleanup.callback(setattr, rigid, "add_reference_to_stage", original_reference)
            from env.scene_manager.objects import garment
            native_particles = garment.SingleParticleSystem

            def station_particles(prim_path, **kwargs):
                # Native garment systems live under /Particle_Attribute/env_<slot>/.
                # Set their owner before the cloth is attached to the solver.
                slot = int(prim_path.split("/")[2].removeprefix("env_"))
                return native_particles(prim_path=prim_path, simulation_owner=str(paths[slot]), **kwargs)

            garment.SingleParticleSystem = station_particles
            cleanup.callback(setattr, garment, "SingleParticleSystem", native_particles)
            from env.scene_manager.objects.fluid import FluidObject
            from inspect import signature

            native_fluid_init = FluidObject.__init__
            fluid_parameters = signature(native_fluid_init)

            @wraps(native_fluid_init)
            def station_fluid(obj, *args, **kwargs):
                # The native constructor attaches the point instancer to its
                # system immediately. Give that system its scene first.
                params = fluid_parameters.bind(obj, *args, **kwargs).arguments
                parts = str(params["prim_path"]).split("/")
                env_name, category, instance = parts[-4], parts[-2], parts[-1]
                slot = int(env_name.removeprefix("env_"))
                physics = params["inst_config"].get("physics", {})
                name = ("particle_system" if physics.get("interaction_with_object", False)
                        else "fluid_particle_system")
                system_path = f"/Particle_Attribute/{env_name}/{category}/{instance}/{name}"
                stage = omni.usd.get_context().get_stage()
                system = PhysxSchema.PhysxParticleSystem.Define(stage, system_path)
                target = paths[slot]
                if not system.CreateSimulationOwnerRel().SetTargets([target]):
                    raise RuntimeError(f"Cannot bind {system_path} to {target}")
                native_fluid_init(obj, *args, **kwargs)
                if (str(obj.particle_system_path) != system_path or
                        obj.particle_system.GetSimulationOwnerRel().GetTargets() != [target]):
                    raise RuntimeError(f"Unexpected fluid system or owner at {params['prim_path']}")

            FluidObject.__init__ = station_fluid
            cleanup.callback(setattr, FluidObject, "__init__", native_fluid_init)
            cleanup.enter_context(_articulation_kit_updates())
            yield


    @contextmanager
    def reset_station(slot):
        # The world is already built. Advance only this scene while its
        # existing actors settle; all native handles stay valid for peers.
        nonlocal active
        old_active = active
        active = (slot,)
        clocks[slot] = 0
        sim = env.scene_manager.sim
        original_step = sim.sim_step
        sim.sim_step = simulate
        try:
            yield
        finally:
            sim.sim_step = original_step
            active = old_active

    @contextmanager
    def initialize_world():
        nonlocal initializing, startup_context, original_simulation
        from isaacsim.core.simulation_manager import SimulationManager

        physics = SimulationManager._physx_interface
        simulation = SimulationManager._physx_sim_interface
        warmup = _SceneSteps(physics, simulation, physics, scenes)
        # Isaac uses separate interfaces for issuing and fetching the warmup step.
        class WarmupSimulation:
            def __getattr__(self, name):
                return getattr(simulation, name)

            def fetch_results(self):
                return warmup.fetch_results()

        SimulationManager._physx_interface = warmup
        SimulationManager._physx_sim_interface = WarmupSimulation()
        initializing = True
        scenes.clear()
        paths.clear()
        clocks.clear()
        try:
            with spawning():
                yield
            if len(scenes) != env.num_envs:
                raise RuntimeError("Batch reset did not create all station physics scenes")
            from .view_rebind import prepare, rebind
            rows = prepare(env)
            if bind_owners(omni.usd.get_context().get_stage()):
                rebind(env, rows, emit)
        finally:
            if startup_context is not None:
                startup_context._physx_sim_interface = original_simulation
                startup_context = original_simulation = None
            SimulationManager._physx_interface = physics
            SimulationManager._physx_sim_interface = simulation
            initializing = False

    env._reset_station_physics = reset_station
    env.step = step
    env.sim_step = simulate
    env._post_setup_scene = setup
    env._batch_physics_steps = clocks
    env._station_physics_paths = paths
    return initialize_world
