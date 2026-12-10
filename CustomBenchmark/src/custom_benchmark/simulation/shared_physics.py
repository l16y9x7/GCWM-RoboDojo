"""CPU PhysX scene ownership and clocks, adapted from the local resident backend."""

from contextlib import contextmanager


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


class Physics:
    """Construct all scenes before admitting policies. Only step the requested scene."""

    def __init__(self, env):
        self.env = env
        self.paths = []
        self.ids = []
        self.ticks = [0] * env.num_envs
        self.context = None

    def step(self, slot, callback=None, render=False):
        ctx = self.env.sim.unwrapped
        dt = ctx.physics_dt
        for _ in range(ctx.cfg.decimation):
            ctx.scene.write_data_to_sim()
            self.simulation.simulate_scene(self.ids[slot], dt, self.ticks[slot] * dt)
            self.simulation.fetch_results_scene(self.ids[slot])
            self.ticks[slot] += 1
            self.physics.update_transformations(True, True, False, False)
            ctx.scene.update(dt=dt)
            # Consume this station's subscribed reports before its next step.
            # Global get_contact_report() can still point at the default scene.
            if callback:
                callback()
        if render:
            self.env.render()

    def _bind(self, root, slot, *, include_root=False):
        from pxr import Usd, UsdPhysics

        changed = False
        for prim in Usd.PrimRange(root):
            if not (
                (include_root and prim == root)
                or prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or prim.HasAPI(UsdPhysics.CollisionAPI)
            ):
                continue
            rel = prim.CreateRelationship("physics:simulationOwner", custom=False)
            if rel.GetTargets() != [self.paths[slot]]:
                if not rel.SetTargets([self.paths[slot]]):
                    raise RuntimeError(f"Cannot isolate physics for {prim.GetPath()}")
                changed = True
        return changed

    def _setup(self, sim):
        import omni.usd
        from pxr import PhysicsSchemaTools, UsdPhysics

        self.env.stage = stage = omni.usd.get_context().get_stage()
        templates = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(templates) != 1:
            raise RuntimeError("Expected a single CPU scene before cloning")
        template = templates[0]
        for slot, root in enumerate(self.env.scene_manager.env_roots):
            prim = template
            if slot:
                prim = UsdPhysics.Scene.Define(stage, f"/World/CustomPhysics{slot}").GetPrim()
                for schema in template.GetAppliedSchemas():
                    prim.AddAppliedSchema(schema)
                for attr in template.GetAttributes():
                    if attr.HasAuthoredValueOpinion() and attr.Get() is not None:
                        prim.CreateAttribute(
                            attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom()
                        ).Set(attr.Get())
            self.paths.append(prim.GetPath())
            self.ids.append(PhysicsSchemaTools.sdfPathToInt(prim.GetPath()))
            self._bind(stage.GetPrimAtPath(root), slot)
        self.context = sim.sim.get_physics_context()
        self.original = self.context._physx_sim_interface
        self.context._physx_sim_interface = _SceneSteps(
            self.original, self.original, self.physics, self.ids
        )
        # Tables and rigid objects are added later, on CPU scene reload. Complete
        # assignment and rebind changed views before the first settle step.
        original_step = sim.sim_step

        def settle(*args, **kwargs):
            from .shared_views import prepare, rebind

            sim.sim_step = original_step
            rows = prepare(self.env)
            changes = [
                self._bind(stage.GetPrimAtPath(root), slot)
                for slot, root in enumerate(self.env.scene_manager.env_roots)
            ]
            if any(changes):
                rebind(self.env, rows)
            return original_step(*args, **kwargs)

        sim.sim_step = settle

    def _check_owners(self):
        from pxr import Usd, UsdPhysics

        for slot, root in enumerate(self.env.scene_manager.env_roots):
            bodies = 0
            for prim in Usd.PrimRange(self.env.stage.GetPrimAtPath(root)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    bodies += 1
                elif not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                rel = prim.GetRelationship("physics:simulationOwner")
                if not rel or rel.GetTargets() != [self.paths[slot]]:
                    raise RuntimeError(f"Physics owner mismatch at {prim.GetPath()}")
            if not bodies:
                raise RuntimeError(f"Missing rigid bodies under {root}")

    @contextmanager
    def constructing(self):
        """Redirect Isaac's global warmup calls only while no episode is active."""
        import omni.physx
        from env.scene_manager.objects import rigid
        from isaacsim.core.simulation_manager import SimulationManager

        self.physics = omni.physx.get_physx_interface()
        self.simulation = omni.physx.get_physx_simulation_interface()
        setup = self.env._post_setup_scene
        reference = rigid.add_reference_to_stage
        physics = SimulationManager._physx_interface
        simulation = SimulationManager._physx_sim_interface
        warmup = _SceneSteps(physics, simulation, physics, self.ids)

        def create(sim):
            setup(sim)
            self._setup(sim)

        def owned(usd_path, prim_path, *args, **kwargs):
            prim = reference(usd_path, prim_path, *args, **kwargs)
            parts = str(prim_path).split("/")
            if parts[1:3] == ["World", "envs"]:
                self._bind(prim, int(parts[3].removeprefix("env_")), include_root=True)
            return prim

        class Fetch:
            def __getattr__(self, name):
                return getattr(simulation, name)

            def fetch_results(self):
                return warmup.fetch_results()

        try:
            self.env._post_setup_scene = create
            rigid.add_reference_to_stage = owned
            SimulationManager._physx_interface = warmup
            SimulationManager._physx_sim_interface = Fetch()
            yield
            if len(self.ids) != self.env.num_envs:
                raise RuntimeError("Missing independent physics scene")
            self._check_owners()
        finally:
            if self.context is not None:
                self.context._physx_sim_interface = self.original
            SimulationManager._physx_interface = physics
            SimulationManager._physx_sim_interface = simulation
            self.env._post_setup_scene = setup
            rigid.add_reference_to_stage = reference
