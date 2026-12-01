"""Record simulator state on the owner thread, immediately after a command."""
def canonical(value):
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, "tolist") else value


def station_bodies(env, slot):
    for body in env.robot_manager.robot_key:
        yield body, slot


def capture(env, slot, command):
    manager = env.scene_manager.layout_manager
    objects = {}
    for kind in ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid"):
        for row in manager.get_layout_records(slot, kind):
            name = row["inst_name"]
            obj = manager.get_scene_object(slot, name)
            state = {"kind": kind}
            if kind == "Garment":
                state["state"] = obj.get_state()
                state["vertices_world"] = obj.sample_mesh_vertices()[0]
            elif kind == "Fluid":
                state["particle_positions_local"] = obj.get_particle_positions()[0]
                velocities = obj.point_instancer.GetVelocitiesAttr().Get()
                if velocities is not None:
                    state["particle_velocities_local"] = [list(v) for v in velocities]
            else:
                state["world_pose"] = (obj.get_world_pose() if hasattr(obj, "get_world_pose")
                                       else manager.get_instance_pose(slot, inst_name=name, relative=False))
            for field, method in (("linear_velocity", "get_linear_velocity"),
                                  ("angular_velocity", "get_angular_velocity"),
                                  ("joints", "get_all_joints_info")):
                if hasattr(obj, method):
                    state[field] = getattr(obj, method)()
            objects[name] = state
    robots = []
    for robot, row in station_bodies(env, slot):
        robots.append(dict(joint_names=list(robot.joint_names),
                           joint_positions=robot._root_physx_view.get_dof_positions()[row],
                           joint_velocities=robot._root_physx_view.get_dof_velocities()[row],
                           root_state_world=robot.data.root_state_w[row],
                           position_targets=robot.data.joint_pos_target[row],
                           velocity_targets=robot.data.joint_vel_target[row]))
    clocks = getattr(env, "_batch_physics_steps", None)
    control = dict(env.robot_manager.control_manager.prev_control[slot])
    return canonical(dict(command=command, robots=robots, objects=objects,
                          control=control,
                          env_origin=env.sim.unwrapped.scene.env_origins[slot],
                          physics_step=clocks[slot] if clocks is not None else env.sim.sim.current_time_step_index))
