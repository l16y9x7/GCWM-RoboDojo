"""Inside the custom image, verify concurrent slots, reuse and a solver switch without a policy."""
from contextlib import ExitStack, closing
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np

from custom_benchmark.simulation.bootstrap import asset_preflight
from custom_benchmark.simulation.config import launch_app
from custom_benchmark.simulation.control import ACTION_DIMENSIONS, validate_action
from custom_benchmark.simulation.episode import EpisodeConfig


def case(root, task, layout):
    path = root / "Eval_Layout/CustomBenchmark/arx_x5/0" / f"{task}_{layout}.json"
    return EpisodeConfig(root, path, "/tmp", task_id=task, seed=0, record_video=False)


def snapshot(handle):
    obs = handle.observation()
    info = obs["additional_info"]["custom_benchmark"]
    if (info["task_id"], info["layout_id"]) != (handle.task_id, handle.layout_id):
        raise RuntimeError("Observation identity crossed slots")
    fields = {"clock": handle.physics_time(), "steps": handle.actions_executed,
              "score": handle.diagnostics()["score"]}
    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
        camera = obs["vision"][name]
        if np.asarray(camera["color"]).std() < 1:
            raise RuntimeError(f"Blank camera: {name}")
        if "extrinsic_matrix" in camera:
            fields[name] = camera["extrinsic_matrix"]
    for key in ACTION_DIMENSIONS:
        fields[key] = obs["state"][key]
    if hasattr(handle.env, "read_states"):
        for name, body in handle.env.read_states().items():
            fields["object/" + name] = np.r_[body.position, body.quaternion, body.linear_velocity, body.angular_velocity]
    return {k: np.asarray(v, dtype=float).copy() for k, v in fields.items()}


def unchanged(before, after, tolerance=1e-6):
    if before.keys() != after.keys():
        raise RuntimeError("Station state fields changed")
    for key, value in before.items():
        np.testing.assert_allclose(after[key], value, rtol=0, atol=tolerance,
                                   equal_nan=False, err_msg="Station state changed: " + key)


def move(handle):
    before = snapshot(handle)
    action = validate_action({k: before[k] for k in ACTION_DIMENSIONS})
    action["left_ee_joint_state"] = [0.5]
    for _ in range(4):
        handle.apply_action(action)
    after = snapshot(handle)
    if after["clock"] <= before["clock"] or after["steps"] != before["steps"] + 4:
        raise RuntimeError("Active station did not advance")
    if np.allclose(before["left_ee_joint_state"], after["left_ee_joint_state"], atol=.01):
        raise RuntimeError("Test motion did not move the gripper")


def check_support(handle, delivered, phase):
    env = handle.env
    meta = env.spec.metadata
    states = env.read_states()
    expected = {name: "rack" for name in meta["protected"]}
    expected[meta["target"]] = meta["tray"] if delivered else "rack"
    actual = {name: sorted(states[name].contacts) for name in expected}
    diag = handle.diagnostics()
    report = dict(probe="rack_contacts", phase=phase, slot=handle.slot,
                  layout=handle.layout_id, contacts=actual, score=diag["score"])
    print(json.dumps(report), flush=True)
    if any(actual[name] != [support] for name, support in expected.items()):
        raise RuntimeError(f"Missing or stale support in {report}, expected {expected}")
    if bool(diag["success"]) != delivered or diag["score"] != (100 if delivered else 25):
        raise RuntimeError(f"Unexpected rack fixture verdict in {report}: {diag}")


def deliver_fixture(handle):
    # Isolated test only. Start the target slightly above the tray and let
    # physics supply all contact evidence to the ordinary task evaluator.
    env = handle.env
    meta = env.spec.metadata
    position = np.asarray(env.read_states()[meta["tray"]].position) + [0, 0, meta["tray_floor"] + .003]
    env.set_object_poses({meta["target"]: {"position": position}})
    with env.reward_action_context([0]):
        for _ in range(math.ceil(1.5 / env.dt)):
            env.sim_step(render=False)
        env.reward_manager.step(env_idx_list=[0])


def check_empty_grippers(handle):
    # Use the same measured joint state returned to a custom policy.
    state = handle.observation()["state"]
    action = validate_action({key: state[key] for key in ACTION_DIMENSIONS})
    keys = ("left_ee_joint_state", "right_ee_joint_state")
    for command, expected in ((0., 10 / 54), (1., 1.)):
        for key in keys:
            action[key] = [command]
        previous = None
        stable = 0
        # Allow travel plus settling in both directions. A stalled mid-travel
        # reading alone must never pass the calibration check.
        for tick in range(1, 51):
            handle.apply_action(action)
            state = handle.observation()["state"]
            measured = [float(state[key][0]) for key in keys]
            near = np.allclose(measured, expected, atol=.03, rtol=0)
            steady = previous is not None and np.allclose(measured, previous, atol=.002, rtol=0)
            stable = stable + 1 if near and steady else 0
            print(json.dumps(dict(probe="gripper_travel", command=command, tick=tick,
                                  measured=measured, expected=expected, stable=stable)), flush=True)
            if stable >= 2:
                break
            previous = measured
        else:
            raise RuntimeError(f"Empty grippers did not settle after {tick} steps: "
                               f"{command=}, {expected=}, {measured=}")
        print(json.dumps(dict(probe="empty_grippers", command=command,
                              measured_left_right=measured, expected=expected)), flush=True)
        np.testing.assert_allclose(measured, expected, atol=.03, rtol=0)


def check_shared_contacts(world, root):
    layouts = [case(root, "retrieve_from_storage_rack", i) for i in (0, 1)]
    world.prepare(layouts)
    for phase in ("cold", "reuse"):
        with closing(world.open(layouts[0])) as first, closing(world.open(layouts[1])) as second:
            if phase == "cold":
                check_empty_grippers(first)
            check_support(first, False, phase)
            check_support(second, False, phase)
            deliver_fixture(second)
            check_support(second, True, phase)
            check_support(first, False, phase)
            deliver_fixture(first)
            check_support(first, True, phase)
            check_support(second, True, phase)


def report_failure(exc_type, exc, tb):
    # Isaac shutdown can exit before Python prints an uncaught exception.
    if exc_type is not None:
        traceback.print_exception(exc_type, exc, tb)
    return False


def main():
    root = Path(os.environ.get("CUSTOM_BENCHMARK_ASSETS_ROOT", "/assets")).resolve()
    asset_preflight(root)
    from custom_benchmark.simulation.shared_native import SharedWorld
    a = case(root, "retrieve_from_storage_rack", 0)
    b = case(root, "arrange_tableware_relations", 0)
    shelf = case(root, "assemble_two_level_shelf", 0)
    started = time.monotonic()
    app = launch_app("cpu")
    with ExitStack() as stack:
        stack.callback(app.close)
        stack.push(report_failure)
        # Production enables the console transport after starting Isaac.
        from unittest.mock import patch
        from custom_benchmark.adapters.xpolicylab import XPolicyLabAdapter
        from custom_benchmark.adapters.policy_access_transport import PolicyAccessModelClient
        with patch.object(PolicyAccessModelClient, "_request",
                          return_value={"identity": {"policy_session_id": "probe"}}):
            XPolicyLabAdapter.console("http://localhost", "probe")
        from XPolicyLab.utils.process_data import encode_image_bit
        from utils.rotations import euler_to_quat
        world = stack.enter_context(closing(SharedWorld(app)))
        world.prepare([a, b])
        with closing(world.open(a)) as first:
            frozen = snapshot(first)
            with closing(world.open(b)) as second:
                cold = time.monotonic() - started
                original = snapshot(second)
                move(second)
                unchanged(frozen, snapshot(first))
            reset = time.monotonic()
            with closing(world.open(b)) as second:
                warm = time.monotonic() - reset
                restored = snapshot(second)
                unchanged(original, restored, tolerance=.002)
                unchanged(frozen, snapshot(first))
                move(first)
                unchanged(restored, snapshot(second))
        check_shared_contacts(world, root)
        world.prepare([shelf])
        with closing(world.open(shelf)) as third:
            move(third)
        world.close()
        print(json.dumps(dict(shared_gpu_probe="passed", cold_two_slots_s=cold,
                              warm_reset_s=warm, rack_contacts=True, solver_switch=True)), flush=True)


if __name__ == "__main__":
    main()
