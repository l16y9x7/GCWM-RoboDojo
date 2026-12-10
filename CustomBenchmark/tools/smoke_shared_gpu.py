"""Inside the custom image, verify concurrent slots, reuse and a solver switch without a policy."""
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import time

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
        world.prepare([shelf])
        with closing(world.open(shelf)) as third:
            move(third)
        world.close()
        print(json.dumps(dict(shared_gpu_probe="passed", cold_two_slots_s=cold,
                              warm_reset_s=warm, solver_switch=True)), flush=True)


if __name__ == "__main__":
    main()
