"""Real Isaac smoke test for tableware assets and reward, without any policy API.

Launch through tools/smoke_tableware.py with an explicit independent asset root:
  ./python.sh scripts/internal/smoke_tableware_task.py --headless --enable_cameras \
    --device cpu --layout Assets/Eval_Layout/RoboDojo/arx_x5/0/arrange_tableware_relations_0.json \
    --output /tmp/tableware_smoke

The success fixture directly places the objects and is explicitly synthetic.
It is an environment/reward test, never evidence of SlimAgent task completion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layout", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--env-cfg-type", default="arx_x5")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--settle-seconds", type=float, default=2.0)
parser.add_argument("--fixture-seconds", type=float, default=3.0)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, enable_cameras=True, device="cpu")
args = parser.parse_args()
args.layout = args.layout.resolve()
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=True)
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
add_zero_delay_kit_args(args)
args.kit_args += " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/app/useFabricSceneDelegate=false --/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
from custom_benchmark.simulation.config import configure_extensions
configure_extensions(args)
app = None
env = None
report = {"benchmark_id":"custom10", "benchmark_version":"0.1.0", "kind":"tableware_environment_smoke", "policy_executed":False, "llm_requests":0,
          "synthetic_fixture":True, "layout":str(args.layout), "checks":{}, "phases":{}}
started = time.monotonic()


def serialize(value):
    if isinstance(value, dict):
        return {str(k):serialize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [serialize(v) for v in value]
    if hasattr(value,"detach"):
        return value.detach().cpu().numpy().tolist()
    if hasattr(value,"tolist"):
        return value.tolist()
    return value


def save_report():
    report["wall_seconds"] = round(time.monotonic()-started,3)
    (args.output/"report.json").write_text(json.dumps(serialize(report),indent=2,ensure_ascii=False),encoding="utf-8")


def build_config():
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    cfg_root = ROOT / "env_cfg"
    evaluation = load_yaml(cfg_root / (args.env_cfg_type + ".yml"))
    evaluation.update(task_name="arrange_tableware_relations",num_envs=1,seed=args.seed)
    config = OmegaConf.create({
        key:load_yaml(cfg_root / key / (evaluation["config"][key]+".yml"))
        for key in ["sim","scene","camera","robot"]
    })
    config.task_env = load_yaml(ROOT/"task/CustomBenchmark/config/arrange_tableware_relations.yml")
    config.eval_cfg = evaluation
    config = process_randomization(config)
    config, _ = process_config(config,"arrange_tableware_relations")
    config.sim.scene.num_envs = 1
    config.sim.seed = [args.seed]
    config.sim.device = args.device
    config.sim.use_fabric = False
    config.camera.default_frequency = evaluation["observation"].get("collect_freq",25)
    for robot in config.robot.robots:
        robot.need_planner = False
    return config


def object_for(label):
    layout = env.scene_manager.layout_manager
    name = layout.get_instance_name(0,label=label)
    obj = layout.get_scene_object(0,name) if name else None
    if obj is None:
        raise RuntimeError("Missing scene object: "+label)
    return obj


def zero_motion(obj):
    """Match the live Isaac backend, including a torch backend on the CPU."""
    import numpy as np
    import torch
    for getter,setter in [(obj.get_linear_velocity,obj.set_linear_velocity),
                          (obj.get_angular_velocity,obj.set_angular_velocity)]:
        current = getter()
        zero = torch.zeros_like(current) if torch.is_tensor(current) else np.zeros_like(current)
        setter(zero)


def open_grippers():
    """Use real articulation position targets; no predicate monkeypatching."""
    import torch
    for robot,key in zip(env.robot_manager.robot_list,env.robot_manager.robot_key):
        if robot.type != "target":
            continue
        q = key.data.joint_pos.clone()
        maximum = float(robot.gripper_scale[1])
        mimic = robot.gripper_move["mimic"]
        vals = [maximum,maximum*float(mimic[1])+float(mimic[2])]
        if len(robot.gripper_joint_indices) != len(vals):
            raise RuntimeError("Unexpected gripper joint contract")
        q[:,robot.gripper_joint_indices] = torch.tensor(vals,device=q.device,dtype=q.dtype)
        key.set_joint_position_target(q)
        key.set_joint_velocity_target(torch.zeros_like(q))


def arm_reward():
    """Each synthetic probe gets fresh episode bookkeeping in the same scene."""
    env.reward_manager.reset()
    env.success = [True]
    env.end_flag = [False]
    env.reward_manager.init_state()
    env.placement_monitor.bind_scene()
    env.run_reward()
    env.get_score()
    env._reset_placement_state()


def sample_window(seconds):
    steps = max(1,math.ceil(seconds / (env.dt * env.sim.unwrapped.cfg.decimation)))
    before = env._physics_time()
    with env.reward_action_context([0]):
        for _ in range(steps):
            env.sim_step(render=False)
        env.reward_manager.step(env_idx_list=[0])
        result = dict(env._assess(0))
        result["reward"] = float(env.reward_manager.get_reward(final_check=False,env_idx_list=[0])[0])
        result["process_score"] = float(env.reward_manager.get_score()[0])
        result["grippers_open"] = bool(env._grippers_open(0))
        result["contact_points"] = {label:len(env.placement_monitor.get_support_points(0,label,"table")) for label in LABELS}
        result["poses"] = {label:serialize(env.scene_manager.layout_manager.get_instance_pose(0,label=label)) for label in LABELS}
    result["window_start_physics_time"] = before
    result["native_steps"] = steps
    return serialize(result)


def capture(phase):
    """Persist each camera independently without obscuring physics diagnostics."""
    import numpy as np
    from PIL import Image
    from env.camera_manager.capture.render_sync import wait_for_latest_cameras
    entry = report["phases"][phase]
    entry["images"], entry["capture_errors"] = {}, {}
    before = env._physics_time()
    # Multiple fresh render deliveries stabilize first-frame texture/exposure.
    try:
        for _ in range(8):
            env.render()
        wait_for_latest_cameras(env,capture_manager=env.capture_manager,min_passes=3,max_passes=24)
        data = env.capture_manager.step(env_ids=[0])
        for i in range(env.camera_manager.num_cams):
            name = env.camera_manager.camera_names[0][i]
            try:
                pixels = np.asarray(data[i]["rgb"][0]["data"])[...,:3]
                if pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.any():
                    raise AssertionError("Invalid camera output: "+name)
                path = args.output / f"{phase}_{name}.png"
                Image.fromarray(pixels.astype(np.uint8)).save(path)
                entry["images"][name] = {"file":path.name,"shape":list(pixels.shape),
                    "mean_rgb":pixels.mean(axis=(0,1)).tolist(),
                    "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
                save_report()
            except Exception as exc:
                entry["capture_errors"][name] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        entry["capture_errors"]["render"] = f"{type(exc).__name__}: {exc}"
    after = env._physics_time()
    entry["capture_clock"] = {"before_seconds":before,"after_seconds":after}
    required = {"cam_head","cam_left_wrist","cam_right_wrist"}
    report["checks"][phase+"_three_camera_images"] = required.issubset(entry["images"])
    report["checks"][phase+"_capture_did_not_step_physics"] = math.isclose(before,after,abs_tol=1e-9)
    save_report()


def place_fixture():
    """Synthetic fixture derived from actual collider bounds, not reward stubs."""
    import numpy as np
    table = env.scene_manager.layout_manager.table_info[0]
    z = float(table["height"])
    boxes = {}
    for label in LABELS:
        points = np.asarray(object_for(label).local_collision_vertices,dtype=float)
        boxes[label] = np.array([points.min(axis=0),points.max(axis=0)])
    centers = {label:box.mean(axis=0) for label,box in boxes.items()}
    plate_center = np.array([0.,-0.08])
    positions = {"plate":np.r_[plate_center-centers["plate"][:2],z-boxes["plate"][0,2]+.002]}
    plate_bounds = boxes["plate"] + positions["plate"]
    positions["fork"] = np.array([plate_bounds[0,0]-.035-boxes["fork"][1,0],plate_center[1]-centers["fork"][1],z-boxes["fork"][0,2]+.002])
    positions["spoon"] = np.array([plate_bounds[1,0]+.035-boxes["spoon"][0,0],plate_center[1]-centers["spoon"][1],z-boxes["spoon"][0,2]+.002])
    positions["cup"] = np.array([plate_center[0]-centers["cup"][0],plate_bounds[1,1]+.040-boxes["cup"][0,1],z-boxes["cup"][0,2]+.002])
    for label,pos in positions.items():
        obj = object_for(label)
        obj.set_local_pose(translation=pos,orientation=np.array([1.,0.,0.,0.]))
        zero_motion(obj)
    return serialize(positions)


try:
    if not args.layout.is_file():
        raise FileNotFoundError(args.layout)
    report["layout_sha256"] = hashlib.sha256(args.layout.read_bytes()).hexdigest()
    report["device"] = args.device
    app = AppLauncher(args).app
    import numpy as np
    from task.CustomBenchmark.tasks.arrange_tableware_relations import arrange_tableware_relations
    from custom_benchmark.tasks.tableware_relations import LABELS
    env = arrange_tableware_relations(build_config(),app)
    env.success,env.end_flag = [True],[False]
    env.scene_manager.layout_manager.set_saved_layout(0,json.loads(args.layout.read_text(encoding="utf-8")))
    env.reset(seed=[args.seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    open_grippers()
    arm_reward()
    report["physics_dt"] = float(env.sim.unwrapped.physics_dt)
    report["table"] = serialize(env.scene_manager.layout_manager.table_info[0])
    initial = sample_window(args.settle_seconds)
    report["phases"]["initial"] = {"synthetic_poses":False,"sample":initial,"images":{}}
    report["checks"]["initial_not_complete"] = not initial["stable_complete"] and initial["reward"] == 0.
    report["checks"]["clock_advances"] = initial["physics_time_seconds"] > initial["window_start_physics_time"]
    report["checks"]["initial_all_items_supported"] = all(n>0 for n in initial["contact_points"].values())
    report["checks"]["grippers_open"] = initial["grippers_open"]
    save_report()
    capture("initial")

    positions = place_fixture()
    arm_reward()
    observations = []
    for _ in range(max(4,math.ceil(args.fixture_seconds/.1))):
        observations.append(sample_window(.1))
        if len(observations) >= 4 and observations[-1]["stable_complete"] and observations[-1]["reward"] == 1.:
            break
    valid = observations[-1]
    report["phases"]["valid_fixture"] = {"synthetic_poses":True,"placed_positions":positions,"samples":observations,"images":{}}
    report["checks"]["synthetic_valid_complete"] = bool(valid["stable_complete"] and valid["reward"] == 1.)
    report["checks"]["valid_distinct_physics_samples"] = len({r["physics_time_seconds"] for r in observations}) >= 4
    save_report()
    capture("valid_fixture")

    spoon = object_for("spoon")
    position,quaternion = env.scene_manager.layout_manager.get_instance_pose(0,label="spoon")
    raised = np.asarray(position,dtype=float).copy()
    raised[2] += .15
    spoon.set_local_pose(translation=raised,orientation=np.asarray(quaternion))
    zero_motion(spoon)
    arm_reward()
    # A short physical window keeps the released spoon airborne under gravity.
    lifted = sample_window(.04)
    report["phases"]["lifted_spoon"] = {"synthetic_poses":True,"sample":lifted,"images":{}}
    report["checks"]["lifted_spoon_rejected"] = not lifted["complete"] and not lifted["stable_complete"] and lifted["reward"] == 0.
    report["checks"]["lifted_spoon_no_table_contact"] = lifted["contact_points"]["spoon"] == 0
    save_report()
    capture("lifted_spoon")
    report["passed"] = all(report["checks"].values())
    save_report()
    print(json.dumps({"tableware_smoke":report["passed"],"checks":report["checks"],"report":str(args.output/"report.json")}),flush=True)
except Exception as exc:
    report["passed"] = False
    report["error"] = f"{type(exc).__name__}: {exc}"
    report["traceback"] = traceback.format_exc()
    save_report()
    traceback.print_exc()
finally:
    # Results are persisted before shutdown because native application cleanup
    # can itself fail after a PhysX startup or renderer error.
    if env is not None:
        try:
            env.close()
        except Exception as exc:
            report["cleanup_error"] = repr(exc)
            save_report()
    if app is not None:
        app.close()
sys.exit(0 if report.get("passed") else 1)
