"""Capture executed actions and reconstruct one command in a fresh, fixed scene."""
import base64
import hashlib
import json
import os
from .command_snapshot import snapshot_modes
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def layout_hash(env, slot, layout):
    seed = env.seed_manager.eval_seed_for_slot(slot)
    path = env.seed_manager.explicit_files.get((seed, layout))
    if path is None:
        path = Path(env.seed_manager.seed_info[layout]["scene_layout"])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_step_frames(env, slots):
    from .command_state import capture
    if not slots:
        return
    if not hasattr(env, "step_writers"):
        env.step_writers = {}
    env.obs_manager.render_for_capture()
    observations = env.obs_manager.get_obs(env_idx_list=slots)
    for slot in slots:
        step = env.take_action_cnt[slot]
        if slot not in env.step_writers:
            Path(env.save_dir).mkdir(parents=True, exist_ok=True)
            env.step_writers[slot] = ZipFile(Path(env.save_dir, f".slot_{slot}_frames.part"), "w",
                                             compression=ZIP_DEFLATED, compresslevel=1)
        frame = capture(env, slot, {})
        frame.pop("command")
        frame["action_step"] = step
        frame["slot"] = slot
        frame["images"] = camera_images(observations[slot])
        env.step_writers[slot].writestr(f"{step}.json", json.dumps(frame, allow_nan=False))


def discard_step_writers(env):
    for writer in getattr(env, "step_writers", {}).values():
        writer.close()
        Path(writer.filename).unlink(missing_ok=True)
    env.step_writers = {}


def write_history(env, slot, index):
    layout = int(env.env_seeds[slot])
    actions = env.command_histories[slot]
    if len(actions) != env.take_action_cnt[slot]:
        raise RuntimeError("Incomplete action history for workstation")
    run = env.run_id
    manifest = os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")
    if manifest:
        run = json.loads(Path(manifest).read_text())["items"][slot]["simulation_run_id"]
    document = dict(schema="executed-actions-v1", task=env.task_name, seed=env.seed_manager.eval_seed_for_slot(slot),
                    layout=layout, layout_sha256=layout_hash(env, slot, layout), simulation_run_id=run,
                    config_name=env.config_name, actions=actions)
    if getattr(env, "continuation_sources", None):
        document["source_snapshot"] = env.continuation_sources[slot]
    if not env.seed_manager.explicit_files:
        document["layout"] = int(Path(env.seed_manager.seed_info[layout]["scene_layout"]).stem.rsplit("_", 1)[1])
    path = Path(env.save_dir, f"episode_{index:07d}_actions.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
    pending.replace(path)
    writer = getattr(env, "step_writers", {}).pop(slot, None)
    if writer is not None:
        writer.writestr("identity.json", json.dumps({k:v for k,v in document.items() if k != "actions"}))
        writer.close()
        Path(writer.filename).replace(path.with_name(f"episode_{index:07d}_frames.zip"))


def resume_commands(env, paths):
    from .command_restore import replay_command
    if len(paths) != env.num_envs or not all(paths):
        raise ValueError("每个续跑工位都需要一个快照")
    prepared = env.prepare_episode_actions()
    histories = env.command_histories
    env.command_histories = None  # Capture new policy frames only after the verified boundary.
    env.continuation_sources = []
    try:
        for slot, path in enumerate(paths):
            request = json.loads(Path(path).read_bytes())
            saved, source = request["state"], request["source"]
            layout = env.env_seeds[slot]
            if (env.task_name, env.config_name, env.seed_manager.eval_seed_for_slot(slot), layout) != (
                    saved["task"], saved["config_name"], saved["seed"], saved["layout"]):
                raise ValueError("来源快照与工位配置不匹配")
            support_arm = getattr(env.robot_manager, "station_support", {}).get(slot)
            physical = "physical" in snapshot_modes(saved) and not support_arm
            replay_command(env, slot, saved, layout_hash(env, slot, layout), restore_boundary=physical)
            if env.end_flag[slot] or env.take_action_cnt[slot] >= env.step_lim:
                raise ValueError(f"工位 {slot} 已在所选指令结束时终止，无法续跑")
            histories[slot] = saved["actions"]
            env.continuation_sources.append(source)
    finally:
        env.command_histories = histories
        env._abort_video_writers()
    env.render()
    return prepared


def reconstruct(env, request_path):
    from .command_state import capture
    from .command_restore import restore, replay_command
    directory = Path(request_path).parent
    request = json.loads(Path(request_path).read_text())
    saved, mode = request["snapshot"], request["mode"]
    seed, layout = saved["seed"], saved["layout"]
    digest = layout_hash(env, 0, layout)
    if (env.task_name, env.seed_manager.eval_seed_for_slot(0)) != (saved["task"], seed):
        raise ValueError("Task or evaluation seed mismatch")
    if saved.get("layout_sha256", digest) != digest:
        raise ValueError("Source layout hash differs from the installed asset")
    env.reset(seed=[layout])
    if env.episode_nums != 1 or env.unstable_envs:
        raise RuntimeError("Requested layout failed reset")
    if mode == "physical":
        report = restore(env, 0, saved)
    else:
        env.prepare_episode_actions()
        report = replay_command(env, 0, saved, digest)
    state = capture(env, 0, saved["command"])
    result = dict(schema="post-command-v2" if "actions" in saved else "post-command-v1",
                  task=env.task_name, config_name=env.config_name, seed=seed, layout=layout, layout_sha256=digest,
                  action_step=env.take_action_cnt[0], slot=0, **state)
    if "simulation_run_id" in saved:
        result["simulation_run_id"] = saved["simulation_run_id"]
    if "actions" in saved:
        result["actions"] = saved["actions"]
    (directory / "state.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    env.render()
    obs = env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
    images = camera_images(obs)
    outcome = dict(report=report, images=images, modes=snapshot_modes(result))
    (directory / "outcome.json").write_text(json.dumps(outcome), encoding="utf-8")


def camera_images(obs):
    import cv2
    import numpy as np
    images = {}
    for name, camera in obs.get("vision", {}).items():
        image = camera.get("color")
        if image is None:
            continue
        if hasattr(image, "detach"):
            image = image.detach().cpu().numpy()
        rgb = np.asarray(image)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR))
        if ok:
            images[name] = base64.b64encode(encoded).decode("ascii")
    if not images:
        raise ValueError("The simulator returned no camera frames at the command boundary")
    return images
