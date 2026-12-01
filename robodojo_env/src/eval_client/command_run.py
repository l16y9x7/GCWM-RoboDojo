"""Capture executed actions and reconstruct one command in a fresh, fixed scene."""
import base64
import hashlib
import json
import os
from pathlib import Path


def layout_hash(env, slot, layout):
    seed = env.seed_manager.eval_seed_for_slot(slot)
    path = env.seed_manager.explicit_files[seed, layout]
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    path = Path(env.save_dir, f"episode_{index:07d}_actions.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def reconstruct(env, request_path):
    import cv2
    import numpy as np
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
    images = {}
    env.render()
    obs = env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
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
    from sim_execution.command_replay import validate
    outcome = dict(report=report, images=images, modes=validate(result))
    (directory / "outcome.json").write_text(json.dumps(outcome), encoding="utf-8")
