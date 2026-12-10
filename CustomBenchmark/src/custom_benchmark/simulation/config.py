"""Construct one-environment configs from this distribution only."""
from .bootstrap import RUNTIME_ROOT


def solver_profile(task_id):
    return "pgs" if task_id == "assemble_two_level_shelf" else "tgs"


def configure_extensions(args):
    import os
    from pathlib import Path
    import shlex
    extension_root = os.environ.get("CUSTOM_BENCHMARK_EXTENSION_ROOT")
    if extension_root:
        path = Path(extension_root).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("CUSTOM_BENCHMARK_EXTENSION_ROOT must be an extension directory")
        args.kit_args += " --ext-folder " + shlex.quote(str(path))
    return args


def build_config(task_id="arrange_tableware_relations", seed=0, device="cpu", layout_id=0):
    from custom_benchmark.tasks.catalog import TASK_IDS
    if task_id not in ("arrange_tableware_relations", *TASK_IDS):
        raise ValueError(f"Task is not implemented: {task_id}")
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    cfg_root = RUNTIME_ROOT / "env_cfg"
    evaluation = load_yaml(cfg_root / "arx_x5.yml")
    evaluation.update(task_name=task_id, num_envs=1, seed=seed)
    config = OmegaConf.create({key: load_yaml(cfg_root / key / (evaluation["config"][key] + ".yml"))
                               for key in ("sim", "scene", "camera", "robot")})
    config.task_env = load_yaml(RUNTIME_ROOT / "task/CustomBenchmark/config" / (task_id + ".yml"))
    if task_id in TASK_IDS:
        from custom_benchmark.tasks.catalog import build_task
        spec=build_task(task_id,seed,layout_id)
        config.task_env={'Rigid':[{'common':{'xlim':[-.1,.1],'ylim':[-.1,.1],'relative_plane':'Table',
                 'rotate_rand':False,'rotate_deg':0,'place_tag':None,'margin':0.0},
                 'category':[{'name':'cb_'+task_id+'_'+name,'index':[seed*3+layout_id]}],
                 'select_mode':{'nums':1,'mode':'unique','label':[name]}} for name in spec.objects]}
    config.eval_cfg = evaluation
    config = process_randomization(config)
    config, _ = process_config(config, task_id)
    config.sim.scene.num_envs = 1
    config.sim.seed = [seed]
    config.sim.device = device
    config.sim.use_fabric = False
    if solver_profile(task_id) == "pgs":
        # This task's multi-layer support chain and small cap contacts showed
        # periodic angular-velocity noise under TGS, despite stable poses.
        # PGS with these iterations eliminated it in the real-physics probe;
        # retain the timestep, masses, friction and success/quiet thresholds.
        config.sim.setdefault("physx", {})
        config.sim.physx.solver_type = 0
        config.sim.physx.min_position_iteration_count = 64
        config.sim.physx.min_velocity_iteration_count = 4
        # Retain the validated probe configuration. This flag affects TGS
        # only and is ignored by the selected PGS solver.
        config.sim.physx.enable_external_forces_every_iteration = True
    config.camera.default_frequency = evaluation["observation"].get("collect_freq", 25)
    for robot in config.robot.robots:
        robot.need_planner = False
    return config


def launch_app(device="cpu"):
    import argparse
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])
    args.headless, args.enable_cameras, args.device = True, True, device
    add_zero_delay_kit_args(args)
    args.kit_args += " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
    args.kit_args += " --/app/useFabricSceneDelegate=false --/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"
    configure_extensions(args)
    return AppLauncher(args).app
