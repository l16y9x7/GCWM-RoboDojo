"""The policy server's side of the GCWM adapter.

There are no weights to load.  The "model" is an episode of GCWM: a language model
writes Python against the ``robo`` API, one cell at a time, and each motion call becomes native
joint actions.  XPolicyLab's two calls reach it through a bridge
(``GCWM.hosts.xpolicylab_bridge``): ``update_obs`` hands the program its next observation,
``get_action`` answers with the next action it has asked for, or with "wait" while it is
thinking, or with nothing once it has finished.

One episode at a time: ``reset`` ends whatever is running and the first observation after it
starts the next.  The policy is not told the task's name, the eval seed or the layout:
``deploy.py`` does not send them, and the task's name and eval seed the server was started
with only name the episode's records.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from XPolicyLab.model_template import ModelTemplate

# The console validates model.py directly, outside setup_eval_policy_server.sh.
sys.path.insert(0, str(Path(__file__).resolve().parent / "GCWM" / "src"))

from GCWM.hosts import xpolicylab_robodojo as host
from GCWM.hosts.xpolicylab_bridge import STATUS_KEY, Bridge

#: What the kinematics behind ``robo`` drive: two six-joint arms, one gripper joint each.
ARM_DIM, EE_DIM = [6, 6], [1, 1]
#: The robot of this adapter: colour images and the robot's state, no depth image.
ROBOT = "robodojo_xpl_rgb"


def _episode_directory(root: Path, runtime: dict[str, Any], *, task: str, layout: int, seed: Any) -> Path:
    """Use the console's result layout when available, or allocate a standalone run."""
    try:
        from XPolicyLab.utils.result_paths import allocate_result_directory
    except ModuleNotFoundError as exc:
        if exc.name != "XPolicyLab.utils.result_paths":
            raise
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="episode-", dir=root))
        runtime["result_relative_dir"] = directory.name
        return directory
    return allocate_result_directory(root, runtime, task=task, layout=layout, seed=seed, opaque_workspace=True)


def _hold(obs: dict[str, Any]) -> dict[str, list[float]]:
    """The native action that keeps every joint and gripper where the observation has it."""

    state = obs.get("state") or {}
    return {
        key: [float(v) for v in getattr(value, "tolist", lambda value=value: value)()]
        for key, value in state.items()
        if key.endswith(("arm_joint_state", "ee_joint_state"))
    }


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        self.bridge = Bridge(poll_s=self.poll_s)
        # fixed now: an episode makes its workspace the working directory
        self.result_dir = Path(
            os.environ.get("GCWM_RESULT_DIR") or self.cfg.get("result_dir") or "results"
        ).resolve()
        self._episode: threading.Thread | None = None
        self.results: list[dict[str, Any]] = []
        #: XPolicyLab's wiring check (EVAL_ENV_TYPE=debug) has no simulator behind it and no
        #: task to do: the policy then holds the robot where the observation has it, which
        #: runs the closed loop without a model writing programs
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self._seen: dict[str, Any] = {}
        self._check_embodiment()

    def _check_embodiment(self) -> None:
        """Joint targets for the ARX-X5 pair are all this policy sends."""

        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(
                f"GCWM sends joint targets: action_type must be 'joint', got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"GCWM drives two six-joint arms with one gripper joint each (arx_x5); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    # -- what XPolicyLab's policy server calls -------------------------------------------------

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        # whatever was running belongs to an episode the client has left
        self.bridge.abandon()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        robot = self._robot() if first else ""
        observation = dict(obs)
        additional_info = dict(observation.get("additional_info") or {})
        platform_identity = additional_info.pop("robodojo_go_identity", None)
        observation["additional_info"] = additional_info
        self.bridge.update_obs(observation)
        if first:
            info = (obs.get("additional_info") or {}).get(STATUS_KEY) or {}
            if platform_identity:
                info = {**info, "_robodojo_go_identity": platform_identity}
            self._episode = threading.Thread(
                target=self._play,
                args=(self.bridge, dict(info), robot),
                name="GCWM-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        """The benchmark's verdict, reported by ``deploy.py`` when the episode is over.

        Answered once the episode's record is on disk, or after ``wrap_up_s``: after its
        last trial the client exits, and the script that started this server stops it at
        once.  The wait must stay far below the client's request timeout (120 s): a late
        answer there is an exception in the client, and the trial is not recorded.
        """

        if self.debug:
            return True
        self.bridge.episode_end(result)
        episode = self._episode
        if episode is not None and episode is not threading.current_thread():
            episode.join(self.wrap_up_s)
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("one conversation drives one environment: eval_batch is false")

    # -- the episode ---------------------------------------------------------------------------

    def _robot(self) -> str:
        """The robot the programs are written against (``robot`` of ``deploy.yml``)."""

        return str(self.cfg.get("robot") or ROBOT)

    def _play(self, bridge: Bridge, info: dict[str, Any], robot: str) -> None:
        from GCWM.play import play_episode
        from GCWM.demonstrations import Demonstrations, task_for_episode

        # The task's name and the eval seed are the ones the policy server was started with
        # (deploy.yml); they name the episode's records and reach no prompt.  The layout is
        # the evaluator's alone: the policy side records it as -1, and RoboDojo's own result
        # (eval_result/) holds it.
        task = str(self.cfg.get("task_name") or "unknown")
        eval_seed = self.cfg.get("seed")
        layout = -1
        gpu = self.cfg.get("gpu_id")
        cell = host.Cell(
            suite=str(self.cfg.get("env_cfg_type") or "arx_x5"),
            task=task,
            seed=layout,
            cuda_device=int(gpu) if gpu not in (None, "") else None,
        )
        platform_identity = info.get("_robodojo_go_identity") or {}
        run_id = str(
            platform_identity.get("simulation_run_id")
            or os.environ.get("GCWM_RUN_ID")
            or ""
        )

        def identity_value(platform_key: str, env_key: str) -> str:
            return os.environ.get(env_key) or str(platform_identity.get(platform_key) or "")

        runtime = {
            **{
                key: platform_identity[key]
                for key in (
                    "batch_id",
                    "item_id",
                    "execution_id",
                    "simulation_run_id",
                    "node_id",
                    "resource_pool_id",
                    "workstation_id",
                    "gpu_id",
                    "policy_id",
                    "policy_instance_id",
                    "policy_session_id",
                    "config_version",
                )
                if platform_identity.get(key)
            },
            "batch_id": identity_value("batch_id", "BATCH_ID"),
            "execution_id": identity_value("execution_id", "BATCH_EXECUTION_ID"),
            "item_id": identity_value("item_id", "BATCH_ITEM_ID"),
            # Keep both names: RoboDojo calls this native identity
            # ``evaluation_id`` while the batch control plane calls it
            # ``simulation_run_id``.  They must remain equal for result,
            # timing and video correlation.
            "run_id": run_id,
            "simulation_run_id": run_id,
            "evaluation_id": run_id,
            "control_run_id": os.environ.get("GCWM_CONTROL_RUN_ID", ""),
            "task": task,
            "model": str(self.cfg.get("model") or os.environ.get("GCWM_MODEL") or ""),
            "reasoning_effort": str(
                (self.cfg.get("openai_options") or {}).get("extra_body", {}).get("reasoning_effort")
                or ""
            ),
        }
        out = _episode_directory(
            self.result_dir, runtime, task=task, layout=layout, seed=eval_seed,
        )
        trace_env = {
            "ROBODOJO_TRACE_SIMULATION_RUN_ID": run_id,
            "ROBODOJO_TRACE_EXECUTION_ID": runtime.get("execution_id", ""),
            "ROBODOJO_TRACE_POLICY_SESSION_ID": str(platform_identity.get("policy_session_id") or ""),
            "ROBODOJO_TRACE_WORKSTATION_ID": str(platform_identity.get("workstation_id") or ""),
        }
        previous_trace_env = {key: os.environ.get(key) for key in trace_env}
        if any(runtime.get(key) for key in ("batch_id", "item_id", "simulation_run_id", "policy_session_id")):
            (out / "batch_runtime.json").write_text(
                json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        os.environ.update(trace_env)
        try:
            result = play_episode(
                cell,
                out,
                model=str(self.cfg.get("model") or os.environ["GCWM_MODEL"]),
                robot=robot,
                images=str(self.cfg.get("images") or "on-motion"),
                feedback=str(self.cfg.get("feedback") or "pure"),
                max_turns=int(self.cfg.get("max_turns") or 300),
                budget_s=float(self.cfg.get("budget_s") or 5400.0),
                base_url=os.environ.get("GCWM_BASE_URL"),
                api_key_env=os.environ.get("GCWM_API_KEY_ENV"),
                boot_options={"bridge": bridge},
                demonstrations=Demonstrations(
                    os.environ.get("GCWM_DEMO_DATA") or os.environ.get("ROBODOJO_DEMO_DATA")
                    or self.cfg.get("demo_directory"),
                    task_for_episode(runtime, task),
                ),
                openai_options=dict(self.cfg.get("openai_options") or {}),
            )
            self.results.append(
                {k: result.get(k) for k in ("status", "environment_success", "task", "robot")}
            )
            print(
                f"[Model] {task}: status {result.get('status')}, "
                f"success {result.get('environment_success')}  ({out})",
                flush=True,
            )
        finally:
            for key, value in previous_trace_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            # whatever happened, the client must not wait for an action that will not come
            bridge.finish()
