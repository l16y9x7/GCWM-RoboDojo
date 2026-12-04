"""XPolicyLab policy-server adapter for SlimRoboHarness.

Same Bridge / wait / empty-finish contract as ``policy/robodojo``, but each episode
runs the SlimRoboHarness harness loop (Plan-Execute-Verify via executable workspace code).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from XPolicyLab.model_template import ModelTemplate

from .runtime.hosts import xpolicylab_robodojo as host
from .runtime.hosts.xpolicylab_bridge import STATUS_KEY, Bridge

ARM_DIM, EE_DIM = [6, 6], [1, 1]
ROBOT = "robodojo_xpl_rgb"


def _hold(obs: dict[str, Any]) -> dict[str, list[float]]:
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
        self.result_dir = Path(
            os.environ.get("ROBODOJO_RESULT_DIR")
            or os.environ.get("SLIMROBOHARNESS_RESULT_DIR")
            or self.cfg.get("result_dir")
            or "results"
        ).resolve()
        self._episode: threading.Thread | None = None
        self.results: list[dict[str, Any]] = []
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self._seen: dict[str, Any] = {}
        self._check_embodiment()

    def _check_embodiment(self) -> None:
        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(
                f"SlimRoboHarness sends joint targets: action_type must be 'joint', got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"SlimRoboHarness drives two six-joint arms with one gripper joint each (arx_x5); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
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
                name="slimroboharness-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        return self.bridge.get_action()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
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

    def _robot(self) -> str:
        return str(self.cfg.get("robot") or ROBOT)

    def _play(self, bridge: Bridge, info: dict[str, Any], robot: str) -> None:
        from .play import play_episode

        task = str(info.get("task_name") or self.cfg.get("task_name"))
        layout = int(info.get("layout", 0))
        gpu = self.cfg.get("gpu_id")
        cell = host.Cell(
            suite=str(self.cfg.get("env_cfg_type") or "arx_x5"),
            task=task,
            seed=layout,
            cuda_device=int(gpu) if gpu not in (None, "") else None,
        )
        platform_identity = info.get("_robodojo_go_identity") or {}

        def identity_value(platform_key: str, env_key: str, default: str = "") -> str:
            return os.environ.get(env_key) or str(platform_identity.get(platform_key) or default)

        run_id = str(platform_identity.get("simulation_run_id") or os.environ.get("ROBODOJO_RUN_ID") or "")
        out_base = self.result_dir / (
            f"{task}_l{layout}_s{info.get('eval_seed', 0)}-{int(time.time())}"
            f"{f'-{run_id}' if run_id else ''}"
        )
        out = out_base
        collision = 0
        while True:
            try:
                out.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                collision += 1
                out = out_base.with_name(f"{out_base.name}-{collision}")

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
            "run_id": run_id,
            "simulation_run_id": run_id,
            "evaluation_id": run_id,
            "control_run_id": os.environ.get("ROBODOJO_CONTROL_RUN_ID", ""),
            "task": task,
            "model": str(self.cfg.get("model") or os.environ.get("ROBODOJO_MODEL") or ""),
            "policy": "SlimRoboHarness",
            "reasoning_effort": str(
                (self.cfg.get("openai_options") or {}).get("extra_body", {}).get("reasoning_effort")
                or ""
            ),
        }
        trace_env = {
            "ROBODOJO_TRACE_SIMULATION_RUN_ID": runtime.get("simulation_run_id", ""),
            "ROBODOJO_TRACE_EXECUTION_ID": runtime.get("execution_id", ""),
            "ROBODOJO_TRACE_POLICY_SESSION_ID": str(platform_identity.get("policy_session_id") or ""),
            "ROBODOJO_TRACE_WORKSTATION_ID": str(platform_identity.get("workstation_id") or ""),
        }
        previous_trace_env = {key: os.environ.get(key) for key in trace_env}
        if runtime["batch_id"] or runtime["item_id"]:
            (out / "batch_runtime.json").write_text(
                json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        os.environ.update(trace_env)
        try:
            result = play_episode(
                cell,
                out,
                model=str(self.cfg.get("model") or os.environ["ROBODOJO_MODEL"]),
                robot=robot,
                images=str(self.cfg.get("images") or "on-motion"),
                feedback=str(self.cfg.get("feedback") or "pure"),
                max_turns=int(self.cfg.get("max_turns") or 100),
                budget_s=float(self.cfg.get("budget_s") or 3600.0),
                base_url=os.environ.get("ROBODOJO_BASE_URL"),
                api_key_env=os.environ.get("ROBODOJO_API_KEY_ENV"),
                boot_options={"bridge": bridge},
                openai_options=dict(self.cfg.get("openai_options") or {}),
            )
            self.results.append(
                {k: result.get(k) for k in ("status", "environment_success", "task", "robot", "system")}
            )
            print(
                f"[SlimRoboHarness] {task} layout {layout}: status {result.get('status')}, "
                f"success {result.get('environment_success')}  ({out})",
                flush=True,
            )
        finally:
            for key, value in previous_trace_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            bridge.finish()
