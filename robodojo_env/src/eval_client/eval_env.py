from copy import deepcopy
from contextlib import contextmanager
from datetime import UTC, datetime
from time import perf_counter
import importlib
import inspect
import json
import os

from client_server.ws.model_client import WsModelClient
from src.eval_client.policy_access_client import PolicyAccessModelClient
from src.eval_client.wave_model_client import WaveModelClient
import numpy as np
import transforms3d as t3d
import websockets

from env.global_configs import *
from env.global_configs import BENCHMARK
from env.observation_manager.obs_manager import ObsManager
from env.seed_manager.seed_manager import SeedManager
from utils.cluttered_generator import UnStableError
from utils.pipeline_utils import get_robot_action_dim_info
from utils.save_file import VideoStreamWriter, format_video_saved_message, save_json


def _patch_websockets_proxy_compat():
    # Isaac Sim may load an older bundled websockets package that does not
    # accept the proxy kwarg used by XPolicyLab's websocket client.
    connect = websockets.connect
    if getattr(connect, "_robodojo_proxy_compat", False):
        return

    try:
        if "proxy" in inspect.signature(connect).parameters:
            return
    except (TypeError, ValueError):
        pass

    def connect_without_proxy(*args, proxy=None, **kwargs):
        _ = proxy
        return connect(*args, **kwargs)

    connect_without_proxy._robodojo_proxy_compat = True
    websockets.connect = connect_without_proxy


def create_eval_env(config, app, resume_state=None, **kwargs):
    task_name = config.eval_cfg.get("task_name", None)
    if task_name is None:
        raise ValueError("Task name must be specified in eval_cfg!")

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    task_name, task_class = task_registry.load_task_class(task_name)
    station_items = kwargs.get("station_items")
    inbox = kwargs.pop("inbox", None)
    if station_items is not None:
        from src.eval_client.station_tasks import StationWorld
        task_class = StationWorld
    config.eval_cfg["task_name"] = task_name

    class EvalEnv(task_class):
        def __init__(self, config, app, resume_state=None, **kwargs):
            super().__init__(config, app, **kwargs)
            self.inbox = inbox
            self.eval_cfg = config.eval_cfg
            self.config_name = self.eval_cfg.get("config_name", None)
            self.task_name = self.eval_cfg.get("task_name", None)
            self.eval_batch = self.eval_cfg.get("eval_batch", False)
            self.eval_num = int(self.eval_cfg.get("eval_num", 50))
            self.policy_name = self.eval_cfg.get("policy_name", None)
            managed_run = inbox or os.getenv("ROBODOJO_WAVE_MANIFEST_PATH") or os.getenv("ROBODOJO_POLICY_SESSION_ID")
            self.score_archive_root = "eval_result" if managed_run else None
            self.preparation_mode = os.getenv("ROBODOJO_SCENE_PREP_MODE", "fast" if managed_run else "official")
            if self.preparation_mode not in {"fast", "official"}:
                raise ValueError("ROBODOJO_SCENE_PREP_MODE must be fast or official")
            self.additional_info = self.eval_cfg.get("additional_info", "")
            self.eval_seed = self.eval_cfg.get("seed", 0)
            self.physx_monitor_enabled = bool(self.eval_cfg.get("physx_monitor_enabled", False))
            if self.physx_monitor_enabled:
                from src.eval_client.physx_warning_monitor import (
                    PhysXBrokenError,
                    PhysXFatalError,
                    get_monitor,
                )

                self._physx_get_monitor = get_monitor
                self._PhysXBrokenError = PhysXBrokenError
                self._PhysXFatalError = PhysXFatalError

            run_id = os.environ.get("ROBODOJO_RUN_ID")
            if not run_id:
                run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                os.environ["ROBODOJO_RUN_ID"] = run_id
            self.run_id = run_id
            self.save_dir = os.path.join(
                "eval_result",
                f"{BENCHMARK}",
                self.task_name,
                self.policy_name,
                self.config_name,
                str(self.eval_seed) + "_" + self.additional_info,
                run_id,
            )

            if resume_state is not None:
                resumed_save_dir = resume_state.get("save_dir")
                if resumed_save_dir:
                    self.save_dir = resumed_save_dir

            # Temp dir for in-progress streaming videos. Orphans left behind by
            # a hard kill (SIGKILL/crash) can't be cleaned via the in-memory
            # writer dict, so sweep them from disk on startup: any *.tmp.mp4
            # here belongs to an unfinished episode that will be re-run.
            self._stream_dir = os.path.join(self.save_dir, "_stream")
            self._sweep_stream_dir()

            self.obs_config = deepcopy(self.eval_cfg.get("observation", {}))
            self.obs_config["save_dir"] = self.save_dir
            self.description_cfg = self.eval_cfg.get("description", dict())
            self.obs_manager = ObsManager(
                obs_config=self.obs_config,
                num_envs=self.num_envs,
                dt=self.dt,
                task_name=self.task_name,
                description_cfg=self.description_cfg,
                seeds_per_env=self.env_seed_list,
            )

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            self.runtime_incomplete_episodes: dict[int, str] = {}
            # Per-env streaming video writers: {env_idx: {camera_key: writer}}.
            # Replaces the old full-episode frame cache; only vision frames are
            # streamed to disk as they arrive instead of buffered in RAM.
            self.video_writers: dict[int, dict[str, VideoStreamWriter]] = {}
            self.episode_nums = self.num_envs
            self.unstable_nums = 0
            self.unstable_envs: set[int] = set()
            self.success_nums = 0
            self.fail_nums = 0
            self.total_score = 0

            self.abandoned_seeds: set[int] = set()
            self.current_env_seed_map: dict[int, int] = {}
            self.eval_result = {
                "success_rate": 0.0,
                "eval_time": 0,
                "score": 0.0,
                "details": {},
            }

            self.scene_manager.layout_manager.replay = True
            self.seed_manager = SeedManager(config.eval_cfg)

            completed_layout_ids: list[int] = []
            abandoned_layout_ids: list[int] = []
            if resume_state is not None:
                self.success_nums = int(resume_state.get("success_nums", 0))
                self.fail_nums = int(resume_state.get("fail_nums", 0))
                self.total_score = float(resume_state.get("total_score", 0.0))

                resumed_details = resume_state.get("details") or {}

                normalised_details = {}
                for k, v in resumed_details.items():
                    try:
                        normalised_details[int(k)] = v
                    except (TypeError, ValueError):
                        normalised_details[k] = v
                self.eval_result["details"] = normalised_details
                self.abandoned_seeds = set(int(s) for s in resume_state.get("abandoned_layout_ids", []))
                completed_layout_ids = [
                    int(v["layout_id"]) for v in normalised_details.values() if isinstance(v, dict) and "layout_id" in v
                ]
                abandoned_layout_ids = list(self.abandoned_seeds)
                eval_time = self.success_nums + self.fail_nums
                if eval_time > 0:
                    self.eval_result["success_rate"] = self.success_nums / eval_time
                    self.eval_result["score"] = self.total_score / eval_time * 100
                self.eval_result["eval_time"] = eval_time
                print(
                    f"[EvalEnv][resume] save_dir={self.save_dir} "
                    f"success={self.success_nums} fail={self.fail_nums} "
                    f"completed={len(completed_layout_ids)} "
                    f"abandoned={len(abandoned_layout_ids)}"
                )
            if inbox is None:
                self.seed_manager.init_eval(
                    completed_layout_ids=completed_layout_ids, abandoned_layout_ids=abandoned_layout_ids,
                )

            self.deploy_cfg = config.deploy_cfg
            self.port = self.deploy_cfg.get("port", None)
            if self.port is None:
                raise ValueError("Port must be specified in deploy_cfg for the policy server!")
            self.host = self.deploy_cfg.get("host", "localhost")
            _patch_websockets_proxy_compat()

            policy_server_url = self.deploy_cfg.get("policy_server_url") or f"ws://{self.host}:{self.port}"
            evaluation_id = self.deploy_cfg.get("evaluation_id", self.run_id)
            trial_id = self.deploy_cfg.get("trial_id", f"{self.task_name}-{self.run_id}")
            action_case_id = self.deploy_cfg.get("action_case_id", f"{self.task_name}_case")
            access_url = os.environ.get("ROBODOJO_POLICY_ACCESS_URL", "")
            wave_manifest_path = os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")
            if inbox is not None:
                from src.eval_client.wave_model_client import ResidentModelClient
                self.model_client = ResidentModelClient(access_url, station_items, os.getenv("ROBODOJO_POLICY_ACCESS_TOKEN", ""))
            elif wave_manifest_path:
                if not access_url:
                    raise RuntimeError("policy access URL is required when using a wave manifest")
                with open(wave_manifest_path, encoding="utf-8") as stream:
                    manifest = json.load(stream)
                items = manifest.get("items")
                if not isinstance(items, list) or len(items) != self.num_envs:
                    raise RuntimeError("wave manifest items must match configured num_envs")
                self.score_wave_items = items
                self.model_client = WaveModelClient(
                    access_url,
                    items,
                    os.environ.get("ROBODOJO_POLICY_ACCESS_TOKEN", ""),
                )
            elif access_url:
                access_session_id = os.environ.get("ROBODOJO_POLICY_SESSION_ID", "")
                if not access_session_id:
                    raise RuntimeError("policy session ID is required without a wave manifest")
                self.model_client = PolicyAccessModelClient(
                    access_url,
                    access_session_id,
                    os.environ.get("ROBODOJO_POLICY_ACCESS_TOKEN", ""),
                )
                self.model_client.on_observation_submitted = self._notify_runtime_observation_submitted
            else:
                access_session_id = os.environ.get("ROBODOJO_POLICY_SESSION_ID", "")
                if access_session_id:
                    raise RuntimeError("policy access URL is required when a session ID is configured")
                self.model_client = WsModelClient(
                    url=policy_server_url,
                    evaluation_id=evaluation_id,
                    trial_id=trial_id,
                    action_case_id=action_case_id,
                    repeat_index=self.deploy_cfg.get("repeat_index"),
                    ws_ping_interval_s=self.deploy_cfg.get("ws_ping_interval_s", 20.0),
                    ws_ping_timeout_s=self.deploy_cfg.get("ws_ping_timeout_s", 20.0),
                )
            self.robot_action_dim_info = get_robot_action_dim_info(env_cfg=self.eval_cfg)

        def close(self):
            try:
                self._abort_video_writers()
            finally:
                super().close()

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            self.obs_manager.initialize(self)

        def reset(self, seed=None, options=None):
            if self.inbox is not None or (self.num_envs > 1 and os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")):
                if not hasattr(self, "_initialize_station_world"):
                    from src.eval_client.batch_physics import install

                    def emit(event, **fields):
                        print(json.dumps({"event": event, **fields}), flush=True)

                    self._initialize_station_world = install(self, emit)
                with self._initialize_station_world():
                    return self._reset_episode(seed, options)
            return self._reset_episode(seed, options)

        def _reset_episode(self, seed=None, options=None):
            seed = list(seed)
            if len(seed) < self.num_envs:
                seed = seed + [None] * (self.num_envs - len(seed))

            real_indices = [i for i, s in enumerate(seed) if s is not None]
            safe_seed = seed[real_indices[0]] if real_indices else 0
            # Fill None positions with safe_seed so scene_manager can still load
            self.env_seeds = [s if s is not None else safe_seed for s in seed]

            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            self.runtime_incomplete_episodes.clear()
            self.runtime_started_envs = set()
            # Discard any writers left open by a previous (e.g. crashed or
            # unstable) batch before starting a fresh one.
            self._abort_video_writers()
            self.episode_nums = len(real_indices)
            self.unstable_envs = set()

            self.current_env_seed_map = {}
            for idx in range(self.num_envs):
                if self.inbox is None:
                    layout = self.seed_manager.get_seed_scene_info(self.env_seeds[idx])
                else:
                    layout = self.station_layout(idx)
                self.scene_manager.layout_manager.set_saved_layout(idx, layout)
                if seed[idx] is None:
                    self.success[idx] = False
                    self.end_flag[idx] = True
                else:
                    self.current_env_seed_map[idx] = seed[idx]

            with self._preparation_phase("load_layout"):
                super().reset(seed=self.env_seeds, options=options)
            self.obs_manager.reset()  # Reset observation manager for the next episode
            self.setup_scene()
            self.robot_manager.set_origin_endpose()
            self.robot_manager.set_robot_init_state()
            self.reward_manager.init_state()

            if self.inbox is None:
                self.model_client.call(func_name="reset")
            self._notify_runtime_scene_ready()

        @contextmanager
        def _preparation_phase(self, phase):
            fields = {"run_id": self.run_id, "phase": phase, "mode": self.preparation_mode}
            print(json.dumps({"event": "scene_preparation_started", **fields}), flush=True)
            started = perf_counter()
            try:
                yield
            finally:
                print(json.dumps({"event": "scene_preparation_timing", **fields,
                                  "seconds": round(perf_counter() - started, 3)}), flush=True)

        def setup_scene(self):
            with self._preparation_phase("apply_poses"):
                self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
            self._align_layout_success()
            fast = self.preparation_mode == "fast"
            with self._preparation_phase("layout_stability"):
                success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(
                    self, ready_window=20 if fast else 0,
                )
            unstable_envs = [idx for idx in set(unstable_envs) if idx < self.num_envs]
            self.unstable_nums += len(unstable_envs)
            self.episode_nums -= len(unstable_envs)
            if self.inbox is not None:
                for slot in self.current_env_seed_map:
                    if self.end_flag[slot] or slot in unstable_envs:
                        self.unstable_envs.add(slot)
                        self.success[slot], self.end_flag[slot] = False, True
                if all(self.end_flag):
                    return
            elif not success or self.episode_nums <= 0:
                raise UnStableError("All scene Unstable Error!")
            active = [i for i in self.current_env_seed_map if not self.end_flag[i]]
            self.warmup_observations(active)
            if self.inbox is not None:
                self.start_station_monitors(active)
            elif self.contact_monitor is not None:
                self.contact_monitor.clear_buffers()

        def warmup_observations(self, env_ids):
            fast = self.preparation_mode == "fast"
            with self._preparation_phase("camera_warmup"):
                if fast:
                    try:
                        self.obs_manager.warmup_cameras(env_ids)
                    except TimeoutError as exc:
                        print(f"[scene_ready] {exc}; using full camera warmup", flush=True)
                        fast = False
                if not fast:
                    for _ in range(10):
                        self.render()
                    for idx in range(200):
                        self.sim_step()
                        if idx % 5 == 0:
                            self.obs_manager.render_for_capture()
                            self.obs_manager.get_obs(env_idx_list=env_ids)
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()

        def get_obs(self):
            return self.get_obs_batch(env_idx_list=[0])[0]

        def get_obs_batch(self, env_idx_list=None, last_frame=False):
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            if self.physx_monitor_enabled:
                self._check_endpose_finite(env_idx_list)
            self.obs_manager.render_for_capture()
            data = self.obs_manager.get_obs(env_idx_list=env_idx_list)
            data_list = []
            for env_idx in env_idx_list:
                if not self.end_flag[env_idx] or last_frame:
                    self._stream_vision(env_idx, data[env_idx])
                env_data = deepcopy(data[env_idx])
                env_data["env_idx"] = env_idx
                data_list.append(env_data)
            return data_list

        def eval_one_episode(self):
            if isinstance(self.model_client, PolicyAccessModelClient):
                from src.eval_client.session_eval import eval_session

                return eval_session(self, self.model_client)
            policy_name = self.deploy_cfg["policy_name"]
            try:
                eval_module = __import__(
                    f"XPolicyLab.policy.{policy_name}.deploy",
                    fromlist=["eval_one_episode"],
                )
            except ImportError as e:
                print(
                    "[TestEnv]",
                    f"Failed to import policy module: XPolicyLab.policy.{policy_name}.deploy. Error: {e}",
                    "ERROR",
                )
                raise e

            if not hasattr(eval_module, "eval_one_episode"):
                print(
                    "[TestEnv]",
                    f"Module '.{policy_name}.deploy' does not have 'eval_one_episode' function",
                    "ERROR",
                )
                raise AttributeError("Missing eval_one_episode in policy module")

            eval_module.eval_one_episode(TASK_ENV=self, model_client=self.model_client)

        def eval_one_episode_batch(self):
            if isinstance(self.model_client, WaveModelClient):
                from src.eval_client.wave_eval import eval_wave

                return eval_wave(self, self.model_client)
            if isinstance(self.model_client, PolicyAccessModelClient):
                return self.eval_one_episode()
            policy_name = self.deploy_cfg["policy_name"]
            try:
                eval_module = __import__(
                    f"XPolicyLab.policy.{policy_name}.deploy",
                    fromlist=["eval_one_episode_batch"],
                )
            except ImportError as e:
                print(
                    "[TestEnv]",
                    f"Failed to import policy module: XPolicyLab.policy.{policy_name}.deploy. Error: {e}",
                    "ERROR",
                )
                raise e

            if not hasattr(eval_module, "eval_one_episode_batch"):
                print(
                    "[TestEnv]",
                    f"Module '.{policy_name}.deploy' does not have 'eval_one_episode_batch' function",
                    "ERROR",
                )
                raise AttributeError("Missing eval_one_episode_batch in policy module")

            eval_module.eval_one_episode_batch(TASK_ENV=self, model_client=self.model_client)

        def _write_runtime_lifecycle(self, event_type, env_idx=None):
            if self.inbox is not None:
                slots = range(self.num_envs) if env_idx is None else [env_idx]
                for slot in slots:
                    if self.station_items[slot] is not None and not (event_type == "scene_ready" and self.end_flag[slot]):
                        fields = {"step_limit": int(self.step_limit_for(slot))} if event_type == "episode_started" else {}
                        self.inbox.marker(self.station_items[slot], event_type, **fields)
                return
            marker_path = os.environ.get("ROBODOJO_LIFECYCLE_PATH")
            payload = {
                "event_type": event_type,
                "occurred_at": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            }
            scene_marker_path = os.environ.get("ROBODOJO_SCENE_READY_PATH")
            if event_type in {"episode_started", "episode_finished"}:
                payload["step_limit"] = int(self.step_limit_for(env_idx or 0))
            if event_type == "scene_ready" and scene_marker_path:
                marker_path = scene_marker_path
            paths = [(marker_path, payload)] if marker_path else []
            wave_manifest = os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")
            if wave_manifest:
                try:
                    with open(wave_manifest, encoding="utf-8") as stream:
                        manifest = json.load(stream)
                    paths = []
                    items = manifest.get("items", [])
                    selected = enumerate(items) if env_idx is None else [(env_idx, items[env_idx])]
                    for item_idx, item in selected:
                        item_payload = dict(payload)
                        reason = self.runtime_incomplete_episodes.get(item_idx)
                        if event_type == "episode_finished":
                            if reason:
                                item_payload["event_type"] = "execution_failed"
                                item_payload["reason"] = reason
                            else:
                                item_payload["success"] = bool(self.success[item_idx])
                        path_key = "scene_ready_path" if event_type == "scene_ready" else "marker_path"
                        paths.append((item[path_key], item_payload))
                except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                    print(f"[EvalEnv] wave lifecycle manifest could not be read: {exc}", flush=True)
            for path, event_payload in paths:
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    if event_payload["event_type"] in {"episode_finished", "execution_failed"}:
                        try:
                            with open(path, encoding="utf-8") as stream:
                                previous = json.load(stream)
                            if previous.get("event_type") == "episode_started":
                                event_payload["episode_started_at"] = previous.get("occurred_at")
                        except (OSError, json.JSONDecodeError, AttributeError):
                            pass
                    temporary_path = path + ".tmp"
                    with open(temporary_path, "w", encoding="utf-8") as stream:
                        json.dump(event_payload, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary_path, path)
                except OSError as exc:
                    print(f"[EvalEnv] runtime {event_type} marker could not be written: {exc}", flush=True)

        def mark_runtime_episode_incomplete(self, env_idx, reason):
            self.runtime_incomplete_episodes[int(env_idx)] = str(reason)

        def _notify_runtime_episode_started(self, env_idx=None):
            if env_idx is not None:
                env_idx = int(env_idx)
                started_envs = getattr(self, "runtime_started_envs", None)
                if started_envs is None:
                    started_envs = self.runtime_started_envs = set()
                if env_idx in started_envs:
                    return
                started_envs.add(env_idx)
            self._write_runtime_lifecycle("episode_started", env_idx=env_idx)

        def _notify_runtime_scene_ready(self):
            self._write_runtime_lifecycle("scene_ready")

        def _notify_runtime_observation_submitted(self):
            self._notify_runtime_episode_started(0)
            self._notify_runtime_progress(0)

        def _notify_runtime_progress(self, env_idx=None):
            if self.inbox is not None:
                item = self.station_items[env_idx]
                (self.inbox.runtime / (item["simulation_run_id"] + ".progress")).touch()
                return
            progress_path = os.environ.get("ROBODOJO_PROGRESS_PATH")
            wave_manifest = os.environ.get("ROBODOJO_WAVE_MANIFEST_PATH")
            paths = [progress_path] if progress_path else []
            if wave_manifest:
                try:
                    with open(wave_manifest, encoding="utf-8") as stream:
                        items = json.load(stream).get("items", [])
                    selected = enumerate(items) if env_idx is None else [(env_idx, items[env_idx])]
                    paths = [item["progress_path"] for _, item in selected]
                except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                    print(f"[EvalEnv] runtime progress manifest could not be read: {exc}", flush=True)
            for path in paths:
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as stream:
                        stream.write(datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"))
                except OSError as exc:
                    print(f"[EvalEnv] runtime progress marker could not be written: {exc}", flush=True)

        def notify_runtime_episode_finished(self):
            self._write_runtime_lifecycle("episode_finished")

        def get_action_type(self, action):
            action_type = []
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                key_name = self.robot_manager.process_name(robot.arm_name)
                if key_name in action.keys() and "joint" not in action_type:
                    action_type.append("joint")
                key_name = f"{robot.arm_name.split('_')[0]}_ee_pose"
                if key_name in action.keys() and "ee" not in action_type:
                    action_type.append("ee")
            if len(action_type) == 0:
                raise ValueError(f"Cannot infer action type from action dict keys: {action.keys()}")
            if len(action_type) > 1:
                raise ValueError(f"Multiple action types found in action dict keys: {action.keys()}")
            return action_type[0]

        def take_action(self, action):
            self.validate_action_dict(action)
            self.take_action_batch([action], env_idx_list=[0])

        def step_limit_for(self, slot):
            return self.station_step_limit(slot) if self.inbox is not None else self.step_lim

        def _queue_action_batch(self, actions_list, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            if len(actions_list) != len(env_idx_list):
                raise ValueError("action batch length must match env_idx_list")
            # Preflight the complete batch before incrementing a station's
            # action counter or consuming its support-arm control sequence.
            action_types = []
            for action in actions_list:
                self.validate_action_dict(action)
                action_types.append(self.get_action_type(action))
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
            control_info_list = []
            queued_env_idx_list = []
            for idx, env_idx in enumerate(env_idx_list):
                action = actions_list[idx]
                action_type = action_types[idx]
                if self.take_action_cnt[env_idx] >= self.step_limit_for(env_idx) or self.end_flag[env_idx]:
                    continue

                self.take_action_cnt[env_idx] += 1
                print(
                    f"env{env_idx} step: \033[92m{self.take_action_cnt[env_idx]} / {self.step_limit_for(env_idx)}\033[0m",
                    end="\r",
                )
                control_info = dict()
                if action_type == "joint":
                    for robot in self.robot_manager.robot_list:
                        if robot.type != "target":
                            continue
                        key_name = self.robot_manager.process_name(robot.arm_name)
                        control_info[key_name] = {
                            "position": action[key_name],
                        }

                        key_name = self.robot_manager.process_name(robot.gripper_name)
                        if robot.ee_type == "gripper":
                            val = deepcopy(action[key_name][0])
                            val = np.clip(val, 0, 1)
                            if robot.gripper_move["sign"] == 1:
                                val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                            else:
                                val = (1 - val) * (
                                    robot.gripper_scale[1] - robot.gripper_scale[0]
                                ) + robot.gripper_scale[0]
                            vals = [
                                val,
                                val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
                            control_info[key_name] = {"position": vals}
                        elif robot.ee_type == "hand":
                            control_info[key_name] = {
                                "position": action[key_name],
                            }
                        else:
                            pass
                elif action_type == "ee":
                    for robot in self.robot_manager.robot_list:
                        if robot.type != "target":
                            continue
                        name = robot.arm_name.split("_")[0]
                        key_name = f"{name}_ee_pose"
                        obs_name = self.robot_manager.process_name(robot.arm_name)
                        target_pose = action[key_name]
                        ik_result = self.robot_manager.solve_ik(
                            target_pose=target_pose,
                            env_idx=env_idx,
                            robot=robot,
                        )
                        if ik_result["status"] == "Success":
                            control_info[obs_name] = {
                                "position": ik_result["joint_value"],
                            }

                        key_name = self.robot_manager.process_name(robot.gripper_name)
                        if robot.ee_type == "gripper":
                            val = deepcopy(action[key_name][0])
                            val = np.clip(val, 0, 1)
                            if robot.gripper_move["sign"] == 1:
                                val = val * (robot.gripper_scale[1] - robot.gripper_scale[0]) + robot.gripper_scale[0]
                            else:
                                val = (1 - val) * (
                                    robot.gripper_scale[1] - robot.gripper_scale[0]
                                ) + robot.gripper_scale[0]
                            vals = [
                                val,
                                val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
                            control_info[key_name] = {"position": vals}
                        elif robot.ee_type == "hand":
                            control_info[key_name] = {
                                "position": action[key_name],
                            }
                        else:
                            pass
                control_seq = self.process_control_info(control_info, env_idx)
                control_info_list.append(control_seq)
                queued_env_idx_list.append(env_idx)

            if len(control_info_list) > 0:
                for owner, monitor, indices in self._placement_windows(queued_env_idx_list):
                    monitor.begin_action(indices, ended_flags=getattr(owner, "end_flag", None))
                self.robot_manager.control_manager.push(queued_env_idx_list, control_info_list)
                for env_idx in queued_env_idx_list:
                    self._notify_runtime_progress(env_idx)
            return queued_env_idx_list

        def _placement_windows(self, slots):
            tasks = getattr(self, "station_tasks", None)
            if tasks is None:
                if getattr(self, "placement_monitor", None) is not None:
                    yield self, self.placement_monitor, slots
                return
            for slot in slots:
                task = tasks[slot]
                if task is not None and task.placement_monitor is not None:
                    yield task, task.placement_monitor, [0]

        def _finish_action_batch(self, env_idx_list):
            for env_idx in env_idx_list:
                self._notify_runtime_progress(env_idx)
            self.reward_manager.step(env_idx_list=env_idx_list)
            for owner, monitor, indices in self._placement_windows(env_idx_list):
                try:
                    monitor.snapshot_positions(indices, owner.reward_manager.func_parser)
                finally:
                    monitor.end_action()
            if getattr(self, "interact", False):
                if hasattr(self, "query_support_arm_traj"):
                    for env_idx in env_idx_list:
                        self.query_support_arm_traj(env_idx=env_idx)
                if hasattr(self, "check_support_arm_stable"):
                    for env_idx in env_idx_list:
                        self.check_support_arm_stable(env_idx=env_idx)
            if hasattr(self, "_initialize_station_world"):
                # Each scene reaches its final reward check on its own action clock.
                for env_idx in env_idx_list:
                    self.is_episode_end([env_idx])
            else:
                self.is_episode_end()

        def has_pending_control(self, env_idx):
            return not self.robot_manager.control_manager.is_empty(env_idx)

        def clear_pending_control(self, env_idx):
            self.robot_manager.control_manager.clear(env_idx)
            for _, monitor, _ in self._placement_windows([env_idx]):
                monitor.end_action()

        def advance_action_batch(self, env_idx_list):
            """Advance one interpolation frame, preserving other station queues."""
            control_manager = self.robot_manager.control_manager
            pending = [idx for idx in env_idx_list if not control_manager.is_empty(idx)]
            if not pending:
                return []
            self.step(env_idx_list=pending, preserve_pending=True)
            for env_idx in pending:
                self._notify_runtime_progress(env_idx)
            if self.physx_monitor_enabled:
                self._check_physx_broken_envs()
                self._check_endpose_finite(pending)
            completed = [idx for idx in pending if control_manager.is_empty(idx)]
            if completed:
                self._finish_action_batch(completed)
            return completed

        def take_action_batch(self, actions_list, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            queued = self._queue_action_batch(actions_list, env_idx_list=env_idx_list)
            while any(self.has_pending_control(idx) for idx in queued):
                pending = [idx for idx in queued if self.has_pending_control(idx)]
                self.step(env_idx_list=pending)
                if self.physx_monitor_enabled:
                    self._check_physx_broken_envs()
                    self._check_endpose_finite(pending)
            self._finish_action_batch(env_idx_list)

        def mark_env_unstable(self, env_idx):
            """Flag an env as unstable so run_eval drops it from the eval set.

            Unstable envs produce no fail video and are not counted toward the
            eval total (they are accounted under ``unstable_nums`` instead).
            """
            self.unstable_envs.add(env_idx)

        def process_control_info(self, control_info, env_idx):
            """Expand one-step `control_info` into a per-step control sequence.

            This method returns a list with `interpolation_nums` control dicts
            (deep copies of the input), then overwrites arm/gripper positions
            frame by frame:

            - First 80% (floor) steps: linear interpolation from current state
                to target state.
            - Last 20% steps: hold the target state.

            Notes:
            - Arm joints are interpolated in joint space.
            - For grippers, interpolation is done on the primary scalar opening,
                then mapped to mimic joints.
            - Gripper values are clamped to `robot.gripper_scale` to avoid
                out-of-range commands.

            Args:
                    control_info: One-step target control dict for a single env.
                    env_idx: Environment index used to read current robot states.

            Returns:
                    List[dict]: A control sequence of length `interpolation_nums`.
            """
            interpolation_nums = int(self.obs_manager.collect_interval)
            if interpolation_nums <= 0:
                return [deepcopy(control_info)]

            control_info_list = [deepcopy(control_info) for _ in range(interpolation_nums)]
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    if hasattr(self, "support_arm_action") and len(self.support_arm_action[env_idx]) > 0:
                        for i in range(interpolation_nums):
                            if len(self.support_arm_action[env_idx]) == 0:
                                break
                            control_info_list[i].update(self.support_arm_action[env_idx][0])
                            self.support_arm_action[env_idx].pop(0)

                key_name = self.robot_manager.process_name(robot.arm_name)
                if key_name in control_info.keys():
                    position = control_info[key_name]["position"]
                    current_position = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if current_position is not None:
                        interp_count = int(np.floor(interpolation_nums * 0.8))

                        current_arr = np.array(current_position)
                        target_arr = np.array(position)

                        for i in range(interp_count):
                            alpha = (i + 1) / (interp_count + 1)
                            interp_pos = (1 - alpha) * current_arr + alpha * target_arr
                            control_info_list[i][key_name]["position"] = interp_pos.tolist()

                        for i in range(interp_count, interpolation_nums):
                            control_info_list[i][key_name]["position"] = target_arr.tolist()

                key_name = self.robot_manager.process_name(robot.gripper_name)
                if key_name in control_info.keys() and robot.ee_type == "gripper":
                    position = control_info[key_name]["position"][0]
                    current_position = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[
                        env_idx
                    ][0]
                    if current_position is not None:
                        interp_count = int(np.floor(interpolation_nums * 0.8))

                        scale = robot.gripper_scale
                        for i in range(interp_count):
                            alpha = (i + 1) / (interp_count + 1)
                            interp_pos = (1 - alpha) * current_position + alpha * position
                            interp_pos = np.clip(interp_pos, scale[0], scale[1])
                            vals = [
                                interp_pos,
                                interp_pos * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
                            control_info_list[i][key_name]["position"] = vals

                        position = np.clip(position, scale[0], scale[1])
                        vals = [
                            position,
                            position * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                        ]
                        for i in range(interp_count, interpolation_nums):
                            control_info_list[i][key_name]["position"] = vals

            return control_info_list

        def validate_action_dict(self, action_dict: dict) -> None:
            """Validate a complete executable policy action without side effects.

            Args:
                action_dict: action mapping returned by the policy. Single-arm
                    robots use unprefixed keys (e.g. ``arm_joint_state``,
                    ``ee_pose``); bi-manual robots use ``left_``/``right_`` prefixes.

            Raises:
                ValueError: unexpected/missing keys, invalid dimensions or values.
                TypeError: the action is not a dict or a value is not array-like.
            """
            if not isinstance(action_dict, dict):
                raise TypeError(f"policy action must be a dict, got {type(action_dict).__name__}")
            if any(not isinstance(key, str) for key in action_dict):
                raise TypeError("policy action keys must be strings")
            arm_dims = deepcopy(self.robot_action_dim_info["arm_dim"])
            ee_dims = deepcopy(self.robot_action_dim_info["ee_dim"])

            if len(arm_dims) != len(ee_dims):
                raise ValueError(
                    f"robot_action_dim_info mismatch: len(arm_dim)={len(arm_dims)} != len(ee_dim)={len(ee_dims)}"
                )

            arm_count = len(arm_dims)

            if arm_count == 1:
                expected = {
                    "arm_joint_state": arm_dims[0],
                    "ee_joint_state": ee_dims[0],
                    "ee_pose": 7,
                    "tcp_pose": 7,
                    "delta_ee_pose": 7,
                }
                forbidden_prefixes = ("left_", "right_")

            elif arm_count == 2:
                expected = {
                    "left_arm_joint_state": arm_dims[0],
                    "left_ee_joint_state": ee_dims[0],
                    "left_ee_pose": 7,
                    "left_tcp_pose": 7,
                    "left_delta_ee_pose": 7,
                    "right_arm_joint_state": arm_dims[1],
                    "right_ee_joint_state": ee_dims[1],
                    "right_ee_pose": 7,
                    "right_tcp_pose": 7,
                    "right_delta_ee_pose": 7,
                }
                forbidden_prefixes = ()
            else:
                raise ValueError(f"Unsupported arm count: {arm_count}")

            if forbidden_prefixes:
                bad_prefixed_keys = [k for k in action_dict.keys() if k.startswith(forbidden_prefixes)]
                if bad_prefixed_keys:
                    raise ValueError(f"Single-arm robot should not contain prefixed keys, but got: {bad_prefixed_keys}")
            unexpected_keys = [k for k in action_dict if k not in expected]
            if unexpected_keys:
                raise ValueError(f"Unexpected state keys: {unexpected_keys}")

            for key, expected_dim in expected.items():
                if key not in action_dict.keys():
                    continue
                value = action_dict[key]

                if not isinstance(value, (np.ndarray, list, tuple)):
                    raise TypeError(f"action_dict['{key}'] must be array-like, got {type(value)}")

                arr = np.asarray(value)

                if arr.ndim != 1:
                    raise ValueError(f"action_dict['{key}'] must be 1D, got shape {arr.shape}")

                if arr.shape[0] != expected_dim:
                    raise ValueError(
                        f"action_dict['{key}'] dim mismatch: expected {expected_dim}, got shape {arr.shape}"
                    )
                if arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
                    raise ValueError(f"action_dict['{key}'] must contain finite real numbers")

            action_type = self.get_action_type(action_dict)
            required = []
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                arm_key = self.robot_manager.process_name(robot.arm_name)
                if action_type == "ee":
                    arm_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                required.append(arm_key)
                if robot.ee_type in {"gripper", "hand"}:
                    required.append(self.robot_manager.process_name(robot.gripper_name))
            missing = [key for key in required if key not in action_dict]
            if missing:
                raise ValueError(f"Missing action keys: {missing}")

        def step(self, env_idx_list, decimation=1, preserve_pending=False):
            control_manager = self.robot_manager.control_manager
            if preserve_pending:
                meta_control_list = control_manager.pop_selected(env_idx_list)
            else:
                meta_control_list = control_manager.pop(env_idx_list)
            for _ in range(decimation):
                super().step(meta_control_list=meta_control_list)
                self.sim_step(render=False)

        def _align_layout_success(self):
            for env_idx in range(self.num_envs):
                if self.end_flag[env_idx]:
                    continue
                if not self.scene_manager.layout_manager.layout_valid[env_idx]:
                    self.success[env_idx] = False
                    self.end_flag[env_idx] = True
                    self.episode_nums -= 1

        def resume_manifest_path(self) -> str:
            """Stable-but-run-id-tagged path for the resume manifest.

            Lives one directory above the timestamped save_dir so that
            independent eval invocations (each with their own ROBODOJO_RUN_ID)
            never overwrite each other's manifest while still being easy to
            locate by humans.
            """
            return os.path.join(
                "eval_result",
                f"{BENCHMARK}",
                self.task_name,
                self.policy_name,
                self.config_name,
                str(self.eval_seed) + "_" + self.additional_info,
                f"_resume_{self.run_id}.json",
            )

        def persist_resume_manifest(self, restart_count: int = 0) -> str:
            """Atomically persist enough state to resume after process death.

            Writes ``_resume_<run_id>.json`` next to the timestamped save_dir.
            Always called at the end of run_eval() (best-effort) and again
            from main.py's PhysXFatalError handler (authoritative). Atomic
            via tmp + rename so a partial write cannot corrupt resume.
            """
            manifest_path = self.resume_manifest_path()
            os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
            completed_layout_ids = sorted(
                {
                    int(v["layout_id"])
                    for v in self.eval_result.get("details", {}).values()
                    if isinstance(v, dict) and "layout_id" in v
                }
            )
            payload = {
                "run_id": self.run_id,
                "save_dir": self.save_dir,
                "task_name": self.task_name,
                "policy_name": self.policy_name,
                "config_name": self.config_name,
                "eval_seed": self.eval_seed,
                "additional_info": self.additional_info,
                "success_nums": int(self.success_nums),
                "fail_nums": int(self.fail_nums),
                "unstable_nums": int(self.unstable_nums),
                "total_score": float(self.total_score),
                "completed_layout_ids": completed_layout_ids,
                "abandoned_layout_ids": sorted(int(s) for s in self.abandoned_seeds),
                "details": self.eval_result.get("details", {}),
                "restart_count": int(restart_count),
            }
            tmp_path = manifest_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2, default=str)
            os.replace(tmp_path, manifest_path)
            return manifest_path

        def _check_physx_broken_envs(self):
            if not self.physx_monitor_enabled:
                return
            # Fatal kernel-failure short-circuit: the GPU solver has died and
            # nothing inside this process can recover. Surface immediately
            # so main.py can persist progress and re-exec.
            monitor = self._physx_get_monitor()
            if monitor.is_fatal():
                raise self._PhysXFatalError(monitor.get_fatal_message())
            bad = monitor.get_broken_envs()
            new_bad = {i for i in bad if i < self.num_envs and not self.end_flag[i]}
            if new_bad:
                raise self._PhysXBrokenError(new_bad)

        def _check_endpose_finite(self, env_idx_list):
            """NaN backstop run right before obs_manager.get_obs.

            Carb's PhysX warnings are captured by PhysXWarningMonitor via fd
            interception. Kit/Carb rebinds its logger fd across
            env.close()/recreate cycles, so the monitor occasionally misses
            warnings. When a miss happens, the next obs_manager.get_obs
            feeds a NaN-laden 3x3 into mat2quat, which throws LinAlgError.
            main.py's generic except then sees an empty broken-env set,
            falls through to seed_manager.eval_step(), and silently consumes
            the whole batch of seeds.

            This method recomputes the exact 3x3 that get_delta_endpose is
            about to hand to mat2quat and verifies np.isfinite on it. Any env
            that fails the check is treated as PhysX-broken and we raise
            PhysXBrokenError so main.py's existing recovery path (abandon
            seed -> refill from queue -> retry round) fires.
            """
            if not self.physx_monitor_enabled:
                return
            bad = set()
            for robot in self.robot_manager.robot_list:
                poses = self.robot_manager.get_real_endpose(robot, env_idx_list=env_idx_list, is_relative=True)
                for env_idx in env_idx_list:
                    if env_idx >= self.num_envs or self.end_flag[env_idx]:
                        continue
                    ee_pose = poses.get(env_idx)
                    if ee_pose is None:
                        continue
                    if not np.isfinite(ee_pose).all():
                        bad.add(env_idx)
                        continue
                    try:
                        rot_3x3 = t3d.quaternions.quat2mat(ee_pose[-4:]) @ robot.delta_matrix
                    except Exception:
                        bad.add(env_idx)
                        continue
                    if not np.isfinite(rot_3x3).all():
                        bad.add(env_idx)
            if bad:
                self._physx_get_monitor().add_broken_envs(bad)
                raise self._PhysXBrokenError(bad)

        def get_seeds_for_envs(self, env_idxs) -> set:
            return {self.current_env_seed_map[i] for i in env_idxs if i in self.current_env_seed_map}

        def run_eval(self):
            self.run_reward()
            if hasattr(self, "get_score"):
                self.get_score()
            exist_envs = self.get_running_env_idx_list()
            if getattr(self, "interact", False):
                if hasattr(self, "query_support_arm_traj"):
                    for env_idx in exist_envs:
                        self.query_support_arm_traj(env_idx=env_idx)
            if self.eval_batch:
                self.eval_one_episode_batch()
            else:
                self.eval_one_episode()
            success = 0
            process_scores = self.reward_manager.get_score() if hasattr(self, "get_score") else None
            # Envs flagged unstable during the episode (e.g. make_kong's
            # support-arm discard failed to knock the target tile down) are not
            # valid eval samples: skip their videos and exclude them from the
            # eval total, accounting them under unstable_nums instead.
            unstable_in_batch = [e for e in exist_envs if e in self.unstable_envs]
            if unstable_in_batch:
                for env_idx in unstable_in_batch:
                    self.reward_manager.log_final_score(env_idx, None, None, reason="unstable simulation layout")
                self.unstable_nums += len(unstable_in_batch)
                self.episode_nums -= len(unstable_in_batch)
            eval_envs = [e for e in exist_envs if e not in self.unstable_envs]
            for idx, env_idx in enumerate(eval_envs):
                index = idx + self.success_nums + self.fail_nums
                episode_score = 0.0
                tag = "fail"
                if self.success[env_idx]:
                    self.total_score += 1.0
                    episode_score = 1.0
                    success += 1
                    tag = "success"
                elif process_scores is not None:
                    episode_score = process_scores[env_idx] / 100.0
                    self.total_score += episode_score

                # seed_list was filtered by completed/abandoned ids on resume,
                # so seed_list.index(seed) no longer yields the original
                # layout id. Since init_eval populates seed_list as
                # range(N_layouts), seed == layout_id by construction; use
                # env_seeds[env_idx] directly.
                self.eval_result["details"][index] = {
                    "layout_id": int(self.env_seeds[env_idx]),
                    "success": bool(self.success[env_idx]),
                    "score": episode_score,
                    "sim_step": int(self.take_action_cnt[env_idx]),
                    "step_limit": int(self.step_limit_for(env_idx)),
                }
                self.reward_manager.log_final_score(env_idx, bool(self.success[env_idx]), episode_score * 100)
                video_path = os.path.join(self.save_dir, f"episode_{index:07d}.mp4")
                self.save_video(env_idx, video_path, tag)

            # Drop streams for envs not saved this batch (e.g. unstable ones).
            self._abort_video_writers()

            fail = self.episode_nums - success
            self.success_nums += success
            self.fail_nums += fail
            eval_time = self.success_nums + self.fail_nums
            if eval_time > 0:
                self.eval_result["success_rate"] = self.success_nums / eval_time
                self.eval_result["score"] = self.total_score / eval_time * 100
            self.eval_result["eval_time"] = eval_time
            save_json(self.eval_result, os.path.join(self.save_dir, "_result.json"))
            # Refresh the resume manifest at the end of every batch so that a
            # downstream SIGABRT (which beats the in-process PhysXFatalError
            # handler) still recovers everything up to the previous batch.
            try:
                self.persist_resume_manifest()
            except Exception as e:
                print(f"[EvalEnv] persist_resume_manifest after run_eval failed: {e}")

        def is_episode_end(self, env_idx_list=None):
            indices = range(self.num_envs) if env_idx_list is None else env_idx_list
            pre_end_flag = deepcopy(self.end_flag)
            pre_success = deepcopy(self.success)
            final_check = any(self.take_action_cnt[i] >= self.step_limit_for(i)
                              or (not self.success[i] and not self.end_flag[i]) for i in indices)
            reward_list = self.reward_manager.get_reward(final_check=final_check, env_idx_list=env_idx_list)
            for env_idx in indices:
                if self.end_flag[env_idx]:
                    continue
                if reward_list[env_idx] > 1 - 1e-3:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = True
                    continue
                if self.take_action_cnt[env_idx] >= self.step_limit_for(env_idx) or not self.success[env_idx]:
                    self.end_flag[env_idx] = True
                    self.success[env_idx] = False

            end_flag_changed_list = [
                env_idx for env_idx in indices if self.end_flag[env_idx] != pre_end_flag[env_idx]
            ]
            if len(end_flag_changed_list) > 0:
                for env_idx in end_flag_changed_list:
                    if self.take_action_cnt[env_idx] < self.step_limit_for(env_idx):
                        reason = "task_success" if self.success[env_idx] else "task_failure"
                        print(
                            "[EvalEnv] episode_ended_before_step_limit "
                            f"env_idx={env_idx} task={self.station_name(env_idx) if self.inbox is not None else self.task_name} "
                            f"steps={self.take_action_cnt[env_idx]}/{self.step_limit_for(env_idx)} "
                            f"reason={reason} success_before={bool(pre_success[env_idx])} "
                            f"success={bool(self.success[env_idx])} reward={reward_list[env_idx]}",
                            flush=True,
                        )
                self.get_obs_batch(env_idx_list=end_flag_changed_list, last_frame=True)
            return all(self.end_flag)

        def finish_env_from_policy(self, env_idx):
            """Finalize a policy-stopped slot from the simulator's task checks."""
            if self.end_flag[env_idx]:
                return
            rewards = self.reward_manager.get_reward(final_check=True, env_idx_list=[env_idx])
            self.success[env_idx] = rewards[env_idx] > 1 - 1e-3
            self.end_flag[env_idx] = True
            self.get_obs_batch(env_idx_list=[env_idx], last_frame=True)

        def get_running_env_idx_list(self):
            return [idx for idx in range(self.num_envs) if not self.end_flag[idx]]

        def _stream_vision(self, env_idx, frame):
            """Append this env's per-camera RGB frames to its ffmpeg streams.

            Only the vision ("color") data is recorded; writers are created
            lazily on the first frame (when the resolution is known) and write
            to temporary files until the episode outcome decides the name.
            """
            vision = frame.get("vision") if isinstance(frame, dict) else None
            if not vision:
                return
            writers = self.video_writers.setdefault(env_idx, {})
            fps = self.obs_manager.collect_freq
            for cam_key, cam_data in vision.items():
                color = cam_data.get("color") if isinstance(cam_data, dict) else None
                if color is None:
                    continue
                color = np.ascontiguousarray(color)
                if color.ndim != 3 or color.shape[2] not in (3, 4):
                    continue
                if cam_key not in writers:
                    height, width, channels = color.shape
                    prefix = self.station_items[env_idx]["simulation_run_id"] if self.inbox is not None else f"env{env_idx}"
                    tmp_path = os.path.join(self._stream_dir, f"{prefix}_{cam_key}.tmp.mp4")
                    writers[cam_key] = VideoStreamWriter(tmp_path, height, width, channels, fps=fps)
                writers[cam_key].append(color)

        def _sweep_stream_dir(self):
            """Remove orphan temp videos left by a previous hard kill/crash."""
            stream_dir = getattr(self, "_stream_dir", None)
            if not stream_dir or not os.path.isdir(stream_dir):
                return
            for name in os.listdir(stream_dir):
                if name.endswith(".tmp.mp4"):
                    try:
                        os.remove(os.path.join(stream_dir, name))
                    except Exception:
                        pass

        def _abort_video_writers(self, env_idx_list=None):
            """Close and delete partial videos for the given (or all) envs."""
            if env_idx_list is None:
                env_idx_list = list(self.video_writers.keys())
            for env_idx in list(env_idx_list):
                writers = self.video_writers.pop(env_idx, {})
                for writer in writers.values():
                    try:
                        writer.abort()
                    except Exception:
                        pass

        def save_video(self, env_idx, video_path, tag):
            self.save_video_writers(env_idx, self.video_writers.pop(env_idx, {}), video_path, tag)

        @staticmethod
        def save_video_writers(env_idx, writers, video_path, tag):
            for cam_key, writer in writers.items():
                tmp_path = writer.out_path
                final_path = video_path.replace(".mp4", f"_{cam_key}_{tag}.mp4")
                try:
                    writer.close(announce=False)
                except Exception as e:
                    print(f"[EvalEnv] Failed to finalize video for env {env_idx} cam {cam_key}: {e}")
                    writer.abort()
                    continue
                os.makedirs(os.path.dirname(final_path), exist_ok=True)
                os.replace(tmp_path, final_path)
                print(
                    format_video_saved_message(
                        final_path,
                        writer.n_frames,
                        writer.width,
                        writer.height,
                        writer.fps,
                    )
                )

        def have_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return len(self.get_control_empty(env_idx_list=env_idx_list)) != 0

        def get_control_empty(self, env_idx_list=None):
            if env_idx_list is None:
                env_idx_list = list(range(self.num_envs))
            return self.robot_manager.control_manager.get_empty(env_idx_list=env_idx_list)

    return EvalEnv(config, app, resume_state=resume_state, **kwargs)
