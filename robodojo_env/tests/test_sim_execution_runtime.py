from __future__ import annotations

from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest.mock import MagicMock, patch
from urllib.request import urlopen

from sim_execution.runtime import (
    DockerRuntime, Journal, RuntimeService, Settings, _additional_info,
    _simulator_failure, make_handler,
)


class FakeDocker:
    def __init__(self):
        self.started = []
        self.signals = []
        self.terminated = []
        self.terminated_waves = []
        self.signaled_waves = []
        self.termination_confirmed = True
        self.running_gpus = {"2", "3"}

    def ensure_container(self, gpu):
        self.running_gpus.add(gpu)

    def stop_container(self, gpu):
        self.running_gpus.discard(gpu)

    def container_status(self, gpu):
        running = gpu in self.running_gpus
        return {"container_id": f"container-{gpu}", "state": "running" if running else "exited", "running": running}

    def signal_execution(self, gpu, simulation_run_id, sig="TERM"):
        self.signals.append((gpu, simulation_run_id, sig))

    def clear_execution_marker(self, gpu, simulation_run_id):
        pass

    def terminate_execution(self, gpu, simulation_run_id, grace_s=3.0):
        self.terminated.append((gpu, simulation_run_id))
        self.signals.append((gpu, simulation_run_id, "TERM"))
        return self.termination_confirmed

    def terminate_wave(self, gpu, wave_id, grace_s=3.0):
        self.terminated_waves.append((gpu, wave_id))
        return True

    def signal_wave(self, gpu, wave_id, sig="TERM"):
        self.signaled_waves.append((gpu, wave_id, sig))


class SimExecutionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.settings = Settings.__new__(Settings)
        self.settings.node_id = "test-node"
        self.settings.host = "127.0.0.1"
        self.settings.port = 25600
        self.settings.token = ""
        self.settings.gpus = ("2", "3")
        self.settings.workstations_per_gpu = 1
        self.settings.pool_sizes = {}
        self.settings.image = "robodojo:test"
        self.settings.gpu_device_mode = "gpus"
        self.settings.asset_path = root / "Assets"
        self.settings.asset_mount_path = self.settings.asset_path.resolve()
        self.settings.asset_compat_path = None
        self.settings.results_path = root / "results"
        self.settings.cache_path = root / "cache"
        self.settings.state_path = root / "runtime.sqlite3"
        self.settings.log_path = root / "runtime.log"
        self.settings.policy_access_url = ""
        self.settings.policy_access_token = ""
        self.settings.policy_start_timeout_s = 1250
        self.settings.result_api_url = "http://127.0.0.1:25542"
        self.settings.result_api_token = ""
        self.settings.result_api_timeout_s = 1
        self.settings.policy_name = ""
        self.settings.env_cfg = "arx_x5"
        self.settings.action_type = "ee"
        self.settings.container_prefix = "test-sim"
        self.settings.startup_wait_s = 0
        self.settings.wave_collect_timeout_s = 5
        self.settings.scene_prep_mode = "fast"
        self.docker = FakeDocker()
        self.journal = Journal(self.settings.state_path)
        self.service = RuntimeService(self.settings, docker=self.docker, journal=self.journal)

        self.configure_initial_capacity()

    def configure_initial_capacity(self):
        self.service.command({"command_id": "capacity-initial", "command_type": "configure_workstations",
                              "node_id": self.settings.node_id, "payload": {"workstations_per_gpu": 1, "revision": "initial"}})
        self.service._sync_containers()

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def test_reclaim_only_current_idle_resident_under_memory_pressure(self):
        from sim_execution.station_worker import StationWorkers
        from src.eval_client.resident import write_json

        generation = "resident_" + "a" * 32
        self.docker.settings = self.settings
        workers = self.service.station_workers = StationWorkers(self.docker)
        root = workers.gpu_dir("2") / generation
        write_json(root.parent / "current.json", {"generation": generation})
        write_json(root / "ready.json", {})
        write_json(root / "scenes.json", {"phase": "ready", "slots": []})
        process = MagicMock()
        process.poll.return_value = None
        workers.workers["2"] = process, root
        pool = self.settings.node_id + "-gpu-2"
        self.assertEqual(workers.scene_routing()[pool]["generation"], generation)
        payload = {"resource_pool_id": pool, "generation": generation, "reserve_mib": 8192}
        command = {"command_id": "reclaim", "command_type": "reclaim_idle_worker",
                   "node_id": self.settings.node_id, "payload": payload}
        def reclaim():
            result, code = self.service.command(command)
            self.assertEqual(code, 200)
            return result["accepted"]

        with patch.object(self.service, "_gpu_free_memory", return_value=8153) as free:
            self.service.active["2"] = {"members": [{}]}
            self.assertFalse(reclaim())
            self.service.active.clear()
            self.service.unresolved["run"] = {"gpu_index": "2"}
            self.assertFalse(reclaim())
            self.service.unresolved.clear()
            payload["generation"] = "resident_" + "b" * 32
            self.assertFalse(reclaim())
            payload["generation"] = generation
            free.return_value = 8192
            self.assertFalse(reclaim())
            free.return_value = 8153
            pending = root / "pending" / "run.json"
            write_json(pending, {})
            self.assertFalse(reclaim())
            pending.unlink()
            self.assertEqual(self.docker.terminated_waves, [])
            def check_admission(timeout):
                response, code = self.service.command(self.command())
                self.assertEqual(code, 200)
                self.assertFalse(response["accepted"])
                self.assertIn("exiting", response["message"])
            process.wait.side_effect = check_admission
            self.assertTrue(reclaim())
            self.assertFalse(reclaim())
        self.assertEqual(self.docker.terminated_waves, [("2", generation)])
        process.wait.assert_called_once()
        self.assertNotIn("2", workers.workers)
        self.assertFalse((root.parent / "current.json").exists())
        self.assertIn("2", self.docker.running_gpus)

    def test_default_runtime_gpu_configuration_uses_gpu_3_only(self):
        with patch.dict("os.environ", {}, clear=True):
            settings = Settings()

        self.assertEqual(settings.gpus, ("3",))

    def test_cold_runtime_waits_for_capacity_before_starting_containers(self):
        self.service.close()
        self.docker.running_gpus.clear()
        self.service = RuntimeService(self.settings, docker=self.docker)
        self.service._sync_containers()
        self.assertFalse(self.docker.running_gpus)
        self.assertIsNone(self.service.status()["workstations_per_gpu"])
        self.service.command({"command_id": "cold-one-card", "command_type": "configure_workstations",
                              "node_id": self.settings.node_id, "payload": {"workstations_per_gpu": 1,
                              "pool_sizes": {"test-node-gpu-3": 0}, "revision": "cold"}})
        self.service._sync_containers()
        self.assertEqual(self.docker.running_gpus, {"2"})
        self.assertTrue(self.service.status()["ready"])

    def test_runtime_accepts_multiple_workstations_per_gpu(self):
        with patch.dict("os.environ", {
            "SIM_NODE_ID": "test-node",
        }, clear=True):
            settings = Settings()

        self.assertEqual(settings.workstations_per_gpu, 1)
        settings.workstations_per_gpu = 2
        self.assertEqual(settings.workstation_ids("3"), (
            "test-node-gpu-3-ws-01", "test-node-gpu-3-ws-02",
        ))

    def test_disabled_gpu_requires_positive_container_release_evidence(self):
        self.service.command({
            "command_id": "disable-for-handoff", "command_type": "configure_workstations",
            "node_id": self.settings.node_id,
            "payload": {"workstations_per_gpu": 1, "pool_sizes": {"test-node-gpu-3": 0}, "revision": "handoff"},
        })
        original_status = self.docker.container_status
        for state in ("exited", "dead", "missing", "unavailable", "unknown", "unmanaged_name_conflict", "created"):
            with self.subTest(container_state=state):
                def container_status(gpu):
                    return ({"container_id": "disabled-gpu", "running": False, "state": state}
                            if gpu == "3" else original_status(gpu))
                with patch.object(self.docker, "container_status", side_effect=container_status):
                    snapshot = self.service.status()
                process = next(row for row in snapshot["processes"] if row["gpu_index"] == "3")
                confirmed = state in {"exited", "dead", "missing"}
                self.assertEqual(process["container_state"], state)
                self.assertEqual(process["release_confirmed"], confirmed)
                self.assertEqual(process["state"], "stopped" if confirmed else "error")
                self.assertEqual(snapshot["ready"], confirmed)
                self.assertFalse(any(row["gpu_index"] == "3" for row in snapshot["workstations"]))
        running = next(row for row in self.service.status()["processes"] if row["gpu_index"] == "2")
        self.assertFalse(running["release_confirmed"])
        self.assertEqual(running["container_state"], "running")

    def test_stopped_container_with_unresolved_execution_is_not_released(self):
        self.docker.running_gpus.discard("3")
        self.service.unresolved["exec-orphan"] = {
            "gpu_index": "3", "workstation_id": "test-node-gpu-3-ws-01", "execution_id": "exec-orphan",
        }
        snapshot = self.service.status()
        process = next(row for row in snapshot["processes"] if row["gpu_index"] == "3")
        self.assertEqual(process["container_state"], "exited")
        self.assertFalse(process["release_confirmed"])
        self.assertEqual(process["state"], "error")

    def test_runtime_capacity_command_resizes_and_drains_busy_station(self):
        command = {
            "command_id": "cmd-capacity-4", "command_type": "configure_workstations",
            "node_id": self.settings.node_id,
            "payload": {"workstations_per_gpu": 4, "revision": "rev-4"},
        }
        response, status = self.service.command(command)
        self.assertEqual(status, 200)
        self.assertEqual(response["accepted"], True)
        self.assertEqual(len(self.service.status()["workstations"]), 8)

        busy_station = self.settings.workstation_id("3", 4)
        self.service.active["3"] = {
            "state": "running", "members": [{
                "identity": {"workstation_id": busy_station, "execution_id": "exec-busy"},
                "workstation_state": "running",
            }],
        }
        command = {
            "command_id": "cmd-capacity-2", "command_type": "configure_workstations",
            "node_id": self.settings.node_id,
            "payload": {"workstations_per_gpu": 2, "revision": "rev-2"},
        }
        response, status = self.service.command(command)
        self.assertEqual(status, 200)
        self.assertEqual(response["draining_workstations"], [busy_station])
        self.assertIn(busy_station, {item["workstation_id"] for item in self.service.status()["workstations"]})
        self.service.active.clear()
        self.assertEqual(len(self.service.status()["workstations"]), 4)

    def command(self):
        return {
            "command_id": "cmd-1", "command_type": "start_execution", "node_id": "test-node",
            "payload": {
                "batch_id": "batch-1", "item_id": "item-1", "task_name": "stack_blocks",
                "seed": 1, "execution_id": "exec-1", "simulation_run_id": "sim-1",
                "workstation_id": "test-node-gpu-2-ws-01", "resource_pool_id": "test-node-gpu-2",
                "policy_id": "thin-agent", "policy_session_id": "session-1",
            },
        }

    def test_per_gpu_capacity_controls_wave_size_and_slot_validation(self):
        pool = "test-node-gpu-3"
        configure = {"command_id": "capacity-per-card", "command_type": "configure_workstations",
                     "node_id": self.settings.node_id,
                     "payload": {"workstations_per_gpu": 1, "pool_sizes": {pool: 3}, "revision": "r1"}}
        self.assertEqual(self.service.command(configure)[1], 200)
        self.assertEqual(self.service.status()["pool_sizes"], {pool: 3})
        self.assertEqual(len(self.service.status()["workstations"]), 4)
        small = self.command()
        small["payload"]["target_wave_size"] = 2
        self.assertEqual(self.service.command(small)[1], 400)
        small["payload"].update(workstation_id="test-node-gpu-2-ws-02", target_wave_size=1)
        self.assertEqual(self.service.command(small)[1], 400)
        with patch("sim_execution.runtime.Thread.start"):
            for slot in range(1, 4):
                start = self.command()
                start["command_id"] = f"start-{slot}"
                start["payload"].update(resource_pool_id=pool, workstation_id=f"{pool}-ws-{slot:02d}",
                                        execution_id=f"exec-{slot}", simulation_run_id=f"run-{slot}",
                                        target_wave_size=3)
                self.assertTrue(self.service.command(start)[0]["accepted"])
        self.assertEqual(self.service.active["3"]["state"], "launching")
        configure["command_id"] = "capacity-shrink"
        configure["payload"].update(pool_sizes={pool: 2}, revision="r2")
        self.assertEqual(self.service.command(configure)[0]["draining_workstations"], [f"{pool}-ws-03"])
        configure["command_id"] = "capacity-invalid"
        configure["payload"]["pool_sizes"] = {"test-node-gpu-8": 1, pool: 4}
        self.assertEqual(self.service.command(configure)[1], 400)
        self.assertEqual(self.settings.workstation_capacity("2"), 1)
        self.assertEqual(self.settings.workstation_capacity("3"), 2)
        configure["command_id"] = "capacity-disable"
        configure["payload"].update(pool_sizes={pool: 0}, revision="r3")
        response, status = self.service.command(configure)
        self.assertEqual(status, 200)
        self.assertEqual(response["draining_workstations"], [f"{pool}-ws-{slot:02d}" for slot in range(1, 4)])
        self.assertFalse(self.settings.workstation_ids("3"))
        self.assertTrue(self.service.status()["ready"])
        new_start = self.command()
        new_start["payload"].update(resource_pool_id=pool, workstation_id=f"{pool}-ws-01")
        self.assertEqual(self.service.command(new_start)[1], 400)
        self.service._sync_containers()
        self.assertIn("3", self.docker.running_gpus)  # The active wave is still draining.
        self.service.active.clear()
        self.service._sync_containers()
        self.assertEqual(self.docker.running_gpus, {"2"})
        self.assertTrue(self.service.status()["ready"])
        self.assertEqual(self.service.status()["processes"][1]["state"], "stopped")
        configure["command_id"] = "capacity-enable"
        configure["payload"].update(pool_sizes={pool: 1}, revision="r4")
        self.service.command(configure)
        self.service._sync_containers()
        self.assertIn("3", self.docker.running_gpus)

    def test_container_start_reuses_existing_managed_container(self):
        self.settings.asset_path.mkdir()
        docker = DockerRuntime(self.settings)
        calls = []

        def run(args, *, check=True, timeout=30):
            calls.append(args)
            if args[:2] == ["docker", "ps"]:
                return "container-id"
            if args[:2] == ["docker", "inspect"]:
                return "true|2"
            return ""

        docker._run = run
        docker.ensure_container("2")

        self.assertTrue(any(args[:3] == ["docker", "start", "test-sim-gpu-2"] for args in calls))
        self.assertFalse(any(args[:2] == ["docker", "run"] for args in calls))

    def test_relative_configured_paths_are_anchored_to_robodojo_root(self):
        with patch.dict("os.environ", {
            "SIM_EXEC_ASSETS_PATH": "relative-assets",
            "SIM_EXEC_RESULTS_PATH": "relative-results",
            "SIM_EXEC_CACHE_PATH": "relative-cache",
        }):
            settings = Settings()

        self.assertEqual(settings.asset_path, Path(__file__).resolve().parents[1] / "relative-assets")
        self.assertEqual(settings.results_path, Path(__file__).resolve().parents[1] / "relative-results")
        self.assertEqual(settings.cache_path, Path(__file__).resolve().parents[1] / "relative-cache")

    def test_container_mount_preserves_asset_symlink_path_for_runtime_config(self):
        root = Path(self.temp.name)
        real_assets = root / "asset-cache" / "Assets"
        real_assets.mkdir(parents=True)
        logical_assets = root / "RoboDojo" / "Assets"
        logical_assets.parent.mkdir()
        logical_assets.symlink_to(real_assets, target_is_directory=True)
        self.settings.asset_path = logical_assets
        self.settings.asset_mount_path = logical_assets.resolve()
        docker = DockerRuntime(self.settings)
        calls = []

        def run(args, *, check=True, timeout=30):
            calls.append(args)
            if args[:2] == ["docker", "ps"]:
                return ""
            return ""

        docker._run = run
        docker.ensure_container("2")

        run_args = next(args for args in calls if args[:2] == ["docker", "run"])
        mounts = [run_args[index + 1] for index, arg in enumerate(run_args[:-1]) if arg == "-v"]
        self.assertIn(f"{real_assets}:/workspace/RoboDojo/Assets:ro", mounts)
        self.assertIn(f"{real_assets}:{logical_assets}:ro", mounts)

    def test_container_mounts_assets_at_legacy_curobo_config_path(self):
        self.settings.asset_path.mkdir()
        self.settings.asset_compat_path = Path("/legacy/RoboDojo/Assets")
        docker = DockerRuntime(self.settings)
        calls = []

        def run(args, *, check=True, timeout=30):
            calls.append(args)
            if args[:2] == ["docker", "ps"]:
                return ""
            return ""

        docker._run = run
        docker.ensure_container("2")

        run_args = next(args for args in calls if args[:2] == ["docker", "run"])
        mounts = [run_args[index + 1] for index, arg in enumerate(run_args[:-1]) if arg == "-v"]
        self.assertIn(f"{self.settings.asset_mount_path}:/legacy/RoboDojo/Assets:ro", mounts)

    def test_existing_container_must_have_legacy_asset_mount(self):
        self.settings.asset_path.mkdir()
        self.settings.asset_compat_path = Path("/legacy/RoboDojo/Assets")
        docker = DockerRuntime(self.settings)

        def run(args, *, check=True, timeout=30):
            if args[:2] == ["docker", "ps"]:
                return "container-id"
            if args[:2] == ["docker", "inspect"] and "{{range .Mounts}}" not in args:
                return "true|2"
            if args[:2] == ["docker", "inspect"]:
                return "/workspace/RoboDojo/Assets\n"
            return ""

        docker._run = run
        with self.assertRaisesRegex(RuntimeError, "missing asset compatibility mount"):
            docker.ensure_container("2")

    def test_container_management_rejects_unconfigured_gpu(self):
        docker = DockerRuntime(self.settings)
        with self.assertRaisesRegex(ValueError, "not configured"):
            docker.ensure_container("9")

    def test_eval_activates_robodojo_conda_environment_before_running_client(self):
        docker = DockerRuntime(self.settings)
        log_path = Path(self.temp.name) / "logs" / "sim.log"
        payload = {
            "task_name": "stack_blocks",
            "policy_id": "roboskylar",
            "simulation_run_id": "sim-1",
            "policy_session_id": "session-1",
        }
        self.settings.policy_access_url = "http://211.137.21.33:25542"

        with patch("sim_execution.runtime.subprocess.Popen", return_value=object()) as popen:
            docker.start_eval("2", payload, log_path)

        command = popen.call_args.args[0]
        self.assertEqual(command[:4], ["docker", "exec", "-i", "test-sim-gpu-2"])
        shell_command = command[-1]
        self.assertIn("source /root/miniconda3/etc/profile.d/conda.sh", shell_command)
        self.assertIn("conda activate RoboDojo", shell_command)
        self.assertLess(shell_command.index("conda activate RoboDojo"), shell_command.index("exec env"))
        self.assertIn("bash scripts/robodojo.sh client", shell_command)

    def test_eval_uses_public_policy_access_and_inert_cli_websocket_placeholder(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        docker = DockerRuntime(self.settings)
        payload = {
            "task_name": "stack_blocks",
            "policy_id": "roboskylar",
            "simulation_run_id": "sim-1",
            "policy_session_id": "session-1",
            "policy_instance": {"host": "127.0.0.1", "port": 25056},
        }

        with patch("sim_execution.runtime.subprocess.Popen", return_value=object()) as popen:
            docker.start_eval("2", payload, Path(self.temp.name) / "sim.log")

        shell_command = popen.call_args.args[0][-1]
        self.assertIn("--policy-host policy-session.invalid --policy-port 1", shell_command)
        self.assertIn("ROBODOJO_POLICY_ACCESS_URL=http://211.137.21.33:25542", shell_command)

    def test_eval_wave_limits_eval_count_to_wave_size_and_preserves_cancel_marker(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        docker = DockerRuntime(self.settings)
        members = []
        for index in range(2):
            payload = {
                "task_name": "stack_blocks", "policy_id": "robodojo",
                "policy_session_id": f"session-{index}", "simulation_run_id": f"sim-{index}",
                "execution_id": f"exec-{index}", "workstation_id": f"test-node-gpu-2-ws-0{index + 1}",
                "seed": index,
            }
            members.append({"payload": payload, "identity": payload})
        cancel_dir = self.settings.results_path / "_runtime" / "cancel"
        cancel_dir.mkdir(parents=True)
        cancel_marker = cancel_dir / "sim-1.json"
        cancel_marker.write_text("{}", encoding="utf-8")

        with patch("sim_execution.runtime.subprocess.Popen", return_value=object()) as popen:
            docker.start_eval_wave("2", "wave-test", members, Path(self.temp.name) / "wave.log")

        shell_command = popen.call_args.args[0][-1]
        self.assertIn("EVAL_NUM=2", shell_command)
        self.assertIn("-u ROBODOJO_POLICY_SESSION_ID", shell_command)
        self.assertIn("--policy-host policy-session.invalid --policy-port 1", shell_command)
        self.assertIn("ROBODOJO_POLICY_ACCESS_URL=http://211.137.21.33:25542", shell_command)
        self.assertTrue(cancel_marker.exists())
        manifest = json.loads(
            (self.settings.results_path / "_runtime" / "waves" / "wave-test.json").read_text()
        )
        self.assertNotIn("sessions", manifest)
        self.assertEqual(
            [item["policy_session_id"] for item in manifest["items"]],
            ["session-0", "session-1"],
        )

    def test_eval_wave_rejects_duplicate_policy_sessions(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        docker = DockerRuntime(self.settings)
        members = []
        for index in range(2):
            payload = {
                "task_name": "stack_blocks", "policy_id": "robodojo",
                "policy_name": "robodojo",
                "policy_session_id": "same-session", "simulation_run_id": f"sim-{index}",
                "execution_id": f"exec-{index}", "workstation_id": f"ws-{index}",
            }
            members.append({"payload": payload, "identity": payload})

        with patch("sim_execution.runtime.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "must be unique"):
                docker.start_eval_wave("2", "wave-duplicate", members, Path(self.temp.name) / "wave.log")

        popen.assert_not_called()

    def test_mixed_wave_starts_task_workers_and_keeps_layouts_per_member(self):
        members = []
        for index, (task, seed, layout_id) in enumerate((
            ("stack_blocks", 1, 3),
            ("hang_mugs", 1, 7),
            ("stack_blocks", 1, 8),
        )):
            payload = {
                "batch_id": "batch-mixed", "item_id": f"item-{index}",
                "task_name": task, "seed": seed, "layout_id": layout_id,
                "execution_id": f"exec-{index}", "simulation_run_id": f"sim-{index}",
                "workstation_id": f"test-node-gpu-2-ws-0{index + 1}",
                "resource_pool_id": "test-node-gpu-2", "policy_id": "thin-agent",
                "policy_session_id": f"session-{index}",
            }
            members.append({
                "payload": payload, "identity": payload, "command_id": f"cmd-{index}",
                "log_path": self.settings.results_path / f"sim-{index}.log",
                "cancel": threading.Event(),
            })
        wave = {
            "wave_id": "wave-mixed", "members": members, "cancel": threading.Event(),
            "target_wave_size": len(members),
        }
        process_by_task = {}
        started_groups = []
        slow_group_exit = threading.Event()

        def start_eval_wave(_gpu, group_wave_id, group_members, _log_path):
            task = group_members[0]["payload"]["task_name"]
            started_groups.append((task, group_wave_id, group_members))
            if task == "stack_blocks":
                class SlowProcess:
                    pid = 101

                    def poll(self):
                        return 0 if slow_group_exit.is_set() else None

                    def wait(self, timeout=None):
                        if not slow_group_exit.wait(timeout):
                            raise subprocess.TimeoutExpired("slow-group", timeout)
                        return 0

                process = SlowProcess()
            else:
                process = MagicMock()
                process.pid = 100 + len(started_groups)
                process.wait.return_value = 0
            process_by_task[task] = process
            return process

        def read_report(payload, _wave_id):
            count = 2 if payload["task_name"] == "stack_blocks" else 1
            return {"details": {str(index): {"success": True, "score": 1.0}
                                for index in range(count)}}

        published = []

        def publish(payload, result, _log):
            published.append(result)
            if payload["task_name"] == "hang_mugs":
                self.assertFalse(slow_group_exit.is_set())
                slow_group_exit.set()

        self.service.active["2"] = wave
        with (
            patch.object(self.service, "_create_policy_session"),
            patch.object(self.service, "_wait_episode_started", return_value=("2026-12-01T00:00:00Z", 800)),
            patch.object(self.service, "_emit_wave_resource_stable"),
            patch.object(self.service, "_episode_terminal_event", side_effect=lambda run_id: {
                "event_type": "episode_finished",
                "occurred_at": "2026-12-01T00:01:00Z" if run_id == "sim-0" else "2026-12-01T00:01:30Z",
            }),
            patch.object(self.service, "_read_wave_report", side_effect=read_report),
            patch.object(self.service, "_split_wave_report", return_value=None),
            patch.object(self.service, "_publish_result",
                         side_effect=publish),
            patch.object(self.service, "_wait_for_stable_gpu_free", return_value=8192),
            patch.object(self.service, "_end_policy_session"),
            patch.object(self.service, "_complete_release"),
            patch.object(self.docker, "start_eval_wave", side_effect=start_eval_wave, create=True),
        ):
            self.service._run_wave("2", wave)

        self.assertEqual({task for task, _wave_id, _members in started_groups}, {
            "stack_blocks", "hang_mugs",
        })
        stack_group = next(group for task, _wave_id, group in started_groups if task == "stack_blocks")
        self.assertEqual([member["payload"]["layout_id"] for member in stack_group], [3, 8])
        self.assertEqual([member["payload"]["seed"] for member in stack_group], [1, 1])
        self.assertEqual(len(published), 3)
        self.assertTrue(all(result["success"] for result in published))
        durations = {result["simulation_run_id"]: result["duration_seconds"] for result in published}
        self.assertEqual(durations, {"sim-0": 60.0, "sim-1": 90.0, "sim-2": 90.0})
        self.assertEqual([event["step_limit"] for event in self.journal.pending_events()
                          if event["event_type"] == "execution_started"], [800, 800, 800])
        self.assertNotIn("2", self.service.active)

    def test_wave_without_episode_finished_marker_cannot_report_success(self):
        payload = {
            "task_name": "stack_blocks", "policy_id": "robodojo", "policy_name": "robodojo",
            "simulation_run_id": "sim-1", "execution_id": "exec-1", "workstation_id": "ws-1",
        }
        member = {
            "payload": payload, "identity": payload, "command_id": "cmd-1",
            "log_path": self.settings.results_path / "sim-1.log", "cancel": threading.Event(),
        }
        wave = {"wave_id": "wave-1", "members": [member], "cancel": threading.Event()}
        process = MagicMock()
        process.pid = 123
        process.wait.return_value = 0
        self.service.active["2"] = wave
        published = []

        with (
            patch.object(self.service, "_create_policy_session"),
            patch.object(self.service, "_wait_episode_started", return_value=("2026-11-26T00:00:00Z", None)),
            patch.object(self.service, "_emit_wave_resource_stable"),
            patch.object(self.service, "_episode_finished_at", return_value=None),
            patch.object(self.service, "_read_wave_report", return_value={"details": {"0": {"success": True}}}),
            patch.object(self.service, "_split_wave_report", return_value=None),
            patch.object(self.service, "_publish_result", side_effect=lambda _p, result, _log: published.append(result)),
            patch.object(self.service, "_wait_for_stable_gpu_free", return_value=4096),
            patch.object(self.service, "_end_policy_session"),
            patch.object(self.service, "_complete_release"),
            patch.object(self.service.docker, "start_eval_wave", return_value=process, create=True),
        ):
            self.service._run_wave("2", wave)

        self.assertEqual(len(published), 1)
        self.assertFalse(published[0]["success"])
        self.assertEqual(published[0]["source"], "robodojo_runtime")
        self.assertEqual(published[0]["error"]["code"], "simulation_lifecycle_incomplete")

    def test_runtime_failure_marker_is_a_terminal_with_reason(self):
        marker = self.settings.results_path / "_runtime" / "sim-1.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps({
            "event_type": "execution_failed",
            "occurred_at": "2026-11-26T00:00:01Z",
            "reason": "policy_ended_before_task_success",
        }), encoding="utf-8")

        event = self.service._episode_terminal_event("sim-1")

        self.assertEqual(event["event_type"], "execution_failed")
        self.assertEqual(event["reason"], "policy_ended_before_task_success")
        self.assertIsNone(self.service._episode_finished_at("sim-1"))

    def test_episode_start_time_survives_a_fast_terminal_marker(self):
        marker = self.settings.results_path / "_runtime" / "sim-fast.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps({
            "event_type": "episode_finished",
            "occurred_at": "2026-11-26T00:00:02Z",
            "episode_started_at": "2026-11-26T00:00:01Z",
            "step_limit": 300,
        }), encoding="utf-8")
        process = MagicMock()
        process.poll.return_value = 0

        started_at = self.service._wait_episode_started(process, "sim-fast", threading.Event())

        self.assertEqual(started_at, ("2026-11-26T00:00:01Z", 300))

    def test_scene_ready_is_emitted_while_waiting_for_first_policy_observation(self):
        runtime_dir = self.settings.results_path / "_runtime"
        runtime_dir.mkdir(parents=True)
        (runtime_dir / "sim-scene.scene_ready.json").write_text(json.dumps({
            "event_type": "scene_ready", "occurred_at": "2026-11-26T00:00:01Z",
        }), encoding="utf-8")
        (runtime_dir / "sim-scene.json").write_text(json.dumps({
            "event_type": "episode_started", "occurred_at": "2026-11-26T00:00:02Z",
        }), encoding="utf-8")
        process = MagicMock()
        process.poll.return_value = None
        scene_events = []

        started_at = self.service._wait_episode_started(
            process, "sim-scene", threading.Event(), on_scene_ready=scene_events.append,
        )

        self.assertEqual(scene_events, ["2026-11-26T00:00:01Z"])
        self.assertEqual(started_at, ("2026-11-26T00:00:02Z", None))

    def test_stalled_task_group_is_not_failed_by_progress_timeout(self):
        member = {
            "identity": {"simulation_run_id": "sim-stalled"},
            "cancel": threading.Event(),
        }
        process = MagicMock()
        process.poll.side_effect = [None, None, 0]
        process.wait.return_value = 0
        group = {"process": process, "members": [member]}

        self.assertEqual(self.service._wait_for_group_progress(group, threading.Event()), 0)

    def test_split_wave_report_copies_all_camera_videos_for_episode(self):
        source_dir = self.settings.results_path / "native-wave"
        source_dir.mkdir(parents=True)
        report_path = source_dir / "_result.json"
        report_path.write_text("{}", encoding="utf-8")
        video_names = (
            "episode_0000001_cam_head_success.mp4",
            "episode_0000001_cam_left_wrist_success.mp4",
            "episode_0000001_cam_right_wrist_success.mp4",
        )
        for name in video_names:
            (source_dir / name).write_bytes(name.encode("ascii"))
        (source_dir / "episode_0000000_cam_head_success.mp4").write_bytes(b"other episode")

        split_report = self.service._split_wave_report(
            {"simulation_run_id": "sim-1"},
            "wave-1",
            {"_report_path": str(report_path), "details": {"1": {"success": True}}},
            1,
        )

        self.assertIsNotNone(split_report)
        split_dir = split_report.parent
        self.assertEqual(
            sorted(path.name for path in split_dir.glob("*.mp4")),
            sorted(video_names),
        )

    def test_result_directory_suffix_matches_eval_metadata(self):
        docker = DockerRuntime(self.settings)
        payload = {
            "batch_id": "batch-1",
            "item_id": "item-1",
            "execution_id": "exec-1",
            "simulation_run_id": "sim-1",
            "policy_id": "roboskylar",
            "policy_instance_id": "instance-1",
            "policy_session_id": "session-1",
        }

        self.assertEqual(
            _additional_info(payload),
            "run_id=sim-1",
        )

    def test_result_directory_suffix_stays_within_component_limit(self):
        payload = {
            "simulation_run_id": "sim_7ef8af9d94974fb2",
            "batch_id": "batch_" + "x" * 80,
            "item_id": "item_" + "x" * 80,
            "execution_id": "exec_" + "x" * 80,
            "policy_instance_id": "policy_instance_" + "x" * 80,
            "policy_session_id": "policy_session_" + "x" * 80,
        }

        suffix = _additional_info(payload)
        self.assertEqual(suffix, "run_id=sim_7ef8af9d94974fb2")
        self.assertLess(len(suffix), 255)

    def test_stop_container_ignores_unmanaged_name_conflict(self):
        docker = DockerRuntime(self.settings)
        calls = []

        def run(args, *, check=True, timeout=30):
            calls.append(args)
            return "false|2"

        docker._run = run
        docker.stop_container("2")

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:2], ["docker", "inspect"])

    def test_remove_container_refuses_unmanaged_name_conflict(self):
        docker = DockerRuntime(self.settings)
        calls = []
        docker._run = lambda args, *, check=True, timeout=30: calls.append(args) or "false|2"

        with self.assertRaisesRegex(RuntimeError, "refusing to remove unmanaged"):
            docker.remove_container("2")

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:2], ["docker", "inspect"])

    def test_signal_execution_keeps_marker_for_kill_escalation(self):
        docker = DockerRuntime(self.settings)
        calls = []
        docker._run = lambda args, *, check=True, timeout=30: calls.append(args) or ""

        docker.signal_execution("2", "sim-1", "TERM")
        docker.signal_execution("2", "sim-1", "KILL")

        self.assertIn('if [ "$signal_name" = "KILL" ]; then', calls[0][5])
        self.assertIn('rm -f "$pid_file"', calls[0][5])
        self.assertEqual([call[-1] for call in calls], ["TERM", "KILL"])

    def test_stop_escalates_to_kill_and_waits_for_execution_exit(self):
        class Process:
            returncode = None
            waits = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout):
                self.waits += 1
                if self.waits == 1:
                    raise subprocess.TimeoutExpired("docker exec", timeout)
                self.returncode = -9
                return self.returncode

        process = Process()
        active = {
            "identity": {"execution_id": "exec-1", "simulation_run_id": "sim-1",
                         "workstation_id": "test-node-gpu-2-ws-01"},
            "process": process, "cancel": threading.Event(),
        }
        self.service.active["2"] = active

        self.service._stop({"command_id": "cmd-stop"}, {
            "execution_id": "exec-1", "workstation_id": "test-node-gpu-2-ws-01",
        })

        self.assertTrue(active["cancel"].is_set())
        self.assertEqual(self.docker.signals, [
            ("2", "sim-1", "TERM"), ("2", "sim-1", "KILL"),
        ])
        self.assertEqual(process.returncode, -9)

    def test_stopped_execution_release_does_not_wait_for_gpu_stability_window(self):
        self.service._gpu_free_memory = lambda gpu: 18000.0
        self.service._wait_for_stable_gpu_free = MagicMock(
            side_effect=AssertionError("stop release must not wait for the stability window"),
        )
        self.service._complete_release = MagicMock(return_value=True)

        payload = {
            "execution_id": "exec-stop",
            "workstation_id": "test-node-gpu-2-ws-01",
            "resource_pool_id": "test-node-gpu-2",
        }
        self.assertTrue(self.service._emit_release(payload, "stopped"))
        self.service._complete_release.assert_called_once_with(
            payload, "stopped", 18000.0, allow_active=True,
        )

    def test_stopped_policy_session_end_has_short_single_attempt_timeout(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        request = MagicMock(side_effect=TimeoutError("policy service unavailable"))
        self.service._policy_request = request

        self.service._end_policy_session(
            {"execution_id": "exec-stop", "policy_session_id": "session-stop"},
            status="execution_stopped",
        )

        request.assert_called_once()
        self.assertEqual(request.call_args.kwargs["timeout_s"], 3)

    def test_stop_releases_execution_recovered_after_runtime_restart(self):
        identity = {
            "batch_id": "batch-orphan", "item_id": "item-orphan", "execution_id": "exec-orphan",
            "simulation_run_id": "sim-orphan", "node_id": "test-node",
            "workstation_id": "test-node-gpu-2-ws-01", "resource_pool_id": "test-node-gpu-2",
            "policy_id": "thin-agent", "policy_session_id": "session-orphan",
        }
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state,started_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (identity["execution_id"], "cmd-orphan", "2", identity["workstation_id"],
                 json.dumps(identity), "running", "2026-11-20T01:00:00Z"),
            )
        self.service.unresolved[identity["execution_id"]] = {
            "execution_id": identity["execution_id"], "gpu_index": "2",
            "identity_json": json.dumps(identity), "workstation_id": identity["workstation_id"],
        }
        self.service._gpu_free_memory = lambda gpu: 18000.0
        self.service._stop(
            {"command_id": "cmd-stop-orphan"},
            {"execution_id": identity["execution_id"], "workstation_id": identity["workstation_id"]},
        )
        self.service._retry_unreleased_executions()
        row = self.journal.executions()[0]
        self.assertEqual(row["state"], "stopped")
        self.assertIsNotNone(row["finished_at"])
        self.assertNotIn(identity["execution_id"], self.service.unresolved)
        self.assertEqual(self.docker.signals, [("2", "sim-orphan", "TERM")])
        event_types = [event["event_type"] for event in self.journal.pending_events()]
        self.assertIn("execution_stopped", event_types)
        self.assertIn("execution_released", event_types)

    def test_runtime_start_recovers_and_stops_a_durable_orphan_before_release(self):
        identity = {
            "batch_id": "batch-orphan", "item_id": "item-orphan", "execution_id": "exec-orphan",
            "simulation_run_id": "sim-orphan", "node_id": "test-node",
            "workstation_id": "test-node-gpu-2-ws-01", "resource_pool_id": "test-node-gpu-2",
            "policy_id": "thin-agent", "policy_session_id": "session-orphan",
        }
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state,started_at) "
                "VALUES(?,?,?,?,?,?,?)",
                ("exec-orphan", "cmd-orphan", "2", identity["workstation_id"],
                 json.dumps(identity), "running", "2026-11-20T01:00:00Z"),
            )

        self.service._recover_interrupted_executions()

        row = next(item for item in self.journal.executions() if item["execution_id"] == "exec-orphan")
        self.assertEqual(row["state"], "stopped_unreleased")
        self.assertEqual(self.docker.terminated, [("2", "sim-orphan")])
        self.assertIn("execution_stopped", [event["event_type"] for event in self.journal.pending_events()])

        self.service._gpu_free_memory = lambda gpu: 18000.0
        self.service._retry_unreleased_executions()
        row = next(item for item in self.journal.executions() if item["execution_id"] == "exec-orphan")
        self.assertEqual(row["state"], "stopped")

    def test_runtime_does_not_report_or_release_unconfirmed_orphan(self):
        payload = self.command()["payload"]
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state) "
                "VALUES(?,?,?,?,?,?)",
                (payload["execution_id"], "cmd-orphan", "2", payload["workstation_id"],
                 json.dumps(payload), "running"),
            )
        self.docker.termination_confirmed = False

        self.service._recover_interrupted_executions()

        row = next(item for item in self.journal.executions() if item["execution_id"] == payload["execution_id"])
        self.assertEqual(row["state"], "running")
        self.assertFalse(any(event["event_type"] == "execution_stopped"
                             for event in self.journal.pending_events()))

    def test_stop_for_missing_runtime_execution_persists_and_releases_assignment(self):
        payload = self.command()["payload"]
        payload.update({
            "node_id": "test-node", "process_id": "container-2", "gpu_id": "GPU-test",
            "config_version": "config-1",
        })
        stop = {
            "command_id": "cmd-stop-unstarted", "command_type": "stop_execution",
            "node_id": "test-node", "payload": payload,
        }
        self.service._gpu_free_memory = lambda gpu: 18000.0

        response, status = self.service.command(stop)
        self.assertEqual(status, 202)
        self.assertTrue(response["accepted"])
        row = self.journal.executions()[0]
        self.assertEqual(row["state"], "stopped_unreleased")
        self.assertIn("exec-1", self.service.unresolved)
        stop_events = [event for event in self.journal.pending_events()
                       if event["event_type"] == "execution_stopped"]
        self.assertEqual(len(stop_events), 1)
        self.assertEqual(stop_events[0]["resource_pool_id"], "test-node-gpu-2")

        # Retrying the same command repairs a crash between journal acceptance
        # and stop handling without duplicating its lifecycle event.
        self.service.command(stop)
        self.service._retry_unreleased_executions()
        released = [event for event in self.journal.pending_events()
                    if event["event_type"] == "execution_released"]
        self.assertEqual(len(released), 1)
        self.assertEqual(self.journal.executions()[0]["state"], "stopped")
        report = self.service.reconcile("reconcile-unstarted", {
            "executions": [{"execution_id": "exec-1"}],
        })
        self.assertEqual(report["executions"][0], {
            "execution_id": "exec-1", "state": "absent", "cleaned": True,
            "started_at": None, "finished_at": self.journal.executions()[0]["finished_at"],
        })

    def test_status_reports_configured_workstations_per_gpu(self):
        status = self.service.status()
        self.assertTrue(status["ready"])
        self.assertEqual([station["workstation_id"] for station in status["workstations"]], [
            "test-node-gpu-2-ws-01", "test-node-gpu-3-ws-01",
        ])
        self.assertEqual([process["gpu_index"] for process in status["processes"]], ["2", "3"])

        self.settings.workstations_per_gpu = 2
        status = self.service.status()
        self.assertEqual([station["workstation_id"] for station in status["workstations"]], [
            "test-node-gpu-2-ws-01", "test-node-gpu-2-ws-02",
            "test-node-gpu-3-ws-01", "test-node-gpu-3-ws-02",
        ])

    def test_status_keeps_unassigned_stations_idle_while_wave_prepares(self):
        self.settings.workstations_per_gpu = 2
        self.service.active["2"] = {
            "state": "starting",
            "members": [{
                "identity": {"workstation_id": "test-node-gpu-2-ws-01"},
                "workstation_state": "preparing",
            }],
        }

        status = self.service.status()
        states = {station["workstation_id"]: station["state"] for station in status["workstations"]}
        self.assertEqual(states["test-node-gpu-2-ws-01"], "preparing")
        self.assertEqual(states["test-node-gpu-2-ws-02"], "idle")

    def test_status_is_not_ready_when_container_nvml_probe_fails(self):
        self.docker.gpu_access_status = lambda gpu: (False, "NVML_ERROR_UNKNOWN")
        status = self.service.status()
        self.assertFalse(status["ready"])
        self.assertTrue(all(process["state"] == "error" for process in status["processes"]))
        self.assertTrue(all(pool["gpu_available"] is False for pool in status["resource_pools"]))
        self.assertTrue(all(station["state"] == "error" for station in status["workstations"]))

    def test_simulator_log_failure_classification_distinguishes_memory_from_nvml(self):
        log_path = Path(self.temp.name) / "gpu-failure.log"
        log_path.write_text("VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n", encoding="utf-8")
        self.assertEqual(_simulator_failure(log_path, "generic", "failed")["code"], "gpu_memory_exhausted")
        log_path.write_text("Could not initialize NVML: NVML_ERROR_UNKNOWN\n", encoding="utf-8")
        self.assertEqual(_simulator_failure(log_path, "generic", "failed")["code"], "gpu_unavailable")

    def test_full_wave_starts_once_all_configured_workstations_are_assigned(self):
        self.settings.workstations_per_gpu = 2
        launched = threading.Event()
        self.service._run_wave = lambda gpu, wave: launched.set()
        first = self.command()
        first["payload"].update({
            "policy_name": "robodojo", "task_name": "stack_blocks", "target_wave_size": 2,
        })
        second = json.loads(json.dumps(first))
        second.update({"command_id": "cmd-2"})
        second["payload"].update({
            "item_id": "item-2", "execution_id": "exec-2", "simulation_run_id": "sim-2",
            "workstation_id": "test-node-gpu-2-ws-02", "policy_session_id": "session-2",
        })

        first_response, first_status = self.service.command(first)
        second_response, second_status = self.service.command(second)

        self.assertEqual((first_status, second_status), (202, 202))
        self.assertTrue(first_response["accepted"])
        self.assertTrue(second_response["accepted"])
        self.assertTrue(launched.wait(timeout=1))
        self.assertEqual(len(self.service.active["2"]["members"]), 2)
        self.assertEqual(self.service.active["2"]["state"], "launching")

    def test_cancelled_resident_build_exits_only_after_all_members_stop(self):
        from sim_execution.station_worker import StationTicket, StationWorkers
        from src.eval_client.resident import write_json

        self.docker.settings = self.settings
        workers = self.service.station_workers = StationWorkers(self.docker)
        root = workers.gpu_dir("2") / ("resident_" + "b" * 32)
        write_json(root.parent / "current.json", {"generation": root.name})
        write_json(root / "scenes.json", {"phase": "building"})
        worker = MagicMock()
        worker.poll.return_value = None
        workers.workers["2"] = worker, root
        members = [{"process": StationTicket(worker, root, name), "cancel": threading.Event(),
                    "workstation_state": "preparing"} for name in ("first", "second")]
        self.service.active["2"] = {"state": "resident", "members": members}
        first, second = members
        def abort():
            self.service._abort_cancelled_build("2", first)
        first["cancel"].set()
        abort()
        second["cancel"].set()
        write_json(root / "scenes.json", {"phase": "ready"})
        abort()
        write_json(root / "scenes.json", {"phase": "building"})
        write_json(root.parent / "current.json", {"generation": "other"})
        abort()
        self.assertEqual(self.docker.terminated_waves, [])
        write_json(root.parent / "current.json", {"generation": root.name})
        worker.wait.side_effect = lambda timeout: setattr(worker.poll, "return_value", -15)
        with patch("sim_execution.station_worker.time.sleep"):
            code = first["process"].wait_result(lambda run: None, cancel=first["cancel"],
                                                abort_cancelled_build=abort)
        self.assertEqual(code, -15)
        self.assertEqual(self.docker.terminated_waves, [("2", root.name)])
        self.assertNotIn("2", self.service._reclaiming)

    def test_stopping_all_mixed_wave_members_signals_each_task_worker(self):
        members = []
        for index, task in enumerate(("stack_blocks", "fold_clothes"), start=1):
            payload = self.command()["payload"]
            payload.update({
                "execution_id": f"exec-{index}", "simulation_run_id": f"sim-{index}",
                "workstation_id": f"test-node-gpu-2-ws-0{index}", "task_name": task,
            })
            members.append({
                "identity": {"execution_id": f"exec-{index}",
                             "simulation_run_id": f"sim-{index}",
                             "workstation_id": payload["workstation_id"]},
                "payload": payload, "command_id": f"cmd-{index}",
                "cancel": threading.Event(), "workstation_state": "running",
            })
        process = MagicMock()
        process.poll.return_value = None
        self.service.active["2"] = {
            "wave_id": "wave-parent", "state": "running", "members": members,
            "group_runs": [{"wave_id": "wave-parent_g00"}, {"wave_id": "wave-parent_g01"}],
            "process": process,
        }

        self.service._stop({"command_id": "cmd-stop"}, {
            "execution_id": "exec-1", "workstation_id": members[0]["payload"]["workstation_id"],
        })
        self.service._stop({"command_id": "cmd-stop-2"}, {
            "execution_id": "exec-2", "workstation_id": members[1]["payload"]["workstation_id"],
        })

        self.assertEqual(self.docker.signaled_waves, [
            ("2", "wave-parent_g00", "TERM"), ("2", "wave-parent_g01", "TERM"),
        ])

    def test_command_requires_identity_and_routes_only_configured_station(self):
        command = self.command()
        command["payload"]["workstation_id"] = "other-node-gpu-2-ws-01"
        response, status = self.service.command(command)
        self.assertEqual(status, 400)
        self.assertIn("workstation_id does not belong", response["error"]["message"])

    def test_batch_execution_binds_and_ends_policy_session(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        self.settings.policy_access_token = "node-token"
        calls = []

        def policy_request(method, path, body=None, **kwargs):
            calls.append((method, path, body))
            if path == "/v1/policy-sessions":
                identity = dict(body["identity"])
                identity.update({
                    "policy_instance_id": "policy_instance_1",
                    "policy_session_id": "policy_session_1",
                })
                return {
                    "identity": identity,
                    "policy_instance": {"policy_instance_id": "policy_instance_1", "host": "127.0.0.1", "port": 50100},
                }
            return {"state": "finished"}

        self.service._policy_request = policy_request
        payload = self.command()["payload"]
        payload["gpu_id"] = "2"
        payload.pop("policy_session_id")
        execution = {"identity": dict(payload), "command_id": "cmd-1"}

        self.service._create_policy_session("2", execution, payload)
        self.assertEqual(payload["policy_session_id"], "policy_session_1")
        self.assertEqual(execution["identity"]["policy_instance_id"], "policy_instance_1")
        event = self.journal.pending_events()[0]
        self.assertEqual(event["event_type"], "policy_session_bound")
        self.assertEqual(event["gpu_id"], "2")
        self.assertEqual(event["policy_session_id"], "policy_session_1")
        self.assertEqual(event["process_id"], "container-container-2")
        self.assertEqual(execution["identity"]["process_id"], event["process_id"])

        self.service._end_policy_session(payload)
        self.assertEqual(calls[-1][0:2], ("POST", "/v1/policy-sessions/policy_session_1/end"))

    def test_shared_process_identity_survives_container_session_binding(self):
        self.settings.policy_access_url = "http://policy.invalid"
        command = self.command()
        payload = command["payload"]
        payload.pop("policy_session_id")
        payload.update(node_id=self.settings.node_id, process_id="shared-gpu-2", gpu_id="GPU-test-2")
        with patch("sim_execution.runtime.threading.Thread.start"):
            response, status = self.service.command(command)
        self.assertEqual(status, 202)
        self.assertTrue(response["accepted"])
        execution = self.service.active["2"]

        def policy_request(method, path, body=None, **kwargs):
            self.assertEqual(body["identity"]["process_id"], "shared-gpu-2")
            self.assertNotIn("container_id", body["identity"])
            return {
                "identity": {**body["identity"], "policy_instance_id": "instance-shared", "policy_session_id": "session-shared"},
                "policy_instance": {"policy_instance_id": "instance-shared"},
            }

        self.service._policy_request = policy_request
        self.service._create_policy_session("2", execution, payload)
        self.assertEqual(payload["process_id"], "shared-gpu-2")
        self.assertEqual(execution["physical_process_id"], "container-container-2")
        self.assertEqual(execution["container_id"], "container-2")
        self.assertEqual(json.loads(self.journal.executions()[0]["identity_json"])["process_id"], "shared-gpu-2")
        events = self.journal.pending_events()
        self.assertEqual([row["event_type"] for row in events], ["execution_preparing", "policy_session_bound"])
        self.assertTrue(all(row["process_id"] == "shared-gpu-2" for row in events))

    def test_policy_request_includes_http_error_body(self):
        self.settings.policy_access_url = "http://211.137.21.33:25542"
        body = b'{"error":{"code":"session_create_failed","message":"no ready policy instance"}}'
        error = urllib.error.HTTPError(
            "http://211.137.21.33:25542/v1/policy-sessions", 409, "Conflict", {}, io.BytesIO(body),
        )

        with patch("sim_execution.runtime.urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "no ready policy instance"):
                self.service._policy_request("POST", "/v1/policy-sessions", {"identity": {}})

    def test_command_identity_must_include_policy_and_simulation_ids(self):
        command = self.command()
        del command["payload"]["simulation_run_id"]
        response, status = self.service.command(command)
        self.assertEqual(status, 400)
        self.assertEqual(response["error"]["code"], "invalid_command")

    def test_journal_is_idempotent_and_rejects_command_id_collision(self):
        command = self.command()
        response, fresh = self.journal.accept(command)
        duplicate, duplicate_fresh = self.journal.accept(command)
        self.assertTrue(fresh)
        self.assertFalse(duplicate_fresh)
        self.assertEqual(response, duplicate)
        command["payload"]["seed"] = 2
        with self.assertRaisesRegex(ValueError, "different payload"):
            self.journal.accept(command)

    def test_events_remain_until_acknowledged(self):
        event = {"event_id": "evt-1", "event_type": "execution_started"}
        self.journal.add_event(event)
        self.assertEqual(self.journal.pending_events(), [event])
        self.journal.ack_events(["evt-1"])
        self.assertEqual(self.journal.pending_events(), [])

    def test_reconciliation_reports_only_requested_execution_ids(self):
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state) "
                "VALUES(?,?,?,?,?,?)",
                ("exec-1", "cmd-1", "2", "test-node-gpu-2-ws-01", json.dumps({}), "running"),
            )
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state) "
                "VALUES(?,?,?,?,?,?)",
                ("exec-2", "cmd-2", "3", "test-node-gpu-3-ws-01", json.dumps({}), "running"),
            )
        self.service.unresolved["exec-1"] = {"execution_id": "exec-1", "gpu_index": "2"}
        self.service.unresolved["exec-2"] = {"execution_id": "exec-2", "gpu_index": "3"}
        response = self.service.reconcile("reconcile-1", {"executions": [{"execution_id": "exec-1"}]})
        self.assertEqual([item["execution_id"] for item in response["executions"]], ["exec-1"])
        self.assertEqual(response["executions"][0]["state"], "unknown")

    def test_reconciliation_confirms_execution_missing_from_journal_was_never_started(self):
        response = self.service.reconcile("reconcile-missing", {
            "executions": [{"execution_id": "exec-never-started"}],
        })

        self.assertEqual(response["executions"], [{
            "execution_id": "exec-never-started", "state": "absent", "cleaned": True,
        }])

    def test_unreleased_terminal_execution_is_preserved_until_gpu_sample_recovers(self):
        identity = {
            "batch_id": "batch-1", "item_id": "item-1", "execution_id": "exec-terminal",
            "simulation_run_id": "sim-terminal", "node_id": "test-node",
            "workstation_id": "test-node-gpu-2-ws-01", "resource_pool_id": "test-node-gpu-2",
        }
        result = {"success": True, "source": "robodojo_result"}
        with self.journal.lock, self.journal.db:
            self.journal.db.execute(
                "INSERT INTO executions(execution_id,command_id,gpu_index,workstation_id,identity_json,state,"
                "started_at,finished_at,result_json) VALUES(?,?,?,?,?,?,?,?,?)",
                ("exec-terminal", "cmd-terminal", "2", identity["workstation_id"], json.dumps(identity),
                 "succeeded_unreleased", "2026-11-20T01:00:00Z", "2026-11-20T01:00:10Z", json.dumps(result)),
            )

        # Recreate the service to exercise startup recovery from the durable journal.
        self.service.close()
        self.journal = Journal(self.settings.state_path)
        self.service = RuntimeService(self.settings, docker=self.docker, journal=self.journal)
        self.service._wait_for_stable_gpu_free = lambda gpu, process=None, cancel=None: None
        self.configure_initial_capacity()
        report = self.service.reconcile("reconcile-pending", {"executions": [{"execution_id": "exec-terminal"}]})
        self.assertEqual(report["executions"][0]["state"], "succeeded")
        self.assertFalse(report["executions"][0]["cleaned"])
        self.assertEqual(self.journal.executions()[0]["state"], "succeeded_unreleased")

        self.service.unresolved["exec-terminal"] = {"execution_id": "exec-terminal", "gpu_index": "2"}
        self.service._wait_for_stable_gpu_free = lambda gpu, process=None, cancel=None: 18000.0
        self.service._retry_unreleased_executions()
        self.service._retry_unreleased_executions()
        released = [event for event in self.journal.pending_events() if event["event_type"] == "execution_released"]
        self.assertEqual(len(released), 1)
        self.assertEqual(released[0]["execution_id"], "exec-terminal")
        self.assertEqual(released[0]["memory_free_mib"], 18000.0)
        self.assertEqual(self.journal.executions()[0]["state"], "succeeded")
        self.assertNotIn("exec-terminal", self.service.unresolved)
        self.assertNotIn("2", self.service.active)

        self.service._run_execution = lambda *args: None
        command = self.command()
        command["command_id"] = "cmd-after-release"
        command["payload"].update({
            "item_id": "item-after-release", "execution_id": "exec-after-release",
            "simulation_run_id": "sim-after-release",
        })
        with patch("sim_execution.runtime.threading.Thread") as thread:
            response, status = self.service.command(command)
        self.assertEqual(status, 202)
        self.assertTrue(response["accepted"])
        thread.return_value.start.assert_called_once()

        report = self.service.reconcile("reconcile-released", {"executions": [{"execution_id": "exec-terminal"}]})
        self.assertEqual(report["executions"][0]["state"], "succeeded")
        self.assertTrue(report["executions"][0]["cleaned"])

    def test_result_reader_uses_robo_dojo_report_as_success_source(self):
        payload = self.command()["payload"]
        payload.update({"policy_name": "thin-agent", "seed": 1})
        report = (
            self.settings.results_path / "RoboDojo" / "stack_blocks" / "thin-agent" / "arx_x5"
            / "1_run_id=sim-1"
            / "sim-1" / "_result.json"
        )
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"eval_time": 1, "success_rate": 1.0,
                                      "details": {"0": {"success": True, "score": 1.0}}}))
        result = self.service._read_result(payload)
        self.assertIsNotNone(result)
        self.assertTrue(result["success"])
        self.assertEqual(result["report_path"], str(report))

    def test_local_http_status_and_event_ack_contract(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service, ""))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/v1/runtime/status", timeout=2) as response:
                status = json.loads(response.read())
            self.assertTrue(status["ready"])
            event = {"event_id": "http-event", "event_type": "execution_started"}
            self.journal.add_event(event)
            with urlopen(base + "/v1/runtime/events?timeout_s=0", timeout=2) as response:
                self.assertEqual(json.loads(response.read())["events"], [event])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
