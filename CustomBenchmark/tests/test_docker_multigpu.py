"""A scheduled workstation, rather than the old default GPU, selects Docker's device."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from custom_benchmark.services.docker_backend import DockerBackend
from custom_benchmark.services.runtime import RuntimeConfig
from custom_benchmark.services import recover


class LaunchIntercepted(Exception):
    pass


class DockerMultiGpuTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config = RuntimeConfig("node", "3", self.root / "runtime.sqlite3", self.root / "results",
                               gpu_indices=("0", "1", "3"))
        with patch.dict(os.environ, {"CUSTOM_BENCHMARK_GPU_MODE": "cdi",
                                     "CUSTOM_BENCHMARK_WORKER_MODE": "independent"}):
            self.backend = DockerBackend(config)
        self.backend.memory_guard = Mock()
        self.payload = {"execution_id": "exec-one", "simulation_run_id": "sim-one", "node_id": "node",
                        "resource_pool_id": "node-gpu-1", "workstation_id": "node-gpu-1-ws-02",
                        "benchmark_id": "custom10", "benchmark_version": "0.1.0",
                        "task_name": "arrange_tableware_relations", "seed": 0,
                        "policy_session_id": "session-one"}
        self.run_dir = config.results_root / "0.1.0/sim-one"
        self.run_dir.mkdir(parents=True)
        self.backend.material_cache = self.root / "material_cache"
        self.backend.material_cache.mkdir()

    @unittest.skipUnless(os.name == "posix", "Linux worker permissions")
    def test_beyond_shares_only_sanitized_request_under_private_service_umask(self):
        payload = dict(self.payload, benchmark_id="custom_beyond", benchmark_version="1.0.0",
                       task_name="gate_puck", policy_access_token="must-not-leak")
        directory = self.backend._run_directory(payload)
        directory.mkdir(parents=True)
        identity = directory / "identity.json"
        identity.write_text("{}")
        identity.chmod(0o600)
        monitor = Mock(return_value={"status": "intercepted"})
        self.backend.beyond = Mock()
        self.backend.beyond_ready = lambda: True
        self.backend._monitor_session = monitor
        # Emulate service file creation without changing the test process umask.
        from custom_benchmark.simulation.recording import save_json

        def private_save(path, value):
            save_json(path, value)
            path.chmod(0o600)

        with patch("custom_benchmark.services.docker_backend.save_json", side_effect=private_save), \
             patch("custom_benchmark.services.docker_backend.policy_link"):
            self.backend._run_admitted_session(directory, payload, Mock(), threading.Event(), Mock(), Mock())
        monitor.assert_called_once()
        request = directory / "request.json"
        self.assertEqual(request.stat().st_mode & 0o777, 0o640)
        self.assertEqual(identity.stat().st_mode & 0o777, 0o600)
        self.assertEqual(json.loads(request.read_text()), {"identity": self.backend.journal_identity(payload)})
        self.assertNotIn("must-not-leak", request.read_text())

    def test_gpu_mode_uses_scheduled_workstation_for_both_docker_device_modes(self):
        for mode, argument, value in (("cdi", "--device", "nvidia.com/gpu=1"), ("nvidia", "--gpus", "device=1")):
            self.backend.gpu_mode = mode
            with patch("custom_benchmark.services.docker_backend.shutil.copytree"), patch("custom_benchmark.services.docker_backend.subprocess.Popen", side_effect=LaunchIntercepted) as launch:
                with self.assertRaises(LaunchIntercepted):
                    self.backend._run_session(self.run_dir, self.payload, lambda *args: None, threading.Event())
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index(argument) + 1], value)

    def test_conflicting_gpu_rejected_before_launch(self):
        with patch("custom_benchmark.services.docker_backend.subprocess.Popen") as launch:
            with self.assertRaises(ValueError):
                self.backend._run_session(self.run_dir, {**self.payload, "gpu_index": "0"}, lambda *args: None, threading.Event())
            launch.assert_not_called()

    def test_workers_isolate_ipc_while_retaining_host_policy_network(self):
        for mode in ("cdi", "nvidia"):
            with self.subTest(gpu_mode=mode):
                self.backend.gpu_mode = mode
                with patch("custom_benchmark.services.docker_backend.shutil.copytree"), patch("custom_benchmark.services.docker_backend.subprocess.Popen", side_effect=LaunchIntercepted) as launch:
                    with self.assertRaises(LaunchIntercepted):
                        self.backend._run_session(self.run_dir, self.payload, lambda *args: None, threading.Event())
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index("--ipc") + 1], "private")
                self.assertEqual(command[command.index("--shm-size") + 1], "4g")
                self.assertEqual(command[command.index("--network") + 1], "host")

    def test_recover_accepts_nondefault_gpu_and_rejects_foreign_station(self):
        identity = self.run_dir / "identity.json"
        identity.write_text(json.dumps(self.payload), encoding="utf-8")
        with patch.object(self.backend, "worker_stopped", return_value=True):
            self.assertTrue(self.backend.recover(self.run_dir, lambda *args: None)["recovered"])
        identity.write_text(json.dumps({**self.payload, "workstation_id": "node-gpu-7-ws-01"}), encoding="utf-8")
        with patch.object(self.backend, "worker_stopped", return_value=True) as stopped:
            with self.assertRaises(ValueError):
                self.backend.recover(self.run_dir, lambda *args: None)
            stopped.assert_not_called()

    def test_recovery_cli_checks_database_identity_before_ending_a_session(self):
        with sqlite3.connect(self.backend.config.state_path) as db:
            db.execute("CREATE TABLE executions(id TEXT PRIMARY KEY,state TEXT,payload TEXT)")
            db.execute("INSERT INTO executions VALUES(?,?,?)", ("exec-one", "failed", json.dumps(self.payload)))
        db.close()
        (self.run_dir / "identity.json").write_text(json.dumps({**self.payload, "policy_session_id": "another-session"}), encoding="utf-8")
        environment = {"CUSTOM_BENCHMARK_NODE_ID": "node", "CUSTOM_BENCHMARK_GPUS": "0,1,3",
                       "CUSTOM_BENCHMARK_DATA_ROOT": str(self.root),
                       "CUSTOM_BENCHMARK_STATE_PATH": str(self.backend.config.state_path)}
        with patch.dict(os.environ, environment), patch("sys.argv", ["recover", "--run-dir", str(self.run_dir)]), \
                patch.object(recover, "DockerBackend") as backend:
            with self.assertRaisesRegex(ValueError, "policy_session_id"):
                recover.main()
            backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
