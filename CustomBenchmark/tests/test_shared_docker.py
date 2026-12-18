"""Resident Docker protocol without requiring a GPU or Docker daemon."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from custom_benchmark.services.docker_backend import DockerBackend
from custom_benchmark.services.runtime import RuntimeConfig
from custom_benchmark.simulation.recording import save_json


class ResidentHostTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        env = patch.dict(os.environ, CUSTOM_BENCHMARK_WORKER_MODE="shared",
                         CUSTOM_BENCHMARK_IMAGE_ID="sha256:image")
        env.start()
        self.addCleanup(env.stop)
        self.backend = DockerBackend(RuntimeConfig("node", "1", root / "db", root / "results"))
        self.backend.material_cache = root / "material"
        self.backend.material_cache.mkdir()
        self.backend.memory_guard = Mock()
        self.backend.publish_result = Mock()
        self.host = self.backend.residents
        self.host.watch = Mock()
        self.host.docker = Mock(side_effect=self.docker)
        self.container = None
        self.commands = []
        self.cancel = threading.Event()

    def docker(self, *args, **kwargs):
        if args[:2] == ("image", "inspect"):
            return Mock(stdout="sha256:image\n")
        if args[:2] == ("container", "inspect"):
            if self.container is None:
                raise subprocess.CalledProcessError(1, args, stderr="No such container")
            return Mock(stdout=json.dumps([self.container]))
        if args[0] == "run":
            self.commands.append(args)
            labels = dict(args[i + 1].split("=", 1) for i, x in enumerate(args) if x == "--label")
            self.container = dict(Id=f"id{len(self.commands)}", Image="sha256:image",
                                  State={"Running": True}, Config={"Labels": labels})
            return Mock()
        if args[0] == "stop":
            self.assertEqual(args[-1], self.container["Id"])
            self.container = None
            return Mock()
        raise AssertionError(args)

    def job(self, number):
        payload = dict(execution_id=f"exec-{number}", simulation_run_id=f"sim-{number}",
                       node_id="node", workstation_id=f"node-gpu-1-ws-{number:02d}",
                       benchmark_id="custom10", benchmark_version="0.1.0",
                       task_name="arrange_tableware_relations", policy_session_id=f"session-{number}")
        directory = self.host.directory(payload)
        directory.mkdir(parents=True)
        return directory, payload

    def submit(self, case):
        directory, payload = case
        return self.host.submit("1", directory, self.backend._job(payload), self.cancel, Mock())

    def finish(self, case):
        directory, payload = case
        save_json(directory / "shared_done.json", {"execution_id": payload["execution_id"]})

    def test_packing_v2_uses_readonly_mount_and_rotates_only_idle_worker(self):
        first = self.job(1)
        self.backend.packing_v2 = False
        before = self.submit(first)
        self.assertNotIn('memory_packing.py', str(self.commands[0]))
        self.backend.packing_v2 = True
        second = self.job(2)
        with self.assertRaisesRegex(RuntimeError, 'Drain old shared worker'):
            self.submit(second)
        self.assertEqual(len(self.commands), 1)
        self.finish(first)
        after = self.submit(second)
        self.assertNotEqual(before['profile'], after['profile'])
        self.assertIn('dst=/opt/CustomBenchmark/src/custom_benchmark/tasks/memory_packing.py,readonly',
                      str(self.commands[-1]))

    def test_packing_v2_rejects_unexpected_source(self):
        self.backend.packing_v2 = True
        with patch('custom_benchmark.services.docker_backend.PACKING_V2_SHA256', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'scorer'):
                self.backend.packing_mount()
            self.assertFalse(self.backend.ready())

    def test_two_jobs_share_even_before_kit_ready_and_retire_only_after_both_finish(self):
        a, b = self.job(1), self.job(2)
        resident = self.submit(a)
        self.assertEqual(self.submit(b), resident)
        self.assertEqual(len(self.commands), 1)
        self.assertIn("nvidia.com/gpu=1", self.commands[0])
        self.assertIn("custom_benchmark.services.shared_worker", self.commands[0])
        self.assertEqual(self.backend.container_name(b[1]), "custom10-shared-gpu-1")
        self.assertEqual(set(self.host.active(resident)), {"exec-1", "exec-2"})
        job = json.loads((resident["control"] / "inbox/exec-2.json").read_text())
        self.assertEqual(job["output_dir"], "/runs/sim-2")
        save_json(resident["control"] / "layouts.json", ["task:0:1"])
        self.assertEqual(self.backend.scene_layouts("1"), ["task:0:1"])
        self.finish(a)
        self.assertTrue(self.backend.worker_stopped(a[1]))
        self.assertFalse(self.backend.worker_stopped(b[1]))
        self.assertFalse(self.backend.retire_idle("1"))
        self.finish(b)
        self.assertTrue(self.backend.retire_idle("1"))
        self.assertEqual(self.backend.scene_layouts("1"), [])

    def test_unresponsive_cancel_never_stops_a_live_sibling(self):
        a, b = self.job(1), self.job(2)
        self.submit(a)
        self.submit(b)
        with patch("custom_benchmark.services.shared_docker.time.monotonic", side_effect=[0, 31]):
            self.assertFalse(self.backend.stop(a[1]))
        self.assertTrue((a[0] / "cancel").exists())
        self.assertFalse((b[0] / "cancel").exists())
        self.assertIsNotNone(self.container)

    def test_crash_changes_inbox_and_old_stop_cannot_touch_new_worker(self):
        a, b = self.job(1), self.job(2)
        old = self.submit(a)
        self.container = None
        new = self.submit(b)
        self.assertNotEqual(old["generation"], new["generation"])
        self.assertEqual(list(self.host.active(new)), ["exec-2"])
        self.assertTrue(self.backend.stop(a[1]))
        self.assertIsNotNone(self.container)

    def test_kit_readiness_releases_startup_gate_and_idle_timer_retires(self):
        case = self.job(1)
        resident = self.submit(case)
        self.assertEqual(self.backend.startup_gate.active["1"], 1)
        save_json(resident["control"] / "ready.json", {"ready": True})
        with patch("custom_benchmark.services.shared_docker.time.sleep", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                self.host.maintain("1")
        self.assertEqual(self.backend.startup_gate.active["1"], 0)
        self.assertIsNotNone(self.container)
        self.finish(case)
        with patch("custom_benchmark.services.shared_docker.time.monotonic", side_effect=[0, 301]), \
             patch("custom_benchmark.services.shared_docker.time.sleep", side_effect=[None, StopIteration]):
            with self.assertRaises(StopIteration):
                self.host.maintain("1")
        self.assertIsNone(self.container)

    def test_cancelled_ram_recheck_does_not_publish_or_launch(self):
        case = self.job(1)
        token = self.backend.memory_guard.acquire.return_value
        token.recheck.return_value = False
        result = self.backend._run_session(*case, Mock(), self.cancel)
        self.assertEqual(result["status"], "cancelled")
        self.assertFalse(self.commands)
        self.assertFalse(self.host.owns(case[1]))
        self.assertEqual(self.backend.startup_gate.active["1"], 0)
        token.release.assert_called_once()

    def test_foreign_container_blocks_submission_and_retirement(self):
        self.submit(self.job(1))
        self.container["Config"]["Labels"]["custom-benchmark.shared.node"] = "foreign"
        with self.assertRaisesRegex(RuntimeError, "foreign"):
            self.backend.retire_idle("1")
        with self.assertRaisesRegex(RuntimeError, "foreign"):
            self.submit(self.job(2))

    def test_terminal_result_and_lifecycle_are_published_independently(self):
        case = self.job(1)
        path, payload = case
        submit = self.host.submit
        def complete(*args):
            resident = submit(*args)
            with (path / "lifecycle.jsonl").open("w") as stream:
                for name in ("scene_waiting", "scene_loading", "scene_ready", "execution_started"):
                    stream.write(json.dumps({"event": name}) + "\n")
            save_json(path / "result.json", {"status": "succeeded", "success": True})
            self.finish(case)
            return resident
        events = []
        self.host.submit = complete
        result = self.backend._run_session(path, payload, lambda name, fields: events.append(name), self.cancel)
        self.assertEqual(events, ["scene_ready", "execution_started"])
        self.assertEqual(result["simulation_run_id"], "sim-1")
        self.backend.publish_result.assert_called_once()
        token = self.backend.memory_guard.acquire.return_value
        token.ready.assert_called_once()
        token.release.assert_called_once()
        self.assertIsNotNone(self.container)

    def test_recovery_honors_journal_after_mode_change(self):
        case = self.job(1)
        self.submit(case)
        self.backend.shared = False
        self.assertFalse(self.backend.worker_stopped(case[1]))
        self.finish(case)
        self.assertTrue(self.backend.worker_stopped(case[1]))
