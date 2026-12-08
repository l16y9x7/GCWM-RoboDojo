"""Durability and GPU ownership contract checks with a fake backend (no Docker)."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from custom_benchmark.services.runtime import RuntimeConfig, RuntimeService


class Backend:
    def __init__(self):
        self.calls = 0
        self.entered, self.finish = threading.Event(), threading.Event()
        self.clean = True
        self.result = {"success": False, "status": "failed"}
    def ready(self): return True
    def run(self, payload, on_event, cancel):
        self.calls += 1
        on_event("execution_started", {"step": 0})
        on_event("result_registered", {"result_id": "result-id"})
        self.entered.set()
        if not self.finish.wait(3):
            raise RuntimeError("test backend was not released")
        return self.result
    def stop(self, payload):
        if isinstance(self.clean, Exception):
            raise self.clean
        return self.clean


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.config = RuntimeConfig("test-node", "3", root / "state.sqlite", root / "results", True)
        self.backend = Backend()
        self.service = RuntimeService(self.config, self.backend)

    def tearDown(self):
        self.backend.finish.set()
        self.wait_done()
        self.service.db.close()
        self.temp.cleanup()

    def command(self, command_id="cmd1", execution_id="exec1", kind="start_execution"):
        return {"command_id": command_id, "node_id": self.config.node_id, "command_type": kind,
                "payload": {"execution_id": execution_id, "workstation_id": self.config.station_id,
                            "resource_pool_id": self.config.pool_id, "batch_id": "batch1", "item_id": "item1",
                            "simulation_run_id": "sim1", "policy_id": "policy1",
                            "benchmark_id": "custom10", "benchmark_version": "0.1.0",
                            "task_name": "arrange_tableware_relations", "seed": 0, "layout_id": 0}}

    def wait_done(self):
        deadline = time.monotonic() + 4
        while self.service.active and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(self.service.active)

    def start(self):
        self.assertTrue(self.service.command(self.command())["accepted"])
        self.assertTrue(self.backend.entered.wait(2))

    def test_idempotent_start_and_payload_collision(self):
        self.start()
        self.assertTrue(self.service.command(self.command())["duplicate"])
        changed = self.command()
        changed["payload"]["layout_id"] = 1
        with self.assertRaises(ValueError): self.service.command(changed)
        self.assertEqual(self.backend.calls, 1)

    def test_artifact_event_does_not_revert_running_state(self):
        self.start()
        self.assertEqual(self.service.status()["workstations"][0]["state"], "running")

    def test_exception_result_is_not_task_failure(self):
        self.backend.result = {"success": False, "status": "exception", "reason": "test worker error"}
        self.start()
        self.backend.finish.set()
        self.wait_done()
        events = self.service.events()
        self.assertTrue(any(e["event_type"] == "execution_failed" and e["error"]["code"] == "worker_exception" for e in events))
        self.assertEqual(self.service.db.execute("SELECT state FROM executions").fetchone()[0], "exception")

    def test_failed_cleanup_never_releases_gpu(self):
        self.backend.clean = RuntimeError("daemon unavailable")
        self.start()
        self.backend.finish.set()
        self.wait_done()
        self.assertEqual(self.service.status()["workstations"][0]["state"], "unhealthy")
        self.assertFalse(self.service.status()["ready"])
        self.assertFalse(any(e["event_type"] == "execution_released" for e in self.service.events()))

    def test_restart_replay_keeps_unresolved_occupied(self):
        with patch("custom_benchmark.services.runtime.threading.Thread"):
            self.service.command(self.command())
        self.service.active.clear()
        self.service.db.close()
        self.service = RuntimeService(self.config, self.backend)
        self.assertFalse(self.service.status()["ready"])
        self.assertTrue(self.service.command(self.command())["duplicate"])
        self.assertEqual(self.backend.calls, 0)
        self.backend.clean = False
        stop = self.command("stop1", kind="stop_execution")
        self.assertFalse(self.service.command(stop)["accepted"])
        self.assertFalse(self.service.status()["ready"])
        self.backend.clean = True
        self.assertTrue(self.service.command(stop)["accepted"])
        self.assertTrue(self.service.status()["ready"])

    def test_busy_rejection_is_durable(self):
        self.start()
        rejected = self.command("cmd2", "exec2")
        self.assertFalse(self.service.command(rejected)["accepted"])
        self.backend.finish.set()
        self.wait_done()
        replay = self.service.command(rejected)
        self.assertTrue(replay["duplicate"])
        self.assertFalse(replay["accepted"])
        self.assertEqual(self.backend.calls, 1)

    def test_reconcile_command_cannot_change_payload(self):
        command = {"command_id": "reconcile1", "node_id": self.config.node_id,
                   "command_type": "reconcile_node", "payload": {"executions": []}}
        self.service.command(command)
        self.assertTrue(self.service.command(command)["duplicate"])
        command["payload"]["executions"].append({"execution_id": "exec1", "benchmark_id": "custom10", "benchmark_version": "0.1.0"})
        with self.assertRaises(ValueError): self.service.command(command)

    def test_wrong_benchmark_rejected_before_backend(self):
        command = self.command()
        command["payload"]["benchmark_id"] = "robodojo"
        with self.assertRaises(ValueError): self.service.command(command)
        self.assertEqual(self.backend.calls, 0)
        self.assertEqual(self.service.db.execute("SELECT count(*) FROM commands").fetchone()[0], 0)

    def test_stop_is_stopping_until_cleanup_confirmed(self):
        self.start()
        self.service.command(self.command("stop1", kind="stop_execution"))
        self.assertEqual(self.service.status()["workstations"][0]["state"], "cleaning")
        self.assertFalse(any(e["event_type"] == "execution_released" for e in self.service.events()))
        self.backend.finish.set()
        self.wait_done()
        self.assertTrue(any(e["event_type"] == "execution_released" and e["final_state"] == "stopped" for e in self.service.events()))

    def test_terminal_reconcile_echoes_namespace_and_result(self):
        self.start()
        self.backend.finish.set()
        self.wait_done()
        request = {"execution_id": "exec1", "benchmark_id": "custom10", "benchmark_version": "0.1.0"}
        report = self.service.reconcile([request])[0]
        self.assertEqual(report["benchmark_id"], "custom10")
        self.assertEqual(report["benchmark_version"], "0.1.0")
        self.assertEqual(report["result"]["success"], False)
        self.assertTrue(report["cleaned"])
        self.assertEqual(report["state"], "failed")

    def test_start_event_carries_actual_timestamp_and_budget(self):
        self.start()
        event = next(e for e in self.service.events() if e["event_type"] == "execution_started")
        self.assertTrue(event["started_at"])
        self.assertEqual(event["step_limit"], 800)
        self.assertEqual(event["workstation_id"], self.config.station_id)

    def test_stop_and_reconcile_cannot_cross_namespace(self):
        stop = self.command("stop-other", kind="stop_execution")
        stop["payload"]["benchmark_id"] = "robodojo"
        with self.assertRaises(ValueError): self.service.command(stop)
        request = {"command_id": "reconcile-other", "node_id": self.config.node_id,
                   "command_type": "reconcile_node", "payload": {"executions": [{"execution_id": "exec1"}]}}
        with self.assertRaises(ValueError): self.service.command(request)

    def test_lifecycle_and_worker_results_cannot_change_identity(self):
        payload = self.command()["payload"]
        with self.assertRaises(ValueError):
            self.service.emit("scene_ready", payload, workstation_id="other-station")
        self.backend.result = {"success": True, "status": "succeeded", "benchmark_id": "robodojo"}
        self.start()
        self.backend.finish.set()
        self.wait_done()
        self.assertEqual(self.service.db.execute("SELECT state FROM executions").fetchone()[0], "exception")


if __name__ == "__main__":
    unittest.main(verbosity=2)
