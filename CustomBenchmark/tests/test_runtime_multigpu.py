"""Admission and recovery contracts for independently running GPU workstations."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from custom_benchmark.services.runtime import RuntimeConfig, RuntimeService, config_from_environment


NODE = "existing-node"
NS = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}


def start(execution="one", gpu="0", slot=1):
    pool = f"{NODE}-gpu-{gpu}"
    return {"node_id": NODE, "command_id": "start-" + execution, "command_type": "start_execution",
            "payload": {**NS, "execution_id": execution, "simulation_run_id": "sim-" + execution,
                        "batch_id": "batch-one", "item_id": "item-" + execution, "policy_id": "test-policy",
                        "node_id": NODE, "resource_pool_id": pool, "workstation_id": f"{pool}-ws-{slot:02d}",
                        "task_name": "arrange_tableware_relations", "seed": 0, "layout_id": 0,
                        "process_id": "scheduler-process-" + gpu}}


class BlockingBackend:
    def __init__(self):
        self.released = set()
        self.runs = {}
        self.clean = True

    def ready(self):
        return True

    def run(self, payload, on_event, cancel):
        self.runs[payload["execution_id"]] = payload.copy()
        on_event("execution_started", {})
        while payload["execution_id"] not in self.released and not cancel.wait(.005):
            pass
        return {"status": "succeeded", "success": True}

    def stop(self, payload):
        return self.clean


class MultiGpuRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = RuntimeConfig(NODE, "3", self.root / "runtime.sqlite3", self.root / "results",
                                    enabled=True, gpu_indices=("0", "1", "3"), workstations_per_gpu=2)
        self.backend = BlockingBackend()
        self.service = RuntimeService(self.config, self.backend)

    def tearDown(self):
        for cancel in list(self.service.active.values()):
            cancel.set()
        self.until(lambda: not self.service.active)
        self.service.db.close()
        self.temp.cleanup()

    def until(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.005)
        self.fail("runtime did not reach expected state")

    def configure(self, *, command_id="configure", default=2, pools=None):
        return self.service.command({"node_id": NODE, "command_id": command_id,
                                    "command_type": "configure_workstations", "payload": {
                                        "workstations_per_gpu": default, "pool_sizes": pools or {},
                                        "revision": command_id}})

    def station(self, gpu, slot=1):
        return next(row for row in self.service.status()["workstations"]
                    if row["workstation_id"] == self.config.station_for(gpu, slot))

    def test_parallel_gpu_and_same_gpu_slots_keep_distinct_identity(self):
        for execution, gpu, slot in (("zero-a", "0", 1), ("zero-b", "0", 2), ("one", "1", 1)):
            self.assertTrue(self.service.command(start(execution, gpu, slot))["accepted"])
        self.until(lambda: len(self.backend.runs) == 3)
        self.assertEqual({row["gpu_index"] for row in self.backend.runs.values()}, {"0", "1"})
        self.assertEqual(self.backend.runs["zero-b"]["process_id"], "scheduler-process-0")
        self.assertFalse(self.service.command(start("collision", "0", 1))["accepted"])
        self.assertEqual(self.station("1")["execution_id"], "one")
        self.assertEqual(self.station("3")["state"], "idle")

    def test_temporary_busy_response_does_not_poison_start_retry(self):
        self.assertTrue(self.service.command(start("one"))["accepted"])
        queued = start("two")
        self.assertFalse(self.service.command(queued)["accepted"])
        self.backend.released.add("one")
        self.until(lambda: "one" not in self.service.active)
        self.assertTrue(self.service.command(queued)["accepted"])
        self.assertTrue(self.service.command(queued)["duplicate"])

    def test_capacity_zero_drains_without_stopping_and_removes_finished_slots(self):
        self.service.command(start("retired", "1", 2))
        self.until(lambda: "retired" in self.backend.runs)
        response = self.configure(pools={self.config.pool_for("1"): 0})
        self.assertEqual(response["pool_sizes"], {self.config.pool_for(gpu): 0 if gpu == "1" else 2 for gpu in self.config.gpus})
        self.assertEqual(response["draining_workstations"], [self.config.station_for("1", 2)])
        self.assertFalse(self.service.active["retired"].is_set())
        self.assertTrue(self.station("1", 2)["draining"])
        self.assertFalse(self.service.command(start("new-one", "1"))["accepted"])
        self.assertTrue(self.service.command(start("other-gpu", "0"))["accepted"])
        self.backend.released.add("retired")
        self.until(lambda: "retired" not in self.service.active)
        state = self.service.status()
        self.assertFalse(any(row["gpu_index"] == "1" for row in state["workstations"]))
        self.assertEqual(next(row for row in state["processes"] if row["gpu_index"] == "1")["state"], "stopped")

    def test_unconfirmed_cleanup_blocks_only_its_gpu_until_explicit_stop(self):
        self.backend.clean = False
        self.service.command(start("one"))
        self.backend.released.add("one")
        self.until(lambda: not self.service.active)
        state = self.service.status()
        self.assertTrue(state["ready"])
        self.assertEqual(self.station("0")["state"], "unhealthy")
        self.assertEqual(self.station("0", 2)["state"], "error")
        self.assertFalse(self.service.command(start("same-gpu", "0", 2))["accepted"])
        self.assertTrue(self.service.command(start("other-gpu", "1"))["accepted"])
        self.backend.clean = True
        self.service.command({**start("one"), "command_id": "stop-one", "command_type": "stop_execution"})
        self.assertEqual(self.station("0")["state"], "idle")

    def test_restart_retains_capacity_and_does_not_replay_inflight(self):
        self.configure(default=1, pools={self.config.pool_for("0"): 0})
        payload = start("crashed", "3")["payload"]
        with self.service.db:
            self.service.db.execute("INSERT INTO executions(id,payload,state) VALUES(?,?,'running')", ("crashed", json.dumps(payload)))
        self.service.db.close()
        self.service = RuntimeService(self.config, self.backend)
        state = self.service.status()
        self.assertEqual(state["pool_sizes"][self.config.pool_for("0")], 0)
        self.assertEqual(self.station("3")["state"], "unhealthy")
        self.assertEqual(self.backend.runs, {})
        self.assertTrue(self.service.command(start("healthy", "1"))["accepted"])

    def test_foreign_pool_and_inconsistent_start_stop_identities_rejected(self):
        with self.assertRaises(ValueError):
            self.configure(pools={"other-node-gpu-0": 0})
        with self.assertRaises(ValueError):
            self.configure(pools={self.config.pool_for("7"): 0})
        bad = start("mismatch", "1")
        bad["payload"]["resource_pool_id"] = self.config.pool_for("0")
        with self.assertRaises(ValueError):
            self.service.command(bad)
        bad["payload"]["resource_pool_id"] = self.config.pool_for("1")
        bad["payload"]["gpu_index"] = "0"
        with self.assertRaises(ValueError):
            self.service.command(bad)
        self.service.command(start("one", "1"))
        stop = {**start("one", "0"), "command_id": "wrong-stop", "command_type": "stop_execution"}
        with self.assertRaises(ValueError):
            self.service.command(stop)
        self.assertFalse(self.service.active["one"].is_set())

    def test_superseded_capacity_replay_does_not_report_old_state_as_applied(self):
        self.configure(command_id="first", default=1)
        self.configure(command_id="second", default=2)
        result = self.configure(command_id="first", default=1)
        self.assertFalse(result["accepted"])
        self.assertEqual(set(result["pool_sizes"].values()), {2})

    def test_legacy_single_gpu_defaults_and_plural_environment(self):
        old = RuntimeConfig(NODE, "3", self.root / "old.sqlite3", self.root / "old")
        self.assertEqual(old.gpus, ("3",))
        self.assertEqual(old.station_id, f"{NODE}-gpu-3-ws-01")
        with patch.dict(os.environ, {"CUSTOM_BENCHMARK_NODE_ID": NODE, "CUSTOM_BENCHMARK_GPU": "3",
                                     "CUSTOM_BENCHMARK_GPUS": "0,1,2,3", "CUSTOM_BENCHMARK_WORKSTATIONS_PER_GPU": "5"}):
            configured = config_from_environment()
        self.assertEqual(configured.gpus, ("0", "1", "2", "3"))
        self.assertEqual(configured.workstations_per_gpu, 5)
        for gpus in (("0", "0"), ("01",), ("",)):
            with self.assertRaises(ValueError):
                RuntimeConfig(NODE, "3", self.root / "bad", self.root / "bad", gpu_indices=gpus)


if __name__ == "__main__":
    unittest.main()
