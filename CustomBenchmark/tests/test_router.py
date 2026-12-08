"""No-GPU contract tests against two isolated fake runtime backends."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from custom_benchmark.services.router import BackendError, RouterConfig, RouterService

NS = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}
POOL = "existing-node-gpu-3"
STATION = POOL + "-ws-01"


class FakeBackend:
    def __init__(self, custom=False):
        self.custom = custom
        self.calls, self.acks, self.outbox = [], [], []
        self.delayed_stop = False
        indices = ["3"] if custom else ["0", "3"]
        self.value = {
            "ready": True, "resident_stations": not custom,
            "workstations_per_gpu": 1 if custom else 4,
            "pool_sizes": {}, "warm_worker_pools": [] if custom else ["existing-node-gpu-0", POOL],
            "scene_routing": {POOL: {"phase": "ready"}},
            "processes": [{"gpu_index": gpu, "process_id": ("custom-" if custom else "legacy-") + gpu, "state": "running"} for gpu in indices],
            "resource_pools": [{"gpu_index": gpu, "gpu_available": True} for gpu in indices],
            "workstations": [{"gpu_index": gpu, "workstation_id": f"existing-node-gpu-{gpu}-ws-01", "state": "idle"} for gpu in indices],
        }

    def status(self):
        return deepcopy(self.value)

    def command(self, command):
        self.calls.append(deepcopy(command))
        if command["command_type"] == "configure_workstations":
            self.value["pool_sizes"] = dict(command["payload"].get("pool_sizes", {}))
            if self.value["pool_sizes"].get(POOL) == 0:
                self.value["workstations"] = [row for row in self.value["workstations"] if row["gpu_index"] != "3"]
                self.value["warm_worker_pools"] = [pool for pool in self.value["warm_worker_pools"] if pool != POOL]
                for row in self.value["processes"]:
                    if row["gpu_index"] == "3":
                        row["state"] = "stopping" if self.delayed_stop else "stopped"
            return {"accepted": True, "pool_sizes": self.value["pool_sizes"]}
        if command["command_type"] == "reconcile_node":
            return {"executions": [{"execution_id": row["execution_id"], "state": "absent", "cleaned": True}
                                   for row in command["payload"]["executions"]]}
        return {"accepted": True}

    def events(self):
        return deepcopy(self.outbox)

    def acknowledge(self, ids):
        self.acks.extend(ids)


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = RouterConfig("existing-node", Path(self.temp.name) / "router.sqlite3", enabled=True)
        self.legacy, self.custom = FakeBackend(), FakeBackend(custom=True)
        self.router = RouterService(self.config, self.legacy, self.custom)

    def tearDown(self):
        self.router.close()
        self.temp.cleanup()

    def configure(self, size=1, command_id="configure-one"):
        return self.router.command({"node_id": "existing-node", "command_id": command_id,
            "command_type": "configure_workstations", "payload": {
                "workstations_per_gpu": 4, "pool_sizes": {POOL: size}, "revision": command_id}})

    def start(self, custom=True, gpu="3", **fields):
        return {"node_id": "existing-node", "command_id": "start-one", "command_type": "start_execution",
                "payload": {**(NS if custom else {}), "task_name": "arrange_tableware_relations" if custom else "stack_blocks",
                    "execution_id": "exec-one", "simulation_run_id": "sim-one",
                    "workstation_id": f"existing-node-gpu-{gpu}-ws-01", "resource_pool_id": f"existing-node-gpu-{gpu}", **fields}}

    def test_disabled_is_legacy_passthrough_without_custom_calls(self):
        self.router.close()
        self.router = RouterService(RouterConfig("existing-node", self.config.state_path), self.legacy, self.custom)
        self.assertEqual(len(self.router.status()["workstations"]), 2)
        self.router.command(self.start(False))
        self.assertEqual(len(self.legacy.calls), 1)
        with self.assertRaises(ValueError):
            self.router.command(self.start())
        self.assertEqual(self.custom.calls, [])

    def test_no_mutation_on_startup_and_no_handoff_without_idle(self):
        self.assertFalse(self.router.status()["ready"])
        self.assertEqual(self.legacy.calls, [])
        with self.assertRaises(ValueError):
            self.router.command(self.start())
        self.legacy.value["workstations"][1].update(state="running", execution_id="still-running")
        visible = self.router.status()
        old = next(row for row in visible["workstations"] if row["gpu_index"] == "3")
        self.assertEqual((old["state"], old["execution_id"]), ("running", "still-running"))
        self.assertEqual(old["benchmark_capabilities"], [])
        self.assertEqual(next(row for row in visible["processes"] if row["gpu_index"] == "3")["process_id"], "legacy-3")
        self.assertFalse(self.configure()["accepted"])
        self.assertEqual(self.legacy.calls, [])
        self.assertEqual(self.custom.calls, [])

    def test_explicit_capacity_required_and_applied_only_to_legacy_gpu3(self):
        with self.assertRaises(ValueError):
            self.configure(2)
        response = self.configure()
        self.assertTrue(response["accepted"])
        self.assertEqual(response["pool_sizes"], {POOL: 1})
        self.assertEqual(self.legacy.calls[0]["payload"]["pool_sizes"], {POOL: 0})
        self.assertEqual(self.legacy.calls[0]["payload"]["workstations_per_gpu"], 4)
        self.assertEqual(self.custom.calls, [])
        status = self.router.status()
        self.assertTrue(status["ready"])
        gpu3 = [row for row in status["workstations"] if row["gpu_index"] == "3"]
        self.assertEqual(len(gpu3), 1)
        self.assertEqual(gpu3[0]["workstation_id"], STATION)
        self.assertEqual(gpu3[0]["benchmark_capabilities"][0]["benchmark_id"], "custom10")
        self.assertNotIn(POOL, status["warm_worker_pools"])
        self.assertNotIn(POOL, status["scene_routing"])

    def test_capacity_zero_does_not_mean_container_released(self):
        self.legacy.delayed_stop = True
        self.configure()
        status = self.router.status()
        self.assertFalse(status["handoff_ready"])
        self.assertEqual(next(row for row in status["processes"] if row["gpu_index"] == "3")["state"], "stopping")
        self.assertFalse(any(row.get("process_id") == "custom-3" for row in status["processes"]))
        with self.assertRaises(ValueError):
            self.router.command(self.start())
        self.legacy.value["processes"][1]["state"] = "stopped"
        self.legacy.value["warm_worker_pools"].append(POOL)
        self.assertFalse(self.router.status()["handoff_ready"])
        self.assertIn(POOL, self.router.status()["warm_worker_pools"])
        self.legacy.value["warm_worker_pools"].remove(POOL)
        self.assertTrue(self.router.status()["handoff_ready"])

    def test_zero_capacity_disabled_custom_is_not_falsely_draining(self):
        self.custom.value["ready"] = False
        self.custom.value["workstations"][0]["state"] = "error"
        response = self.configure(0)
        self.assertEqual(response["draining_workstations"], [])
        status = self.router.status()
        self.assertTrue(status["handoff_ready"])
        self.assertTrue(status["ready"])
        self.assertFalse(any(row["gpu_index"] == "3" for row in status["workstations"]))

    def test_exact_namespace_and_gpu_route_with_unchanged_execution_ids(self):
        self.configure()
        custom, legacy = self.start(), self.start(False, "0")
        self.router.command(custom)
        self.router.command(legacy)
        self.assertEqual(self.custom.calls, [custom])
        self.assertEqual(self.legacy.calls[-1], legacy)
        for command in (self.start(False), self.start(True, "0"), self.start(benchmark_version="2"),
                        self.start(False, gpu_index="0"), self.start(gpu_index="0")):
            with self.subTest(command=command), self.assertRaises(ValueError):
                self.router.command(command)
        stop = {**custom, "command_type": "stop_execution", "command_id": "stop-one"}
        self.router.command(stop)
        self.assertEqual(self.custom.calls[-1], stop)

    def test_disabling_custom_preserves_active_identity_until_release(self):
        self.configure()
        self.custom.value["workstations"][0].update(state="running", execution_id="busy-custom", **NS)
        response = self.configure(0, "capacity-zero")
        self.assertEqual(response["draining_workstations"], [STATION])
        status = self.router.status()
        self.assertEqual(status["pool_sizes"][POOL], 0)
        self.assertEqual(next(row for row in status["workstations"] if row["gpu_index"] == "3")["execution_id"], "busy-custom")
        with self.assertRaises(ValueError):
            self.router.command(self.start())

    def test_reconcile_splits_backends_and_restores_namespace_not_execution_id(self):
        rows = [{**self.start()["payload"], "execution_id": "custom-exec"},
                {**self.start(False, "0")["payload"], "execution_id": "legacy-exec"}]
        command = {"node_id": "existing-node", "command_id": "reconcile-one", "command_type": "reconcile_node",
                   "payload": {"executions": rows}}
        result = self.router.command(command)
        actual = {row["execution_id"]: row["benchmark_id"] for row in result["executions"]}
        self.assertEqual(actual, {"custom-exec": "custom10", "legacy-exec": "robodojo"})
        self.assertEqual(self.custom.calls[0]["payload"]["executions"][0]["execution_id"], "custom-exec")
        self.assertEqual(result["command_id"], "reconcile-one")

    def test_backend_event_collision_and_ack_mapping_survive_router_restart(self):
        self.legacy.outbox = [{"event_id": "evt_same", "execution_id": "old-exec"}]
        self.custom.outbox = [{"event_id": "evt_same", "execution_id": "new-exec", **NS}]
        before = self.router.events()
        self.assertNotEqual(before[0]["event_id"], before[1]["event_id"])
        self.router.close()
        self.router = RouterService(self.config, self.legacy, self.custom)
        self.assertEqual(self.router.events(), before)
        self.router.acknowledge([row["event_id"] for row in before])
        self.assertEqual(self.legacy.acks, ["evt_same"])
        self.assertEqual(self.custom.acks, ["evt_same"])
        with self.assertRaises(ValueError):
            self.router.acknowledge(["evt_unprefixed"])

    def test_capacity_idempotency_is_durable_and_detects_payload_reuse(self):
        self.configure()
        self.router.close()
        self.router = RouterService(self.config, self.legacy, self.custom)
        self.assertTrue(self.configure()["duplicate"])
        self.assertEqual(len(self.legacy.calls), 1)
        self.assertTrue(self.router.status()["ready"])
        with self.assertRaises(ValueError):
            self.configure(0)

    def test_wrong_custom_node_and_unexpected_reconciliation_report_rejected(self):
        self.custom.value["workstations"][0]["workstation_id"] = "other-node-gpu-3-ws-01"
        with self.assertRaises(BackendError):
            self.configure()
        self.custom.command = lambda command: {"executions": [{"execution_id": "unrequested", "state": "absent"}]}
        with self.assertRaises(BackendError):
            self.router.command({"node_id": "existing-node", "command_id": "reconcile-one", "command_type": "reconcile_node",
                                 "payload": {"executions": [self.start()["payload"]]}})


if __name__ == "__main__":
    unittest.main()
