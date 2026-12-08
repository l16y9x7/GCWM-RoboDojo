"""Shared GPU admission keeps backend models, memory budgets and identities apart."""
import copy
import tempfile
import unittest
from pathlib import Path

from core.benchmark_registry import execution_runtime, supports_execution
from core.models import utc_now
from task_scheduler.service import SchedulerService


CUSTOM = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}
TASK = "arrange_tableware_relations"
CAPABILITIES = [
    {**CUSTOM, "task_ids": [TASK]},
    {"benchmark_id": "robodojo", "benchmark_version": "legacy", "all_tasks": True},
]


class SharedBenchmarkSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = SchedulerService(str(Path(self.temp.name) / "scheduler.sqlite3"), node_timeout_s=120)
        self.service.register_policy("policy")

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def node(self, *, gpus=2, slots=2, free=24000):
        self.service.workstation_pool(slots)
        pools, stations, worlds = [], [], {}
        for gpu in range(gpus):
            pool = f"node-gpu-{gpu}"
            pools.append({"resource_pool_id": pool, "gpu_id": f"GPU-real-{gpu}",
                          "memory_total_mib": 32768, "memory_free_mib": free,
                          "memory_stable": True, "active_execution_ids": []})
            for slot in range(1, slots + 1):
                stations.append({"workstation_id": f"{pool}-ws-{slot:02d}",
                                 "resource_pool_id": pool, "state": "idle"})
            worlds[pool] = {"phase": "ready", "capacity": slots, "generation": "resident_" + str(gpu) * 32,
                            "slots": {}, "layouts": {}}
        return {"node_id": "node", "resource_pools": pools, "workstations": stations,
                "metadata": {"runtime": {
                    "resident_stations": True, "warm_worker_pools": list(worlds), "scene_routing": worlds,
                    "benchmark_capabilities": copy.deepcopy(CAPABILITIES),
                    "benchmark_execution_profiles": [{**CUSTOM, "resident_stations": False,
                                                       "worker_per_execution": True}],
                }}}

    def start(self, *, custom=True, count=1):
        value = {"policy_id": "policy", "gpu_safety_reserve_mib": 8192,
                 "task_plan": [{"task_name": TASK if custom else "stack_blocks", "seed": 0,
                                "layout_id": 0, "repeat_count": count}]}
        if custom:
            value.update(CUSTOM)
        batch = self.service.create_batch(value)
        return self.service.start_batch(batch["batch_id"])

    def test_custom_uses_any_compatible_gpu_and_ignores_legacy_scene_reuse(self):
        snapshot = self.node(gpus=2, slots=1)
        self.service.register_node(snapshot)
        batch = self.start(count=2)
        self.assertEqual({item["resource_pool_id"] for item in batch["items"]}, {"node-gpu-0", "node-gpu-1"})
        self.assertEqual({item["state"] for item in batch["items"]}, {"assigned"})
        self.assertTrue(all(command["payload"]["benchmark_id"] == "custom10"
                            for command in self.service.poll_commands("node", 0)))

    def test_each_custom_container_reserves_startup_memory_even_for_same_task_seed(self):
        snapshot = self.node(gpus=1, slots=3, free=17000)
        self.service.register_node(snapshot)
        batch = self.start(count=3)
        self.assertEqual([item["state"] for item in batch["items"]], ["assigned", "assigned", "queued"])
        self.assertEqual(batch["items"][2]["blocked_reason"], "gpu_safety_reserve")

    def test_legacy_retains_resident_warm_worker_budget(self):
        snapshot = self.node(gpus=1, slots=3, free=9000)
        # A warm legacy world permits a same-profile wave without three startups.
        self.service.register_node(snapshot)
        batch = self.start(custom=False, count=3)
        self.assertEqual([item["state"] for item in batch["items"]], ["assigned"] * 3)

    def test_different_benchmarks_use_different_pools_while_executions_are_active(self):
        snapshot = self.node(gpus=2, slots=2)
        self.service.register_node(snapshot)
        custom = self.start()
        legacy = self.start(custom=False)
        self.assertNotEqual(custom["items"][0]["resource_pool_id"], legacy["items"][0]["resource_pool_id"])

    def test_running_custom_can_fill_another_slot_after_measured_memory_is_stable(self):
        snapshot = self.node(gpus=1, slots=2)
        self.service.register_node(snapshot)
        first = self.start()
        command = self.service.poll_commands("node", 0)[0]
        identity = command["payload"]
        for name in ("command_accepted", "execution_started"):
            self.service.node_event("node", {**identity, "command_id": command["command_id"],
                "event_id": "first-" + name, "event_type": name})
        snapshot["resource_pools"][0]["active_execution_ids"] = [identity["execution_id"]]
        snapshot["workstations"][0]["state"] = "running"
        snapshot["workstations"][0]["execution_id"] = identity["execution_id"]
        self.service.heartbeat("node", snapshot)
        self.service.node_event("node", {**identity, "event_id": "first-stable", "event_type": "resource_stable",
            "memory_free_mib": 20000, "observed_at": utc_now()})
        second = self.start()
        self.assertEqual(second["items"][0]["state"], "assigned")
        self.assertNotEqual(first["items"][0]["workstation_id"], second["items"][0]["workstation_id"])

    def test_custom_can_reclaim_an_idle_legacy_world_before_cold_start(self):
        snapshot = self.node(gpus=1, slots=1, free=10000)
        self.service.register_node(snapshot)
        batch = self.start()
        self.assertEqual(batch["items"][0]["state"], "queued")
        reply = self.service.heartbeat("node", snapshot)
        self.assertEqual(reply["reclaim_idle_worker"]["resource_pool_id"], "node-gpu-0")
        self.assertEqual(reply["reclaim_idle_worker"]["generation"], "resident_" + "0" * 32)
        snapshot["metadata"]["runtime"].update(warm_worker_pools=[], scene_routing={})
        snapshot["resource_pools"][0].update(memory_free_mib=20000, memory_stable=False)
        self.service.heartbeat("node", snapshot)
        self.assertEqual(self.service.get_batch(batch["batch_id"])["items"][0]["state"], "queued")
        snapshot["resource_pools"][0]["memory_stable"] = True
        self.service.heartbeat("node", snapshot)
        self.assertEqual(self.service.get_batch(batch["batch_id"])["items"][0]["state"], "assigned")

    def test_all_tasks_capability_is_legacy_only_and_station_overrides_still_apply(self):
        runtime = {"benchmark_capabilities": copy.deepcopy(CAPABILITIES)}
        self.assertTrue(supports_execution(runtime, "ws", {}, "stack_blocks"))
        self.assertFalse(supports_execution(runtime, "ws", CUSTOM, "unknown-task"))
        runtime["benchmark_capabilities"] = [{**CUSTOM, "all_tasks": True}]
        self.assertFalse(supports_execution(runtime, "ws", CUSTOM, TASK))
        runtime["benchmark_capabilities"] = copy.deepcopy(CAPABILITIES)
        runtime["workstations"] = [{"workstation_id": "ws", "benchmark_capabilities": []}]
        self.assertFalse(supports_execution(runtime, "ws", {}, "stack_blocks"))

    def test_execution_profile_is_exact_and_preserves_shared_resource_facts(self):
        runtime = self.node()["metadata"]["runtime"]
        custom = execution_runtime(runtime, CUSTOM)
        self.assertFalse(custom["resident_stations"])
        self.assertTrue(custom["worker_per_execution"])
        self.assertEqual(custom["scene_routing"], runtime["scene_routing"])
        self.assertTrue(execution_runtime(runtime, {})["resident_stations"])
        self.assertTrue(execution_runtime(runtime, {**CUSTOM, "benchmark_version": "0.2.0"})["resident_stations"])
        self.assertTrue(runtime["resident_stations"])


if __name__ == "__main__":
    unittest.main()
