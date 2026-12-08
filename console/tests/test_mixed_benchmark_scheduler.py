"""Mixed backend admission shares slots and accounts for both worker models."""
import json
import unittest

from core.models import utc_now
import test_shared_benchmark_scheduler as shared_fixture
from task_scheduler.service import _mixed_startup_count


class MixedBenchmarkSchedulerTests(unittest.TestCase):
    setUp = shared_fixture.SharedBenchmarkSchedulerTests.setUp
    tearDown = shared_fixture.SharedBenchmarkSchedulerTests.tearDown
    start = shared_fixture.SharedBenchmarkSchedulerTests.start

    def node(self, *, slots=5, free=32000, warm=True, mixed=True):
        snapshot = shared_fixture.SharedBenchmarkSchedulerTests.node(self, gpus=1, slots=slots, free=free)
        runtime = snapshot["metadata"]["runtime"]
        runtime["mixed_benchmark_slots"] = mixed
        runtime["routing_mode"] = "mixed" if mixed else "shared"
        if not warm:
            runtime.update(warm_worker_pools=[], scene_routing={})
        self.service.register_node(snapshot)
        return snapshot

    def commands(self):
        return self.service.poll_commands("node", 0)

    def mark_running(self, snapshot, command, *, free=24000):
        identity = command["payload"]
        for name in ("command_accepted", "execution_started"):
            self.service.node_event("node", {**identity, "command_id": command["command_id"],
                "event_id": identity["execution_id"] + name, "event_type": name})
        snapshot["resource_pools"][0].update(active_execution_ids=[identity["execution_id"]], memory_free_mib=free)
        station = next(row for row in snapshot["workstations"] if row["workstation_id"] == identity["workstation_id"])
        station.update(state="running", execution_id=identity["execution_id"])
        self.service.heartbeat("node", snapshot)
        self.service.node_event("node", {**identity, "event_id": identity["execution_id"] + "-stable",
            "event_type": "resource_stable", "memory_free_mib": free, "observed_at": utc_now()})

    def test_custom_and_legacy_share_five_global_slots_without_combining_waves(self):
        self.node()
        custom = self.start(count=2)
        legacy = self.start(custom=False, count=3)
        items = custom["items"] + legacy["items"]
        self.assertEqual([item["state"] for item in items], ["assigned"] * 5)
        self.assertEqual(len({item["workstation_id"] for item in items}), 5)
        self.assertEqual({item["resource_pool_id"] for item in items}, {"node-gpu-0"})
        commands = self.commands()
        self.assertEqual([c["payload"]["target_wave_size"] for c in commands
                          if c["payload"]["benchmark_id"] == "custom10"], [1, 1])
        self.assertEqual([c["payload"]["target_wave_size"] for c in commands
                          if c["payload"]["benchmark_id"] == "robodojo"], [3, 3, 3])
        self.assertEqual(self.start()["items"][0]["state"], "queued")

    def test_custom_fills_slots_alongside_a_legacy_reservation(self):
        self.node(slots=3)
        legacy = self.start(custom=False)
        custom = self.start(count=2)
        self.assertEqual([item["state"] for item in legacy["items"] + custom["items"]], ["assigned"] * 3)

    def test_legacy_ignores_custom_profile_and_activity_for_scene_opening(self):
        snapshot = self.node(slots=2)
        self.start()
        self.mark_running(snapshot, self.commands()[0])
        legacy = self.start(custom=False)
        self.assertEqual(legacy["items"][0]["state"], "assigned")
        self.assertEqual(legacy["items"][0]["workstation_id"], "node-gpu-0-ws-02")

    def test_custom_can_join_observed_legacy_after_memory_stabilizes(self):
        snapshot = self.node(slots=2)
        self.start(custom=False)
        self.mark_running(snapshot, self.commands()[0])
        self.assertEqual(self.start()["items"][0]["state"], "assigned")

    def test_cold_legacy_world_counts_once_alongside_two_custom_workers(self):
        self.node(slots=5, free=8192 + 3 * 4096, warm=False)
        custom = self.start(count=2)
        legacy = self.start(custom=False, count=2)
        self.assertEqual([item["state"] for item in custom["items"] + legacy["items"]], ["assigned"] * 4)
        extra = self.start()
        self.assertEqual(extra["items"][0]["state"], "queued")
        self.assertEqual(extra["items"][0]["blocked_reason"], "gpu_safety_reserve")

    def test_legacy_candidate_keeps_other_backend_cold_start_reservations(self):
        self.node(slots=3, free=8192 + 2 * 4096, warm=False)
        self.assertEqual([i["state"] for i in self.start(count=2)["items"]], ["assigned"] * 2)
        legacy = self.start(custom=False)
        self.assertEqual(legacy["items"][0]["state"], "queued")
        self.assertEqual(legacy["items"][0]["blocked_reason"], "gpu_safety_reserve")

    def test_custom_candidate_keeps_pending_legacy_world_budget(self):
        self.node(slots=3, free=8192 + 2 * 4096, warm=False)
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "assigned")
        custom = self.start(count=2)
        self.assertEqual([item["state"] for item in custom["items"]], ["assigned", "queued"])
        self.assertEqual(custom["items"][1]["blocked_reason"], "gpu_safety_reserve")

    def test_observed_custom_occupancy_is_not_charged_twice(self):
        snapshot = self.node(slots=2, warm=False)
        self.start()
        self.mark_running(snapshot, self.commands()[0], free=8192 + 4096)
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "assigned")

    def test_other_backend_initializing_still_requires_stable_sample(self):
        self.node(slots=2)
        self.start()
        command = self.commands()[0]
        self.service.node_event("node", {**command["payload"], "command_id": command["command_id"],
            "event_id": "custom-accepted", "event_type": "command_accepted"})
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "queued")

    def test_stable_event_and_heartbeat_do_not_confirm_other_initializing_workers(self):
        snapshot = self.node(slots=4)
        self.start(custom=False)
        self.start(count=2)
        commands = self.commands()
        legacy = next(c for c in commands if c["payload"]["benchmark_id"] == "robodojo")
        custom = [c for c in commands if c["payload"]["benchmark_id"] == "custom10"]

        def emit(command, event):
            self.service.node_event("node", {**command["payload"], "command_id": command["command_id"],
                "event_id": command["command_id"] + event, "event_type": event,
                "memory_free_mib": 20000, "observed_at": utc_now()})

        for command in commands:
            emit(command, "command_accepted")
            emit(command, "execution_preparing")
        emit(legacy, "execution_started")
        snapshot["resource_pools"][0]["active_execution_ids"] = [c["payload"]["execution_id"] for c in commands]
        for command in commands:
            station = next(row for row in snapshot["workstations"]
                           if row["workstation_id"] == command["payload"]["workstation_id"])
            station.update(state="running" if command is legacy else "preparing",
                           execution_id=command["payload"]["execution_id"])
        self.service.heartbeat("node", snapshot)
        emit(legacy, "resource_stable")
        pool = self.service._db.execute("SELECT * FROM pools WHERE resource_pool_id='node-gpu-0'").fetchone()
        self.assertFalse(pool["memory_stable"])
        self.assertIn(pool["stabilizing_execution_id"], {c["payload"]["execution_id"] for c in custom})
        self.assertEqual(set(json.loads(pool["active_json"])), set(snapshot["resource_pools"][0]["active_execution_ids"]))
        assignments = self.service._db.execute(
            "SELECT a.data_json,i.item_json FROM assignments a JOIN items i USING(item_id)").fetchall()
        self.assertEqual(_mixed_startup_count(snapshot["metadata"]["runtime"], "node-gpu-0", assignments,
                                              {"task_name": "stack_blocks", "seed": 0}), 2)
        waiting_legacy = self.start(custom=False)
        self.assertEqual(waiting_legacy["items"][0]["state"], "queued")
        emit(custom[0], "execution_started")
        emit(custom[0], "resource_stable")
        pool = self.service._db.execute("SELECT * FROM pools WHERE resource_pool_id='node-gpu-0'").fetchone()
        self.assertFalse(pool["memory_stable"])
        self.assertEqual(pool["stabilizing_execution_id"], custom[1]["payload"]["execution_id"])
        emit(custom[1], "execution_started")
        emit(custom[1], "resource_stable")
        pool = self.service._db.execute("SELECT * FROM pools WHERE resource_pool_id='node-gpu-0'").fetchone()
        self.assertTrue(pool["memory_stable"])
        self.assertIsNone(pool["stabilizing_execution_id"])

    def test_releasing_legacy_keeps_custom_startup_barrier(self):
        self.node(slots=3)
        self.start(custom=False)
        self.start()
        commands = self.commands()
        legacy = next(c for c in commands if c["payload"]["benchmark_id"] == "robodojo")
        custom = next(c for c in commands if c["payload"]["benchmark_id"] == "custom10")
        for name in ("execution_stopped", "execution_released"):
            self.service.node_event("node", {**legacy["payload"], "command_id": legacy["command_id"],
                "event_id": name, "event_type": name, "memory_free_mib": 24000,
                "final_state": "stopped", "observed_at": utc_now()})
        pool = self.service._db.execute("SELECT * FROM pools WHERE resource_pool_id='node-gpu-0'").fetchone()
        self.assertFalse(pool["memory_stable"])
        self.assertEqual(pool["stabilizing_execution_id"], custom["payload"]["execution_id"])

    def test_idle_legacy_world_can_be_reclaimed_while_custom_runs(self):
        snapshot = self.node(slots=2)
        self.start()
        self.mark_running(snapshot, self.commands()[0], free=10000)
        self.assertEqual(self.start()["items"][0]["state"], "queued")
        reply = self.service.heartbeat("node", snapshot)
        self.assertEqual(reply["reclaim_idle_worker"]["resource_pool_id"], "node-gpu-0")

    def test_legacy_running_world_cannot_be_reclaimed_for_custom(self):
        snapshot = self.node(slots=2)
        self.start(custom=False)
        self.mark_running(snapshot, self.commands()[0], free=10000)
        self.assertEqual(self.start()["items"][0]["state"], "queued")
        self.assertNotIn("reclaim_idle_worker", self.service.heartbeat("node", snapshot))

    def test_shared_mode_remains_exclusive(self):
        self.node(slots=2, mixed=False)
        self.start()
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "queued")

    def test_mixed_capability_requires_a_boolean(self):
        self.node(slots=2, mixed="true")
        self.start()
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "queued")


if __name__ == "__main__":
    unittest.main()
