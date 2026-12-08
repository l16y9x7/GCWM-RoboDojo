"""Shared GPU ownership contract with independently draining fake runtimes."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest

from custom_benchmark.services.router import BackendError, RouterConfig
from custom_benchmark.services.shared_router import SharedRouterService


NODE = "shared-node"
GPUS = ("0", "1")
CUSTOM = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}
LEGACY = {"benchmark_id": "robodojo", "benchmark_version": "legacy"}


def pool(gpu):
    return f"{NODE}-gpu-{gpu}"


def station(gpu, slot=1):
    return f"{pool(gpu)}-ws-{slot:02d}"


class SharedBackend:
    """Capacity zero fences admission but never removes an active execution."""
    def __init__(self, custom=False):
        self.custom = custom
        self.sizes = {pool(gpu): 0 if custom else 2 for gpu in GPUS}
        self.default = 2
        self.running = set() if custom else set(GPUS)
        self.delay_release = set()
        self.probe_state = {}
        self.active = {}
        self.completed = set()
        self.calls = []
        self.cache = {}
        self.outbox = []
        self.acks = []
        self.available = True
        self.lose_start_reply = False
        self.delay_stop = set()

    def _refresh(self):
        for gpu in GPUS:
            busy = any(value["workstation_id"].startswith(pool(gpu) + "-") for value in self.active.values())
            if self.sizes[pool(gpu)]:
                self.running.add(gpu)
            elif not busy and gpu not in self.delay_release:
                self.running.discard(gpu)

    def finish(self, execution_id):
        self.active.pop(execution_id)
        self.completed.add(execution_id)
        self._refresh()

    def release(self, gpu):
        self.delay_release.discard(gpu)
        self._refresh()

    def status(self):
        if not self.available:
            raise BackendError("simulated backend unavailable")
        self._refresh()
        processes, pools, stations, warm = [], [], [], []
        for gpu in GPUS:
            busy = {key: value for key, value in self.active.items() if value["workstation_id"].startswith(pool(gpu) + "-")}
            running = gpu in self.running
            physical_state = self.probe_state.get(gpu, "running" if running else "exited")
            confirmed = not running and not busy and physical_state in {"exited", "dead", "missing"}
            processes.append({"gpu_index": gpu, "process_id": ("custom-" if self.custom else "legacy-") + gpu,
                              "state": "running" if running else "stopped" if confirmed else "error",
                              "container_state": physical_state, "release_confirmed": confirmed})
            pools.append({"gpu_index": gpu, "gpu_available": running,
                          "active_execution_ids": sorted(busy)})
            if running and not self.custom:
                warm.append(pool(gpu))
            busy_by_station = {value["workstation_id"]: value for value in busy.values()}
            names = {station(gpu, slot) for slot in range(1, self.sizes[pool(gpu)] + 1)} | set(busy_by_station)
            for name in sorted(names):
                stations.append({"gpu_index": gpu, "workstation_id": name, "state": "idle",
                                 "process_id": ("custom-" if self.custom else "legacy-") + gpu,
                                 **deepcopy(busy_by_station.get(name, {}))})
        return {"ready": True, "resident_stations": not self.custom, "workstations_per_gpu": self.default,
                "pool_sizes": dict(self.sizes), "processes": processes, "resource_pools": pools,
                "workstations": stations, "warm_worker_pools": warm,
                "scene_routing": {value: {"phase": "ready"} for value in warm}}

    def command(self, command):
        if not self.available:
            raise BackendError("simulated backend unavailable")
        self.calls.append(deepcopy(command))
        cid = command["command_id"]
        if cid in self.cache:
            old, reply = self.cache[cid]
            if old != command:
                raise ValueError("backend command ID collision")
            return {**deepcopy(reply), "duplicate": True}
        kind, payload = command["command_type"], command["payload"]
        if kind == "configure_workstations":
            self.default = payload["workstations_per_gpu"]
            self.sizes = {pool(gpu): payload.get("pool_sizes", {}).get(pool(gpu), self.default) for gpu in GPUS}
            self._refresh()
            reply = {"accepted": True, "pool_sizes": dict(self.sizes), "workstations_per_gpu": self.default}
        elif kind == "start_execution":
            gpu = next(g for g in GPUS if payload["workstation_id"].startswith(pool(g) + "-"))
            slot = int(payload["workstation_id"].rsplit("-", 1)[1])
            if slot > self.sizes[pool(gpu)] or any(row["workstation_id"] == payload["workstation_id"] for row in self.active.values()):
                return {"accepted": False, "message": "busy or disabled"}
            self.active[payload["execution_id"]] = {**deepcopy(payload), "state": "running"}
            reply = {"accepted": True}
        elif kind == "stop_execution":
            if payload["execution_id"] in self.delay_stop and payload["execution_id"] in self.active:
                self.active[payload["execution_id"]]["state"] = "cleaning"
            else:
                self.active.pop(payload["execution_id"], None)
            self._refresh()
            reply = {"accepted": True}
        elif kind == "reconcile_node":
            reply = {"executions": [{"execution_id": row["execution_id"],
                                     "state": "running" if row["execution_id"] in self.active else "absent",
                                     "cleaned": row["execution_id"] not in self.active}
                                    for row in payload["executions"]]}
        else:
            reply = {"accepted": True}
        self.cache[cid] = deepcopy(command), deepcopy(reply)
        if kind == "start_execution" and self.lose_start_reply:
            self.lose_start_reply = False
            raise BackendError("start accepted but response was lost")
        return reply

    def events(self):
        if not self.available:
            raise BackendError("simulated backend unavailable")
        return deepcopy(self.outbox)

    def acknowledge(self, ids):
        self.acks.extend(ids)
        self.outbox = [row for row in self.outbox if row["event_id"] not in ids]


class SharedRouterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = RouterConfig(NODE, Path(self.temp.name) / "router.sqlite3", enabled=True, shared_gpus=GPUS)
        self.legacy, self.custom = SharedBackend(), SharedBackend(custom=True)
        self.router = SharedRouterService(self.config, self.legacy, self.custom)
        self.reconcile_sequence = 0
        self.configure()

    def tearDown(self):
        self.router.close()
        self.temp.cleanup()

    def configure(self, sizes=None, command_id="capacity-initial"):
        return self.router.command({"node_id": NODE, "command_id": command_id, "command_type": "configure_workstations",
            "payload": {"workstations_per_gpu": 2, "pool_sizes": sizes or {pool(g): 2 for g in GPUS}, "revision": command_id}})

    def start(self, execution_id="exec-custom", gpu="0", custom=True, slot=1):
        return {"node_id": NODE, "command_id": "start-" + execution_id, "command_type": "start_execution",
                "payload": {**(CUSTOM if custom else LEGACY), "execution_id": execution_id,
                    "batch_id": "batch-shared", "item_id": "item-" + execution_id, "simulation_run_id": "sim-" + execution_id,
                    "task_name": "arrange_tableware_relations" if custom else "stack_blocks", "seed": 0, "layout_id": 0,
                    "policy_id": "test-policy", "node_id": NODE, "gpu_id": "GPU-" + gpu,
                    "process_id": "benchmark-router-gpu-" + gpu,
                    "workstation_id": station(gpu, slot), "resource_pool_id": pool(gpu)}}

    def restart(self):
        self.router.close()
        self.router = SharedRouterService(self.config, self.legacy, self.custom)

    def reconcile(self, commands):
        self.reconcile_sequence += 1
        return self.router.command({"node_id": NODE, "command_id": "reconcile-" + str(self.reconcile_sequence),
                                   "command_type": "reconcile_node", "payload": {"executions": [c["payload"] for c in commands]}})

    def test_bidirectional_handoff_preserves_other_gpu_and_exact_start(self):
        start = self.start()
        self.assertTrue(self.router.command(start)["accepted"])
        self.assertEqual(self.legacy.sizes, {pool("0"): 0, pool("1"): 2})
        self.assertEqual(self.custom.sizes, {pool("0"): 2, pool("1"): 0})
        self.assertNotIn("0", self.legacy.running)
        self.assertEqual(next(c for c in self.custom.calls if c["command_type"] == "start_execution"), start)
        self.custom.finish(start["payload"]["execution_id"])
        old = self.start("exec-legacy", custom=False)
        self.assertTrue(self.router.command(old)["accepted"])
        self.assertEqual(self.legacy.sizes, {pool("0"): 2, pool("1"): 2})
        self.assertEqual(self.custom.sizes, {pool("0"): 0, pool("1"): 0})
        self.assertNotIn("0", self.custom.running)

    def test_busy_gpu_does_not_change_capacity_and_other_gpu_can_start(self):
        old = self.start("old-busy", custom=False)
        self.assertTrue(self.router.command(old)["accepted"])
        before = (len(self.legacy.calls), len(self.custom.calls))
        self.assertFalse(self.router.command(self.start())["accepted"])
        self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))
        self.assertTrue(self.router.command(self.start("custom-other", gpu="1"))["accepted"])
        self.assertIn("old-busy", self.legacy.active)
        self.assertIn("0", self.legacy.running)

    def test_racing_benchmarks_cannot_both_acquire_one_gpu(self):
        commands = [self.start("racing-custom"), self.start("racing-legacy", custom=False, slot=2)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.router.command, commands))
        self.assertEqual(sum(result["accepted"] is True for result in results), 1)
        self.assertFalse(self.legacy.active and self.custom.active)

    def test_two_custom_workstations_share_one_owned_gpu_without_reswitching(self):
        self.assertTrue(self.router.command(self.start())["accepted"])
        capacity_calls = sum(c["command_type"] == "configure_workstations" for c in self.legacy.calls + self.custom.calls)
        self.assertTrue(self.router.command(self.start("second-custom", slot=2))["accepted"])
        self.assertEqual(sum(c["command_type"] == "configure_workstations" for c in self.legacy.calls + self.custom.calls), capacity_calls)
        self.assertEqual(set(self.custom.active), {"exec-custom", "second-custom"})
        self.assertEqual(self.router.status()["resource_pools"][0]["active_execution_ids"], ["exec-custom", "second-custom"])

    def test_conflicting_physical_occupancy_is_not_hidden_or_reconfigured(self):
        first = self.start("old-live", custom=False)
        self.assertTrue(self.router.command(first)["accepted"])
        unexpected = self.start("unexpected-custom")["payload"]
        self.custom.active[unexpected["execution_id"]] = {**unexpected, "state": "running"}
        self.custom.running.add("0")
        before = (len(self.legacy.calls), len(self.custom.calls))
        self.assertFalse(self.configure(command_id="capacity-conflict")["accepted"])
        self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))
        snapshot = self.router.status()
        gpu = next(row for row in snapshot["resource_pools"] if row["gpu_index"] == "0")
        self.assertFalse(gpu["gpu_available"])
        self.assertTrue(all(not row["benchmark_capabilities"] and row["state"] == "unhealthy"
                            for row in snapshot["workstations"] if row["gpu_index"] == "0"))

    def test_release_wait_keeps_target_station_and_other_gpu_available(self):
        self.legacy.delay_release.add("0")
        self.assertFalse(self.router.command(self.start())["accepted"])
        self.assertEqual(self.custom.sizes[pool("0")], 0)
        snapshot = self.router.status()
        self.assertTrue(snapshot["ready"])
        target = next(row for row in snapshot["workstations"] if row["workstation_id"] == station("0"))
        self.assertEqual(target["state"], "preparing")
        self.assertEqual(target["execution_id"], "exec-custom")
        self.assertEqual(target["benchmark_capabilities"][0]["benchmark_id"], "custom10")
        pools = {row["gpu_index"]: row for row in snapshot["resource_pools"]}
        self.assertFalse(pools["0"]["gpu_available"])
        self.assertTrue(pools["1"]["gpu_available"])
        self.assertFalse(any(c["command_type"] == "start_execution" for c in self.custom.calls))
        self.legacy.release("0")
        self.assertTrue(self.router.command(self.start())["accepted"])

    def test_false_stopped_probe_never_opens_target(self):
        self.legacy.probe_state["0"] = "unavailable"
        self.assertFalse(self.router.command(self.start())["accepted"])
        self.assertEqual(self.custom.sizes[pool("0")], 0)
        self.assertFalse(any(c["command_type"] == "start_execution" for c in self.custom.calls))
        self.legacy.probe_state["0"] = "exited"
        self.assertTrue(self.router.command(self.start())["accepted"])

    def test_pending_handoff_survives_restart_and_starts_exactly_once(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        self.restart()
        self.assertFalse(self.router.command(start)["accepted"])
        self.legacy.release("0")
        self.assertTrue(self.router.command(start)["accepted"])
        self.restart()
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(len([c for c in self.custom.calls if c["command_type"] == "start_execution"]), 1)

    def test_reconcile_pending_never_reports_absent_or_cleaned(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        row = self.reconcile([start])["executions"][0]
        self.assertFalse(row["cleaned"])
        self.assertNotEqual(row["state"], "absent")
        self.assertEqual(row["benchmark_id"], "custom10")

    def test_cancelled_pending_is_durable_and_events_acknowledge(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        stop = {**start, "command_id": "stop-pending", "command_type": "stop_execution"}
        self.assertTrue(self.router.command(stop)["accepted"])
        self.assertTrue(self.router.command(stop)["accepted"])
        events = self.router.events()
        self.assertEqual(len([e for e in events if e["event_type"] == "execution_released"]), 1)
        self.restart()
        self.legacy.release("0")
        self.assertTrue(self.router.command(start)["cancelled"])
        self.assertFalse(any(c["command_type"] == "start_execution" for c in self.custom.calls))
        row = self.reconcile([start])["executions"][0]
        self.assertEqual((row["state"], row["cleaned"]), ("absent", True))
        self.assertEqual(self.router.events(), events)
        self.router.acknowledge([e["event_id"] for e in events])
        self.assertEqual(self.router.events(), [])

    def test_cancel_after_lost_start_reply_stops_the_actual_backend(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.assertIn("exec-custom", self.custom.active)
        self.restart()
        stop = {**start, "command_id": "stop-after-timeout", "command_type": "stop_execution"}
        self.assertTrue(self.router.command(stop)["accepted"])
        self.assertNotIn("exec-custom", self.custom.active)
        self.assertTrue(any(c["command_type"] == "stop_execution" for c in self.custom.calls))

    def test_started_event_recovers_lost_start_reply_without_replaying_command(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.custom.outbox.append({**start["payload"], "event_id": "evt-started", "event_type": "execution_started"})
        events = self.router.events()
        self.assertEqual(events[0]["event_type"], "execution_started")
        self.restart()
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(len([c for c in self.custom.calls if c["command_type"] == "start_execution"]), 1)
        current = next(row for row in self.router.status()["workstations"] if row["workstation_id"] == station("0"))
        self.assertEqual(current["state"], "running")

    def test_finished_event_clears_uncertain_reservation_after_worker_already_exited(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.custom.finish("exec-custom")
        self.custom.outbox.append({**start["payload"], "event_id": "evt-finished", "event_type": "execution_finished"})
        self.router.events()
        self.restart()
        row = next(row for row in self.router.status()["workstations"] if row["workstation_id"] == station("0"))
        self.assertEqual(row["state"], "idle")
        self.assertNotIn("execution_id", row)
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertFalse(self.custom.active)

    def test_cancel_accepted_waits_for_real_backend_cleanup_before_release(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.custom.delay_stop.add("exec-custom")
        stop = {**start, "command_id": "stop-delayed-cleanup", "command_type": "stop_execution"}
        self.assertTrue(self.router.command(stop)["accepted"])
        self.assertIn("exec-custom", self.custom.active)
        self.assertFalse(any(row["event_type"] == "execution_released" for row in self.router.events()))
        row = self.reconcile([start])["executions"][0]
        self.assertEqual((row["state"], row["cleaned"]), ("running", False))
        visible = next(row for row in self.router.status()["workstations"] if row["workstation_id"] == station("0"))
        self.assertEqual(visible["state"], "cleaning")
        self.restart()
        self.assertTrue(self.router.command(start)["cancelled"])
        self.assertFalse(self.router.command(self.start("new-work"))["accepted"])
        self.custom.finish("exec-custom")
        self.custom.outbox.append({**start["payload"], "event_id": "evt-released", "event_type": "execution_released"})
        self.assertEqual(len(self.router.events()), 1)
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])

    def test_wrong_backend_event_cannot_confirm_uncertain_start(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.legacy.outbox.append({**start["payload"], "event_id": "wrong-backend", "event_type": "execution_started"})
        with self.assertRaises(BackendError):
            self.router.events()
        self.assertEqual(self.router.db.execute("SELECT state FROM shared_starts WHERE id='exec-custom'").fetchone()[0], "forwarding")

    def test_opposite_pending_benchmark_cannot_reverse_an_inflight_handoff(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        opposite = self.start("old-second-slot", custom=False, slot=2)
        calls = (len(self.legacy.calls), len(self.custom.calls))
        self.assertFalse(self.router.command(opposite)["accepted"])
        self.assertEqual(calls, (len(self.legacy.calls), len(self.custom.calls)))
        self.assertEqual(self.router.status()["gpu_routes"]["0"]["target"], "custom")

    def test_pending_reconcile_and_stop_reject_another_benchmark(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        wrong = deepcopy(start)
        wrong["payload"].update(LEGACY)
        with self.assertRaises(ValueError):
            self.reconcile([wrong])
        wrong.update(command_id="wrong-stop", command_type="stop_execution")
        with self.assertRaises(ValueError):
            self.router.command(wrong)
        self.assertEqual(self.router.events(), [])

    def test_uncertain_delivery_stop_rejects_wrong_namespace_without_releasing_worker(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        wrong = deepcopy(start)
        wrong.update(command_id="wrong-uncertain-stop", command_type="stop_execution")
        wrong["payload"].update(LEGACY)
        before = (len(self.legacy.calls), len(self.custom.calls))
        with self.assertRaises(ValueError):
            self.router.command(wrong)
        self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))
        self.assertIn("exec-custom", self.custom.active)
        self.assertEqual(self.router.events(), [])

    def test_forwarded_reconcile_and_stop_reject_wrong_station(self):
        start = self.start()
        self.assertTrue(self.router.command(start)["accepted"])
        wrong = deepcopy(start)
        wrong["payload"]["workstation_id"] = station("0", 2)
        with self.assertRaises(ValueError):
            self.reconcile([wrong])
        wrong.update(command_id="wrong-forwarded-stop", command_type="stop_execution")
        with self.assertRaises(ValueError):
            self.router.command(wrong)
        self.assertIn("exec-custom", self.custom.active)

    def test_unreachable_backend_does_not_hide_other_backend_events(self):
        self.legacy.available = False
        self.custom.outbox.append({"event_id": "evt-custom", "event_type": "execution_finished", **CUSTOM})
        events = self.router.events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["benchmark_id"], "custom10")
        self.router.acknowledge([events[0]["event_id"]])
        self.assertEqual(self.custom.acks, ["evt-custom"])

    def test_capacity_zero_preserves_active_execution_until_it_finishes(self):
        start = self.start()
        self.assertTrue(self.router.command(start)["accepted"])
        reply = self.configure({pool("0"): 0, pool("1"): 2}, "capacity-zero")
        self.assertIn(station("0"), reply["draining_workstations"])
        snapshot = self.router.status()
        active = next(row for row in snapshot["workstations"] if row["workstation_id"] == station("0"))
        self.assertEqual(active["execution_id"], "exec-custom")
        self.assertFalse(self.router.command(self.start("new-custom"))["accepted"])
        self.assertIn("exec-custom", self.custom.active)
        self.custom.finish("exec-custom")
        self.assertFalse(any(row["gpu_index"] == "0" for row in self.router.status()["workstations"]))

    def test_capacity_zero_preserves_pending_station_for_cancellation(self):
        self.legacy.delay_release.add("0")
        start = self.start()
        self.assertFalse(self.router.command(start)["accepted"])
        self.configure({pool("0"): 0, pool("1"): 2}, "capacity-zero-pending")
        visible = [row for row in self.router.status()["workstations"] if row["workstation_id"] == station("0")]
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0]["execution_id"], "exec-custom")
        self.assertFalse(any(c["command_type"] == "start_execution" for c in self.custom.calls))

    def test_namespace_or_station_mismatch_is_rejected_before_mutation(self):
        for field, value in (("benchmark_version", "9"), ("benchmark_id", "unknown"),
                             ("resource_pool_id", pool("1")), ("workstation_id", "other-gpu-0-ws-01"),
                             ("gpu_index", "1")):
            with self.subTest(field=field):
                start = self.start()
                start["payload"][field] = value
                before = (len(self.legacy.calls), len(self.custom.calls))
                with self.assertRaises(ValueError):
                    self.router.command(start)
                self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))

    def test_execution_and_command_identity_collisions_are_rejected(self):
        first = self.start()
        self.assertTrue(self.router.command(first)["accepted"])
        changed = deepcopy(first)
        changed["payload"]["simulation_run_id"] = "different-run"
        with self.assertRaises(ValueError):
            self.router.command(changed)
        second = self.start("different-execution", gpu="1")
        second["command_id"] = first["command_id"]
        before = (len(self.legacy.calls), len(self.custom.calls))
        with self.assertRaises(ValueError):
            self.router.command(second)
        self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))

    def test_independent_gpu_starts_and_reconcile_preserve_namespaces(self):
        custom = self.start()
        legacy = self.start("old-1", gpu="1", custom=False)
        self.assertTrue(self.router.command(custom)["accepted"])
        self.assertTrue(self.router.command(legacy)["accepted"])
        rows = {row["execution_id"]: row for row in self.reconcile([custom, legacy])["executions"]}
        self.assertEqual(rows["exec-custom"]["benchmark_id"], "custom10")
        self.assertEqual(rows["old-1"]["benchmark_id"], "robodojo")
        self.assertTrue(all(row["state"] == "running" and not row["cleaned"] for row in rows.values()))

    def test_capacity_cycle_and_restart_use_new_configuration_intents(self):
        for value, cid in ((0, "off-1"), (2, "on-1"), (0, "off-2"), (2, "on-2")):
            result = self.configure({pool("0"): value, pool("1"): 2}, cid)
            self.assertTrue(result["accepted"])
            self.assertEqual(self.legacy.sizes[pool("0")], value)
            self.assertEqual(self.router.status()["pool_sizes"][pool("0")], value)
        self.restart()
        before = (len(self.legacy.calls), len(self.custom.calls))
        self.assertTrue(self.configure({pool("0"): 2, pool("1"): 2}, "on-2")["duplicate"])
        self.assertEqual(before, (len(self.legacy.calls), len(self.custom.calls)))


if __name__ == "__main__":
    unittest.main()
