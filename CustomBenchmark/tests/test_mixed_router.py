"""No-GPU contracts for mixed benchmarks sharing a bounded logical slot pool.

Backend admission, uncertain delivery and cleanup are deliberately independent.
Only the router owns the combined slot count; a fake's capacity is not a lease.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import ast
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import uuid

from custom_benchmark.services.mixed_router import MixedRouterService
from custom_benchmark.services.router import BackendError, RouterConfig
from custom_benchmark.services.runtime import event_envelope, utc_now
from custom_benchmark.services.shared_router import SharedRouterService
from test_shared_router import CUSTOM, GPUS, LEGACY, NODE, SharedBackend, pool, station


def legacy_event(event_type, payload, **fields):
    """Run the actual legacy emit method without importing its simulator runtime."""
    source = Path(__file__).resolve().parents[2] / "robodojo_env/sim_execution/runtime.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RuntimeService")
    emit = next(node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name == "emit")
    module = ast.Module(body=[emit], type_ignores=[])
    context = {"Any": object, "uuid": uuid, "utc_now": utc_now, "LOG": logging.getLogger(__name__)}
    exec(compile(module, str(source), "exec"), context)
    events = []
    receiver = SimpleNamespace(settings=SimpleNamespace(node_id=NODE), journal=SimpleNamespace(add_event=events.append))
    context["emit"](receiver, event_type, deepcopy(payload), **fields)
    return events[0]


class MixedBackend(SharedBackend):
    def __init__(self, custom=False):
        super().__init__(custom)
        self.station_overrides = {}
        self.pool_orphans = {}
        self.reject_next_start = False
        self.actual_starts = []
        self.unclean_reconcile = set()
        self.defer_next_start = False
        self.deferred_starts = []

    def status(self):
        snapshot = super().status()
        for row in snapshot["workstations"]:
            row.update(deepcopy(self.station_overrides.get(row["workstation_id"], {})))
        for row in snapshot["resource_pools"]:
            row["active_execution_ids"].extend(self.pool_orphans.get(row["gpu_index"], []))
        return snapshot

    def command(self, command):
        if command["command_type"] == "start_execution" and self.defer_next_start:
            self.defer_next_start = False
            self.calls.append(deepcopy(command))
            self.deferred_starts.append(deepcopy(command))
            raise BackendError("request timed out while delivery is still pending")
        if command["command_type"] == "start_execution" and self.reject_next_start:
            self.reject_next_start = False
            self.calls.append(deepcopy(command))
            return {"accepted": False, "message": "backend admission is still preparing"}
        before = set(self.active)
        try:
            response = super().command(command)
            if command["command_type"] == "reconcile_node":
                for row in response["executions"]:
                    if row["execution_id"] in self.unclean_reconcile:
                        row.update(state="unknown", cleaned=False)
            return response
        finally:
            if command["command_type"] == "start_execution":
                self.actual_starts.extend(sorted(set(self.active) - before))

    def deliver_deferred_start(self):
        return self.command(self.deferred_starts.pop(0))


class MixedRouterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = RouterConfig(NODE, Path(self.temp.name) / "router.sqlite3", enabled=True, shared_gpus=GPUS)
        self.legacy, self.custom = MixedBackend(), MixedBackend(custom=True)
        self.router = MixedRouterService(self.config, self.legacy, self.custom)
        self.reconcile_sequence = 0
        self.configure()

    def tearDown(self):
        self.router.close()
        self.temp.cleanup()

    def configure(self, sizes=None, command_id="capacity-initial"):
        return self.router.command({"node_id": NODE, "command_id": command_id, "command_type": "configure_workstations",
            "payload": {"workstations_per_gpu": 2, "pool_sizes": sizes if sizes is not None else {pool(g): 2 for g in GPUS},
                        "revision": command_id}})

    def start(self, execution_id="exec-custom", gpu="0", custom=True, slot=1):
        return {"node_id": NODE, "command_id": "start-" + execution_id, "command_type": "start_execution",
            "payload": {**(CUSTOM if custom else LEGACY), "execution_id": execution_id,
                "batch_id": "batch-mixed", "item_id": "item-" + execution_id, "simulation_run_id": "sim-" + execution_id,
                "task_name": "arrange_tableware_relations" if custom else "stack_blocks", "seed": 0, "layout_id": 0,
                "policy_id": "test-policy", "node_id": NODE, "gpu_id": "GPU-" + gpu,
                "process_id": "benchmark-router-gpu-" + gpu,
                "workstation_id": station(gpu, slot), "resource_pool_id": pool(gpu)}}

    def stop(self, start, command_id=None):
        return self.router.command({**deepcopy(start), "command_id": command_id or "stop-" + start["payload"]["execution_id"],
                                    "command_type": "stop_execution"})

    def restart(self):
        self.router.close()
        self.router = MixedRouterService(self.config, self.legacy, self.custom)

    def reconcile(self, commands):
        self.reconcile_sequence += 1
        return self.router.command({"node_id": NODE, "command_id": "reconcile-" + str(self.reconcile_sequence),
            "command_type": "reconcile_node", "payload": {"executions": [command["payload"] for command in commands]}})

    def row(self, gpu="0", slot=1):
        return next(row for row in self.router.status()["workstations"] if row["workstation_id"] == station(gpu, slot))

    @staticmethod
    def starts(backend):
        return [row for row in backend.calls if row["command_type"] == "start_execution"]

    def test_idle_capacity_is_one_logical_pool_with_both_capabilities(self):
        snapshot = self.router.status()
        self.assertEqual(snapshot["routing_mode"], "mixed")
        self.assertTrue(snapshot["mixed_benchmark_slots"])
        self.assertTrue(snapshot["ready"])
        self.assertEqual(snapshot["pool_sizes"], {pool(gpu): 2 for gpu in GPUS})
        self.assertEqual(len(snapshot["workstations"]), 4)
        self.assertEqual(len({row["workstation_id"] for row in snapshot["workstations"]}), 4)
        for row in snapshot["workstations"]:
            self.assertEqual(row["state"], "idle")
            self.assertEqual({cap["benchmark_id"] for cap in row["benchmark_capabilities"]}, {"robodojo", "custom10"})

    def test_unconfigured_startup_never_changes_runtime_capacity(self):
        fresh_config = RouterConfig(NODE, Path(self.temp.name) / "fresh.sqlite3", enabled=True, shared_gpus=GPUS)
        legacy, custom = MixedBackend(), MixedBackend(custom=True)
        fresh = MixedRouterService(fresh_config, legacy, custom)
        try:
            self.assertFalse(fresh.status()["ready"])
            self.assertEqual(legacy.calls, [])
            self.assertEqual(custom.calls, [])
        finally:
            fresh.close()

    def test_disable_cannot_hide_an_active_custom_lease(self):
        self.assertTrue(self.router.command(self.start('disable-active'))['accepted'])
        disabled = RouterConfig(NODE, self.config.state_path, enabled=False, shared_gpus=GPUS)
        with self.assertRaisesRegex(ValueError, 'Drain mixed execution leases'):
            MixedRouterService(disabled, self.legacy, self.custom)
        self.assertEqual(self.row()['execution_id'], 'disable-active')

    def test_same_gpu_different_slots_run_both_benchmarks_without_gpu_handoff(self):
        commands = [self.start("legacy-one", custom=False), self.start("custom-two", slot=2)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.router.command, commands))
        self.assertTrue(all(row["accepted"] for row in results))
        self.assertEqual(self.starts(self.legacy), [commands[0]])
        self.assertEqual(self.starts(self.custom), [commands[1]])
        self.assertEqual(self.legacy.sizes[pool("0")], 2)
        self.assertEqual(self.custom.sizes[pool("0")], 2)
        snapshot = self.router.status()
        self.assertEqual(len([row for row in snapshot["workstations"] if row["gpu_index"] == "0"]), 2)
        self.assertEqual(next(row for row in snapshot["resource_pools"] if row["gpu_index"] == "0")["active_execution_ids"],
                         ["custom-two", "legacy-one"])
        self.assertEqual(self.row()["execution_id"], "legacy-one")
        self.assertEqual(self.row(slot=2)["execution_id"], "custom-two")

    def test_same_slot_race_admits_exactly_one_backend(self):
        commands = [self.start("race-custom"), self.start("race-legacy", custom=False)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.router.command, commands))
        self.assertEqual(sum(row["accepted"] is True for row in results), 1)
        self.assertEqual(len(self.legacy.active) + len(self.custom.active), 1)
        self.assertEqual(len(self.legacy.actual_starts) + len(self.custom.actual_starts), 1)

    def test_unrelated_slot_is_not_blocked_by_running_or_cleaning_execution(self):
        first = self.start("cleaning-custom")
        self.assertTrue(self.router.command(first)["accepted"])
        self.custom.delay_stop.add("cleaning-custom")
        self.assertTrue(self.stop(first)["accepted"])
        self.assertIn(self.row()["state"], {"cleaning", "stopping"})
        self.assertFalse(self.router.command(self.start("wrong-slot-owner", custom=False))["accepted"])
        self.assertTrue(self.router.command(self.start("other-slot", custom=False, slot=2))["accepted"])
        self.assertIn("cleaning-custom", self.custom.active)
        self.assertFalse(self.reconcile([first])["executions"][0]["cleaned"])

    def test_unknown_station_state_without_execution_is_not_proof_of_idle(self):
        for state in ("unknown", "unresolved", "cleaning", "unhealthy"):
            with self.subTest(state=state):
                self.legacy.station_overrides[station("0")] = {"state": state}
                self.assertFalse(self.router.command(self.start("candidate-" + state))["accepted"])
                self.assertNotEqual(self.row()["state"], "idle")
        self.assertEqual(self.custom.actual_starts, [])
        self.assertTrue(self.router.command(self.start("safe-slot", slot=2))["accepted"])

    def test_untracked_execution_is_visible_and_blocks_only_its_station(self):
        orphan = self.start("untracked-legacy", custom=False)["payload"]
        self.legacy.active[orphan["execution_id"]] = {**orphan, "state": "running"}
        self.assertFalse(self.router.command(self.start("collision"))["accepted"])
        self.assertEqual(self.row()["execution_id"], "untracked-legacy")
        self.assertTrue(self.router.command(self.start("different-slot", slot=2))["accepted"])

    def test_missing_active_row_requires_confirmed_reconcile_before_reuse(self):
        start = self.start()
        self.assertTrue(self.router.command(start)["accepted"])
        self.custom.finish("exec-custom")
        self.custom.unclean_reconcile.add("exec-custom")
        self.assertNotEqual(self.row()["state"], "idle")
        self.assertFalse(self.router.command(self.start("not-yet-safe", custom=False))["accepted"])
        self.restart()
        self.assertFalse(self.router.command(self.start("still-not-safe", custom=False))["accepted"])
        self.custom.unclean_reconcile.clear()
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])
        self.assertTrue(self.router.command(self.start("confirmed-safe", custom=False))["accepted"])

    def test_pool_occupancy_without_station_mapping_quarantines_that_gpu(self):
        self.legacy.pool_orphans["0"] = ["unknown-location"]
        self.assertFalse(self.router.command(self.start("unmapped-1"))["accepted"])
        self.assertFalse(self.router.command(self.start("unmapped-2", slot=2))["accepted"])
        self.assertTrue(all(not row["benchmark_capabilities"] for row in self.router.status()["workstations"]
                            if row["gpu_index"] == "0"))
        self.assertTrue(self.router.command(self.start("known-other-gpu", gpu="1"))["accepted"])
        self.legacy.available = False
        self.restart()
        self.assertFalse(self.router.command(self.start("unmapped-after-outage"))["accepted"])

    def test_capacity_zero_drains_both_benchmarks_without_cancelling(self):
        first, second = self.start("legacy-one", custom=False), self.start("custom-two", slot=2)
        self.assertTrue(self.router.command(first)["accepted"])
        self.assertTrue(self.router.command(second)["accepted"])
        reply = self.configure({pool("0"): 0, pool("1"): 2}, "capacity-zero")
        self.assertTrue(reply["accepted"])
        self.assertEqual(set(reply["draining_workstations"]), {station("0"), station("0", 2)})
        self.assertEqual(self.row()["execution_id"], "legacy-one")
        self.assertEqual(self.row(slot=2)["execution_id"], "custom-two")
        self.assertFalse(self.router.command(self.start("new-disabled"))["accepted"])
        self.assertFalse(any(row["command_type"] == "stop_execution" for row in self.legacy.calls + self.custom.calls))
        self.legacy.finish("legacy-one")
        self.custom.finish("custom-two")
        self.assertFalse(any(row["gpu_index"] == "0" for row in self.router.status()["workstations"]))

    def test_shrink_preserves_busy_high_slot_until_real_cleanup(self):
        start = self.start("high-slot", slot=2)
        self.assertTrue(self.router.command(start)["accepted"])
        result = self.configure({pool("0"): 1, pool("1"): 2}, "shrink")
        self.assertIn(station("0", 2), result["draining_workstations"])
        self.assertEqual(self.row(slot=2)["execution_id"], "high-slot")
        self.assertFalse(self.router.command(self.start("disabled-high", custom=False, slot=2))["accepted"])
        self.assertTrue(self.router.command(self.start("enabled-low", custom=False))["accepted"])
        self.custom.finish("high-slot")
        self.assertFalse(any(row["workstation_id"] == station("0", 2) for row in self.router.status()["workstations"]))

    def test_stop_and_reconcile_keep_original_namespace_and_slot(self):
        first, second = self.start("legacy-one", custom=False), self.start("custom-two", slot=2)
        self.router.command(first)
        self.router.command(second)
        rows = {row["execution_id"]: row for row in self.reconcile([first, second])["executions"]}
        self.assertEqual(rows["legacy-one"]["benchmark_id"], "robodojo")
        self.assertEqual(rows["custom-two"]["benchmark_id"], "custom10")
        self.assertTrue(all(row["state"] == "running" and not row["cleaned"] for row in rows.values()))
        self.assertTrue(self.stop(first)["accepted"])
        self.assertNotIn("legacy-one", self.legacy.active)
        self.assertIn("custom-two", self.custom.active)
        self.assertFalse(any(row["command_type"] == "stop_execution" for row in self.custom.calls))

    def test_wrong_namespace_or_station_cannot_stop_or_reconcile_saved_execution(self):
        start = self.start()
        self.router.command(start)
        for fields in (LEGACY, {"workstation_id": station("0", 2)}, {"simulation_run_id": "wrong-run"}):
            with self.subTest(fields=fields):
                wrong = deepcopy(start)
                wrong["payload"].update(fields)
                with self.assertRaises(ValueError):
                    self.reconcile([wrong])
                with self.assertRaises(ValueError):
                    self.stop(wrong, "wrong-stop-" + next(iter(fields)))
        self.assertIn("exec-custom", self.custom.active)

    def test_rejected_forward_is_persisted_pending_and_retried_after_restart(self):
        start = self.start()
        self.custom.reject_next_start = True
        self.assertFalse(self.router.command(start)["accepted"])
        self.restart()
        row = self.reconcile([start])["executions"][0]
        self.assertFalse(row["cleaned"])
        self.assertNotEqual(row["state"], "absent")
        self.assertFalse(self.router.command(self.start("opposite-pending", custom=False))["accepted"])
        self.assertTrue(self.router.command(self.start("other-slot", custom=False, slot=2))["accepted"])
        self.assertTrue(self.router.command(start)["accepted"])
        self.restart()
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(self.custom.actual_starts, ["exec-custom"])

    def test_pending_cancel_is_durable_and_cannot_start_after_restart(self):
        start = self.start()
        self.custom.reject_next_start = True
        self.assertFalse(self.router.command(start)["accepted"])
        self.configure({pool("0"): 0, pool("1"): 2}, "disable-pending")
        self.assertEqual(self.row()["execution_id"], "exec-custom")
        self.assertTrue(self.stop(start)["accepted"])
        self.restart()
        self.assertTrue(self.router.command(start)["cancelled"])
        self.assertEqual(self.custom.actual_starts, [])
        row = self.reconcile([start])["executions"][0]
        self.assertEqual((row["state"], row["cleaned"]), ("absent", True))
        events = self.router.events()
        self.assertEqual(len([row for row in events if row["event_type"] == "execution_released"]), 1)
        self.router.acknowledge([row["event_id"] for row in events])
        self.assertEqual(self.router.events(), [])

    def test_lost_start_reply_and_restart_never_duplicate_actual_start(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.restart()
        self.assertFalse(self.router.command(self.start("collision-after-loss", custom=False))["accepted"])
        self.assertTrue(self.router.command(start)["accepted"])
        self.restart()
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(self.custom.actual_starts, ["exec-custom"])

    def test_started_event_confirms_lost_reply_without_replaying_start(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.custom.outbox.append({**start["payload"], "event_id": "started-custom", "event_type": "execution_started"})
        self.router.events()
        self.restart()
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(len(self.starts(self.custom)), 1)

    def test_finished_event_does_not_replay_lost_start_after_worker_exits(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.custom.finish("exec-custom")
        self.custom.outbox.append({**start["payload"], "event_id": "finished-custom", "event_type": "execution_finished"})
        self.router.events()
        self.restart()
        self.assertEqual(self.row()["state"], "idle")
        self.assertTrue(self.router.command(start)["duplicate"])
        self.assertEqual(len(self.starts(self.custom)), 1)
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])

    def test_finished_event_is_not_cleanup_proof_while_worker_is_cleaning(self):
        start = self.start()
        self.assertTrue(self.router.command(start)["accepted"])
        self.custom.active["exec-custom"]["state"] = "cleaning"
        self.custom.outbox.append({**start["payload"], "event_id": "done-before-cleanup", "event_type": "execution_finished"})
        self.router.events()
        self.assertEqual(self.row()["state"], "cleaning")
        self.assertFalse(self.router.command(self.start("too-early-after-finish", custom=False))["accepted"])
        self.assertFalse(self.reconcile([start])["executions"][0]["cleaned"])

    def test_cancel_lost_reply_routes_backend_and_waits_for_cleanup(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.restart()
        self.custom.delay_stop.add("exec-custom")
        self.assertTrue(self.stop(start)["accepted"])
        self.assertFalse(any(row["command_type"] == "stop_execution" for row in self.legacy.calls))
        self.assertFalse(any(row["event_type"] == "execution_released" for row in self.router.events()))
        self.restart()
        self.assertTrue(self.router.command(start)["cancelled"])
        self.assertFalse(self.router.command(self.start("too-early", custom=False))["accepted"])
        self.custom.finish("exec-custom")
        self.custom.outbox.append({**start["payload"], "event_id": "released-custom", "event_type": "execution_released"})
        self.router.events()
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])
        self.assertTrue(self.router.command(self.start("after-cleanup", custom=False))["accepted"])

    def test_unreachable_backend_does_not_disable_known_free_slot_on_healthy_backend(self):
        self.router.status()
        self.legacy.available = False
        snapshot = self.router.status()
        self.assertTrue(snapshot["ready"])
        idle = self.row(slot=2)
        self.assertEqual({cap["benchmark_id"] for cap in idle["benchmark_capabilities"]}, {"custom10"})
        self.assertTrue(self.router.command(self.start("healthy-custom", slot=2))["accepted"])

    def test_unreachable_owned_slot_remains_quarantined_across_restart(self):
        first = self.start("lost-legacy", custom=False)
        self.assertTrue(self.router.command(first)["accepted"])
        self.router.status()
        self.legacy.available = False
        self.restart()
        self.assertEqual(self.row()["execution_id"], "lost-legacy")
        self.assertNotEqual(self.row()["state"], "idle")
        self.assertFalse(self.router.command(self.start("cannot-steal"))["accepted"])
        healthy = self.start("unaffected-slot", slot=2)
        self.assertTrue(self.router.command(healthy)["accepted"])
        rows = {row["execution_id"]: row for row in self.reconcile([first, healthy])["executions"]}
        row = rows["lost-legacy"]
        self.assertFalse(row["cleaned"])
        self.assertNotEqual(row["state"], "absent")
        self.assertEqual(rows["unaffected-slot"]["state"], "running")
        self.assertFalse(rows["unaffected-slot"]["cleaned"])

    def test_unknown_observed_slot_is_not_freed_when_its_backend_disappears(self):
        self.legacy.station_overrides[station("0")] = {"state": "unresolved", "execution_id": "untracked"}
        self.router.status()
        self.legacy.available = False
        self.restart()
        self.assertFalse(self.router.command(self.start("unknown-collision"))["accepted"])
        self.assertTrue(self.router.command(self.start("known-free", slot=2))["accepted"])

    def test_wrong_backend_event_cannot_confirm_forwarding_execution(self):
        start = self.start()
        self.custom.lose_start_reply = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.legacy.outbox.append({**start["payload"], "event_id": "wrong-source", "event_type": "execution_started"})
        with self.assertRaises(BackendError):
            self.router.events()
        self.assertFalse(self.router.command(self.start("cannot-steal-forwarding", custom=False))["accepted"])

    def test_event_ack_routes_to_both_backends_and_tolerates_partial_outage(self):
        self.legacy.outbox.append({**LEGACY, "event_id": "evt-legacy", "event_type": "execution_finished"})
        self.custom.outbox.append({**CUSTOM, "event_id": "evt-custom", "event_type": "execution_finished"})
        events = self.router.events()
        self.assertEqual({row["benchmark_id"] for row in events}, {"robodojo", "custom10"})
        self.router.acknowledge([row["event_id"] for row in events])
        self.assertEqual(self.legacy.acks, ["evt-legacy"])
        self.assertEqual(self.custom.acks, ["evt-custom"])
        self.legacy.available = False
        self.custom.outbox.append({**CUSTOM, "event_id": "evt-custom-2", "event_type": "execution_finished"})
        available = self.router.events()
        self.assertEqual(len(available), 1)
        self.assertEqual(available[0]["benchmark_id"], "custom10")
        self.router.acknowledge([available[0]["event_id"]])
        self.assertEqual(self.custom.acks, ["evt-custom", "evt-custom-2"])

    def test_command_and_execution_identity_collisions_reject_before_new_start(self):
        original = self.start()
        self.assertTrue(self.router.command(original)["accepted"])
        altered = deepcopy(original)
        altered["payload"]["simulation_run_id"] = "another-run"
        with self.assertRaises(ValueError):
            self.router.command(altered)
        another = self.start("different-id", slot=2)
        another["command_id"] = original["command_id"]
        with self.assertRaises(ValueError):
            self.router.command(another)
        self.assertEqual(self.custom.actual_starts, ["exec-custom"])

    def test_configuration_retry_is_idempotent_after_restart(self):
        self.configure({pool("0"): 1, pool("1"): 2}, "one-slot")
        self.restart()
        before = len(self.legacy.calls) + len(self.custom.calls)
        response = self.configure({pool("0"): 1, pool("1"): 2}, "one-slot")
        self.assertTrue(response["accepted"])
        self.assertTrue(response["duplicate"])
        self.assertEqual(before, len(self.legacy.calls) + len(self.custom.calls))
        self.assertEqual(len(self.router.status()["workstations"]), 3)

    def test_actual_backend_event_shapes_confirm_forwarding_with_complete_identity(self):
        for custom, slot in ((True, 1), (False, 2)):
            with self.subTest(custom=custom):
                backend = self.custom if custom else self.legacy
                start = self.start("real-custom" if custom else "real-legacy", custom=custom, slot=slot)
                start["payload"]["config_version"] = "config-1"
                backend.lose_start_reply = True
                with self.assertRaises(BackendError):
                    self.router.command(start)
                extra = {"command_id": start["command_id"], "started_at": utc_now(), "step_limit": 800}
                event = (event_envelope("execution_started", start["payload"], owner_node_id=NODE, **extra) if custom
                         else legacy_event("execution_started", start["payload"], **extra))
                self.assertNotIn("task_name", event)
                if not custom:
                    self.assertNotIn("benchmark_id", event)
                backend.outbox.append(event)
                returned = next(row for row in self.router.events() if row.get("execution_id") == start["payload"]["execution_id"])
                for key, value in event.items():
                    if key != "event_id":
                        self.assertEqual(returned[key], value, key)
                self.assertNotEqual(returned["event_id"], event["event_id"])
                self.assertTrue(self.router.command(start)["duplicate"])
                self.assertEqual(len(self.starts(backend)), 1)
                self.router.acknowledge([returned["event_id"]])
                self.assertIn(event["event_id"], backend.acks)

    def test_late_old_release_cannot_release_new_execution_in_same_slot(self):
        old = self.start("old-custom")
        self.router.command(old)
        self.custom.finish("old-custom")
        self.assertTrue(self.reconcile([old])["executions"][0]["cleaned"])
        newer = self.start("new-legacy", custom=False)
        self.assertTrue(self.router.command(newer)["accepted"])
        self.custom.outbox.append(event_envelope("execution_released", old["payload"], owner_node_id=NODE,
                                                 final_state="succeeded"))
        self.router.events()
        self.restart()
        self.router.events()
        self.assertEqual(self.row()["execution_id"], "new-legacy")
        self.assertFalse(self.reconcile([newer])["executions"][0]["cleaned"])
        self.assertFalse(self.router.command(self.start("third-owner"))["accepted"])
        self.assertEqual(self.legacy.actual_starts, ["new-legacy"])

    def test_event_with_same_benchmark_but_wrong_process_cannot_release_lease(self):
        start = self.start()
        self.router.command(start)
        event = event_envelope("execution_released", start["payload"], owner_node_id=NODE, final_state="succeeded")
        event["process_id"] = "benchmark-router-gpu-1"
        self.custom.outbox.append(event)
        with self.assertRaises((ValueError, BackendError)):
            self.router.events()
        self.assertFalse(self.router.command(self.start("cannot-steal", custom=False))["accepted"])

    def test_stop_and_reconcile_reject_same_namespace_wrong_process(self):
        start = self.start()
        self.router.command(start)
        wrong = deepcopy(start)
        wrong["payload"]["process_id"] = "benchmark-router-gpu-1"
        with self.assertRaises(ValueError):
            self.reconcile([wrong])
        with self.assertRaises(ValueError):
            self.stop(wrong, "wrong-process-stop")
        self.assertIn("exec-custom", self.custom.active)

    def test_policy_session_first_binding_is_durable_and_cannot_be_rebound(self):
        start = self.start()
        self.router.command(start)
        binding = {"policy_session_id": "session-first", "policy_instance_id": "instance-first"}
        self.custom.outbox.append(event_envelope("policy_session_bound", start["payload"], owner_node_id=NODE, **binding))
        returned = self.router.events()
        self.router.acknowledge([row["event_id"] for row in returned])
        self.restart()
        self.custom.outbox.append(event_envelope("policy_session_bound", start["payload"], owner_node_id=NODE, **binding))
        repeated = self.router.events()
        self.assertEqual(repeated[0]["policy_session_id"], "session-first")
        self.router.acknowledge([row["event_id"] for row in repeated])
        for field in binding:
            with self.subTest(field=field):
                changed = {**binding, field: "different-value"}
                self.custom.outbox.append(event_envelope("policy_session_bound", start["payload"], owner_node_id=NODE,
                                                         **changed))
                try:
                    with self.assertRaises((ValueError, BackendError)):
                        self.router.events()
                finally:
                    self.custom.outbox.clear()

    def test_bound_session_identity_applies_to_following_lifecycle_events(self):
        start = self.start()
        self.router.command(start)
        binding = {"policy_session_id": "session-first", "policy_instance_id": "instance-first"}
        self.custom.outbox.append(event_envelope("policy_session_bound", start["payload"], owner_node_id=NODE, **binding))
        returned = self.router.events()
        self.router.acknowledge([row["event_id"] for row in returned])
        self.restart()
        for field in binding:
            with self.subTest(field=field):
                wrong_payload = {**start["payload"], **binding, field: "another-session-or-instance"}
                self.custom.outbox.append(event_envelope("execution_released", wrong_payload, owner_node_id=NODE,
                                                         final_state="succeeded"))
                try:
                    with self.assertRaises((ValueError, BackendError)):
                        self.router.events()
                finally:
                    self.custom.outbox.clear()
        correct = event_envelope("execution_started", {**start["payload"], **binding}, owner_node_id=NODE)
        self.custom.outbox.append(correct)
        self.assertEqual(self.router.events()[0]["policy_session_id"], "session-first")

    def test_pending_cancel_event_pair_preserves_identity_and_ack_contract(self):
        start = self.start("pending-cancel")
        start["payload"]["config_version"] = "version-cancel"
        self.custom.reject_next_start = True
        self.assertFalse(self.router.command(start)["accepted"])
        self.assertTrue(self.stop(start, "cancel-pending-command")["accepted"])
        self.assertTrue(self.stop(start, "cancel-pending-command")["accepted"])
        self.restart()
        events = self.router.events()
        self.assertEqual({row["event_type"] for row in events},
                         {"command_accepted", "execution_stopped", "execution_released"})
        self.assertEqual(len(events), 3)
        self.assertEqual(len({row["event_id"] for row in events}), 3)
        for event in events:
            for key in ("batch_id", "item_id", "execution_id", "simulation_run_id", "node_id", "resource_pool_id",
                        "workstation_id", "process_id", "gpu_id", "policy_id", "config_version",
                        "benchmark_id", "benchmark_version"):
                self.assertEqual(event[key], start["payload"][key], key)
            self.assertTrue(event["occurred_at"])
        stopped = next(row for row in events if row["event_type"] == "execution_stopped")
        self.assertEqual(stopped["command_id"], "cancel-pending-command")
        accepted = next(row for row in events if row["event_type"] == "command_accepted")
        self.assertEqual(accepted["command_id"], "cancel-pending-command")
        released = next(row for row in events if row["event_type"] == "execution_released")
        self.assertEqual(released["final_state"], "stopped")
        self.assertEqual(self.router.events(), events)
        self.router.acknowledge([row["event_id"] for row in events])
        self.restart()
        self.assertEqual(self.router.events(), [])
        self.assertTrue(self.router.command(start)["cancelled"])
        self.assertEqual(self.custom.actual_starts, [])

    def test_first_mixed_configuration_requires_cleanup_of_shared_forwarded_execution(self):
        config = RouterConfig(NODE, Path(self.temp.name) / "switch.sqlite3", enabled=True, shared_gpus=GPUS)
        legacy, custom = MixedBackend(), MixedBackend(custom=True)
        shared = SharedRouterService(config, legacy, custom)
        configure = {"node_id": NODE, "command_id": "shared-config", "command_type": "configure_workstations",
                     "payload": {"workstations_per_gpu": 2, "pool_sizes": {pool(g): 2 for g in GPUS}, "revision": "shared"}}
        start = self.start("shared-forwarded", custom=False)
        try:
            self.assertTrue(shared.command(configure)["accepted"])
            self.assertTrue(shared.command(start)["accepted"])
        finally:
            shared.close()
        # Its status row vanished, but reconciliation explicitly cannot confirm cleanup.
        legacy.finish("shared-forwarded")
        legacy.unclean_reconcile.add("shared-forwarded")
        mixed = MixedRouterService(config, legacy, custom)
        try:
            configure.update(command_id="mixed-config")
            configure["payload"]["revision"] = "mixed"
            before = (dict(legacy.sizes), dict(custom.sizes))
            result = mixed.command(configure)
            self.assertFalse(result["accepted"])
            self.assertEqual((legacy.sizes, custom.sizes), before)
            self.assertFalse(mixed.status()["ready"])
        finally:
            mixed.close()

    def test_cancel_uncertain_delivery_waits_for_late_start_then_automatically_stops(self):
        start = self.start("delayed-delivery")
        self.custom.defer_next_start = True
        with self.assertRaises(BackendError):
            self.router.command(start)
        self.assertNotIn("delayed-delivery", self.custom.active)
        # A clean absence is only a present observation, not a cancellation tombstone.
        self.stop(start, "durable-cancel-delayed-delivery")
        self.restart()
        self.assertNotEqual(self.row()["state"], "idle")
        report = self.reconcile([start])["executions"][0]
        self.assertFalse(report["cleaned"])
        self.assertNotEqual(report["state"], "absent")
        self.assertFalse(self.router.command(self.start("cannot-reuse-during-delivery", custom=False))["accepted"])
        self.assertFalse(any(row["event_type"] == "execution_released" for row in self.router.events()))

        # Original network delivery completes later, without another router start call.
        self.custom.delay_stop.add("delayed-delivery")
        self.assertTrue(self.custom.deliver_deferred_start()["accepted"])
        self.router.status()
        stops = [row for row in self.custom.calls if row["command_type"] == "stop_execution"]
        self.assertTrue(any(row["command_id"] == "durable-cancel-delayed-delivery" for row in stops))
        self.assertEqual(self.custom.active["delayed-delivery"]["state"], "cleaning")
        self.assertFalse(self.reconcile([start])["executions"][0]["cleaned"])
        self.assertFalse(self.router.command(self.start("cannot-reuse-during-cleanup", custom=False))["accepted"])
        self.custom.finish("delayed-delivery")
        self.router.status()
        self.assertTrue(self.reconcile([start])["executions"][0]["cleaned"])
        self.assertTrue(self.router.command(self.start("after-delayed-cleanup", custom=False))["accepted"])
        self.assertEqual(self.custom.actual_starts, ["delayed-delivery"])

    def test_status_restores_only_backend_that_lost_capacity_using_fresh_operation_id(self):
        configured = {pool(gpu): 2 for gpu in GPUS}
        old_ids = {row["command_id"] for row in self.legacy.calls if row["command_type"] == "configure_workstations"}
        custom_configures = len([row for row in self.custom.calls if row["command_type"] == "configure_workstations"])
        # Keep its command cache: replaying an old capacity command cannot repair this restart.
        self.legacy.sizes = {pool(gpu): 0 for gpu in GPUS}
        self.legacy._refresh()
        snapshot = self.router.status()
        self.assertEqual(self.legacy.sizes, configured)
        self.assertEqual(self.custom.sizes, configured)
        self.assertEqual(snapshot["pool_sizes"], configured)
        self.assertEqual({row["workstation_id"] for row in snapshot["workstations"]},
                         {station(gpu, slot) for gpu in GPUS for slot in (1, 2)})
        capacity_commands = [row for row in self.legacy.calls if row["command_type"] == "configure_workstations"]
        self.assertNotIn(capacity_commands[-1]["command_id"], old_ids)
        self.assertEqual(capacity_commands[-1]["payload"]["pool_sizes"], configured)
        self.assertEqual(len([row for row in self.custom.calls if row["command_type"] == "configure_workstations"]),
                         custom_configures)
        self.restart()
        before = len(self.legacy.calls) + len(self.custom.calls)
        self.router.status()
        self.assertEqual(before, len(self.legacy.calls) + len(self.custom.calls))


if __name__ == "__main__":
    unittest.main()
