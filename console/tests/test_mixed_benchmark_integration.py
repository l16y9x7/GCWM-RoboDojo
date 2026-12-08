"""Scheduler -> node -> mixed router contracts, with no GPU or policy service."""
from copy import deepcopy
import importlib.util
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_shared_benchmark_integration as shared_fixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CustomBenchmark/tests"))
spec = importlib.util.spec_from_file_location("mixed_backend_integration_fixture",
                                             ROOT / "CustomBenchmark/tests/test_mixed_router.py")
mixed_fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed_fixture)

from custom_benchmark.services.mixed_router import MixedRouterService
from custom_benchmark.services.router import RouterConfig
from custom_benchmark.services.runtime import event_envelope
from sim_node.agent import SimNodeAgent
from sim_node.config import SimNodeConfig
from sim_node.journal import NodeJournal
from sim_node.resource_probe import GPUReading
from task_scheduler.service import SchedulerService

NODE, GPUS = mixed_fixture.NODE, mixed_fixture.GPUS
POOL = mixed_fixture.pool("0")


class AdjustableProbe:
    def __init__(self):
        self.free = 32000

    def sample(self, indices):
        return tuple(GPUReading(f"GPU-integration-{gpu}", gpu, 32768, 32768 - self.free,
                                self.free, 0, "2026-12-08T00:00:00Z") for gpu in indices)

    def sample_processes(self, gpu_ids):
        return ()


class MixedBenchmarkIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.scheduler = SchedulerService(base / "scheduler.sqlite3", node_timeout_s=120)
        self.scheduler.register_policy("test-policy")
        self.scheduler.workstation_pool(5)
        self.legacy, self.custom = mixed_fixture.MixedBackend(), mixed_fixture.MixedBackend(custom=True)
        self.router = MixedRouterService(RouterConfig(NODE, base / "router.sqlite3", enabled=True, shared_gpus=GPUS),
                                         self.legacy, self.custom)
        self.router.command({"node_id": NODE, "command_id": "mixed-initial", "command_type": "configure_workstations",
                             "payload": {"workstations_per_gpu": 5, "pool_sizes": {mixed_fixture.pool("1"): 0},
                                         "revision": "mixed-initial"}})
        config = SimNodeConfig.from_env({"SIM_NODE_ID": NODE, "SIM_NODE_GPU_INDICES": ",".join(GPUS),
            "SIM_NODE_STATE_PATH": str(base / "node.sqlite3"), "SIM_NODE_TUNNEL_ENABLED": "false"})
        self.journal = NodeJournal(config.state_path)
        self.bridge = shared_fixture.SchedulerBridge(self.scheduler)
        self.probe = AdjustableProbe()
        logger = logging.getLogger("mixed-integration-" + str(id(self)))
        logger.addHandler(logging.NullHandler())
        self.agent = SimNodeAgent(config, logger=logger, scheduler=self.bridge,
            runtime=shared_fixture.RouterBridge(self.router), gpu_probe=self.probe,
            tunnel=shared_fixture.NoTunnel(), journal=self.journal)
        self.sample()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        self.scheduler.workstation_pool(0, mixed_fixture.pool("1"))
        self.agent._sync_workstation_capacity()
        self.refresh()

    def tearDown(self):
        self.journal.close()
        self.router.close()
        self.scheduler.close()
        self.temp.cleanup()

    start = shared_fixture.SharedBenchmarkIntegrationTests.start

    def sample(self):
        for _ in range(self.agent.config.memory_stable_samples):
            self.agent._sample_host()

    def refresh(self):
        self.sample()
        self.agent._refresh_runtime(force=True)
        self.agent._heartbeat()

    def dispatch(self):
        commands = self.scheduler.poll_commands(NODE, 0)
        for command in commands:
            self.agent._dispatch_command(command)
            if command["command_type"] == "start_execution":
                backend = self.custom if command["payload"]["benchmark_id"] == "custom10" else self.legacy
                backend.active[command["payload"]["execution_id"]]["state"] = "preparing"
        self.agent._flush_outbox()
        return commands

    def emit(self, command, name):
        payload = command["payload"]
        backend = self.custom if payload["benchmark_id"] == "custom10" else self.legacy
        if name == "execution_started":
            backend.active[payload["execution_id"]]["state"] = "running"
        backend.outbox.append({**deepcopy(payload), "command_id": command["command_id"],
            "event_id": command["command_id"] + "-" + name, "event_type": name,
            "memory_free_mib": self.probe.free, "final_state": "stopped" if name == "execution_released" else None})
        self.agent._poll_runtime_events()
        self.agent._flush_outbox()
        self.assertEqual(self.journal.pending(), [])

    def pool(self):
        return self.scheduler._db.execute("SELECT * FROM pools WHERE resource_pool_id=?", (POOL,)).fetchone()

    def test_same_gpu_mixed_wave_uses_five_unique_slots_and_no_backend_handoff(self):
        custom = self.start(count=2)
        legacy = self.start(custom=False, count=3)
        commands = self.dispatch()
        self.assertEqual(len(commands), 5)
        self.assertEqual(len(self.custom.actual_starts), 2)
        self.assertEqual(len(self.legacy.actual_starts), 3)
        self.assertEqual({c["payload"]["resource_pool_id"] for c in commands}, {POOL})
        self.assertEqual(len({c["payload"]["workstation_id"] for c in commands}), 5)
        self.assertEqual({c["payload"]["process_id"] for c in commands}, {"benchmark-router-gpu-0"})
        self.assertEqual([c["payload"]["target_wave_size"] for c in commands if c["payload"]["benchmark_id"] == "custom10"], [1, 1])
        self.assertEqual([c["payload"]["target_wave_size"] for c in commands if c["payload"]["benchmark_id"] == "robodojo"], [3, 3, 3])
        for command in commands:
            self.emit(command, "execution_started")
        self.refresh()
        snapshot = self.router.status()
        self.assertEqual(len(snapshot["workstations"]), 5)
        self.assertTrue(snapshot["mixed_benchmark_slots"])
        self.assertEqual(self.custom.sizes[POOL], 5)
        self.assertEqual(self.legacy.sizes[POOL], 5)
        self.assertEqual(set(json.loads(self.pool()["active_json"])),
                         {c["payload"]["execution_id"] for c in commands})
        for batch in (custom, legacy):
            self.assertEqual({i["state"] for i in self.scheduler.get_batch(batch["batch_id"])["items"]}, {"running"})
        self.assertEqual(self.start()["items"][0]["state"], "queued")

    def test_custom_each_reserves_memory_even_with_same_task_seed_and_legacy_warm(self):
        self.probe.free = 8192 + 2 * 4096
        self.refresh()
        legacy = self.start(custom=False)
        custom = self.start(count=3)
        self.assertEqual(legacy["items"][0]["state"], "assigned")
        self.assertEqual([i["state"] for i in custom["items"]], ["assigned", "assigned", "queued"])
        self.assertEqual(custom["items"][2]["blocked_reason"], "gpu_safety_reserve")
        commands = self.dispatch()
        legacy_command = next(c for c in commands if c["payload"]["benchmark_id"] == "robodojo")
        self.emit(legacy_command, "execution_started")
        self.refresh()
        self.emit(legacy_command, "resource_stable")
        self.assertFalse(self.pool()["memory_stable"])
        self.assertIn(self.pool()["stabilizing_execution_id"], self.custom.active)
        self.assertEqual(set(json.loads(self.pool()["active_json"])), set(self.legacy.active) | set(self.custom.active))
        self.assertEqual(self.scheduler.get_batch(custom["batch_id"])["items"][2]["state"], "queued")
        custom_commands = [c for c in commands if c["payload"]["benchmark_id"] == "custom10"]
        for command in custom_commands:
            self.emit(command, "execution_started")
        self.refresh()
        # The stable NVML sample now includes both running custom containers.
        final = self.scheduler.get_batch(custom["batch_id"])["items"][2]
        self.assertEqual(final["state"], "assigned")
        self.assertNotIn(final["workstation_id"], {c["payload"]["workstation_id"] for c in commands})

    def test_stopping_custom_releases_its_slot_without_stopping_legacy(self):
        custom, legacy = self.start(), self.start(custom=False)
        commands = self.dispatch()
        for command in commands:
            self.emit(command, "execution_started")
        self.refresh()
        custom_command = next(c for c in commands if c["payload"]["benchmark_id"] == "custom10")
        legacy_command = next(c for c in commands if c["payload"]["benchmark_id"] == "robodojo")
        self.scheduler.stop_batch(custom["batch_id"])
        stops = self.dispatch()
        self.assertEqual([c["command_type"] for c in stops], ["stop_execution"])
        self.assertEqual(stops[0]["payload"]["execution_id"], custom_command["payload"]["execution_id"])
        self.emit(custom_command, "execution_stopped")
        self.emit(custom_command, "execution_released")
        self.refresh()
        self.assertEqual(self.scheduler.get_batch(custom["batch_id"])["state"], "stopped")
        self.assertEqual(self.scheduler.get_batch(legacy["batch_id"])["items"][0]["state"], "running")
        self.assertIn(legacy_command["payload"]["execution_id"], self.legacy.active)
        self.assertFalse(any(c["command_type"] == "stop_execution" for c in self.legacy.calls))
        self.assertNotIn(custom_command["payload"]["execution_id"], json.loads(self.pool()["active_json"]))
        self.assertEqual(len(self.router.status()["workstations"]), 5)

    def test_unmapped_pool_execution_survives_router_node_scheduler_heartbeat(self):
        self.legacy.pool_orphans["0"] = ["unmapped-legacy-execution"]
        self.refresh()
        self.assertIn("unmapped-legacy-execution", json.loads(self.pool()["active_json"]))
        snapshot = self.router.status()
        self.assertFalse(any(row.get("execution_id") == "unmapped-legacy-execution" for row in snapshot["workstations"]))
        self.assertEqual(self.start()["items"][0]["state"], "queued")
        self.assertEqual(self.custom.actual_starts, [])

    def test_actual_custom_release_without_telemetry_uses_node_gpu_sample(self):
        custom, legacy = self.start(), self.start(custom=False)
        commands = self.dispatch()
        for command in commands:
            self.emit(command, "execution_started")
        self.refresh()
        command = next(c for c in commands if c["payload"]["benchmark_id"] == "custom10")
        self.emit(command, "execution_stopped")
        # Production CustomBenchmark cleanup emits this envelope without host
        # memory; synthetic fixtures must not silently add the missing field.
        event = event_envelope("execution_released", command["payload"], owner_node_id=NODE,
                               final_state="stopped")
        self.assertNotIn("memory_free_mib", event)
        self.custom.active.pop(command["payload"]["execution_id"])
        self.custom.outbox.append(event)
        self.agent._poll_runtime_events()
        self.probe.free = 25000  # The earlier heartbeat is deliberately stale.
        with patch.object(self.probe, "sample", wraps=self.probe.sample) as sample:
            self.agent._flush_outbox()
        sample.assert_called_once_with(("0",))
        self.assertEqual(self.journal.pending(), [])
        self.assertEqual(self.journal._db.execute("SELECT COUNT(*) FROM dead_letter_events").fetchone()[0], 0)
        assignment = self.scheduler._db.execute("SELECT state FROM assignments WHERE execution_id=?",
                                                (command["payload"]["execution_id"],)).fetchone()
        self.assertEqual(assignment["state"], "released")
        self.assertEqual(self.pool()["memory_free_mib"], 25000)
        self.assertEqual(self.scheduler.get_batch(legacy["batch_id"])["items"][0]["state"], "running")
        self.assertEqual(len(self.legacy.active), 1)

    def test_cancelling_undelivered_custom_preserves_other_accepted_execution_barrier(self):
        legacy = self.start(custom=False)
        custom = self.start()
        self.assertEqual(custom["items"][0]["state"], "assigned")
        # A bounded command poll delivers legacy first; custom is still pending
        # at the scheduler when the user cancels that batch.
        with patch("task_scheduler.service.MAX_COMMANDS_PER_POLL", 1):
            commands = self.dispatch()
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0]["payload"]["benchmark_id"], "robodojo")
        self.emit(commands[0], "execution_preparing")
        self.scheduler.stop_batch(custom["batch_id"])
        self.assertFalse(self.pool()["memory_stable"])
        self.assertEqual(self.pool()["stabilizing_execution_id"], legacy["items"][0]["execution_id"])
        self.assertEqual(self.custom.actual_starts, [])
        self.assertEqual(self.scheduler.get_batch(legacy["batch_id"])["items"][0]["state"], "preparing")


if __name__ == "__main__":
    unittest.main()
