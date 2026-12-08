from __future__ import annotations

import logging
import copy
import tempfile
import threading
import unittest
from unittest.mock import patch
from pathlib import Path

from core.models import utc_now
from sim_node.agent import SimNodeAgent
from sim_node.config import SimNodeConfig
from sim_node.http_client import HttpApiError
from sim_node.journal import NodeJournal
from sim_node.resource_probe import GPUReading


class FakeScheduler:
    def __init__(self):
        self.registrations = []
        self.heartbeats = []
        self.events = []
        self.event_errors = {}
        self.event_responses = {}
        self.event_entered = threading.Event()
        self.event_gate = None
        self.heartbeat_received = threading.Event()

    def register(self, payload, *, timeout_s=None):
        self.registrations.append(payload)
        return {"node_id": payload["node_id"], "state": payload["state"]}

    def heartbeat(self, node_id, payload, *, timeout_s=None):
        self.heartbeats.append((node_id, payload))
        self.heartbeat_received.set()
        return {"node_id": node_id, "state": payload["state"]}

    def event(self, node_id, payload):
        self.events.append((node_id, payload))
        self.event_entered.set()
        if self.event_gate is not None:
            self.event_gate.wait(timeout=2)
        error = self.event_errors.get(payload["event_id"])
        if error:
            raise error
        return self.event_responses.get(payload["event_id"], {"accepted": True})

    def poll_commands(self, node_id, timeout_s):
        return []


class FakeRuntime:
    def __init__(self, *, ready=True):
        self.ready = ready
        self.commands = []
        self.events = []
        self.acked_events = []

    def status(self):
        return {
            "ready": self.ready,
            "processes": [
                {"process_id": f"proc-{gpu}", "gpu_index": gpu, "state": "running"}
                for gpu in ("2", "3")
            ],
            "resource_pools": [{"gpu_id": "GPU-2", "memory_stable": True}],
            "workstations": [
                {"workstation_id": f"test-node-gpu-{gpu}-ws-01", "gpu_index": gpu,
                 "process_id": f"proc-{gpu}", "state": "idle" if self.ready else "error"}
                for gpu in ("2", "3")
            ],
        }

    def command(self, payload):
        self.commands.append(payload)
        if payload["command_type"] == "reconcile_node":
            return {"executions": []}
        return {"accepted": True}

    def poll_events(self):
        result, self.events = self.events, []
        return result

    def acknowledge_events(self, event_ids):
        self.acked_events.extend(event_ids)


class FakeProbe:
    def sample(self, indices):
        return tuple(
            GPUReading(f"GPU-{index}", index, 81920, 10000, 71820, 5, "2026-11-19T00:00:00.000Z")
            for index in indices
        )

    def sample_processes(self, gpu_ids):
        return ()


class MissingProbe:
    def sample(self, indices):
        return ()


class FakeTunnel:
    def ensure_running(self):
        return True

    def stop(self):
        pass


class SimNodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = SimNodeConfig.from_env({
            "SIM_NODE_ID": "test-node", "SIM_NODE_GPU_INDICES": "2,3",
            "SIM_NODE_STATE_PATH": str(Path(self.temp.name) / "node.sqlite3"),
            "SIM_NODE_TUNNEL_ENABLED": "false",
        })
        self.scheduler = FakeScheduler()
        self.runtime = FakeRuntime()
        self.logger = logging.getLogger(f"sim-node-test-{id(self)}")
        self.logger.addHandler(logging.NullHandler())
        self.journal = NodeJournal(self.config.state_path)
        self.agent = SimNodeAgent(
            self.config, logger=self.logger, scheduler=self.scheduler,
            runtime=self.runtime, gpu_probe=FakeProbe(), tunnel=FakeTunnel(), journal=self.journal,
        )

    def tearDown(self):
        self.journal.close()
        self.temp.cleanup()

    def test_reclaim_heartbeat_forwards_once_and_waits_for_new_samples(self):
        agent = self.agent
        agent._refresh_runtime(force=True)
        for _ in range(self.config.memory_stable_samples):
            agent._sample_host()
        hint = {"resource_pool_id": "test-node-gpu-2", "generation": "resident_" + "a" * 32,
                "reserve_mib": 8192}
        self.scheduler.heartbeat = lambda *a, **kw: {"reclaim_idle_worker": hint}
        with patch("sim_node.agent.threading.Thread") as thread:
            agent._heartbeat()
            agent._heartbeat()
            thread.return_value.start.assert_called_once()
            self.assertEqual([p["memory_stable"] for p in agent._snapshot_payload()[0]], [False, True])
            thread.call_args.kwargs["target"](*thread.call_args.kwargs["args"])
        self.assertEqual(self.runtime.commands[-1]["payload"], hint)
        self.assertEqual(self.runtime.commands[-1]["command_type"], "reclaim_idle_worker")
        for _ in range(self.config.memory_stable_samples):
            agent._sample_host()
        self.assertFalse(agent._snapshot_payload()[0][0]["memory_stable"])
        agent._refresh_runtime(force=True)
        self.assertTrue(agent._snapshot_payload()[0][0]["memory_stable"])

    def test_default_gpu_configuration_uses_gpu_3_only(self):
        config = SimNodeConfig.from_env({
            "SIM_NODE_ID": "test-node",
            "SIM_NODE_TUNNEL_ENABLED": "false",
        })

        self.assertEqual(config.gpu_indices, ("3",))

    def test_capacity_cycle_does_not_replay_an_earlier_configuration_response(self):
        desired = {"workstations_per_gpu": 5, "revision": "zero", "pool_sizes": {
            "test-node-gpu-2": 5, "test-node-gpu-3": 0}}
        actual = self.runtime.status()
        cache = {}
        calls = []
        self.scheduler.workstation_config = lambda node_id: copy.deepcopy(desired)
        self.runtime.status = lambda: copy.deepcopy(actual)

        def configure(command):
            calls.append(copy.deepcopy(command))
            key = command["command_id"]
            if key not in cache:
                actual.update(copy.deepcopy(command["payload"]))
                cache[key] = {"accepted": True, "pool_sizes": copy.deepcopy(actual["pool_sizes"])}
            return copy.deepcopy(cache[key])

        self.runtime.command = configure
        for size in (0, 1, 0):
            desired["pool_sizes"]["test-node-gpu-3"] = size
            desired["revision"] = "one" if size else "zero"
            self.agent._refresh_runtime(force=True)
            self.agent._sync_workstation_capacity()
            self.agent._refresh_runtime(force=True)
            self.agent._sync_workstation_capacity()
            self.assertEqual(actual["pool_sizes"]["test-node-gpu-3"], size)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len({command["command_id"] for command in calls}), 3)
        self.assertEqual(calls[0]["payload"], calls[2]["payload"])

    def test_capacity_timeout_retries_the_same_operation_id(self):
        desired = {"workstations_per_gpu": 5, "revision": "five", "pool_sizes": {"test-node-gpu-2": 5}}
        actual = self.runtime.status()
        calls = []
        self.scheduler.workstation_config = lambda node_id: copy.deepcopy(desired)
        self.runtime.status = lambda: copy.deepcopy(actual)

        def configure(command):
            calls.append(copy.deepcopy(command))
            actual.update(copy.deepcopy(command["payload"]))
            if len(calls) == 1:
                raise HttpApiError("response lost after application")
            return {"accepted": True, "pool_sizes": copy.deepcopy(actual["pool_sizes"])}

        self.runtime.command = configure
        self.agent._refresh_runtime(force=True)
        self.agent._sync_workstation_capacity()
        self.agent._sync_workstation_capacity()
        self.assertEqual(calls[0], calls[1])
        self.agent._refresh_runtime(force=True)
        self.agent._sync_workstation_capacity()
        self.assertEqual(len(calls), 2)

    def test_capacity_sync_accepts_effective_maps_and_sparse_overrides(self):
        desired = {"workstations_per_gpu": 3, "revision": "mixed", "pool_sizes": {"test-node-gpu-2": 1}}
        actual = self.runtime.status()
        calls = []
        self.scheduler.workstation_config = lambda node_id: copy.deepcopy(desired)
        self.runtime.status = lambda: copy.deepcopy(actual)

        def configure(command):
            calls.append(copy.deepcopy(command))
            default = command["payload"]["workstations_per_gpu"]
            effective = {f"test-node-gpu-{gpu}": command["payload"].get("pool_sizes", {}).get(f"test-node-gpu-{gpu}", default)
                         for gpu in ("2", "3")}
            actual.update(workstations_per_gpu=default, pool_sizes=effective)
            return {"accepted": True, "workstations_per_gpu": default, "pool_sizes": effective}

        self.runtime.command = configure
        for overrides, revision in (({"test-node-gpu-2": 1}, "mixed"), ({}, "defaults")):
            desired.update(pool_sizes=overrides, revision=revision)
            self.agent._refresh_runtime(force=True)
            self.agent._sync_workstation_capacity()
            self.assertEqual(self.agent._capacity_revision, revision)
            self.agent._refresh_runtime(force=True)
            count = len(calls)
            self.agent._sync_workstation_capacity()
            self.assertEqual(len(calls), count)
        self.assertEqual(actual["pool_sizes"], {"test-node-gpu-2": 3, "test-node-gpu-3": 3})

    def test_registers_online_only_when_runtime_and_all_gpus_are_ready(self):
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        registration = self.scheduler.registrations[0]
        self.assertEqual(registration["state"], "online")
        self.assertEqual(len(registration["resource_pools"]), 2)
        self.assertEqual([item["state"] for item in registration["workstations"]], ["idle", "idle"])
        self.assertEqual([item["memory_stable"] for item in registration["resource_pools"]], [False, False])

    def test_runtime_gpu_index_matches_nvidia_uuid_in_heartbeat(self):
        status = self.runtime.status()
        status["resource_pools"] = [{"gpu_index": "2", "gpu_id": "host-gpu-2", "gpu_available": False}]
        self.runtime.status = lambda: status
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._heartbeat()
        pools = self.scheduler.heartbeats[-1][1]["resource_pools"]
        self.assertEqual([(p["gpu_id"], p["gpu_available"]) for p in pools],
                         [("GPU-2", False), ("GPU-3", True)])

    def test_gpu_memory_stability_requires_consecutive_samples(self):
        self.agent._sample_host()
        self.assertEqual(self.agent._gpu_stable["2"], False)
        self.agent._sample_host()
        self.assertEqual(self.agent._gpu_stable["2"], False)
        self.agent._sample_host()
        self.assertEqual(self.agent._gpu_stable["2"], True)

    def test_heartbeat_preserves_pool_and_station_execution_union_per_gpu(self):
        status = self.runtime.status()
        status["resource_pools"] = [
            {"gpu_index": "2", "active_execution_ids": ["pool-only-2", "station-2", "pool-only-2"]},
            {"gpu_id": "GPU-3", "active_execution_ids": ["pool-only-3"]},
        ]
        status["workstations"][0].update(state="running", execution_id="station-2")
        status["workstations"][1].update(state="running", execution_id="station-3")
        self.runtime.status = lambda: status
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._heartbeat()
        pools = self.scheduler.heartbeats[-1][1]["resource_pools"]
        self.assertEqual(pools[0]["active_execution_ids"], ["pool-only-2", "station-2"])
        self.assertEqual(pools[1]["active_execution_ids"], ["pool-only-3", "station-3"])

    def test_invalid_pool_execution_collection_does_not_expand_string_characters(self):
        status = self.runtime.status()
        status["resource_pools"][0]["active_execution_ids"] = "not-an-array"
        status["workstations"][0].update(state="running", execution_id="station-2")
        self.runtime.status = lambda: status
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.assertEqual(self.agent._snapshot_payload()[0][0]["active_execution_ids"], ["station-2"])

    def test_gpu_memory_stability_rejects_slow_drift_across_window(self):
        class DriftingProbe:
            values = iter((10000, 10200, 10400))

            def sample(self, indices):
                free = next(self.values)
                return tuple(
                    GPUReading(f"GPU-{index}", index, 81920, 81920 - free, free, 5,
                               "2026-11-19T00:00:00.000Z")
                    for index in indices
                )

        agent = SimNodeAgent(
            self.config, logger=self.logger, scheduler=self.scheduler, runtime=self.runtime,
            gpu_probe=DriftingProbe(), tunnel=FakeTunnel(), journal=self.journal,
        )
        for _ in range(3):
            agent._sample_host()
        self.assertFalse(agent._gpu_stable["2"])

    def test_resource_snapshot_contains_full_gpu_sample_and_time(self):
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        pools, stations = self.agent._snapshot_payload()
        self.assertIn("memory_used_mib", pools[0])
        self.assertIn("utilization_percent", pools[0])
        self.assertEqual(pools[0]["observed_at"], "2026-11-19T00:00:00.000Z")
        self.assertEqual(len(self.agent._metadata()["gpu_samples"]), 2)
        self.assertEqual(self.agent._metadata()["gpu_processes"], [])
        self.assertEqual(stations[0]["process_id"], "proc-2")
        self.assertNotIn("container_name", stations[0])

    def test_unready_runtime_registers_degraded_and_quarantines_workstations(self):
        self.runtime.ready = False
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        registration = self.scheduler.registrations[0]
        self.assertEqual(registration["state"], "degraded")
        self.assertEqual([item["state"] for item in registration["workstations"]], ["error", "error"])

    def test_runtime_process_failure_marks_node_degraded(self):
        self.runtime.status = lambda: {
            "ready": True,
            "processes": [{"process_id": "proc-2", "gpu_index": "2", "state": "running"}],
            "resource_pools": [],
            "workstations": [
                {"workstation_id": f"test-node-gpu-{gpu}-ws-01", "gpu_index": gpu,
                 "process_id": f"proc-{gpu}", "state": "idle"}
                for gpu in ("2", "3")
            ],
        }
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        self.assertEqual(self.scheduler.registrations[0]["state"], "degraded")
        stations = {item["workstation_id"]: item for item in self.scheduler.registrations[0]["workstations"]}
        self.assertEqual(stations["test-node-gpu-2-ws-01"]["state"], "idle")
        self.assertEqual(stations["test-node-gpu-3-ws-01"]["state"], "error")

    def test_unknown_runtime_process_state_is_rejected_and_node_degraded(self):
        self.runtime.status = lambda: {
            "ready": True,
            "processes": [{"process_id": "proc-2", "gpu_index": "2", "state": "booting"}],
            "resource_pools": [],
            "workstations": [],
        }
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        self.assertEqual(self.scheduler.registrations[0]["state"], "degraded")
        self.assertEqual(self.agent._runtime_error, "runtime process state is invalid")

    def test_missing_gpu_probe_registers_visible_degraded_node(self):
        agent = SimNodeAgent(
            self.config, logger=self.logger, scheduler=self.scheduler,
            runtime=self.runtime, gpu_probe=MissingProbe(), tunnel=FakeTunnel(), journal=self.journal,
        )
        agent._sample_host()
        agent._refresh_runtime(force=True)
        agent._register()
        registration = self.scheduler.registrations[0]
        self.assertEqual(registration["state"], "degraded")
        self.assertEqual(registration["resource_pools"], [])
        self.assertEqual(registration["workstations"], [])

    def test_command_forwards_original_identity_and_journals_acceptance(self):
        command = {
            "command_id": "cmd-1", "command_type": "start_execution", "node_id": "test-node",
            "created_at": "2026-11-19T00:00:00.000Z",
            "payload": {"batch_id": "batch-1", "item_id": "item-1", "task_name": "stack_blocks",
                        "execution_id": "exec-1", "simulation_run_id": "sim-1",
                        "workstation_id": "test-node-gpu-2-ws-01",
                        "resource_pool_id": "test-node-gpu-2", "gpu_id": "GPU-2",
                        "policy_id": "policy-1"},
        }
        self.agent._refresh_runtime(force=True)
        self.agent._dispatch_command(command)
        self.assertEqual(self.runtime.commands, [command])
        self.assertEqual(self.journal.command("cmd-1")["state"], "accepted")
        self.agent._flush_outbox()
        event = self.scheduler.events[0][1]
        self.assertEqual(event["event_type"], "command_accepted")
        self.assertEqual(event["execution_id"], "exec-1")
        self.assertEqual(event["simulation_run_id"], "sim-1")
        self.assertEqual(event["gpu_id"], "GPU-2")
        self.assertEqual(self.journal.pending(), [])
        self.agent._dispatch_command(command)
        self.assertEqual(len(self.runtime.commands), 1)

    def test_custom_command_requires_matching_runtime_capability_and_echoes_identity(self):
        identity = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}
        command = {
            "command_id": "cmd-custom", "command_type": "start_execution", "node_id": "test-node",
            "payload": {**identity, "batch_id": "batch-1", "item_id": "item-1",
                "task_name": "arrange_tableware_relations", "execution_id": "exec-1", "simulation_run_id": "sim-1",
                "workstation_id": "test-node-gpu-2-ws-01", "resource_pool_id": "test-node-gpu-2", "policy_id": "policy-1"},
        }
        self.agent._refresh_runtime(force=True)
        self.agent._dispatch_command(command)
        self.assertEqual(self.runtime.commands, [])
        status = self.runtime.status()
        status["benchmark_capabilities"] = [{**identity, "task_ids": ["arrange_tableware_relations"]}]
        self.runtime.status = lambda: status
        self.agent._refresh_runtime(force=True)
        command["command_id"] = "cmd-custom-capable"
        self.agent._dispatch_command(command)
        self.assertEqual(self.runtime.commands, [command])
        self.agent._flush_outbox()
        event = next(payload for _, payload in self.scheduler.events if payload["event_type"] == "command_accepted")
        for field, value in identity.items():
            self.assertEqual(event[field], value)

    def test_command_id_reuse_with_different_payload_is_rejected(self):
        command = {
            "command_id": "cmd-collision", "command_type": "start_execution", "node_id": "test-node",
            "created_at": "2026-11-19T00:00:00.000Z",
            "payload": {"batch_id": "batch-1", "item_id": "item-1", "task_name": "stack_blocks",
                        "execution_id": "exec-1", "simulation_run_id": "sim-1",
                        "workstation_id": "test-node-gpu-2-ws-01",
                        "resource_pool_id": "test-node-gpu-2", "policy_id": "policy-1"},
        }
        self.agent._refresh_runtime(force=True)
        self.agent._dispatch_command(command)
        altered = {**command, "payload": {**command["payload"], "simulation_run_id": "sim-other"}}
        self.agent._dispatch_command(altered)
        self.assertEqual(len(self.runtime.commands), 1)

    def test_command_for_other_node_or_unknown_workstation_is_not_forwarded(self):
        command = {
            "command_id": "cmd-wrong-node", "command_type": "start_execution", "node_id": "other-node",
            "payload": {"batch_id": "batch-1", "item_id": "item-1", "task_name": "stack_blocks",
                        "execution_id": "exec-1", "simulation_run_id": "sim-1",
                        "workstation_id": "test-node-gpu-2-ws-01",
                        "resource_pool_id": "test-node-gpu-2", "policy_id": "policy-1"},
        }
        self.agent._refresh_runtime(force=True)
        self.agent._dispatch_command(command)
        command["node_id"] = "test-node"
        command["command_id"] = "cmd-wrong-station"
        command["payload"]["workstation_id"] = "other-node-gpu-2-ws-01"
        self.agent._dispatch_command(command)
        self.assertEqual(self.runtime.commands, [])
        self.assertIsNone(self.journal.command("cmd-wrong-node"))
        self.assertIsNone(self.journal.command("cmd-wrong-station"))

    def test_journal_survives_agent_restart_without_replaying_accepted_command(self):
        command = {
            "command_id": "cmd-restart", "command_type": "start_execution", "node_id": "test-node",
            "created_at": "2026-11-19T00:00:00.000Z",
            "payload": {"batch_id": "batch-1", "item_id": "item-1", "task_name": "stack_blocks",
                        "execution_id": "exec-1", "simulation_run_id": "sim-1",
                        "workstation_id": "test-node-gpu-2-ws-01",
                        "resource_pool_id": "test-node-gpu-2", "policy_id": "policy-1"},
        }
        self.agent._refresh_runtime(force=True)
        self.agent._dispatch_command(command)
        pending_before_restart = self.journal.pending()
        self.journal.close()
        journal_after_restart = NodeJournal(self.config.state_path)
        restarted_agent = SimNodeAgent(
            self.config, logger=self.logger, scheduler=self.scheduler, runtime=self.runtime,
            gpu_probe=FakeProbe(), tunnel=FakeTunnel(), journal=journal_after_restart,
        )
        restarted_agent._refresh_runtime(force=True)
        restarted_agent._dispatch_command(command)
        self.assertEqual(len(self.runtime.commands), 1)
        self.assertEqual(journal_after_restart.pending(), pending_before_restart)
        journal_after_restart.close()
        self.journal = NodeJournal(self.config.state_path)

    def test_runtime_events_are_queued_and_delivered_with_same_identity(self):
        self.runtime.events = [{
            "event_id": "runtime-event-1", "event_type": "execution_started",
            "execution_id": "exec-1", "simulation_run_id": "sim-1", "workstation_id": "ws-1",
        }]
        self.agent._poll_runtime_events()
        self.agent._flush_outbox()
        forwarded = self.scheduler.events[0][1]
        self.assertEqual(forwarded["event_id"], "runtime-event-1")
        self.assertEqual(forwarded["execution_id"], "exec-1")
        self.assertEqual(self.runtime.acked_events, ["runtime-event-1"])

    def test_execution_progress_is_forwarded_with_benchmark_identity(self):
        event = {"event_id": "progress-event", "event_type": "execution_progress", "step": 12,
                 "execution_id": "exec-progress", "benchmark_id": "custom10", "benchmark_version": "0.1.0"}
        self.runtime.events = [event]
        self.agent._poll_runtime_events()
        self.agent._flush_outbox()
        forwarded = self.scheduler.events[0][1]
        self.assertEqual({key: forwarded[key] for key in event}, event)
        self.assertEqual(forwarded["node_id"], "test-node")
        self.assertEqual(self.runtime.acked_events, ["progress-event"])

    def test_custom_release_samples_its_gpu_after_cleanup_instead_of_cached_heartbeat(self):
        self.agent._sample_host()
        event = {"event_id": "custom-release", "event_type": "execution_released",
                 "execution_id": "custom-execution", "resource_pool_id": "test-node-gpu-3",
                 "benchmark_id": "custom10", "benchmark_version": "0.1.0", "final_state": "failed"}
        self.runtime.events = [event]
        self.agent._poll_runtime_events()
        fresh = GPUReading("GPU-3", "3", 81920, 21920, 60000, 0, "2026-12-08T13:00:00Z")
        with patch.object(self.agent.gpu_probe, "sample", return_value=(fresh,)) as sample:
            self.agent._flush_outbox()
        sample.assert_called_once_with(("3",))
        forwarded = self.scheduler.events[0][1]
        self.assertEqual(forwarded["memory_free_mib"], 60000)
        self.assertEqual(forwarded["observed_at"], fresh.observed_at)
        self.assertEqual({key: forwarded[key] for key in event}, event)
        self.assertNotIn("memory_free_mib", event)
        self.assertEqual(self.journal.pending(), [])

    def test_release_gpu_probe_failure_keeps_acked_event_durable_until_sample_recovers(self):
        self.runtime.events = [{"event_id": "release-retry", "event_type": "execution_released",
                                "resource_pool_id": "test-node-gpu-2"}]
        self.agent._poll_runtime_events()
        self.assertEqual(self.runtime.acked_events, ["release-retry"])
        self.agent.gpu_probe = MissingProbe()
        self.agent._flush_outbox()
        self.assertEqual(self.scheduler.events, [])
        self.assertEqual([event["event_id"] for event in self.journal.pending()], ["release-retry"])
        self.assertEqual(self.journal._db.execute("SELECT COUNT(*) FROM dead_letter_events").fetchone()[0], 0)
        self.assertGreater(self.agent._outbox_retry_at, 0)
        self.agent.gpu_probe = FakeProbe()
        self.agent._outbox_retry_at = 0
        self.agent._flush_outbox()
        self.assertEqual(self.scheduler.events[0][1]["memory_free_mib"], 71820)
        self.assertEqual(self.journal.pending(), [])

    def test_release_does_not_use_invalid_or_other_gpu_samples(self):
        event = {"event_id": "release-invalid", "event_type": "execution_released",
                 "resource_pool_id": "test-node-gpu-2"}
        self.journal.enqueue(event, utc_now())
        samples = [
            GPUReading("GPU-3", "3", 81920, 10000, 71820, 0, utc_now()),
            GPUReading("GPU-2", "2", 81920, 10000, float("nan"), 0, utc_now()),
            GPUReading("GPU-2", "2", 81920, 10000, float("inf"), 0, utc_now()),
            GPUReading("GPU-2", "2", 81920, 10000, 90000, 0, utc_now()),
        ]
        for sample in samples:
            with self.subTest(sample=sample), patch.object(self.agent.gpu_probe, "sample", return_value=(sample,)):
                self.agent._outbox_retry_at = 0
                self.agent._flush_outbox()
                self.assertEqual(self.scheduler.events, [])
                self.assertEqual(self.journal.pending(), [event])

    def test_release_with_existing_runtime_telemetry_is_preserved(self):
        event = {"event_id": "legacy-release", "event_type": "execution_released",
                 "resource_pool_id": "test-node-gpu-2", "memory_free_mib": 60000,
                 "observed_at": "2026-12-08T13:00:00Z"}
        self.journal.enqueue(event, utc_now())
        with patch.object(self.agent.gpu_probe, "sample") as sample:
            self.agent._flush_outbox()
        sample.assert_not_called()
        self.assertEqual(self.scheduler.events[0][1], event)

    def test_permanent_bad_event_is_dead_lettered_and_later_events_continue(self):
        stale = {"event_id": "stale-event", "event_type": "execution_released", "execution_id": "old"}
        current = {"event_id": "current-event", "event_type": "execution_started", "execution_id": "new"}
        self.journal.enqueue(stale, "2026-11-21T23:47:44.800Z")
        self.journal.enqueue(current, "2026-11-23T04:03:21.000Z")
        self.scheduler.event_errors["stale-event"] = HttpApiError("HTTP 409: identity mismatch", status=409)

        self.agent._flush_outbox()
        self.assertEqual([event[1]["event_id"] for event in self.scheduler.events], [
            "stale-event", "current-event",
        ])
        self.assertEqual(self.journal.pending(), [])
        row = self.journal._db.execute(
            "SELECT error FROM dead_letter_events WHERE event_id='stale-event'",
        ).fetchone()
        self.assertIn("409", row["error"])

    def test_transient_outbox_error_keeps_order_and_pending_events(self):
        first = {"event_id": "first-event", "event_type": "execution_released"}
        second = {"event_id": "second-event", "event_type": "execution_started"}
        self.journal.enqueue(first, "2026-11-21T23:47:44.800Z")
        self.journal.enqueue(second, "2026-11-23T04:03:21.000Z")
        self.scheduler.event_errors["first-event"] = HttpApiError("connection reset")

        self.agent._flush_outbox()

        self.assertEqual([event[1]["event_id"] for event in self.scheduler.events], ["first-event"])
        self.assertEqual([event["event_id"] for event in self.journal.pending()], [
            "first-event", "second-event",
        ])

    def test_heartbeat_runs_while_ordered_event_delivery_is_blocked(self):
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        self.journal.enqueue({"event_id": "slow-event", "event_type": "execution_started"}, utc_now())
        release_event = threading.Event()
        self.scheduler.event_gate = release_event
        outbox_thread = threading.Thread(target=self.agent._flush_outbox)
        outbox_thread.start()
        self.assertTrue(self.scheduler.event_entered.wait(timeout=1))

        self.agent._stop.clear()
        heartbeat_thread = threading.Thread(target=self.agent._heartbeat_loop)
        heartbeat_thread.start()
        try:
            self.assertTrue(self.scheduler.heartbeat_received.wait(timeout=1))
        finally:
            release_event.set()
            self.agent.request_stop()
            heartbeat_thread.join(timeout=2)
            outbox_thread.join(timeout=2)

        self.assertEqual(len(self.scheduler.heartbeats), 1)


if __name__ == "__main__":
    unittest.main()
