from __future__ import annotations

import logging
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
