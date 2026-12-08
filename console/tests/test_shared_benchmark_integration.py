"""Real scheduler and node agent against the router's draining backend fixtures."""
from copy import deepcopy
import importlib.util
import logging
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CustomBenchmark/src"))
fixture_spec = importlib.util.spec_from_file_location(
    "custom_shared_backend_fixture", ROOT / "CustomBenchmark/tests/test_shared_router.py")
fixture_module = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixture_module)
SharedBackend = fixture_module.SharedBackend
NODE, GPUS = fixture_module.NODE, fixture_module.GPUS

from custom_benchmark.services.router import BackendError, RouterConfig
from custom_benchmark.services.shared_router import SharedRouterService
from sim_node.agent import SimNodeAgent
from sim_node.config import SimNodeConfig
from sim_node.http_client import HttpApiError
from sim_node.journal import NodeJournal
from sim_node.resource_probe import GPUReading
from task_scheduler.service import SchedulerService


class SchedulerBridge:
    def __init__(self, service):
        self.service = service
        self.beats = []

    def register(self, payload, **_):
        return self.service.register_node(payload)

    def heartbeat(self, node_id, payload, **_):
        self.beats.append(deepcopy(payload))
        return self.service.heartbeat(node_id, payload)

    def workstation_config(self, node_id):
        return self.service.workstation_pool_config(node_id)

    def event(self, node_id, payload):
        return self.service.node_event(node_id, payload)


class RouterBridge:
    def __init__(self, router):
        self.router = router

    def status(self):
        return self.router.status()

    def command(self, command):
        try:
            return self.router.command(command)
        except (BackendError, ValueError) as exc:
            raise HttpApiError(str(exc)) from exc

    def poll_events(self):
        return self.router.events()

    def acknowledge_events(self, ids):
        self.router.acknowledge(ids)


class StableGPUProbe:
    def sample(self, indices):
        return tuple(GPUReading(f"GPU-integration-{gpu}", gpu, 32768, 8768, 24000, 0, "2026-12-08T00:00:00Z")
                     for gpu in indices)

    def sample_processes(self, gpu_ids):
        return ()


class NoTunnel:
    def stop(self):
        pass


class SharedBenchmarkIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.scheduler = SchedulerService(str(base / "scheduler.sqlite3"), node_timeout_s=120)
        self.scheduler.register_policy("test-policy")
        self.scheduler.workstation_pool(1)
        self.legacy, self.custom = SharedBackend(), SharedBackend(custom=True)
        self.router = SharedRouterService(RouterConfig(NODE, base / "router.sqlite3", enabled=True, shared_gpus=GPUS),
                                          self.legacy, self.custom)
        self.router.command({"node_id": NODE, "command_id": "initial-config", "command_type": "configure_workstations",
                             "payload": {"workstations_per_gpu": 1, "revision": "initial"}})
        config = SimNodeConfig.from_env({"SIM_NODE_ID": NODE, "SIM_NODE_GPU_INDICES": ",".join(GPUS),
            "SIM_NODE_STATE_PATH": str(base / "node.sqlite3"), "SIM_NODE_TUNNEL_ENABLED": "false"})
        self.journal = NodeJournal(config.state_path)
        self.bridge = SchedulerBridge(self.scheduler)
        logger = logging.getLogger("shared-integration-" + str(id(self)))
        logger.addHandler(logging.NullHandler())
        self.agent = SimNodeAgent(config, logger=logger, scheduler=self.bridge, runtime=RouterBridge(self.router),
            gpu_probe=StableGPUProbe(), tunnel=NoTunnel(), journal=self.journal)
        for _ in range(config.memory_stable_samples):
            self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()

    def tearDown(self):
        self.journal.close()
        self.router.close()
        self.scheduler.close()
        self.temp.cleanup()

    def start(self, custom=True, count=1):
        payload = {"policy_id": "test-policy", "task_plan": [{
            "task_name": "arrange_tableware_relations" if custom else "stack_blocks",
            "seed": 0, "layout_id": 0, "repeat_count": count}]}
        if custom:
            payload.update(benchmark_id="custom10", benchmark_version="0.1.0")
        created = self.scheduler.create_batch(payload)
        return self.scheduler.start_batch(created["batch_id"])

    def refresh(self):
        self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._heartbeat()

    def test_gpu_zero_handoff_does_not_take_other_gpu_or_node_offline(self):
        self.legacy.delay_release.add("0")
        batch = self.start(count=2)
        commands = self.scheduler.poll_commands(NODE, 0)
        self.assertEqual({c["payload"]["resource_pool_id"] for c in commands},
                         {f"{NODE}-gpu-0", f"{NODE}-gpu-1"})
        for command in commands:
            self.agent._dispatch_command(command)
        self.agent._flush_outbox()
        self.refresh()
        self.assertEqual(self.scheduler.get_node(NODE)["state"], "online")
        pools = {p["resource_pool_id"]: p for p in self.bridge.beats[-1]["resource_pools"]}
        self.assertFalse(pools[f"{NODE}-gpu-0"]["gpu_available"])
        self.assertTrue(pools[f"{NODE}-gpu-1"]["gpu_available"])
        pending = next(c for c in commands if c["payload"]["resource_pool_id"].endswith("-0"))
        self.assertEqual(self.journal.command(pending["command_id"])["state"], "waiting_runtime")
        self.assertEqual(len(self.custom.active), 1)
        self.assertEqual(self.start(custom=False)["items"][0]["state"], "queued")
        self.legacy.release("0")
        self.refresh()
        self.agent._dispatch_command(pending)
        self.agent._flush_outbox()
        self.assertEqual(len(self.custom.active), 2)
        self.assertEqual(self.journal.command(pending["command_id"])["state"], "accepted")
        self.assertEqual({i["benchmark_id"] for i in self.scheduler.get_batch(batch["batch_id"])["items"]}, {"custom10"})

    def test_logical_process_identity_survives_backend_events(self):
        batch = self.start()
        command = self.scheduler.poll_commands(NODE, 0)[0]
        self.agent._dispatch_command(command)
        self.agent._flush_outbox()
        identity = self.custom.active[command["payload"]["execution_id"]]
        self.assertTrue(identity["process_id"].startswith("benchmark-router-gpu-"))
        self.custom.outbox.append({**identity, "event_id": "real-start-event", "event_type": "execution_started"})
        self.agent._poll_runtime_events()
        self.agent._flush_outbox()
        item = self.scheduler.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual(item["state"], "running")
        self.assertEqual(item["process_id"], command["payload"]["process_id"])
        self.assertEqual(self.journal.pending(), [])

    def test_default_capacity_and_expanded_router_maps_converge(self):
        # Scheduler returns only overrides, router reports every effective pool.
        self.assertEqual(self.scheduler.workstation_pool_config(NODE)["pool_sizes"], {})
        self.agent._sync_workstation_capacity()
        revision = self.scheduler.workstation_pool_config(NODE)["revision"]
        self.assertEqual(self.agent._capacity_revision, revision)
        self.refresh()
        before = len(self.legacy.calls) + len(self.custom.calls)
        self.agent._sync_workstation_capacity()
        self.assertEqual(len(self.legacy.calls) + len(self.custom.calls), before)


if __name__ == "__main__":
    unittest.main()
