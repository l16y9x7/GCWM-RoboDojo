from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import tempfile
import threading
import unittest
from pathlib import Path

from sim_node.agent import SimNodeAgent
from sim_node.config import SimNodeConfig
from sim_node.journal import NodeJournal
from sim_node.resource_probe import GPUReading
from task_scheduler.http_api import create_http_server
from task_scheduler.service import SchedulerService


class RuntimeState:
    commands: list[dict] = []
    status: dict = {}


class RuntimeHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/v1/runtime/status":
            self._json(200, RuntimeState.status)
        elif self.path.startswith("/v1/runtime/events"):
            self._json(200, {"events": []})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/runtime/commands":
            self._json(404, {"error": "not found"})
            return
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        RuntimeState.commands.append(payload)
        if payload["command_type"] == "configure_workstations":
            limits = payload["payload"]
            RuntimeState.status.update(workstations_per_gpu=limits["workstations_per_gpu"],
                                       pool_sizes=limits.get("pool_sizes", {}))
            self._json(200, {"accepted": True, "pool_sizes": RuntimeState.status["pool_sizes"]})
            return
        self._json(200, {"accepted": True})

    def _json(self, status: int, payload: dict):
        encoded = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_):
        pass


class FixedProbe:
    def sample(self, indices):
        return tuple(
            GPUReading(f"GPU-{index}", index, 81920, 10000, 71820, 5, "2026-11-19T00:00:00.000Z")
            for index in indices
        )


class NoTunnel:
    def ensure_running(self):
        return True

    def stop(self):
        pass


class SimNodeHTTPIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.scheduler_service = SchedulerService(f"{self.temp.name}/scheduler.sqlite3")
        self.scheduler_service.register_policy("policy-http")
        self.scheduler_server = create_http_server(
            "127.0.0.1", 0, self.scheduler_service, token="scheduler-secret",
        )
        self.scheduler_thread = threading.Thread(target=self.scheduler_server.serve_forever, daemon=True)
        self.scheduler_thread.start()
        self.runtime_server = ThreadingHTTPServer(("127.0.0.1", 0), RuntimeHandler)
        self.runtime_thread = threading.Thread(target=self.runtime_server.serve_forever, daemon=True)
        self.runtime_thread.start()
        RuntimeState.commands = []
        RuntimeState.status = {
            "ready": True,
            "processes": [
                {"process_id": f"proc-{gpu}", "gpu_index": gpu, "state": "running"}
                for gpu in ("2", "3")
            ],
            "resource_pools": [],
            "workstations": [
                {"workstation_id": f"http-node-gpu-{gpu}-ws-01", "gpu_index": gpu,
                 "process_id": f"proc-{gpu}", "state": "idle"}
                for gpu in ("2", "3")
            ],
        }
        self.config = SimNodeConfig.from_env({
            "SIM_NODE_ID": "http-node",
            "SIM_NODE_SCHEDULER_URL": f"http://127.0.0.1:{self.scheduler_server.server_port}",
            "SIM_NODE_SCHEDULER_TOKEN": "scheduler-secret",
            "SIM_NODE_RUNTIME_URL": f"http://127.0.0.1:{self.runtime_server.server_port}",
            "SIM_NODE_GPU_INDICES": "2,3",
            "SIM_NODE_STATE_PATH": str(Path(self.temp.name) / "sim_node.sqlite3"),
            "SIM_NODE_TUNNEL_ENABLED": "false",
        })
        self.journal = NodeJournal(self.config.state_path)
        self.agent = SimNodeAgent(
            self.config, logger=logging.getLogger("sim-node-http-test"),
            gpu_probe=FixedProbe(), tunnel=NoTunnel(), journal=self.journal,
        )

    def tearDown(self):
        self.journal.close()
        self.runtime_server.shutdown()
        self.runtime_server.server_close()
        self.scheduler_server.shutdown()
        self.scheduler_server.server_close()
        self.scheduler_service.close()
        self.temp.cleanup()

    def test_scheduler_command_crosses_real_http_apis_and_keeps_identity(self):
        for _ in range(3):
            self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        batch = self.scheduler_service.create_batch({
            "policy_id": "policy-http", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_blocks", "seed": 1}],
        })
        self.scheduler_service.start_batch(batch["batch_id"])
        commands = self.agent.scheduler.poll_commands(self.config.node_id, 0)
        self.assertEqual(len(commands), 1)
        self.agent._dispatch_command(commands[0])
        self.agent._flush_outbox()

        runtime_command = RuntimeState.commands[0]
        item = self.scheduler_service.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual(runtime_command["command_id"], commands[0]["command_id"])
        self.assertEqual(runtime_command["payload"]["item_id"], item["item_id"])
        self.assertEqual(runtime_command["payload"]["simulation_run_id"], item["simulation_run_id"])
        self.assertEqual(item["state"], "assigned")
        self.assertEqual(item["execution_id"], runtime_command["payload"]["execution_id"])

    def test_console_capacity_reaches_runtime_through_outbound_node_channel(self):
        for _ in range(3):
            self.agent._sample_host()
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        self.scheduler_service.workstation_pool(3)

        self.agent._sync_workstation_capacity()

        command = RuntimeState.commands[-1]
        self.assertEqual(command["command_type"], "configure_workstations")
        self.assertEqual(command["payload"]["workstations_per_gpu"], 3)

        self.scheduler_service.workstation_pool(5, "http-node-gpu-2")
        self.agent._sync_workstation_capacity()
        self.assertEqual(RuntimeState.commands[-1]["payload"]["pool_sizes"], {"http-node-gpu-2": 5})
        self.assertEqual(RuntimeState.commands[-1]["payload"]["workstations_per_gpu"], 3)
        self.agent._refresh_runtime(force=True)
        count = len(RuntimeState.commands)
        self.agent._sync_workstation_capacity()
        self.assertEqual(len(RuntimeState.commands), count)
        # Reapply the same configuration with a fresh operation ID after runtime
        # state loss; the backend may retain an older command-response cache.
        RuntimeState.status["pool_sizes"] = {}
        self.agent._refresh_runtime(force=True)
        self.agent._sync_workstation_capacity()
        self.assertEqual(RuntimeState.commands[-1]["payload"], RuntimeState.commands[-2]["payload"])
        self.assertNotEqual(RuntimeState.commands[-1]["command_id"], RuntimeState.commands[-2]["command_id"])
        self.assertEqual(RuntimeState.status["pool_sizes"], {"http-node-gpu-2": 5})

        for gpu in ("2", "3"):
            self.scheduler_service.workstation_pool(0, f"http-node-gpu-{gpu}")
        self.agent._sync_workstation_capacity()
        self.assertEqual(RuntimeState.status["pool_sizes"], {"http-node-gpu-2": 0, "http-node-gpu-3": 0})
        RuntimeState.status["workstations"] = []
        for process in RuntimeState.status["processes"]:
            process["state"] = "stopped"
        self.agent._refresh_runtime(force=True)
        self.agent._register()
        node = self.scheduler_service.get_node("http-node")
        self.assertEqual(node["state"], "online")
        self.assertEqual(node["workstations"], [])

if __name__ == "__main__":
    unittest.main()
