import json
import tempfile
import threading
import time
import unittest
import urllib.request

from fixtures.mock_policy_server import MockPolicyHTTPServer
from core.models import ExecutionIdentity, ObservationMessage, utc_now
from fixtures.mock_sim_node import HTTPClient, MockSimNode
from task_scheduler.http_api import create_http_server
from task_scheduler.service import SchedulerService


class PolicyMockHTTPTests(unittest.TestCase):
    def setUp(self):
        self.server = MockPolicyHTTPServer(("127.0.0.1", 0), "mock-token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Authorization": "Bearer mock-token", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            return response.status, json.loads(response.read()) if response.status != 204 else {}

    def test_http_observation_becomes_identity_bound_action(self):
        identity = ExecutionIdentity(
            batch_id="batch_mock", item_id="item_0001", execution_id="exec_mock",
            simulation_run_id="sim_mock", node_id="node_mock", workstation_id="ws_mock",
            policy_id="thin-smoke", policy_instance_id="policy_instance_mock",
            policy_session_id="policy_session_exec_mock",
        )
        self.request("POST", "/v1/mock-sessions", {"identity": identity.to_dict()})
        message = ObservationMessage(
            identity, 1, utc_now(), {"state": {
                "left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [0.0],
                "right_arm_joint_state": [0.0] * 6, "right_ee_joint_state": [0.0],
            }, "vision": {}},
        )
        status, accepted = self.request(
            "POST", f"/v1/policy-sessions/{identity.policy_session_id}/observations", message.to_dict(),
        )
        self.assertEqual(status, 202)
        self.assertTrue(accepted["accepted"])
        _status, action = self.request(
            "GET", f"/v1/policy-sessions/{identity.policy_session_id}/actions?timeout_s=0.1",
        )
        self.assertEqual(action["identity"]["simulation_run_id"], "sim_mock")
        self.assertEqual(action["identity"]["workstation_id"], "ws_mock")
        self.request("POST", f"/v1/policy-sessions/{identity.policy_session_id}/end", {"result": {"success": True}})

    def test_scheduler_assignment_runs_over_policy_http_action_queue(self):
        with tempfile.TemporaryDirectory() as temp:
            scheduler = SchedulerService(f"{temp}/scheduler.sqlite3", default_safety_reserve_mib=8192)
            scheduler_server = create_http_server("127.0.0.1", 0, scheduler, token="scheduler-token")
            scheduler_thread = threading.Thread(target=scheduler_server.serve_forever, daemon=True)
            scheduler_thread.start()
            scheduler_url = f"http://127.0.0.1:{scheduler_server.server_port}"
            scheduler_client = HTTPClient(scheduler_url, "scheduler-token")
            node = MockSimNode(
                base_url=scheduler_url, token="scheduler-token", node_id="node-e2e",
                gpus=("2",), workstations_per_gpu=1, memory_total_mib=32768,
                initial_free_mib=20000, memory_per_execution_mib=1000, duration_s=0.02,
                policy_url=self.base_url, policy_token="mock-token",
            )
            node_thread = threading.Thread(target=node.run, kwargs={"poll_timeout_s": 0.05}, daemon=True)
            node_thread.start()
            try:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    try:
                        scheduler_client.request("GET", "/v1/nodes/node-e2e")
                        break
                    except RuntimeError:
                        time.sleep(0.02)
                else:
                    self.fail("mock sim_node did not register")
                scheduler_client.request("POST", "/v1/policies", {"policy_id": "thin-smoke", "ready": True})
                batch = scheduler_client.request("POST", "/v1/batches", {
                    "policy_id": "thin-smoke", "max_concurrency": 1,
                    "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
                })
                scheduler_client.request("POST", f"/v1/batches/{batch['batch_id']}/start", {})
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    result = scheduler_client.request("GET", f"/v1/batches/{batch['batch_id']}")
                    if result["state"] == "completed":
                        break
                    time.sleep(0.02)
                else:
                    self.fail(f"mock linked run did not complete: {result}")
                self.assertEqual(result["item_counts"], {"succeeded": 1})
                self.assertEqual(len(self.server.sessions), 1)
            finally:
                node.stop()
                node_thread.join(timeout=2)
                scheduler_server.shutdown()
                scheduler_server.server_close()
                scheduler_thread.join(timeout=2)
                scheduler.close()


if __name__ == "__main__":
    unittest.main()
