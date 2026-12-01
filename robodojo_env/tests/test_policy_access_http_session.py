from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

from src.eval_client.policy_access_client import PolicyAccessModelClient


class _State:
    requests = []
    action_number = 0


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/v1/policy-sessions/session-1":
            self._json(200, {"identity": {
                "batch_id": "batch-1", "item_id": "item-1", "execution_id": "exec-1",
                "simulation_run_id": "sim-1", "policy_id": "policy-1",
                "policy_instance_id": "instance-1", "policy_session_id": "session-1",
                "node_id": "node-1", "resource_pool_id": "node-1-gpu-2",
                "workstation_id": "ws-1",
            }})
            return
        if self.path.partition("?")[0] == "/v1/policy-sessions/session-1/actions":
            _State.action_number += 1
            identity = _State.requests[-1][1]["identity"]
            if _State.action_number == 1:
                self._json(200, {"identity": identity, "action_type": "joint", "action": {"arm": [0.1]}})
            else:
                self._json(200, {"identity": identity, "action_type": "joint_chunk", "action": {"actions": [{"arm": [0.2]}]}})
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        _State.requests.append((self.path, body))
        if self.path.endswith("/end"):
            self._json(200, {"state": "finished"})
        else:
            self._json(202, {"accepted": True})

    def _json(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class _TensorLike:
    def tolist(self):
        return [[1.0, 2.0]]


class PolicyAccessModelClientTests(unittest.TestCase):
    def setUp(self):
        _State.requests = []
        _State.action_number = 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = PolicyAccessModelClient(
            f"http://127.0.0.1:{self.server.server_port}", "session-1", "node-token",
        )

    def tearDown(self):
        self.client.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_preserves_model_client_calls_and_identity_bound_queue(self):
        self.assertEqual(self.client.call(func_name="reset"), {"status": "ready"})
        self.client.call(func_name="update_obs", obs={"state": _TensorLike()})
        self.assertEqual(self.client.call(func_name="get_action"), [{"arm": [0.1]}])
        self.client.call(func_name="update_obs", obs={"state": {"joint": [3.0]}})
        self.assertEqual(self.client.call(func_name="get_action"), [{"arm": [0.2]}])
        self.assertEqual(self.client.call(func_name="trial_end", result={"success": True}), "finished")
        observation = _State.requests[0][1]
        self.assertEqual(observation["identity"]["policy_session_id"], "session-1")
        self.assertEqual(observation["sequence"], 1)
        self.assertEqual(observation["observation"]["state"], [[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
