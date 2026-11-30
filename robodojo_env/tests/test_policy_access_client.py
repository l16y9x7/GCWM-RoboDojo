from __future__ import annotations

from io import BytesIO
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

import numpy as np

from src.eval_client.policy_access_client import PolicyAccessModelClient


class PolicyAccessModelClientTests(unittest.TestCase):
    def client(self):
        client = PolicyAccessModelClient.__new__(PolicyAccessModelClient)
        client.identity = {
            "policy_session_id": "session-1",
            "execution_id": "exec-1",
            "simulation_run_id": "sim-1",
            "workstation_id": "ws-1",
        }
        client.closed = False
        client.timeout_s = 1
        client.token = ""
        client.session_id = "session-1"
        client.sequence = 0
        return client

    def test_initial_session_request_can_log_before_identity_is_bound(self):
        response = MagicMock()
        response.status = 200
        response.read.return_value = (
            b'{"identity":{"policy_session_id":"session-1",'
            b'"execution_id":"exec-1","simulation_run_id":"sim-1",'
            b'"workstation_id":"ws-1"}}'
        )
        response.__enter__.return_value = response
        with patch("urllib.request.urlopen", return_value=response):
            client = PolicyAccessModelClient("http://policy", "session-1")

        self.assertEqual(client.identity["policy_session_id"], "session-1")

    def test_get_action_rejects_response_for_another_session(self):
        client = self.client()
        other_identity = {**client.identity, "workstation_id": "ws-2", "policy_session_id": "session-2"}
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": other_identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }):
            with self.assertRaisesRegex(RuntimeError, "different policy_session_id"):
                client.call("get_action")

    def test_get_action_returns_action_when_identity_matches(self):
        client = self.client()
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": client.identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }):
            self.assertEqual(client.call("get_action"), [{"arm": [0.0]}])

    def test_get_action_uses_extended_bounded_poll_window(self):
        client = self.client()
        client.timeout_s = 300
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": client.identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }) as request:
            client.call("get_action")

        self.assertEqual(
            request.call_args.args[1],
            "/v1/policy-sessions/session-1/actions?timeout_s=300",
        )
        self.assertEqual(request.call_args.kwargs["request_timeout_s"], 310)

    def test_policy_done_preserves_single_environment_empty_action_contract(self):
        client = self.client()
        with patch.object(client, "_request", return_value={
            "kind": "policy_done", "policy_session_id": "session-1",
        }):
            self.assertEqual(client.call("get_action"), [])

    def test_update_observation_uses_its_bound_session_identity(self):
        client = self.client()
        with patch.object(client, "_request", return_value={}) as request:
            client.call("update_obs", obs={"state": {}})

        method, path, body = request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/policy-sessions/session-1/observations"))
        self.assertEqual(body["identity"], client.identity)

    def test_update_observation_sends_compressed_half_size_head_image_only(self):
        client = self.client()
        head = np.full((480, 640, 3), 127, dtype=np.uint8)
        observation = {
            "vision": {
                "cam_head": {"color": head},
                "cam_left_wrist": {"color": np.zeros((480, 640, 3), dtype=np.uint8)},
                "cam_right_wrist": {"color": np.zeros((480, 640, 3), dtype=np.uint8)},
            },
        }
        with patch.object(client, "_request", return_value={}) as request:
            client.call("update_obs", obs=observation)

        sent_observation = request.call_args.args[2]["observation"]
        self.assertEqual(set(sent_observation["vision"]), {"cam_head"})
        encoded = bytes(sent_observation["vision"]["cam_head"]["color"])
        self.assertTrue(encoded.startswith(b"\xff\xd8"))
        self.assertLess(len(encoded), 240 * 320 * 3 // 10)
        self.assertEqual(observation["vision"]["cam_head"]["color"].shape, (480, 640, 3))
        self.assertIn("cam_left_wrist", observation["vision"])

    def test_http_conflict_preserves_policy_access_error_body(self):
        client = self.client()
        client.base_url = "http://policy"
        error = urllib.error.HTTPError(
            "http://policy/v1/policy-sessions/session-1/observations",
            409,
            "Conflict",
            {},
            BytesIO(b'{"error":{"code":"policy_session_conflict","message":"session is terminal"}}'),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 409.*session is terminal"):
                client._request("POST", "/v1/policy-sessions/session-1/observations", {})


if __name__ == "__main__":
    unittest.main()
