from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from src.eval_client.wave_model_client import WaveModelClient


class FakePolicyClient:
    def __init__(self, base_url, session_id, token):
        self.identity = {
            "policy_session_id": session_id,
            "execution_id": f"exec-{session_id}",
            "simulation_run_id": f"sim-{session_id}",
            "workstation_id": f"ws-{session_id}",
        }
        self.calls = []
        self.closed = False

    def call(self, func_name, *args, **kwargs):
        self.calls.append((func_name, args, kwargs))
        return self.identity["policy_session_id"]

    def close(self):
        self.closed = True


def item(session_id):
    return {
        "policy_session_id": session_id,
        "execution_id": f"exec-{session_id}",
        "simulation_run_id": f"sim-{session_id}",
        "workstation_id": f"ws-{session_id}",
    }


class WaveModelClientTests(unittest.TestCase):
    def test_env_index_routes_to_matching_unique_session(self):
        with patch("src.eval_client.wave_model_client.PolicyAccessModelClient", FakePolicyClient):
            client = WaveModelClient("http://policy", [item("s1"), item("s2")], "token")

        self.assertEqual(client.call("update_obs", obs={"x": 1}, env_idx=0), "s1")
        self.assertEqual(client.call("update_obs", obs={"x": 2}, env_idx=1), "s2")
        self.assertEqual(client.clients[0].calls[0][2]["obs"], {"x": 1})
        self.assertEqual(client.clients[1].calls[0][2]["obs"], {"x": 2})

    def test_duplicate_session_is_rejected_before_clients_are_created(self):
        factory = Mock(side_effect=FakePolicyClient)
        with patch("src.eval_client.wave_model_client.PolicyAccessModelClient", factory):
            with self.assertRaisesRegex(ValueError, "must be unique"):
                WaveModelClient("http://policy", [item("same"), item("same")])

        factory.assert_not_called()

    def test_manifest_identity_mismatch_closes_client_and_fails(self):
        wrong_item = {**item("s1"), "workstation_id": "ws-other"}
        with patch("src.eval_client.wave_model_client.PolicyAccessModelClient", FakePolicyClient):
            with self.assertRaisesRegex(RuntimeError, "identity mismatch for workstation_id"):
                WaveModelClient("http://policy", [wrong_item])


if __name__ == "__main__":
    unittest.main()
