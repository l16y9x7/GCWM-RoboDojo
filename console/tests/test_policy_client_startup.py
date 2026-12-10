"""Exercise the console adapter with the bundled XPolicyLab WebSocket client."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from core.models import ExecutionIdentity
from policy_xpolicylab.src.xpolicylab_client import XPolicyLabClient, XPolicyLabClientConfig


class PolicyClientStartupTests(unittest.TestCase):
    def setUp(self):
        xpl = Path(__file__).resolve().parents[2] / "robodojo_env" / "XPolicyLab"
        path = patch.object(sys, "path", [str(xpl), *sys.path])
        path.start()
        self.addCleanup(path.stop)
        try:
            from client_server.ws.protocol.client import PolicyEvalClient
        except ImportError as exc:
            self.skipTest(f"Optional XPolicyLab runtime unavailable: {exc}")
        self.protocol = PolicyEvalClient
        self.identity = ExecutionIdentity(simulation_run_id="sim_1", policy_session_id="session_1")
        self.config = XPolicyLabClientConfig("ws://127.0.0.1:25051")

    def test_refused_ready_endpoint_stops_after_short_retries(self):
        attempts = []

        async def refused(*args, **kwargs):
            attempts.append(args)
            raise ConnectionRefusedError("listener exited")

        async def no_sleep(client, seconds, label):
            self.assertLess(seconds, 1)

        with patch("websockets.connect", refused), patch.object(
            self.protocol, "_sleep_with_countdown", no_sleep
        ), self.assertRaisesRegex(ConnectionError, "listener exited"):
            XPolicyLabClient(self.identity, self.config)
        self.assertEqual(len(attempts), 3)

    def test_success_restores_session_reconnect_and_inference_limits(self):
        observed = []

        async def connect(client, *, handshake):
            self.assertTrue(handshake)
            observed.append(client)
            self.assertLess(client.config.handshake_timeout_s, 5)

        with patch.object(self.protocol, "connect", connect):
            adapter = XPolicyLabClient(self.identity, self.config)
            self.addCleanup(adapter.close)
        normal = observed[0].config
        self.assertEqual(normal.max_connect_attempts, self.config.max_connect_attempts)
        self.assertEqual(normal.connect_timeout_s, self.config.connect_timeout_s)
        self.assertEqual(normal.max_connect_seconds, self.config.max_connect_seconds)
        self.assertEqual(normal.request_timeout_s, self.config.request_timeout_s)
