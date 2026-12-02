from __future__ import annotations

import urllib.error
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from sim_node.tunnel import TunnelSupervisor


class TunnelSupervisorTests(unittest.TestCase):
    def test_waits_for_forward_listeners_after_ssh_process_starts(self):
        tunnel = TunnelSupervisor.__new__(TunnelSupervisor)
        tunnel.config = SimpleNamespace(
            tunnel_enabled=True,
            tunnel_port=22,
            tunnel_key=None,
            tunnel_forwards=((25542, "127.0.0.1", 25560),),
            tunnel_target="skylar@211-host",
        )
        tunnel.logger = MagicMock()
        tunnel.process = None
        tunnel._backoff_s = 1.0
        tunnel._retry_at = 0.0
        tunnel._probe_failures = 0
        tunnel._last_probe_at = 0.0
        process = MagicMock()
        process.poll.return_value = None
        with (patch("sim_node.tunnel.subprocess.Popen", return_value=process) as popen,
              patch.object(tunnel, "_missing_forward_ports", side_effect=[[25542], []]),
              patch("sim_node.tunnel.time.sleep"),
              patch("sim_node.tunnel.time.monotonic", return_value=0.0)):
            self.assertTrue(tunnel.ensure_running())

        self.assertIn("ConnectTimeout=10", popen.call_args.args[0])

    def test_checks_each_local_forward_listener(self):
        tunnel = TunnelSupervisor.__new__(TunnelSupervisor)
        tunnel.config = SimpleNamespace(tunnel_forwards=(
            (25542, "127.0.0.1", 25560),
            (25053, "127.0.0.1", 50053),
        ))

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def connect(address, timeout):
            if address[1] == 25053:
                raise OSError("local listener missing")
            return Connection()

        with patch("sim_node.tunnel.socket.create_connection", side_effect=connect):
            self.assertEqual(tunnel._missing_forward_ports(), [25053])

    def test_scheduler_health_failures_do_not_restart_ssh(self):
        tunnel = TunnelSupervisor.__new__(TunnelSupervisor)
        tunnel.config = SimpleNamespace(
            tunnel_enabled=True,
            tunnel_forwards=((25542, "127.0.0.1", 25560),),
            scheduler_url="http://127.0.0.1:25542",
            scheduler_token="token",
        )
        tunnel.logger = MagicMock()
        tunnel.process = MagicMock()
        tunnel.process.poll.return_value = None
        tunnel._backoff_s = 1.0
        tunnel._retry_at = 0.0
        tunnel._last_probe_at = 0.0
        tunnel._probe_failures = 0
        tunnel._probe_interval_s = 5.0
        tunnel._probe_failure_threshold = 3

        with (patch.object(tunnel, "_missing_forward_ports", return_value=[]),
              patch.object(tunnel, "_scheduler_reachable", return_value=False),
              patch.object(tunnel, "_stop_process") as stop,
              patch.object(tunnel, "_schedule_retry") as retry,
              patch("sim_node.tunnel.time.monotonic", return_value=10.0)):
            for _ in range(4):
                tunnel._last_probe_at = 0.0
                self.assertTrue(tunnel.ensure_running())
            stop.assert_not_called()
            retry.assert_not_called()
            self.assertEqual(tunnel._probe_failures, 1)

    def test_http_error_still_proves_scheduler_forward_is_reachable(self):
        tunnel = TunnelSupervisor.__new__(TunnelSupervisor)
        tunnel.config = SimpleNamespace(
            scheduler_url="http://127.0.0.1:25542", scheduler_token="token",
        )
        error = urllib.error.HTTPError(
            "http://127.0.0.1:25542/health", 401, "unauthorized", {}, None,
        )
        with patch("sim_node.tunnel.urllib.request.urlopen", side_effect=error) as urlopen:
            self.assertTrue(tunnel._scheduler_reachable())
        self.assertEqual(urlopen.call_args.args[0].get_header("Authorization"), "Bearer token")


if __name__ == "__main__":
    unittest.main()
