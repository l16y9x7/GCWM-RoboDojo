from __future__ import annotations

import urllib.error
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from sim_node.tunnel import TunnelSupervisor


class TunnelSupervisorTests(unittest.TestCase):
    def test_checks_each_local_forward_listener(self):
        tunnel = TunnelSupervisor.__new__(TunnelSupervisor)
        tunnel.config = SimpleNamespace(tunnel_forwards=(
            (25542, "127.0.0.1", 25560),
            (25551, "127.0.0.1", 25551),
            (25053, "127.0.0.1", 50053),
        ))

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def connect(address, timeout):
            if address[1] == 25551:
                raise OSError("local listener missing")
            return Connection()

        with patch("sim_node.tunnel.socket.create_connection", side_effect=connect):
            self.assertEqual(tunnel._missing_forward_ports(), [25551])

    def test_remote_failures_must_repeat_before_restarting_ssh(self):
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
            for expected in (True, True, False):
                tunnel._last_probe_at = 0.0
                self.assertEqual(tunnel.ensure_running(), expected)
            stop.assert_called_once()
            retry.assert_called_once()
            self.assertEqual(tunnel._probe_failures, 0)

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
