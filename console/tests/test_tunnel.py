from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
