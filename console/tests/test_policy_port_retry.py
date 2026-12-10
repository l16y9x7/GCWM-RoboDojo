import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from policy_xpolicylab.src.instance_manager import (
    PolicyInstanceManager, PolicyLaunchError, PolicyLaunchSpec,
)


@unittest.skipUnless(sys.platform.startswith("linux"), "production process groups and /proc")
class PortRetryTests(unittest.TestCase):
    def setUp(self):
        self.manager = PolicyInstanceManager()
        self.addCleanup(self.manager.close)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "shared.log"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]

    def start(self, code, count=5):
        return self.manager.start("test", PolicyLaunchSpec(
            command=(sys.executable, "-c", code, "{policy_port}"),
            port=self.port, port_count=count, log_path=str(self.log),
            ready_timeout_s=5, poll_interval_s=0.02,
        ))

    def test_foreign_listener_wins_race_but_is_never_returned_or_stopped(self):
        select = self.manager._select_port
        with socket.socket() as foreign:
            def steal_first_port(spec, attempted):
                port = select(spec, attempted)
                if not attempted:
                    foreign.bind(("127.0.0.1", port))
                    foreign.listen()
                return port

            with patch.object(self.manager, "_select_port", steal_first_port):
                instance = self.start(f"""
import subprocess, sys, time
if int(sys.argv[1]) == {self.port}:
    time.sleep(30)
else:
    subprocess.run([sys.executable, '-m', 'http.server', sys.argv[1], '--bind', '127.0.0.1'])
""")
            self.assertNotEqual(instance.port, self.port)
            self.assertEqual(instance.state.value, "ready")
            self.manager.stop(instance.policy_instance_id)
            with socket.create_connection(foreign.getsockname(), timeout=1):
                pass

    def test_transient_collision_retries_are_bounded_and_release_ports(self):
        with self.assertRaises(PolicyLaunchError) as caught:
            self.start("""
import sys
print(f"OSError: [Errno 98] error while attempting to bind on address ('127.0.0.1', {sys.argv[1]}): address already in use")
sys.exit(1)
""")
        self.assertEqual(caught.exception.instance.error["code"], "port_collision")
        self.assertEqual(len({item.port for item in self.manager.list()}), 3)
        self.assertFalse(self.manager._reserved_ports)

    def test_stale_or_other_port_error_does_not_retry_broken_policy(self):
        self.log.write_text(f"address already in use: {self.port}\n")
        with self.assertRaises(PolicyLaunchError) as caught:
            self.start("print('address already in use: 1'); raise ImportError('bad policy')")
        self.assertEqual(caught.exception.instance.error["code"], "process_exit")
        self.assertEqual(len(self.manager.list()), 1)
