import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from core.models import ExecutionIdentity, PolicyDefinition, PolicyInstance, PolicyInstanceState
from policy_xpolicylab.src.access_service import PolicyAccessError, PolicyAccessService


class ConnectIsolationTests(unittest.TestCase):
    def test_stalled_handshake_does_not_block_other_station_or_reuse_its_instance(self):
        manager = Mock()
        manager.list.return_value = [
            PolicyInstance(f"i{n}", "p", PolicyInstanceState.READY, host="127.0.0.1", port=28800+n)
            for n in range(2)
        ]
        service = PolicyAccessService(instance_manager=manager)
        service.register_policy(PolicyDefinition("p", "p", "model:Model", "package:p"))
        entered, release = threading.Event(), threading.Event()

        def connect(identity, config):
            if identity.workstation_id == "slow":
                entered.set()
                release.wait(5)
                raise ConnectionError("handshake failed")
            return Mock()

        def start(station):
            return service.create_session("p", ExecutionIdentity(
                simulation_run_id=station, workstation_id=station, policy_session_id=station))

        with patch("policy_xpolicylab.src.access_service.XPolicyLabClient", side_effect=connect):
            with ThreadPoolExecutor(max_workers=2) as pool:
                slow = pool.submit(start, "slow")
                try:
                    self.assertTrue(entered.wait(2))
                    fast = pool.submit(start, "fast").result(timeout=2)
                    self.assertEqual(fast.policy_instance_id, "i1")
                    self.assertEqual(service.get_session("fast").state.value, "ready")
                finally:
                    release.set()
                with self.assertRaisesRegex(PolicyAccessError, "28800"):
                    slow.result(timeout=2)
        manager.stop.assert_called_once_with("i0", timeout_s=1.0)
        self.assertEqual(service.get_session("fast").state.value, "ready")
        service.close()
