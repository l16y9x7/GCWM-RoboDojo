"""Capacity retries must never resurrect a superseded GPU admission limit."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from custom_benchmark.services.mixed_router import MixedRouterService
from custom_benchmark.services.router import BackendError, RouterConfig
from test_mixed_router import MixedBackend
from test_shared_router import GPUS, NODE, pool


class CapacityBackend(MixedBackend):
    """Keep status reachable while capacity application is temporarily failing."""

    def __init__(self, custom=False):
        super().__init__(custom=custom)
        self.fail_capacity = False
        self.capacity_attempts = []

    def command(self, command):
        if command["command_type"] == "configure_workstations":
            self.capacity_attempts.append(deepcopy(command))
            if self.fail_capacity:
                raise BackendError("capacity endpoint temporarily unavailable")
        return super().command(command)


class MixedCapacityOrderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config = RouterConfig(NODE, Path(self.temp.name) / "router.sqlite3",
                                   enabled=True, shared_gpus=GPUS)
        self.legacy = CapacityBackend()
        self.custom = CapacityBackend(custom=True)
        self.router = MixedRouterService(self.config, self.legacy, self.custom)
        self.assertTrue(self.router.command(self.capacity("initial", 2))["accepted"])

    def tearDown(self):
        self.router.close()
        self.temp.cleanup()

    @staticmethod
    def capacity(command_id, size):
        return {
            "node_id": NODE, "command_id": command_id,
            "command_type": "configure_workstations",
            "payload": {"workstations_per_gpu": size,
                        "pool_sizes": {pool(gpu): size for gpu in GPUS},
                        "revision": command_id},
        }

    def restart(self):
        self.router.close()
        self.router = MixedRouterService(self.config, self.legacy, self.custom)

    def pending_capacity(self, backend):
        row = self.router.db.execute(
            "SELECT command FROM mixed_capacity_ops WHERE backend=?", (backend,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def assert_sizes(self, size):
        expected = {pool(gpu): size for gpu in GPUS}
        self.assertEqual(self.router.status()["pool_sizes"], expected)
        self.assertEqual(self.legacy.sizes, expected)
        self.assertEqual(self.custom.sizes, expected)

    def fail_old_then_complete_new(self):
        old, new = self.capacity("partly-applied-old", 1), self.capacity("new-intent", 3)
        self.custom.fail_capacity = True
        self.assertFalse(self.router.command(old)["accepted"])
        self.assertEqual(self.legacy.sizes, old["payload"]["pool_sizes"])
        self.assertEqual(self.custom.sizes, self.capacity("initial", 2)["payload"]["pool_sizes"])
        self.custom.fail_capacity = False
        self.assertTrue(self.router.command(new)["accepted"])
        return old, new

    def test_partial_failed_old_configuration_cannot_override_new_success(self):
        old, _ = self.fail_old_then_complete_new()
        before = (len(self.legacy.capacity_attempts), len(self.custom.capacity_attempts))
        reply = self.router.command(old)
        self.assertFalse(reply["accepted"])
        self.assertIn("superseded", reply.get("message", "").lower())
        self.assertEqual(before, (len(self.legacy.capacity_attempts), len(self.custom.capacity_attempts)))
        self.assert_sizes(3)

    def test_superseded_failed_request_remains_fenced_after_router_restart(self):
        old, new = self.fail_old_then_complete_new()
        self.restart()
        self.assertFalse(self.router.command(old)["accepted"])
        self.assertTrue(self.router.command(new)["accepted"])
        self.assert_sizes(3)

    def test_pending_repair_for_old_intent_is_not_replayed_after_new_intent_and_restart(self):
        old, new = self.capacity("old-needs-repair", 1), self.capacity("new-needs-repair", 3)
        self.custom.fail_capacity = True
        self.assertFalse(self.router.command(old)["accepted"])
        self.router.status()
        pending_old = self.pending_capacity("custom")
        self.assertIsNotNone(pending_old)
        self.assertEqual(pending_old["payload"], old["payload"])

        # The old repair is durable, but it has not taken effect. A newer console
        # configuration must replace that intent even while this backend fails.
        self.assertFalse(self.router.command(new)["accepted"])
        before = len(self.custom.capacity_attempts)
        self.restart()
        self.custom.fail_capacity = False
        self.assert_sizes(3)
        restored = self.custom.capacity_attempts[before:]
        self.assertTrue(restored)
        self.assertTrue(all(row["payload"] == new["payload"] for row in restored))
        self.assertTrue(all(row["command_id"] != pending_old["command_id"] for row in restored))
        self.assertIsNone(self.pending_capacity("custom"))

        stable_attempts = (len(self.legacy.capacity_attempts), len(self.custom.capacity_attempts))
        for _ in range(3):
            self.assert_sizes(3)
        self.assertEqual(stable_attempts, (len(self.legacy.capacity_attempts), len(self.custom.capacity_attempts)))
        self.assertFalse(self.router.command(old)["accepted"])
        self.assert_sizes(3)

    def test_current_repair_reuses_id_across_restart_and_stops_after_observed_confirmation(self):
        command = self.capacity("current-needs-repair", 1)
        self.custom.fail_capacity = True
        self.assertFalse(self.router.command(command)["accepted"])
        self.router.status()
        pending = self.pending_capacity("custom")
        self.assertIsNotNone(pending)
        self.restart()
        before = len(self.custom.capacity_attempts)
        self.router.status()
        self.assertEqual(self.pending_capacity("custom"), pending)
        self.assertEqual(self.custom.capacity_attempts[before:][0]["command_id"], pending["command_id"])

        self.custom.fail_capacity = False
        self.assert_sizes(1)
        self.assertIsNone(self.pending_capacity("custom"))
        attempts = len(self.custom.capacity_attempts)
        self.restart()
        for _ in range(3):
            self.assert_sizes(1)
        self.assertEqual(len(self.custom.capacity_attempts), attempts)


if __name__ == "__main__":
    unittest.main()
