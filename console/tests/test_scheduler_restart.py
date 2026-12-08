"""Archive cleanup must not interrupt scheduler heartbeats or permit batch races."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from core.benchmark_registry import get_benchmark
from task_scheduler.service import SchedulerError, SchedulerService


class SchedulerRestartTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = SchedulerService(Path(self.temp.name) / "scheduler.sqlite3", node_timeout_s=30)
        self.service.register_policy("policy")
        self.tasks = list(get_benchmark("custom10", "0.1.0").tasks)
        self.pool = {
            "resource_pool_id": "pool", "gpu_id": "0", "memory_total_mib": 131072,
            "memory_free_mib": 120000, "memory_stable": True, "active_execution_ids": [],
        }
        self.service.workstation_pool(16)
        self.service.register_node({
            "node_id": "node", "resource_pools": [self.pool],
            "workstations": [{"workstation_id": f"node-gpu-0-ws-{index:02}", "resource_pool_id": "pool"}
                             for index in range(1, 17)],
            "metadata": {"runtime": {
                "mixed_benchmark_slots": True,
                "benchmark_capabilities": [
                    {"benchmark_id": "robodojo", "benchmark_version": "legacy", "all_tasks": True},
                    {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "task_ids": self.tasks},
                ],
                "benchmark_execution_profiles": [{
                    "benchmark_id": "custom10", "benchmark_version": "0.1.0",
                    "resident_stations": False, "worker_per_execution": True,
                }],
            }},
        })
        batch = self.service.create_batch({
            "policy_id": "policy", "benchmark_id": "custom10", "benchmark_version": "0.1.0",
            "task_plan": [{"task_name": name, "seed": 0, "layout_id": 0} for name in self.tasks],
        })
        self.batch_id = batch["batch_id"]
        self.service.stop_batch(self.batch_id)

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def _during_cleanup(self, inspect):
        entered, release, inspected = threading.Event(), threading.Event(), threading.Event()
        errors, results, transactions = [], [], []

        def cleanup():
            transactions.append(self.service._db.in_transaction)
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test cleanup was not released")

        def restart():
            try:
                results.append(self.service.restart_batch(
                    self.batch_id, overwrite_existing=True, delete_artifacts=cleanup))
            except Exception as exc:
                errors.append(exc)

        def probe():
            try:
                inspect()
            except Exception as exc:
                errors.append(exc)
            finally:
                inspected.set()

        worker = threading.Thread(target=restart, daemon=True)
        reader = threading.Thread(target=probe, daemon=True)
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            reader.start()
            self.assertTrue(inspected.wait(3), "scheduler requests blocked behind archive cleanup")
        finally:
            release.set()
            worker.join(3)
            if reader.ident is not None:
                reader.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(reader.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(transactions, [False])
        return results[0]

    def test_slow_overwrite_keeps_heartbeat_reads_and_other_batches_live(self):
        observed = []
        before = self.service.get_batch(self.batch_id)

        def inspect():
            heartbeat = self.service.heartbeat("node", {"resource_pools": [self.pool]})
            observed.append(heartbeat)
            self.assertEqual(self.service.get_node("node")["state"], "online")
            current = self.service.get_batch(self.batch_id)
            self.assertEqual(current["state"], "stopped")
            self.assertEqual(current["item_counts"], before["item_counts"])
            self.assertEqual(len(self.service.list_batches()), 1)
            self.assertEqual(len(self.service.workstation_pool()["slots"]), 16)
            other = self.service.create_batch({
                "policy_id": "policy", "task_plan": [{"task_name": "stack_blocks", "seed": 0}],
            })
            running = self.service.start_batch(other["batch_id"])
            self.assertEqual(running["item_counts"], {"assigned": 1})

        result = self._during_cleanup(inspect)
        self.assertEqual(len(observed), 1)
        self.assertEqual(result["item_counts"], {"assigned": 10})
        self.assertEqual(self.service.get_node("node")["state"], "online")
        self.assertTrue(all(item["attempt_number"] == 1 for item in result["items"]))
        commands = self.service.poll_commands("node", timeout_s=0)
        self.assertEqual(sum(command["payload"].get("batch_id") == self.batch_id for command in commands), 10)

    def test_same_batch_mutations_are_rejected_until_cleanup_completes(self):
        item_id = self.service.get_batch(self.batch_id)["items"][0]["item_id"]
        unexpected_cleanup = []

        def inspect():
            operations = [
                lambda: self.service.start_batch(self.batch_id),
                lambda: self.service.stop_batch(self.batch_id),
                lambda: self.service.resume_batch(self.batch_id),
                lambda: self.service.restart_batch(self.batch_id),
                lambda: self.service.retry_item(self.batch_id, item_id),
                lambda: self.service.cancel_batch(self.batch_id),
                lambda: self.service.request_assignment(self.batch_id, {
                    "item_id": item_id, "workstation_id": "node-gpu-0-ws-01"}),
                lambda: self.service.delete_batch(self.batch_id,
                    delete_artifacts=lambda: unexpected_cleanup.append(True)),
                lambda: self.service.delete_result_artifacts(self.batch_id, item_id,
                    lambda: unexpected_cleanup.append(True)),
                self.service.clear_batch_records,
            ]
            for operation in operations:
                with self.assertRaises(SchedulerError) as raised:
                    operation()
                self.assertEqual(raised.exception.code, "batch_maintenance")
                self.assertEqual(raised.exception.status, 409)
            self.assertEqual(unexpected_cleanup, [])

        self.assertEqual(self._during_cleanup(inspect)["item_counts"], {"assigned": 10})

    def test_cleanup_failure_preserves_state_and_releases_batch_fence(self):
        before = self.service.get_batch(self.batch_id)
        with self.assertRaisesRegex(OSError, "archive unavailable"):
            self.service.restart_batch(self.batch_id, overwrite_existing=True,
                delete_artifacts=lambda: (_ for _ in ()).throw(OSError("archive unavailable")))
        self.assertEqual(self.service.get_batch(self.batch_id), before)
        self.assertEqual(self.service.poll_commands("node", timeout_s=0), [])
        self.assertEqual(self.service.restart_batch(self.batch_id)["item_counts"], {"assigned": 10})

    def test_dispatch_failure_rolls_back_queued_items_and_releases_batch_fence(self):
        before = self.service.get_batch(self.batch_id)
        removed = []
        with patch.object(self.service, "_dispatch_locked", side_effect=RuntimeError("dispatch error")):
            with self.assertRaisesRegex(RuntimeError, "dispatch error"):
                self.service.restart_batch(self.batch_id, overwrite_existing=True,
                    delete_artifacts=lambda: removed.append(True))
        self.assertEqual(removed, [True])
        self.assertEqual(self.service.get_batch(self.batch_id), before)
        self.assertEqual(self.service.restart_batch(self.batch_id)["item_counts"], {"assigned": 10})


if __name__ == "__main__":
    unittest.main()
