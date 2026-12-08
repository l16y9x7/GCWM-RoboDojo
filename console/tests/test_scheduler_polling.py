"""Long polls sleep until useful work arrives instead of waking one another."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from task_scheduler.service import SchedulerService


class SchedulerPollingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = SchedulerService(Path(self.temp.name) / "scheduler.sqlite3", node_timeout_s=120)
        # Keep timed node-health checks out of these command-notification tests.
        self.service._health_stop.set()
        self.service._health_thread.join(timeout=2)
        self.service.register_policy("policy")
        self.service.register_node({
            "node_id": "node", "resource_pools": [{
                "resource_pool_id": "pool", "gpu_id": "0", "memory_total_mib": 32768,
                "memory_free_mib": 24000, "memory_stable": True, "active_execution_ids": [],
            }], "workstations": [{"workstation_id": "station", "resource_pool_id": "pool"}],
            "metadata": {"runtime": {
                "mixed_benchmark_slots": True,
                "benchmark_capabilities": [
                    {"benchmark_id": "robodojo", "benchmark_version": "legacy", "all_tasks": True},
                    {"benchmark_id": "custom10", "benchmark_version": "0.1.0",
                     "task_ids": ["arrange_tableware_relations"]},
                ],
                "benchmark_execution_profiles": [{
                    "benchmark_id": "custom10", "benchmark_version": "0.1.0",
                    "resident_stations": False, "worker_per_execution": True,
                }],
            }},
        })

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def test_empty_concurrent_polls_do_not_repeatedly_wake_each_other(self):
        for count in (2, 8):
            with self.subTest(pollers=count):
                gate = threading.Barrier(count + 1)
                results, errors = [], []

                def poll():
                    try:
                        gate.wait(timeout=3)
                        results.append(self.service.poll_commands("node", timeout_s=0.2))
                    except Exception as exc:
                        errors.append(exc)

                threads = [threading.Thread(target=poll, daemon=True) for _ in range(count)]
                with patch.object(self.service, "_dispatch_locked", wraps=self.service._dispatch_locked) as dispatch:
                    for thread in threads:
                        thread.start()
                    gate.wait(timeout=3)
                    for thread in threads:
                        thread.join(timeout=3)
                    self.assertFalse(any(thread.is_alive() for thread in threads))
                    self.assertEqual(errors, [])
                    self.assertEqual(results, [[]] * count)
                    # Initial check plus timeout check per poll; allow spurious
                    # condition wakes, but never thousands of self-triggered scans.
                    self.assertLessEqual(dispatch.call_count, count * 4)

    def _assert_dispatch_wakes_waiter(self, *, custom):
        config = {"policy_id": "policy", "task_plan": [{
            "task_name": "arrange_tableware_relations" if custom else "stack_blocks", "seed": 0,
        }]}
        if custom:
            config.update(benchmark_id="custom10", benchmark_version="0.1.0")
        batch = self.service.create_batch(config)
        sleeping = threading.Event()
        results, errors, notified = [], [], []
        original_wait = self.service._commands_changed.wait

        def wait(timeout=None):
            sleeping.set()
            result = original_wait(timeout)
            notified.append(result)
            return result

        def poll():
            try:
                results.extend(self.service.poll_commands("node", timeout_s=2))
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=poll, daemon=True)
        with patch.object(self.service._commands_changed, "wait", side_effect=wait):
            thread.start()
            try:
                self.assertTrue(sleeping.wait(timeout=2))
                # Invoke dispatch itself, so an unrelated public API notification
                # cannot mask a lost wake when the command is first created.
                with self.service._lock, self.service._db:
                    self.service._set_batch_state(batch["batch_id"], "queued")
                    self.service._dispatch_locked()
            finally:
                thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["command_type"], "start_execution")
        self.assertEqual(results[0]["payload"]["benchmark_id"], "custom10" if custom else "robodojo")
        self.assertEqual(notified, [True])

    def test_new_legacy_command_notifies_a_sleeping_poll(self):
        self._assert_dispatch_wakes_waiter(custom=False)

    def test_new_independent_custom_command_notifies_a_sleeping_poll(self):
        self._assert_dispatch_wakes_waiter(custom=True)


if __name__ == "__main__":
    unittest.main()
