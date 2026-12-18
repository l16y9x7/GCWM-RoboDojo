"""Exercise real console -> node -> mixed router -> custom runtime with a CPU-only X5 double."""

from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest

import test_mixed_benchmark_integration as fixture

from core.benchmark_registry import (
    BEYOND,
    benchmarks,
    execution_runtime,
    get_benchmark,
    supports_execution,
)
from custom_benchmark.services.runtime import RuntimeConfig, RuntimeService


identity = dict(benchmark_id=BEYOND[0], benchmark_version=BEYOND[1])


def create_plan(task="gate_puck", seed=0, layout=0, count=1):
    return dict(
        **identity,
        policy_id="test-policy",
        task_plan=[dict(task_name=task, seed=seed, layout_id=layout, repeat_count=count)],
    )


class FakeBackend:
    shared = True
    enabled = True

    def __init__(self, benchmark):
        self.beyond = SimpleNamespace(
            tasks=benchmark.tasks,
            task=benchmark.task,
            capability={**identity, "task_ids": list(benchmark.tasks)},
        )
        self.memory_guard = SimpleNamespace(
            snapshot=lambda: dict(
                available_mib=126000,
                reserve_mib=32768,
                pending_mib=0,
                per_worker_mib=16384,
                active={},
                max_active=8,
                max_per_gpu=2,
                shared=True,
            )
        )
        self.running = threading.Event()
        self.finish = threading.Event()
        self.stopped = []

    def beyond_ready(self):
        return self.enabled

    def ready(self):
        return True

    def scene_layouts(self, gpu):
        return []

    def retire_idle(self, gpu):
        return True

    def stop(self, payload):
        self.stopped.append(payload["execution_id"])
        return True

    def run(self, payload, send, cancel):
        send(
            "policy_session_bound",
            dict(policy_session_id="testsession", policy_instance_id="testinstance"),
        )
        send("scene_ready", {})
        send("execution_started", dict(step=0))
        send("execution_progress", dict(step=1, physics_time_seconds=0.04))
        self.running.set()
        if not self.finish.wait(10):
            raise TimeoutError("test driver")
        if cancel.is_set():
            return dict(status="cancelled", success=False)
        return dict(**identity, status="succeeded", success=True, executed_action_steps=1, score=1)


class CatalogTests(unittest.TestCase):
    def test_namespaces_and_plans(self):
        suites = {(b.benchmark_id, b.benchmark_version): b for b in benchmarks()}
        self.assertEqual(len(suites["custom10", "0.1.0"].tasks), 10)
        self.assertEqual(len(suites["robodojo", "legacy"].tasks), 54)
        bench = suites[BEYOND]
        self.assertEqual(len(bench.tasks), 10)
        plan = []
        for name, task in bench.tasks.items():
            self.assertTrue(task["name"] and task["description"])
            self.assertEqual(task["step_limit"], bench.step_limit(name))
            for seed in task["seeds"]:
                for layout in task["layouts"][str(seed)]:
                    bench.validate_case(name, seed, layout)
                    plan.append((name, seed, layout))
                with self.assertRaises(ValueError):
                    bench.validate_case(name, seed, 6)
        self.assertEqual(len(set(plan)), 117)
        for seed, layout in ((0, 3), (False, 0), (1, True), (3, 1)):
            with self.assertRaises(ValueError):
                bench.validate_case("gate_puck", seed, layout)
        with self.assertRaises(ValueError):
            get_benchmark(BEYOND[0], "0.1.0")
        with self.assertRaises(ValueError):
            bench.task("stack_blocks")

    def test_no_fallback_to_unadvertised_legacy_or_custom(self):
        old = dict(
            resident_stations=True,
            benchmark_capabilities=[
                dict(benchmark_id="custom10", benchmark_version="0.1.0", task_ids=["late_signal"])
            ],
        )
        self.assertFalse(supports_execution(old, "station", identity, "late_signal"))
        self.assertFalse(supports_execution({}, "station", identity, "late_signal"))
        self.assertTrue(execution_runtime(old, identity)["worker_per_execution"])
        self.assertFalse(execution_runtime(old, identity)["resident_stations"])


class SchedulingTests(unittest.TestCase):
    sample = fixture.MixedBenchmarkIntegrationTests.sample
    refresh = fixture.MixedBenchmarkIntegrationTests.refresh
    start = fixture.MixedBenchmarkIntegrationTests.start

    def setUp(self):
        fixture.MixedBenchmarkIntegrationTests.setUp(self)
        self.worker = FakeBackend(get_benchmark(*BEYOND))
        base = Path(self.temp.name)
        cfg = RuntimeConfig(
            fixture.NODE,
            "0",
            base / "custom.db",
            base / "runs",
            enabled=True,
            gpu_indices=fixture.GPUS,
            workstations_per_gpu=5,
        )
        self.custom = RuntimeService(cfg, self.worker)
        self.router.backends["custom"] = self.custom
        self.refresh()

    def wait_finish(self):
        self.worker.finish.set()
        deadline = time.monotonic() + 5
        while self.custom.active and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(self.custom.active)

    def tearDown(self):
        self.wait_finish()
        self.custom.db.close()
        fixture.MixedBenchmarkIntegrationTests.tearDown(self)

    def start_x5(self, *args, **kwargs):
        batch = self.scheduler.create_batch(create_plan(*args, **kwargs))
        return self.scheduler.start_batch(batch["batch_id"])

    def send(self, cmd):
        self.agent._dispatch_command(cmd)
        self.agent._flush_outbox()

    def flush(self):
        self.agent._poll_runtime_events()
        self.agent._flush_outbox()
        self.assertEqual(self.journal.pending(), [])

    def one_command(self):
        commands = self.scheduler.poll_commands(fixture.NODE, 0)
        self.assertEqual(len(commands), 1)
        return commands[0]

    def test_round_trip_hidden_pair_and_release(self):
        snapshot = self.router.status()
        self.assertEqual(len(snapshot["workstations"]), 5)
        self.assertTrue(execution_runtime(snapshot, identity)["worker_per_execution"])
        self.assertTrue(
            execution_runtime(snapshot, dict(benchmark_id="custom10", benchmark_version="0.1.0"))[
                "resident_stations"
            ]
        )
        batch = self.start_x5("late_signal", 2, 5)
        command = self.one_command()
        payload = command["payload"]
        self.assertEqual(payload["layout_id"], 5)
        self.assertEqual(payload["benchmark_id"], BEYOND[0])
        self.assertEqual(payload["target_wave_size"], 1)
        self.send(command)
        self.assertTrue(self.worker.running.wait(2))
        self.assertFalse(self.legacy.actual_starts)
        self.flush()
        self.refresh()
        self.assertEqual(
            self.scheduler.get_batch(batch["batch_id"])["items"][0]["state"], "running"
        )
        self.assertTrue(self.router.command(command)["duplicate"])
        self.wait_finish()
        self.flush()
        self.refresh()
        result = self.scheduler.get_batch(batch["batch_id"])
        self.assertEqual(result["items"][0]["state"], "succeeded")
        self.assertEqual(len(self.worker.stopped), 1)
        self.assertEqual(self.custom.reconcile([payload])[0]["state"], "succeeded")
        self.assertEqual(self.custom.events(), [])
        self.assertEqual(self.router._leases()[payload["execution_id"]]["state"], "released")
        self.assertEqual(result["state"], "completed")

    def test_invalid_layout_or_session_does_not_claim_station(self):
        self.start_x5()
        command = self.one_command()
        for i, edit in enumerate(
            (
                dict(seed=-1),
                dict(layout_id=True),
                dict(layout_id=3),
                dict(policy_session_id="wrong"),
            )
        ):
            with self.assertRaises(ValueError):
                self.router.command(
                    {**command, "command_id": f"bad_{i}", "payload": {**command["payload"], **edit}}
                )
        self.assertFalse(self.router._leases())
        self.assertFalse(self.legacy.actual_starts)

    def test_unready_runtime_removes_only_beyond(self):
        self.worker.enabled = False
        self.refresh()
        batch = self.start_x5()
        self.assertEqual(batch["items"][0]["state"], "queued")
        self.assertEqual(self.scheduler.poll_commands(fixture.NODE, 0), [])
        self.assertEqual(self.start()["items"][0]["state"], "assigned")

    def test_shared_quota_counts_both_suites(self):
        custom = self.start()
        batch = self.start_x5(count=2)
        self.assertEqual(custom["items"][0]["state"], "assigned")
        self.assertEqual([i["state"] for i in batch["items"]], ["assigned", "queued"])
        self.assertEqual(batch["items"][1]["blocked_reason"], "custom_gpu_concurrency_limit")
        commands = self.scheduler.poll_commands(fixture.NODE, 0)
        self.assertEqual(len({c["payload"]["workstation_id"] for c in commands}), 2)
        self.assertEqual({c["payload"]["benchmark_id"] for c in commands}, {"custom10", BEYOND[0]})

    def test_reject_stop_with_conflicting_namespace(self):
        batch = self.start_x5()
        command = self.one_command()
        self.send(command)
        self.assertTrue(self.worker.running.wait(2))
        self.flush()
        self.scheduler.stop_batch(batch["batch_id"])
        stop = self.one_command()
        wrong = {
            **stop,
            "command_id": "bad_stop",
            "payload": {
                **stop["payload"],
                "benchmark_id": "custom10",
                "benchmark_version": "0.1.0",
            },
        }
        with self.assertRaises(ValueError):
            self.router.command(wrong)
        self.send(stop)
        self.wait_finish()
        self.flush()
        self.refresh()
        self.assertEqual(self.scheduler.get_batch(batch["batch_id"])["state"], "stopped")
        self.assertFalse(self.legacy.actual_starts)
