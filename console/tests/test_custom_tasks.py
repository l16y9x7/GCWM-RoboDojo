"""Independent registration, safe routing, and legacy evaluation compatibility."""
import copy
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.benchmark_registry import benchmark_key, get_benchmark, supports_execution
from core.task_catalog import OFFICIAL_TASK_NAMES, TASK_NAMES, agent_evaluation_plan, official_standard_plan
from result_store import ResultStore, ResultStoreError
from result_store.official_summary import official_summary_zip
from result_store.history import HistoryCatalog
from task_scheduler.service import SchedulerError, SchedulerService

CUSTOM = {"benchmark_id": "custom10", "benchmark_version": "0.1.0"}
TASK = "arrange_tableware_relations"
CAPABILITY = {**CUSTOM, "task_ids": [TASK]}


@contextmanager
def catalog_fixture():
    """Release status must not remove coverage of a registered draft task."""
    document = {**CUSTOM, "name": "Test benchmark", "tasks": [
        {"task_id": TASK, "status": "ready", "group": "open", "step_limit": 800,
         "seeds": [0, 1, 2], "layouts": {str(seed): list(range(5)) for seed in range(3)}},
        {"task_id": "insert_slider_into_rail", "status": "ready", "group": "precision", "step_limit": 1200,
         "seeds": [0, 1, 2], "layouts": {str(seed): [0, 1, 2] for seed in range(3)}},
        {"task_id": "not_released", "status": "draft", "group": "open"}]}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with patch.dict(os.environ, {"CONSOLE_BENCHMARK_MANIFESTS": str(path)}):
            yield


class CustomTaskCatalogTests(unittest.TestCase):
    def test_custom_registration_does_not_change_official_plans(self):
        self.assertNotIn(TASK, TASK_NAMES)
        self.assertEqual(len(OFFICIAL_TASK_NAMES), 54)
        self.assertEqual(sum(row["repeat_count"] for row in official_standard_plan()), 6300)
        for seed in range(3):
            plan = agent_evaluation_plan(seed)
            self.assertEqual(len(plan), 1700)
            self.assertTrue(all(row["task_name"] in OFFICIAL_TASK_NAMES for row in plan))
        with catalog_fixture():
            custom = get_benchmark(**CUSTOM)
            self.assertEqual(custom.groups(), {"open": [TASK], "precision": ["insert_slider_into_rail"]})
            self.assertEqual(custom.layouts(), {TASK: {str(seed): list(range(5)) for seed in range(3)},
                "insert_slider_into_rail": {str(seed): [0, 1, 2] for seed in range(3)}})
            self.assertEqual(custom.step_limit(TASK), 800)
            self.assertEqual(custom.step_limit("insert_slider_into_rail"), 1200)
            with self.assertRaises(ValueError):
                custom.task("not_released")
        with self.assertRaises(ValueError):
            get_benchmark("custom10", "wrong-version")
        with self.assertRaises(ValueError):
            get_benchmark().task(TASK)

    def test_capabilities_are_exact_and_station_override_is_fail_closed(self):
        self.assertTrue(supports_execution({}, "ws", {}, "stack_blocks"))
        self.assertFalse(supports_execution({}, "ws", CUSTOM, TASK))
        runtime = {"benchmark_capabilities": [CAPABILITY]}
        self.assertTrue(supports_execution(runtime, "ws", CUSTOM, TASK))
        self.assertFalse(supports_execution(runtime, "ws", {**CUSTOM, "benchmark_version": "0.2.0"}, TASK))
        self.assertFalse(supports_execution(runtime, "ws", CUSTOM, "stack_blocks"))
        runtime["workstations"] = [{"workstation_id": "ws", "benchmark_capabilities": []}]
        self.assertFalse(supports_execution(runtime, "ws", CUSTOM, TASK))

    def test_custom_cannot_export_an_official_robodojo_score(self):
        with self.assertRaises(ResultStoreError) as error:
            official_summary_zip({**CUSTOM, "state": "completed", "items": []}, None)
        self.assertEqual(error.exception.code, "wrong_benchmark")


class BenchmarkSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temp.name) / "scheduler.sqlite3")
        self.service = SchedulerService(self.database, node_timeout_s=120)
        self.service.register_policy("policy-test")
        self.node = {
            "node_id": "node", "resource_pools": [{
                "resource_pool_id": "node-gpu-0", "gpu_id": "GPU-physical-one",
                "memory_total_mib": 32768, "memory_free_mib": 24000, "memory_stable": True,
            }], "workstations": [{"workstation_id": "node-gpu-0-ws-01", "resource_pool_id": "node-gpu-0", "state": "idle"}],
        }

    def tearDown(self):
        self.service.close()
        self.temp.cleanup()

    def batch(self, **extra):
        return self.service.create_batch({**CUSTOM, "policy_id": "policy-test",
            "task_plan": [{"task_name": TASK, "seed": 0, "layout_id": 0}], **extra})

    def test_old_node_cannot_receive_custom_task_then_capable_node_can(self):
        self.service.register_node(self.node)
        batch = self.batch()
        started = self.service.start_batch(batch["batch_id"])
        self.assertEqual(started["items"][0]["state"], "queued")
        self.assertEqual(started["items"][0]["blocked_reason"], "benchmark_not_supported")
        self.assertEqual(self.service.poll_commands("node", 0), [])
        self.node["metadata"] = {"runtime": {"benchmark_capabilities": [CAPABILITY]}}
        self.service.register_node(self.node)
        self.service.heartbeat("node", self.node)
        command = self.service.poll_commands("node", 0)[0]
        self.assertEqual(command["command_type"], "start_execution")
        self.assertEqual(benchmark_key(command["payload"]), ("custom10", "0.1.0"))
        item = self.service.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual(item["step_limit"], 800)
        self.assertEqual(benchmark_key(item["attempts"][0]), ("custom10", "0.1.0"))
        identity = command["payload"]
        with self.assertRaises(SchedulerError):
            self.service.execution_step_limit({**identity, "benchmark_id": "robodojo", "benchmark_version": "legacy"})
        with self.assertRaises(SchedulerError):
            self.service.node_event("node", {**identity, "benchmark_version": "0.2.0",
                "event_id": "wrong-version", "event_type": "execution_started"})
        self.assertEqual(self.service.get_batch(batch["batch_id"])["items"][0]["state"], "assigned")
        self.service.node_event("node", {**identity, "event_id": "matching-version", "event_type": "execution_started"})
        self.assertEqual(self.service.get_batch(batch["batch_id"])["items"][0]["state"], "running")
        started_at = self.service.get_batch(batch["batch_id"])["items"][0]["started_at"]
        for step in (4, 2, 4, 7):
            self.service.node_event("node", {**identity, "event_id": "progress-" + str(step),
                "event_type": "execution_progress", "step": step, "started_at": "invalid-new-start", "step_limit": 999})
        progressed = self.service.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual((progressed["sim_step"], progressed["started_at"], progressed["step_limit"]), (7, started_at, 800))
        history = HistoryCatalog(Path(self.temp.name) / "history")
        self.assertEqual(history.live_items(batch["batch_id"], [progressed])[0]["sim_step"], 7)
        with self.assertRaises(SchedulerError):
            self.service.node_event("node", {**identity, "benchmark_version": "wrong", "event_id": "progress-wrong-namespace",
                "event_type": "execution_progress", "step": 100})
        with self.assertRaises(SchedulerError):
            self.service.node_event("node", {**identity, "event_id": "progress-invalid",
                "event_type": "execution_progress", "step": -1})
        self.service.node_event("node", {**identity, "event_id": "finished", "event_type": "execution_finished", "result": {"success": True}})
        self.service.node_event("node", {**identity, "event_id": "late-progress", "event_type": "execution_progress", "step": 50})
        final = self.service.get_batch(batch["batch_id"])["items"][0]
        self.assertEqual((final["state"], final["sim_step"]), ("succeeded", 7))
        self.service.close()
        self.service = SchedulerService(self.database, node_timeout_s=120)
        restored = self.service.get_batch(batch["batch_id"])
        self.assertEqual(benchmark_key(restored), ("custom10", "0.1.0"))
        self.assertEqual(benchmark_key(restored["items"][0]), ("custom10", "0.1.0"))

    def test_unknown_version_cross_task_draft_and_invalid_layout_rejected(self):
        for extra in (
            {"benchmark_version": "0.2.0"},
            {"benchmark_id": "robodojo", "benchmark_version": "legacy"},
            {"task_plan": [{"task_name": TASK, "seed": 0, "layout_id": 5}]},
            {"task_plan": [{"task_name": TASK, "seed": 3, "layout_id": 0}]},
            {"task_plan": [{"task_name": TASK, "seed": 0, "benchmark_id": "robodojo"}]},
            {"preset": "agent_full"},
        ):
            with self.subTest(extra=extra), self.assertRaises(SchedulerError):
                self.batch(**extra)
        with catalog_fixture(), self.assertRaises(SchedulerError):
            self.batch(task_plan=[{"task_name": "not_released", "seed": 0}])

    def test_two_node_names_cannot_allocate_the_same_gpu_twice(self):
        self.service.register_node(self.node)
        duplicate = copy.deepcopy(self.node)
        duplicate["node_id"] = "alias"
        duplicate["resource_pools"][0]["resource_pool_id"] = "alias-gpu-0"
        duplicate["workstations"] = [{"workstation_id": "alias-gpu-0-ws-01", "resource_pool_id": "alias-gpu-0"}]
        with self.assertRaises(SchedulerError) as caught:
            self.service.register_node(duplicate)
        self.assertEqual(caught.exception.code, "duplicate_physical_gpu")


class BenchmarkResultsTests(unittest.TestCase):
    def test_generic_result_and_video_namespace_with_legacy_compatibility(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = ResultStore(root / "results", video_root=root / "videos")
            body = {"identity": {**CUSTOM, "batch_id": "batch-1", "item_id": "item-1",
                    "execution_id": "exec-1", "simulation_run_id": "sim-1"},
                    "task_name": TASK, "policy_id": "test", "seed": 0, "result": {"success": True}}
            result = store.create(body)
            directory = Path(result["record_path"])
            self.assertTrue((directory / "execution.json").is_file())
            self.assertFalse((directory / "robodojo.json").exists())
            self.assertEqual(result["step_limit"], 800)
            self.assertEqual(benchmark_key(result), ("custom10", "0.1.0"))
            video = store.put_artifact("batch-1", "sim-1", "head.mp4", BytesIO(b"fixture"), 7, kind="video", camera="head", content_type="video/mp4")
            self.assertEqual(video["relative_path"], "benchmarks/custom10/0.1.0/open/arrange_tableware_relations/sim-1/head.mp4")
            manifest = json.loads((root / "videos" / video["relative_path"]).with_name("manifest.json").read_text())
            self.assertEqual(benchmark_key(manifest), ("custom10", "0.1.0"))
            with self.assertRaises(ResultStoreError):
                store.create({**body, "identity": {**body["identity"], "benchmark_version": "0.2.0"}})
            legacy = {**body, "task_name": "stack_blocks", "identity": {
                "batch_id": "old-batch", "item_id": "old-item", "execution_id": "old-exec", "simulation_run_id": "old-run"}}
            old = store.create(legacy)
            old_dir = Path(old["record_path"])
            self.assertTrue((old_dir / "robodojo.json").is_file())
            manifest_path = old_dir / "manifest.json"
            document = json.loads(manifest_path.read_text())
            for field in CUSTOM:
                document.pop(field, None)
                document["identity"].pop(field, None)
            manifest_path.write_text(json.dumps(document))
            self.assertEqual(benchmark_key(store.create(legacy)), ("robodojo", "legacy"))


if __name__ == "__main__":
    unittest.main()
