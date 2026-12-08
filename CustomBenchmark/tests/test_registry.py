import unittest
from unittest.mock import patch

from custom_benchmark.registry import capabilities, get_task, load_manifest


class RegistryTests(unittest.TestCase):
    def test_published_catalog_exposes_exactly_its_ready_tasks(self):
        data = load_manifest()
        self.assertEqual(len(data["tasks"]), 10)
        self.assertEqual(capabilities()[0]["task_ids"],
                         [task["task_id"] for task in data["tasks"] if task["status"] == "ready"])
        for task in data["tasks"]:
            if task["status"] == "ready":
                self.assertEqual(get_task(task["task_id"]), task)

    def test_draft_task_is_rejected_independent_of_release_status(self):
        fixture = {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "tasks": [
            {"task_id": "released", "status": "ready"},
            {"task_id": "not_yet_released", "status": "draft"}]}
        with patch("custom_benchmark.registry.load_manifest", return_value=fixture):
            self.assertEqual(capabilities()[0]["task_ids"], ["released"])
            with self.assertRaises(ValueError):
                get_task("not_yet_released")
            self.assertEqual(get_task("not_yet_released", require_ready=False)["status"], "draft")

    def test_layout_budget_is_explicit(self):
        task = get_task("arrange_tableware_relations")
        self.assertEqual(task["step_limit"], 800)
        self.assertEqual(task["layouts"], {str(s): list(range(5)) for s in range(3)})

