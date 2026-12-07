import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from result_store import ResultStore
from result_store import analytics


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class BatchMetricsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.result_root = root / "records"
        self.agent_root = root / "agent"

    def tearDown(self):
        self.temp.cleanup()

    def test_uses_latest_item_events_and_model_pricing(self):
        batch_id, item_id = "batch_1", "item_1"
        run_dir = self.agent_root / "run_1"
        _write(run_dir / "batch_runtime.json", {
            "batch_id": batch_id, "item_id": item_id, "execution_id": "exec_1",
            "simulation_run_id": "sim_1", "model": "gpt-test",
        })
        (run_dir / "openai_events.jsonl").write_text("\n".join([
            json.dumps({"type": "request", "latency_s": 1.25}),
            json.dumps({"type": "assistant", "usage": {"prompt": 100, "completion": 20, "cached": 40}}),
        ]), encoding="utf-8")
        batch = {"items": [{
            "item_id": item_id, "state": "succeeded", "duration_seconds": 40,
            "attempts": [{"execution_id": "exec_1"}],
        }]}
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        with patch.object(analytics, "_pricing", return_value={
            "input": 2.0, "output": 10.0, "cached": 0.5,
        }):
            result = store.batch_metrics(batch_id, batch)

        self.assertEqual(result["average_simulation_seconds"], 40)
        self.assertEqual(result["average_inference_seconds"], 1.25)
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["estimated_cost_usd"], 0.00034)
        self.assertEqual(result["total_estimated_cost_usd"], 0.00034)
        self.assertTrue(result["cost_available"])
        self.assertEqual(result["items"][item_id]["output_tokens"], 20)

    def test_reviewer_usage_requires_its_own_price(self):
        run = self.agent_root / "run"
        _write(run / "batch_runtime.json", {"batch_id": "batch", "item_id": "item", "model": "actor"})
        events = [
            {"type": "assistant", "usage": {"prompt": 100}},
            {"type": "request", "role": "execution_reviewer", "model": "expert",
             "ok": True, "usage": {"prompt": 20, "completion": 10}},
        ]
        (run / "openai_events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
        batch = {"items": [{"item_id": "item", "state": "succeeded", "duration_seconds": 1}]}
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        prices = {"actor": {"input": 2, "output": 10}}
        with patch.dict(analytics._OFFICIAL_OPENAI_PRICES, prices, clear=True):
            metrics = store.batch_metrics("batch", batch)
            self.assertEqual(metrics["input_tokens"], 120)
            self.assertIsNone(metrics["total_estimated_cost_usd"])
            analytics._OFFICIAL_OPENAI_PRICES["expert"] = {"input": 5, "output": 20}
            priced = store.batch_metrics("batch", batch)
            self.assertAlmostEqual(priced["total_estimated_cost_usd"], 0.0005)

    def test_nested_agent_usage_wins_over_simulation_report_and_excludes_old_attempt(self):
        batch_id = "batch_0123456789abcdef"
        folder = self.agent_root / f"trial_1__{batch_id}"
        runtime = {"batch_id": batch_id, "item_id": "item", "execution_id": "current",
                   "simulation_run_id": "sim_new", "model": "gpt-6.2-sol"}
        report = self.result_root / batch_id / "results" / "sim_new"
        _write(report / "batch_runtime.json", runtime)
        run = folder / "0001_stack_bowls_l0_s0__sim_new"
        _write(run / "batch_runtime.json", runtime)
        _write(run / "result.json", {"env_steps_total": 0, "max_episode_steps": 700})
        (run / "openai_events.jsonl").write_text("\n".join([
            json.dumps({"type": "request", "ok": True, "latency_s": 2.5}),
            json.dumps({"type": "assistant", "usage": {"prompt": 100, "cached": 40, "completion": 20}}),
        ]), encoding="utf-8")
        old = folder / "0001_stack_bowls_l0_s0__sim_old"
        _write(old / "batch_runtime.json", dict(runtime, execution_id="old", simulation_run_id="sim_old"))
        _write(old / "openai_events.jsonl", {"usage": {"prompt": 999}})
        _write(old / "result.json", {"env_steps_total": 999})
        store = ResultStore(self.result_root, agent_results_root=self.agent_root)
        result = store.batch_metrics(batch_id, {"items": [{
            "item_id": "item", "state": "succeeded", "duration_seconds": 10,
            "attempts": [{"execution_id": "old"}, {"execution_id": "current"}],
            "task_name": "deposit_coin",
        }]})
        self.assertTrue(result["cost_available"])
        self.assertEqual(result["items"]["item"]["request_count"], 1)
        self.assertEqual(result["items"]["item"]["sim_step"], 0)
        self.assertEqual(result["items"]["item"]["step_limit"], 300)
        self.assertEqual(result["average_inference_seconds"], 2.5)
        self.assertEqual(result["input_tokens"], 100)
        self.assertAlmostEqual(result["total_estimated_cost_usd"], 0.000324)

    def test_unknown_model_price_remains_unavailable(self):
        batch_id, item_id = "batch_2", "item_2"
        run_dir = self.agent_root / "run_2"
        _write(run_dir / "batch_runtime.json", {
            "batch_id": batch_id, "item_id": item_id, "execution_id": "exec_2",
            "simulation_run_id": "sim_2", "model": "unknown-model",
        })
        (run_dir / "openai_events.jsonl").write_text(json.dumps({
            "type": "assistant", "usage": {"prompt": 100, "completion": 20},
        }), encoding="utf-8")
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        with patch.object(analytics, "_pricing", return_value={}):
            result = store.batch_metrics(batch_id, {"items": [{
                "item_id": item_id, "state": "running", "attempts": [{"execution_id": "exec_2"}],
            }]})

        self.assertIsNone(result["estimated_cost_usd"])
        self.assertFalse(result["cost_available"])
        self.assertEqual(result["live_usage"]["input_tokens"], 100)
        self.assertIsNone(result["live_usage"]["total_estimated_cost_usd"])
        self.assertIsNone(result["items"][item_id]["cost_usd"])
        self.assertIsNone(result["items"][item_id]["inference_seconds"])

    def test_batch_token_usage_and_cost_are_averaged_per_episode(self):
        batch_id = "batch_average"
        item_ids = ["item_a", "item_b"]
        for index, item_id in enumerate(item_ids, start=1):
            run_dir = self.agent_root / f"run_{index}"
            _write(run_dir / "batch_runtime.json", {
                "batch_id": batch_id, "item_id": item_id, "execution_id": f"exec_{index}",
                "model": "gpt-test",
            })
            (run_dir / "openai_events.jsonl").write_text(json.dumps({
                "type": "assistant", "usage": {"prompt": 100 * index, "completion": 20},
            }), encoding="utf-8")
        batch = {"items": [{
            "item_id": item_id, "state": "succeeded", "duration_seconds": 30,
            "attempts": [{"execution_id": f"exec_{index}"}],
        } for index, item_id in enumerate(item_ids, start=1)]}
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        with patch.object(analytics, "_pricing", return_value={"input": 2.0, "output": 10.0}):
            result = store.batch_metrics(batch_id, batch)

        self.assertEqual(result["input_tokens"], 150)
        self.assertAlmostEqual(result["estimated_cost_usd"], 0.0005)
        self.assertAlmostEqual(result["total_estimated_cost_usd"], 0.001)
        self.assertEqual(result["cost_basis"], "OpenAI official API prices; cached input uses the official cached-input rate")

    def test_uses_published_openai_rates_for_actor_and_reviewer(self):
        self.assertEqual(analytics._pricing("gpt-6.2-sol"), {
            "input": 2.0, "cached": 0.10, "output": 10.0,
        })
        self.assertEqual(analytics._pricing("gpt-6.2-astra"), {
            "input": 8.0, "cached": 0.40, "output": 40.0,
        })

    def test_prefers_latest_attempt_directory_with_model_events(self):
        batch_id, item_id = "batch_3", "item_3"
        attempt = self.agent_root / "run_with_events"
        _write(attempt / "batch_runtime.json", {
            "batch_id": batch_id, "item_id": item_id, "execution_id": "exec_3",
            "simulation_run_id": "sim_3", "model": "gpt-test",
        })
        (attempt / "openai_events.jsonl").write_text("\n".join([
            json.dumps({"type": "request", "latency_s": 2.5}),
            json.dumps({"type": "assistant", "usage": {"prompt": 200, "completion": 30}}),
        ]), encoding="utf-8")
        newer_copy = self.result_root / batch_id / "results" / "sim_3"
        _write(newer_copy / "batch_runtime.json", {
            "batch_id": batch_id, "item_id": item_id, "execution_id": "exec_3",
            "simulation_run_id": "sim_3",
        })
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        with patch.object(analytics, "_pricing", return_value={"input": 2.0, "output": 10.0}):
            result = store.batch_metrics(batch_id, {"items": [{
                "item_id": item_id, "state": "succeeded", "duration_seconds": 30,
                "attempts": [{"execution_id": "exec_3"}],
            }]})

        self.assertEqual(result["average_inference_seconds"], 2.5)
        self.assertEqual(result["input_tokens"], 200)
        self.assertAlmostEqual(result["estimated_cost_usd"], 0.0007)

    def test_batch_averages_only_completed_items_and_successful_requests(self):
        batch_id = "batch_live"
        for item_id, execution_id, state, duration, prompt, events in (
            ("item_done", "exec_done", "succeeded", 40, 100, [
                {"type": "request", "latency_s": 9.0, "ok": False, "status_code": 503},
                {"type": "request", "latency_s": 2.0, "ok": True, "status_code": 200},
                {"type": "assistant", "usage": {"prompt": 100, "completion": 20}},
            ]),
            ("item_live", "exec_live", "running", None, 900, [
                {"type": "request", "latency_s": 7.0, "ok": True, "status_code": 200},
                {"type": "assistant", "usage": {"prompt": 900, "completion": 20}},
            ]),
            ("item_requeued", "exec_old", "queued", None, 3000, [
                {"type": "assistant", "usage": {"prompt": 3000, "completion": 50}},
            ]),
        ):
            run_dir = self.agent_root / execution_id
            _write(run_dir / "batch_runtime.json", {
                "batch_id": batch_id, "item_id": item_id, "execution_id": execution_id,
                "simulation_run_id": execution_id, "model": "gpt-test",
            })
            (run_dir / "openai_events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events), encoding="utf-8",
            )
        batch = {"items": [
            {"item_id": "item_done", "state": "succeeded", "duration_seconds": 40,
             "attempts": [{"execution_id": "exec_done"}]},
            {"item_id": "item_live", "state": "running", "duration_seconds": None,
             "attempts": [{"execution_id": "exec_live"}]},
            {"item_id": "item_requeued", "state": "queued", "duration_seconds": None,
             "attempts": [{"execution_id": "exec_old"}]},
        ]}
        store = ResultStore(self.result_root, history_root=self.result_root, agent_results_root=self.agent_root)
        with patch.object(analytics, "_pricing", return_value={"input": 2.0, "output": 10.0}):
            result = store.batch_metrics(batch_id, batch)

        self.assertEqual(result["average_simulation_seconds"], 40)
        self.assertEqual(result["average_inference_seconds"], 2.0)
        self.assertEqual(result["input_tokens"], 100)
        live = result["live_usage"]
        self.assertEqual(live["episode_count"], 2)
        self.assertEqual(live["input_tokens"], 500)
        self.assertAlmostEqual(live["estimated_cost_usd"], 0.0012)
        self.assertAlmostEqual(live["total_estimated_cost_usd"], 0.0024)


if __name__ == "__main__":
    unittest.main()
