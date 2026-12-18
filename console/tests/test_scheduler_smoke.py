import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request
import urllib.error

from fixtures.mock_sim_node import HTTPClient, MockSimNode
from task_scheduler.http_api import create_http_server
from task_scheduler.service import SchedulerService


class SchedulerHTTPSmokeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database_path = f"{self.temp.name}/scheduler.sqlite3"
        self.service = SchedulerService(self.database_path, default_safety_reserve_mib=8192)
        self.server = create_http_server("127.0.0.1", 0, self.service, token="smoke-token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"
        self.client = HTTPClient(self.base_url, "smoke-token")
        self.client.request("POST", "/v1/policies", {"policy_id": "thin-smoke", "ready": True})
        self.client.request("POST", "/v1/workstation-pool", {"size": 8})
        self.node = MockSimNode(
            base_url=self.base_url, token="smoke-token", node_id="node-smoke",
            gpus=("2",), workstations_per_gpu=8, memory_total_mib=32768,
            initial_free_mib=20000, memory_per_execution_mib=6000, duration_s=0.08,
        )
        self.node_thread = threading.Thread(target=self.node.run, kwargs={"poll_timeout_s": 0.1}, daemon=True)
        self.node_thread.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                if self.client.request("GET", "/v1/nodes/node-smoke")["state"] == "online":
                    break
            except RuntimeError:
                time.sleep(0.02)
        else:
            self.fail("mock node did not register")

    def tearDown(self):
        self.node.stop()
        self.server.shutdown()
        self.server.server_close()
        self.service.close()
        self.thread.join(timeout=2)
        self.node_thread.join(timeout=2)
        self.temp.cleanup()

    def _wait_batch(self, batch_id, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            batch = self.client.request("GET", f"/v1/batches/{batch_id}")
            if batch["state"] == "completed":
                return batch
            time.sleep(0.03)
        self.fail(f"batch did not complete: {batch}")

    def test_batch_summary_and_status_skip_execution_details(self):
        self.assertEqual(self.client.request("GET", "/v1/batches?summary=1")["batches"], [])
        for name in ("first", "second"):
            created = self.client.request("POST", "/v1/batches", {
                "name": name, "policy_id": "thin-smoke", "allocation_mode": "auto",
                "task_plan": [{"task_name": "stack_blocks", "seed": 1, "repeat_count": 2}],
            })
        bid = created["batch_id"]
        self.client.request("POST", f"/v1/batches/{bid}/start", {})
        self._wait_batch(bid)
        full = self.client.request("GET", "/v1/batches")["batches"]
        self.assertEqual(full[0]["batch_id"], bid)
        self.assertTrue(full[0]["items"][0]["attempts"])
        fields = {"batch_id", "name", "created_at", "updated_at", "state", "policy_id",
                  "allocation_mode", "benchmark_id", "benchmark_version", "item_counts"}
        expected = [{key: row[key] for key in fields} for row in full]
        with patch.object(self.service, "get_batch") as detail, \
                patch.object(self.server.RequestHandlerClass, "_batch_with_policy_errors") as enrich:
            self.assertEqual(self.client.request("GET", "/v1/batches?summary=1&limit=50")["batches"], expected)
            self.assertEqual(self.client.request("GET", "/v1/batches?limit=1&summary=1")["batches"], expected[:1])
            status = self.client.request("GET", f"/v1/batches/{bid}/status")
            self.assertEqual(status["item_counts"], {"succeeded": 2})
            self.assertEqual(status["total_items"], status["finished_items"])
            detail.assert_not_called()
            enrich.assert_not_called()

    def test_http_auto_dispatch_memory_gate_and_station_release(self):
        self.client.request("POST", "/v1/workstation-pool", {"size": 2})
        created = self.client.request("POST", "/v1/batches", {
            "name": "http-smoke", "policy_id": "thin-smoke", "allocation_mode": "auto",
            "min_concurrency": 1, "max_concurrency": 2,
            "gpu_safety_reserve_mib": 8192,
            "task_plan": [
                {"task_name": "stack_blocks", "seed": 1, "repeat_count": 3},
            ],
        })
        started = self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})
        self.assertIn(started["state"], {"queued", "running"})
        batch = self._wait_batch(created["batch_id"])
        self.assertEqual(batch["item_counts"], {"succeeded": 3})
        self.assertEqual([item["item_id"].rsplit("_", 1)[-1] for item in batch["items"]], ["0001", "0002", "0003"])
        self.assertEqual(len({item["execution_id"] for item in batch["items"]}), 3)
        self.assertEqual(len({item["simulation_run_id"] for item in batch["items"]}), 3)
        first = batch["items"][0]
        identity = {
            name: first[name]
            for name in (
                "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                "resource_pool_id", "workstation_id", "process_id", "gpu_id", "policy_id",
                "policy_instance_id", "policy_session_id", "config_version",
            )
            if first.get(name) is not None
        }
        self.client.request("POST", "/v1/nodes/node-smoke/events", {
            "event_id": "evt-result-registered", "event_type": "result_registered",
            **identity,
            "result_id": first["simulation_run_id"],
            "record_path": "/results/batch/results/sim", "stored_report_path": "/results/batch/results/sim/_result.json",
        })
        self.client.request("POST", "/v1/nodes/node-smoke/events", {
            "event_id": "evt-artifacts-published", "event_type": "artifacts_published",
            **identity,
            "artifact_status": "complete",
        })
        updated = self.client.request("GET", f"/v1/batches/{created['batch_id']}")["items"][0]
        self.assertEqual(updated["result_id"], first["simulation_run_id"])
        self.assertEqual(updated["artifact_status"], "complete")
        self.assertGreaterEqual(self.node.max_active_per_gpu["2"], 2)
        self.assertLessEqual(self.node.max_active_per_gpu["2"], 2)
        node = self.client.request("GET", "/v1/nodes/node-smoke")
        self.assertTrue(all(station["state"] == "idle" for station in node["workstations"]))
        reopened = SchedulerService(self.database_path, default_safety_reserve_mib=8192)
        restored = reopened.get_batch(created["batch_id"])
        self.assertEqual(restored["item_counts"], {"succeeded": 3})
        reopened.close()

    def test_manual_assignment_uses_only_requested_workstation(self):
        created = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "allocation_mode": "manual", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_bowls", "seed": 2}],
        })
        requested = self.client.request("POST", f"/v1/batches/{created['batch_id']}/assignments", {
            "item_id": created["items"][0]["item_id"],
            "workstation_id": "node-smoke-gpu-2-ws-02",
        })
        self.assertEqual(requested["state"], "pending")
        self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})
        batch = self._wait_batch(created["batch_id"])
        self.assertEqual(batch["items"][0]["workstation_id"], "node-smoke-gpu-2-ws-02")
        self.assertEqual(batch["items"][0]["state"], "succeeded")

    def test_batch_rejects_seed_above_two(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported seed for robodojo/stack_blocks: 3"):
            self.client.request("POST", "/v1/batches", {
                "policy_id": "thin-smoke",
                "task_plan": [{"task_name": "stack_blocks", "seed": 3}],
            })

    def test_item_failure_is_preserved_without_failing_batch_scheduler(self):
        self.node.fail_tasks.add("stack_bowls")
        created = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 2,
            "task_plan": [{"task_name": "stack_bowls", "seed": 1, "repeat_count": 2}],
        })
        self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})
        batch = self._wait_batch(created["batch_id"])
        self.assertEqual(batch["state"], "completed")
        self.assertEqual(batch["item_counts"], {"failed": 2})
        failed_item = batch["items"][0]
        self.node.fail_tasks.remove("stack_bowls")
        self.client.request(
            "POST",
            f"/v1/batches/{created['batch_id']}/items/{failed_item['item_id']}/retry",
            {},
        )
        retried = self._wait_batch(created["batch_id"])
        retried_item = next(item for item in retried["items"] if item["item_id"] == failed_item["item_id"])
        self.assertEqual(retried_item["state"], "succeeded")
        self.assertEqual(retried_item["attempt_number"], 2)
        self.assertEqual([attempt["state"] for attempt in retried_item["attempts"]], ["failed", "succeeded"])

    def test_batch_accepts_mixed_task_names_and_station_pool_rejects_sizes_above_thirty(self):
        self.client.request("POST", "/v1/workstation-pool", {"size": 2})
        mixed = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 2,
            "task_plan": [
                {"task_name": "stack_blocks", "seed": 0, "repeat_count": 2},
                {"task_name": "stack_blocks_random", "seed": 0, "repeat_count": 2},
            ],
        })
        self.assertEqual([item["task_name"] for item in mixed["items"]], [
            "stack_blocks", "stack_blocks", "stack_blocks_random", "stack_blocks_random",
        ])
        started = self.client.request("POST", f"/v1/batches/{mixed['batch_id']}/start", {})
        first_wave = [item for item in started["items"] if item["state"] == "assigned"]
        self.assertEqual([item["task_name"] for item in first_wave], ["stack_blocks", "stack_blocks"])
        completed = self._wait_batch(mixed["batch_id"])
        self.assertEqual(completed["item_counts"], {"succeeded": 4})
        self.client.request("POST", "/v1/workstation-pool", {"size": 30})
        with self.assertRaisesRegex(RuntimeError, "between 1 and 30"):
            self.client.request("POST", "/v1/workstation-pool", {"size": 31})

    def test_stop_then_resume_keeps_item_identity_and_prior_attempt(self):
        self.client.request("POST", "/v1/workstation-pool", {"size": 1})
        node = MockSimNode(
            base_url=self.base_url, token="smoke-token", node_id="slow-node",
            gpus=("3",), workstations_per_gpu=1, memory_total_mib=32768,
            initial_free_mib=20000, memory_per_execution_mib=1000, duration_s=1.0,
        )
        node_thread = threading.Thread(target=node.run, kwargs={"poll_timeout_s": 0.05}, daemon=True)
        node_thread.start()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                self.client.request("GET", "/v1/nodes/slow-node")
                break
            except RuntimeError:
                time.sleep(0.02)
        batch = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_blocks", "seed": 2, "repeat_count": 1}],
        })
        self.client.request("POST", f"/v1/batches/{batch['batch_id']}/start", {})
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            running = self.client.request("GET", f"/v1/batches/{batch['batch_id']}")
            if running["items"][0]["state"] == "running":
                break
            time.sleep(0.02)
        self.assertEqual(running["items"][0]["state"], "running")
        stopped = self.client.request("POST", f"/v1/batches/{batch['batch_id']}/stop", {})
        self.assertIn(stopped["state"], {"stopping", "stopped"})
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            stopped = self.client.request("GET", f"/v1/batches/{batch['batch_id']}")
            if stopped["state"] == "stopped":
                break
            time.sleep(0.02)
        self.assertEqual(stopped["state"], "stopped")
        self.assertEqual([item["state"] for item in stopped["items"]], ["stopped"])
        item_id = stopped["items"][0]["item_id"]
        resume = self.client.request("POST", f"/v1/batches/{batch['batch_id']}/resume", {})
        self.assertEqual(resume["items"][0]["item_id"], item_id)
        completed = self._wait_batch(batch["batch_id"])
        item = completed["items"][0]
        self.assertEqual(item["attempt_number"], 2)
        self.assertEqual(len(item["attempts"]), 2)
        self.assertEqual(item["attempts"][0]["state"], "stopped")
        self.assertEqual(item["state"], "succeeded")
        node.stop()
        node_thread.join(timeout=2)

    def test_restart_all_requeues_items_and_keeps_prior_attempt_history(self):
        batch = self.service.create_batch({
            "policy_id": "thin-smoke", "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        item = batch["items"][0]
        item["state"] = "stopped"
        item["attempt_number"] = 1
        with self.service._lock, self.service._db:
            self.service._db.execute(
                "UPDATE batches SET state='stopped' WHERE batch_id=?", (batch["batch_id"],),
            )
            self.service._db.execute(
                "UPDATE items SET state='stopped',item_json=? WHERE item_id=?",
                (json.dumps(item), item["item_id"]),
            )
            self.service._db.execute(
                "INSERT INTO executions(execution_id,batch_id,item_id,attempt_number,simulation_run_id,"
                "workstation_id,state) VALUES(?,?,?,?,?,?,?)",
                ("exec-prior", batch["batch_id"], item["item_id"], 1, "sim-prior", "node-gpu-2-ws-01", "stopped"),
            )

        restarted = self.service.restart_batch(batch["batch_id"])

        self.assertIn(restarted["state"], {"queued", "running"})
        completed = self._wait_batch(batch["batch_id"])
        self.assertEqual(completed["items"][0]["state"], "succeeded")
        self.assertEqual(len(completed["items"][0]["attempts"]), 2)
        self.assertEqual(completed["items"][0]["attempts"][0]["execution_id"], "exec-prior")

    def test_batch_status_reports_running_and_completed(self):
        batch = self.service.create_batch({
            "policy_id": "thin-smoke", "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
        })
        self.assertEqual(self.service.batch_status(batch["batch_id"])["status"], "not_started")
        self.service.start_batch(batch["batch_id"])
        self.assertTrue(self.service.batch_status(batch["batch_id"])["is_running"])
        self._wait_batch(batch["batch_id"])
        self.assertEqual(self.service.batch_status(batch["batch_id"])["status"], "completed")

    def test_scheduler_reserves_same_task_wave_up_to_eight_workstations(self):
        created = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 8,
            "task_plan": [{"task_name": "stack_blocks", "seed": 0, "repeat_count": 8}],
        })
        started = self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})
        assigned = [item for item in started["items"] if item["state"] == "assigned"]
        self.assertEqual(len(assigned), 8)
        self.assertEqual(len({item["workstation_id"] for item in assigned}), 8)
        commands = self.service._db.execute(
            "SELECT payload_json FROM commands WHERE command_type='start_execution' "
            "AND json_extract(payload_json,'$.payload.batch_id')=?",
            (created["batch_id"],),
        ).fetchall()
        self.assertEqual(len(commands), 8)
        self.assertEqual({json.loads(row[0])["payload"]["target_wave_size"] for row in commands}, {8})
        completed = self._wait_batch(created["batch_id"])
        self.assertEqual(completed["item_counts"], {"succeeded": 8})

    def test_legacy_max_concurrency_does_not_override_workstation_pool(self):
        self.client.request("POST", "/v1/workstation-pool", {"size": 2})
        created = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 1,
            "task_plan": [{"task_name": "stack_blocks", "seed": 0, "repeat_count": 4}],
        })
        with self.service._lock, self.service._db:
            stored = self.service._db.execute(
                "SELECT config_json FROM batches WHERE batch_id=?", (created["batch_id"],),
            ).fetchone()
            legacy_config = json.loads(stored[0])
            legacy_config["max_concurrency"] = 1
            legacy_config["min_concurrency"] = 1
            self.service._db.execute(
                "UPDATE batches SET config_json=? WHERE batch_id=?",
                (json.dumps(legacy_config), created["batch_id"]),
            )

        started = self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})

        assigned = [item for item in started["items"] if item["state"] == "assigned"]
        self.assertEqual(len(assigned), 2)
        self.assertEqual({item["workstation_id"] for item in assigned}, {
            "node-smoke-gpu-2-ws-01", "node-smoke-gpu-2-ws-02",
        })
        completed = self._wait_batch(created["batch_id"])
        self.assertEqual(completed["item_counts"], {"succeeded": 4})

    def test_policy_reported_capacity_does_not_limit_workstation_wave(self):
        self.client.request("POST", "/v1/workstation-pool", {"size": 2})
        self.client.request("POST", "/v1/policies", {
            "policy_id": "thin-smoke", "ready": True, "max_instances_per_gpu": 1,
        })
        created = self.client.request("POST", "/v1/batches", {
            "policy_id": "thin-smoke", "max_concurrency": 8,
            "task_plan": [{"task_name": "stack_blocks", "seed": 0, "repeat_count": 3}],
        })

        started = self.client.request("POST", f"/v1/batches/{created['batch_id']}/start", {})

        assigned = [item for item in started["items"] if item["state"] == "assigned"]
        self.assertEqual(len(assigned), 2)
        self.assertEqual({item["workstation_id"] for item in assigned}, {
            "node-smoke-gpu-2-ws-01", "node-smoke-gpu-2-ws-02",
        })
        completed = self._wait_batch(created["batch_id"])
        self.assertEqual(completed["item_counts"], {"succeeded": 3})

    def test_policy_capacity_accepts_thirty_but_workstation_pool_remains_independent(self):
        response = self.client.request("POST", "/v1/policies", {
            "policy_id": "thin-smoke", "ready": True, "max_instances_per_gpu": 30,
        })
        self.assertEqual(response["max_instances_per_gpu"], 30)
        self.client.request("POST", "/v1/workstation-pool", {"size": 30})
        with self.assertRaisesRegex(RuntimeError, "between 1 and 30"):
            self.client.request("POST", "/v1/workstation-pool", {"size": 31})

    def test_authentication_rejects_missing_token(self):
        request = urllib.request.Request(self.base_url + "/v1/nodes/node-smoke")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        self.assertEqual(error.exception.code, 401)


if __name__ == "__main__":
    unittest.main()
