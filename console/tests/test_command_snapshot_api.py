"""The read-only snapshot UI must reject unsupported traces without disconnecting."""
import io
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from result_store import ResultStore
from web.server import _Handler, create_http_server


class CommandSnapshotAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ResultStore(self.temp.name + "/records")
        with patch.dict(os.environ, {
            "BATCH_RESULTS_ROOT": self.temp.name + "/web-results",
            "RESULT_HISTORY_ROOT": self.temp.name + "/history",
            "AGENT_RESULTS_ROOT": self.temp.name + "/agents",
            "VIDEO_STORAGE_DIR": self.temp.name + "/videos",
        }):
            self.web = create_http_server(
                "127.0.0.1", 0, scheduler_url="http://127.0.0.1:1", scheduler_token="test-scheduler",
                policy_url="http://127.0.0.1:1", policy_token="test-policy",
            )
        self.web.result_store = self.store
        self.thread = threading.Thread(target=self.web.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.base = f"http://127.0.0.1:{self.web.server_port}"

    def close_server(self):
        self.web.shutdown()
        self.web.server_close()
        self.thread.join(timeout=2)

    def create_run(self, run):
        self.store.create(dict(
            identity=dict(batch_id="b", item_id="i" + run, execution_id="e" + run,
                          simulation_run_id=run, benchmark_id="custom10", benchmark_version="0.1.0"),
            task_name="arrange_tableware_relations", seed=0, layout_id=2, policy_id="p",
            benchmark_id="custom10", benchmark_version="0.1.0", result={"success": False},
        ))

    def attach(self, run, name, value):
        data = json.dumps(value).encode()
        self.store.put_artifact("b", run, name, io.BytesIO(data), len(data),
                                kind="other", content_type="application/json")

    def request(self, path, body=None):
        request = Request(self.base + path,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def test_array_trace_returns_reason_and_post_cannot_start_replay(self):
        for index, trace in enumerate(([], [{"step": 0, "action": {"joint": [0]}, "status": "executed"}])):
            with self.subTest(trace=trace):
                run = f"r{index}"
                self.create_run(run)
                self.attach(run, "actions.json", trace)
                with patch.object(_Handler, "_proxy") as proxy:
                    status, body = self.request("/api/command-snapshots/results/b/" + run)
                    self.assertEqual(status, 200)
                    self.assertEqual(body["commands"], [])
                    self.assertIn("暂不支持命令回放", body["reason"])
                    self.assertIn("仿真视频", body["reason"])
                    status, body = self.request("/api/command-snapshots/jobs", {
                        "batch_id": "b", "result_id": run, "cell": 1,
                    })
                    self.assertEqual(status, 400)
                    self.assertIn("暂不支持命令回放", body["error"]["message"])
                    proxy.assert_not_called()

    def test_malformed_trace_get_is_a_json_response(self):
        for index, trace in enumerate((None, False, 3, "invalid")):
            with self.subTest(trace=trace):
                run = f"r{index}"
                self.create_run(run)
                self.attach(run, "actions.json", trace)
                status, body = self.request("/api/command-snapshots/results/b/" + run)
                self.assertEqual(status, 200)
                self.assertEqual(body["commands"], [])
                self.assertIn("动作记录格式有误", body["reason"])


if __name__ == "__main__":
    unittest.main()
