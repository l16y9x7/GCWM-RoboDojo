from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from result_store import ResultStore, ResultStoreError
from task_scheduler.http_api import create_http_server
from task_scheduler.service import SchedulerService


class ResultStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.video_root = Path(self.temp.name) / "videos"
        self.store = ResultStore(self.temp.name, max_artifact_bytes=1024, video_root=self.video_root)
        self.body = {
            "identity": {"batch_id": "batch-1", "item_id": "item-1",
                         "execution_id": "exec-1", "simulation_run_id": "sim-1"},
            "result_id": "sim-1", "task_name": "stack_blocks", "policy_id": "thin-agent",
            "seed": 1, "result": {"success": True, "status": "complete", "environment_success": True},
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_legacy_batch_layout_and_compatibility_sidecars(self):
        registered = self.store.create(self.body)
        directory = Path(registered["record_path"])
        self.assertEqual(directory, Path(self.temp.name) / "batch-1" / "results" / "sim-1")
        self.assertEqual(json.loads((directory / "robodojo.json").read_text())["item_id"], "item-1")
        self.assertTrue((directory / "result.json").is_file())
        final = self.store.finalize("batch-1", "sim-1", {
            "artifact_status": "pending", "duration_seconds": 12.5,
        })
        self.assertTrue(final["result"]["success"])
        self.assertEqual(json.loads((directory / "result.json").read_text())["status"], "complete")
        self.assertEqual(json.loads((directory / "batch_runtime.json").read_text())["duration_seconds"], 12.5)
        self.assertEqual(json.loads((directory / "batch_runtime.json").read_text())["episode_duration_seconds"], 12.5)

    def test_explicit_layout_survives_duplicate_registration_and_sidecar_write(self):
        record = self.store.create({**self.body, "layout_id": 0})
        self.store.create(self.body)
        directory = Path(record["record_path"])
        for name in ("manifest.json", "robodojo.json"):
            data = json.loads((directory / name).read_text())
            self.assertEqual((data["seed"], data["layout_id"]), (1, 0))
        with self.assertRaises(ResultStoreError):
            self.store.create({**self.body, "layout_id": 2})

    def test_list_exposes_episode_timing_from_legacy_runtime_sidecar(self):
        registered = self.store.create(self.body)
        directory = Path(registered["record_path"])
        (directory / "batch_runtime.json").write_text(json.dumps({
            "episode_started_at": "2026-11-20T01:00:00.000Z",
            "episode_duration_seconds": 17.5,
        }))

        listed = self.store.list_batch("batch-1")["results"][0]

        self.assertEqual(listed["started_at"], "2026-11-20T01:00:00.000Z")
        self.assertEqual(listed["duration_seconds"], 17.5)

    def test_artifact_streaming_is_hashed_and_idempotent(self):
        self.store.create(self.body)
        content = b"video-data"
        artifact = self.store.put_artifact(
            "batch-1", "sim-1", "episode_cam_front.mp4", BytesIO(content), len(content),
            kind="video", content_type="video/mp4", camera="head",
        )
        duplicate = self.store.put_artifact(
            "batch-1", "sim-1", "episode_cam_front.mp4", BytesIO(content), len(content),
            kind="video", content_type="video/mp4", camera="head",
        )
        self.assertEqual(artifact, duplicate)
        video_path = self.video_root / "generalization/stack_blocks/sim-1/episode_cam_front.mp4"
        self.assertEqual(video_path.read_bytes(), content)
        video_manifest = json.loads((video_path.parent / "manifest.json").read_text())
        self.assertEqual(video_manifest["simulation_run_id"], "sim-1")
        self.assertEqual(video_manifest["videos"], [{
            "camera": "head", "filename": "episode_cam_front.mp4", "sha256": artifact["sha256"],
        }])
        self.store.create(self.body)
        public_artifact = self.store.get("batch-1", "sim-1")["artifacts"][0]
        self.assertEqual(public_artifact, {
            **artifact,
            "storage_path": str(video_path.resolve()),
        })
        self.assertEqual(self.store.list_batch("batch-1")["count"], 1)

    def test_global_catalog_replay_and_registered_artifact_lookup(self):
        self.store.create(self.body)
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": "stack the blocks"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
            ]},
            {"role": "assistant", "reasoning_content": "inspect and place", "tool_calls": [
                {"id": "call-1", "function": {"name": "python", "arguments": "{\"code\": \"robo.pick()\"}"}},
            ]},
            {"role": "tool", "content": "{\"stdout\": \"grasped\", \"cell\": 1}"},
        ]
        payload = json.dumps(messages).encode()
        self.store.put_artifact("batch-1", "sim-1", "messages.json", BytesIO(payload), len(payload),
                                kind="other", content_type="application/json")
        calls = b'{"cell":1,"tool":"pick","ok":true,"elapsed_s":1.2}\n'
        self.store.put_artifact("batch-1", "sim-1", "calls.jsonl", BytesIO(calls), len(calls),
                                kind="other", content_type="application/x-ndjson")
        self.store.put_artifact("batch-1", "sim-1", "sample.bin", BytesIO(b"sample"), 6,
                                kind="sample", content_type="application/octet-stream")

        catalog = self.store.list_all(limit=10)
        detail = self.store.get("batch-1", "sim-1")
        replay = self.store.replay("batch-1", "sim-1")
        path, artifact = self.store.artifact_path("batch-1", "sim-1", "messages.json")

        self.assertEqual(catalog["count"], 1)
        self.assertFalse(any(row["kind"] == "sample" for row in catalog["results"][0]["artifacts"]))
        self.assertFalse(any(row["kind"] == "sample" for row in detail["artifacts"]))
        self.assertEqual([row["type"] for row in replay["events"]], ["user", "function_call", "tool_output", "episode_result"])
        self.assertEqual(replay["events"][1]["code"], "robo.pick()")
        self.assertEqual(replay["events"][0]["images"][0]["src"], "data:image/png;base64,aGVsbG8=")
        self.assertEqual(replay["events"][1]["steps"][0]["tool"], "pick")
        self.assertEqual(artifact["filename"], path.name)
        with self.assertRaises(ResultStoreError):
            self.store.artifact_path("batch-1", "sim-1", "../outside")

    def test_delete_record_removes_record_files_and_returns_empty_catalog(self):
        self.store.create(self.body)
        self.store.put_artifact("batch-1", "sim-1", "front.mp4", BytesIO(b"video"), 5,
                                kind="video", content_type="video/mp4", camera="head")

        deleted = self.store.delete_record("batch-1", "sim-1")

        self.assertEqual(deleted["result_directories"], 1)
        self.assertFalse((Path(self.temp.name) / "batch-1").exists())
        self.assertFalse((self.video_root / "generalization/stack_blocks/sim-1").exists())
        self.assertEqual(self.store.list_all()["count"], 0)

    def test_delete_batch_removes_all_stored_batch_files(self):
        self.store.create(self.body)
        self.store.create({**self.body, "identity": {**self.body["identity"],
                            "simulation_run_id": "sim-2"}, "result_id": "sim-2"})

        deleted = self.store.delete_batch("batch-1")

        self.assertEqual(deleted["records"], 2)
        self.assertFalse((Path(self.temp.name) / "batch-1").exists())
        self.assertEqual(self.store.list_all()["count"], 0)

    def test_shared_archive_writes_video_to_legacy_tree_and_clear_preserves_unowned_history(self):
        archive = Path(self.temp.name) / "batch_results"
        videos = Path(self.temp.name) / ".videos"
        store = ResultStore(archive, history_root=archive, video_root=videos)
        owned = store.create(self.body)
        store.put_artifact("batch-1", "sim-1", "cam_head.mp4", BytesIO(b"owned"), 5,
                           kind="video", content_type="video/mp4", camera="head")

        legacy = archive / "batch-legacy" / "results" / "old-record"
        legacy.mkdir(parents=True)
        (legacy / "result.json").write_text(json.dumps({"task": "stack_bowls", "success": True}))
        (legacy / "batch_runtime.json").write_text(json.dumps({"simulation_run_id": "old-run"}))
        old_video = videos / "generalization" / "stack_bowls" / "old-run"
        old_video.mkdir(parents=True)
        (old_video / "cam_head.mp4").write_bytes(b"legacy")
        (old_video / "manifest.json").write_text(json.dumps({
            "simulation_run_id": "old-run", "batch_id": "batch-legacy",
            "videos": [{"camera": "head", "filename": "cam_head.mp4"}],
        }))

        result = store.get("batch-1", owned["result_id"])
        self.assertEqual(result["artifacts"][0]["storage_path"], str(
            (videos / "generalization/stack_blocks/sim-1/cam_head.mp4").resolve()))
        self.assertEqual(store.clear_records(), 1)
        self.assertFalse((archive / "batch-1").exists())
        self.assertFalse((videos / "generalization/stack_blocks/sim-1").exists())
        self.assertTrue(legacy.exists())
        self.assertTrue(old_video.exists())

    def test_replay_uses_runtime_events_when_transcript_is_not_available(self):
        self.store.create(self.body)
        events = (
            '{"type":"assistant","reasoning_content":"place the object",'
            '"tool_calls":[{"id":"call-1","function":{"name":"python",'
            '"arguments":"{\\"code\\": \\"robo.place()\\"}"}}]}\n'
            '{"type":"tool_result","content":"{\\"stdout\\": \\"placed\\"}",'
            '"elapsed_s":2.4,"ok":true}\n'
        ).encode()
        self.store.put_artifact(
            "batch-1", "sim-1", "openai_events.jsonl", BytesIO(events), len(events),
            kind="other", content_type="application/x-ndjson",
        )

        replay = self.store.replay("batch-1", "sim-1")

        self.assertTrue(replay["available"])
        self.assertEqual([row["type"] for row in replay["events"]], [
            "function_call", "tool_output", "episode_result",
        ])
        self.assertEqual(replay["events"][0]["code"], "robo.place()")
        self.assertEqual(replay["events"][1]["text"], "placed")

    def test_replay_without_tui_artifacts_is_an_explicit_empty_state(self):
        self.store.create(self.body)

        replay = self.store.replay("batch-1", "sim-1")

        self.assertFalse(replay["available"])
        self.assertEqual(replay["events"][0]["type"], "episode_result")
        self.assertIn("尚未登记策略交互记录", replay["reason"])

    def test_duplicate_registration_preserves_uploaded_and_finalized_artifact_state(self):
        self.store.create(self.body)
        self.store.put_artifact(
            "batch-1", "sim-1", "capture.mp4", BytesIO(b"video"), 5,
            kind="video", content_type="video/mp4", camera="head",
        )
        finalized = self.store.finalize("batch-1", "sim-1", {
            "artifact_status": "complete", "video_status": "complete",
            "started_at": "2026-11-20T01:00:00.000Z",
            "finished_at": "2026-11-20T01:02:03.000Z", "duration_seconds": 12.5,
        })

        duplicate = self.store.create(self.body)

        self.assertEqual(duplicate["artifact_status"], "complete")
        self.assertEqual(duplicate["video_status"], "complete")
        self.assertEqual(duplicate["finished_at"], finalized["finished_at"])
        self.assertEqual(duplicate["started_at"], finalized["started_at"])
        self.assertEqual(duplicate["duration_seconds"], 12.5)
        self.assertEqual(duplicate["artifacts"], finalized["artifacts"])

    def test_refuses_path_escape_identity_and_result_conflicts(self):
        self.body["identity"]["batch_id"] = "../outside"
        with self.assertRaises(ResultStoreError):
            self.store.create(self.body)
        self.body["identity"]["batch_id"] = ".."
        with self.assertRaises(ResultStoreError):
            self.store.create(self.body)
        self.body["identity"]["batch_id"] = "batch-1"
        self.store.create(self.body)
        conflicting = {**self.body, "result": {"success": False}}
        with self.assertRaises(ResultStoreError):
            self.store.create(conflicting)

    def test_http_register_stream_upload_and_query(self):
        service = SchedulerService(str(Path(self.temp.name) / "scheduler.sqlite3"))
        server = create_http_server("127.0.0.1", 0, service, token="secret", result_store=self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            body = json.dumps(self.body).encode()
            request = Request(base + "/v1/results", data=body, method="POST", headers={
                "Authorization": "Bearer secret", "Content-Type": "application/json",
            })
            with urlopen(request, timeout=2) as response:
                self.assertEqual(response.status, 201)
            upload = Request(base + "/v1/results/batch-1/sim-1/artifacts/capture.mp4",
                             data=b"mp4", method="PUT", headers={
                                 "Authorization": "Bearer secret", "Content-Type": "video/mp4",
                                 "Content-Length": "3", "X-Artifact-Kind": "video",
                                 "X-Video-Camera": "head",
                             })
            with urlopen(upload, timeout=2) as response:
                self.assertEqual(json.loads(response.read())["size_bytes"], 3)
            query = Request(base + "/v1/batches/batch-1/results", headers={"Authorization": "Bearer secret"})
            with urlopen(query, timeout=2) as response:
                self.assertEqual(json.loads(response.read())["count"], 1)
            catalog = Request(base + "/v1/results?limit=10", headers={"Authorization": "Bearer secret"})
            with urlopen(catalog, timeout=2) as response:
                self.assertEqual(json.loads(response.read())["count"], 1)
            ranged = Request(base + "/v1/results/batch-1/sim-1/artifacts/capture.mp4",
                             headers={"Authorization": "Bearer secret", "Range": "bytes=1-2"})
            with urlopen(ranged, timeout=2) as response:
                self.assertEqual(response.status, 206)
                self.assertEqual(response.read(), b"p4")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            service.close()

    def test_dedicated_video_upload_endpoint_writes_legacy_video_layout(self):
        service = SchedulerService(str(Path(self.temp.name) / "video-scheduler.sqlite3"))
        server = create_http_server("127.0.0.1", 0, service, token="secret", result_store=self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            body = json.dumps(self.body).encode()
            register = Request(base + "/v1/results", data=body, method="POST", headers={
                "Authorization": "Bearer secret", "Content-Type": "application/json",
            })
            with urlopen(register, timeout=2):
                pass
            upload = Request(
                base + "/v1/videos/batch-1/sim-1/head/cam_head.mp4", data=b"video-bytes", method="PUT",
                headers={"Authorization": "Bearer secret", "Content-Type": "video/mp4",
                         "Content-Length": "11", "X-Video-Camera": "head",
                         "X-Video-Filename": "cam_head.mp4"},
            )
            with urlopen(upload, timeout=2) as response:
                artifact = json.loads(response.read())
            video_finalize = Request(
                base + "/v1/videos/batch-1/sim-1/finalize",
                data=json.dumps({"video_status": "complete"}).encode(), method="POST",
                headers={"Authorization": "Bearer secret", "Content-Type": "application/json"},
            )
            with urlopen(video_finalize, timeout=2) as response:
                self.assertEqual(json.loads(response.read())["video_status"], "complete")
            expected = self.video_root / "generalization/stack_blocks/sim-1/cam_head.mp4"
            self.assertEqual(expected.read_bytes(), b"video-bytes")
            record = self.store.get("batch-1", "sim-1")
            self.assertEqual(record["artifacts"][0]["camera"], "head")
            self.assertEqual(record["artifacts"][0]["storage_path"], str(expected.resolve()))
            manifest = json.loads((expected.parent / "manifest.json").read_text())
            self.assertEqual(manifest["videos"][0]["filename"], "cam_head.mp4")
            self.assertEqual(artifact["relative_path"], "generalization/stack_blocks/sim-1/cam_head.mp4")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            service.close()

    def test_http_result_and_video_publish_updates_the_same_scheduled_item(self):
        service = SchedulerService(str(Path(self.temp.name) / "integrated-scheduler.sqlite3"))
        server = create_http_server("127.0.0.1", 0, service, token="secret", result_store=self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def request(method, path, body=None, extra_headers=None):
            headers = {"Authorization": "Bearer secret"}
            raw = None
            if body is not None:
                headers["Content-Type"] = "application/json"
                raw = json.dumps(body).encode()
            headers.update(extra_headers or {})
            req = Request(base + path, data=raw, method=method, headers=headers)
            with urlopen(req, timeout=2) as response:
                data = response.read()
                return json.loads(data) if data else None

        try:
            service.register_policy("thin-agent")
            service.register_node({
                "node_id": "node-1",
                "resource_pools": [{
                    "resource_pool_id": "node-1-gpu-2", "gpu_id": "2",
                    "memory_total_mib": 32768, "memory_free_mib": 24000,
                    "memory_stable": True, "active_execution_ids": [],
                }],
                "workstations": [{"workstation_id": "node-1-gpu-2-ws-01",
                                  "resource_pool_id": "node-1-gpu-2"}],
            })
            batch = service.create_batch({
                "policy_id": "thin-agent", "max_concurrency": 1,
                "task_plan": [{"task_name": "stack_blocks", "seed": 2}],
            })
            service.start_batch(batch["batch_id"])
            command = service.poll_commands("node-1", 0)[0]
            identity = {
                key: command["payload"][key]
                for key in (
                    "batch_id", "item_id", "execution_id", "simulation_run_id", "node_id",
                    "resource_pool_id", "workstation_id", "process_id", "gpu_id", "policy_id",
                    "policy_instance_id", "policy_session_id", "config_version",
                )
                if command["payload"].get(key) is not None
            }

            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-command-accepted", "event_type": "command_accepted",
                **identity, "command_id": command["command_id"],
            })
            identity.update({
                "process_id": "container-gpu-2",
                "policy_instance_id": "policy_instance_1",
                "policy_session_id": "policy_session_1",
            })
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-policy-session-bound", "event_type": "policy_session_bound",
                **identity,
            })
            for event_type, extras in (
                ("execution_preparing", {}),
                ("execution_started", {"started_at": "2026-11-20T01:00:00.000Z", "step_limit": 923}),
            ):
                request("POST", "/v1/nodes/node-1/events", {
                    "event_id": f"evt-{event_type}", "event_type": event_type,
                    **identity, **extras,
                })

            result = {"success": True, "status": "complete", "environment_success": True}
            record = request("POST", "/v1/results", {
                "identity": identity, "result_id": identity["simulation_run_id"],
                "task_name": "stack_blocks", "policy_id": "thin-agent", "seed": 7,
                "result": result, "report_path": "/sim/eval_result/_result.json",
            })
            self.assertEqual((record["step_limit"], record["step_limit_source"]), (923, "runtime"))
            self.assertIsNone(service.execution_step_limit(dict(identity, execution_id="previous")))
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-result-registered", "event_type": "result_registered",
                **identity, "result_id": record["result_id"], "record_path": record["record_path"],
                "stored_report_path": record["report_path"],
            })
            report_upload = Request(
                base + f"/v1/results/{identity['batch_id']}/{identity['simulation_run_id']}/artifacts/_result.json",
                data=json.dumps(result).encode(), method="PUT", headers={
                    "Authorization": "Bearer secret", "Content-Type": "application/json",
                    "Content-Length": str(len(json.dumps(result).encode())),
                    "X-Artifact-Kind": "result",
                },
            )
            with urlopen(report_upload, timeout=2) as response:
                report_artifact = json.loads(response.read())
            upload = Request(
                base + f"/v1/results/{identity['batch_id']}/{identity['simulation_run_id']}/artifacts/capture.mp4",
                data=b"video", method="PUT", headers={
                    "Authorization": "Bearer secret", "Content-Type": "video/mp4",
                    "Content-Length": "5", "X-Artifact-Kind": "video",
                    "X-Video-Camera": "head",
                },
            )
            with urlopen(upload, timeout=2) as response:
                artifact = json.loads(response.read())
            finalized = request("POST", f"/v1/results/{identity['batch_id']}/{identity['simulation_run_id']}/finalize", {
                "artifact_status": "complete", "video_status": "complete",
                "finished_at": "2026-11-20T01:00:12.500Z", "duration_seconds": 12.5,
            })
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-artifacts-published", "event_type": "artifacts_published",
                **identity, "artifact_status": finalized["artifact_status"],
                "artifact_count": 1,
            })
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-videos-published", "event_type": "videos_published",
                **identity, "video_status": finalized["video_status"], "video_count": 1,
            })
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-execution-finished", "event_type": "execution_finished",
                **identity, "finished_at": "2026-11-20T01:00:12.500Z",
                "duration_seconds": 12.5, "result": result,
            })
            request("POST", "/v1/nodes/node-1/events", {
                "event_id": "evt-execution-released", "event_type": "execution_released",
                **identity, "resource_pool_id": identity["resource_pool_id"],
                "memory_free_mib": 24000, "observed_at": "2026-11-20T01:00:13.000Z",
            })

            item = service.get_batch(batch["batch_id"])["items"][0]
            listed = request("GET", f"/v1/batches/{batch['batch_id']}/results")
            fetched = request("GET", f"/v1/results/{batch['batch_id']}/{identity['simulation_run_id']}")
            self.assertEqual(item["state"], "succeeded")
            self.assertEqual(item["result_id"], identity["simulation_run_id"])
            self.assertEqual(item["artifact_status"], "complete")
            self.assertEqual(item["video_status"], "complete")
            self.assertEqual(item["policy_session_id"], "policy_session_1")
            self.assertEqual(listed["count"], 1)
            self.assertEqual(fetched["identity"]["execution_id"], identity["execution_id"])
            self.assertEqual(fetched["identity"]["policy_session_id"], "policy_session_1")
            record_dir = Path(fetched["record_path"])
            self.assertEqual(fetched["artifacts"], [
                {**report_artifact, "storage_path": str((record_dir / report_artifact["filename"]).resolve())},
                {**artifact, "storage_path": str((
                    self.video_root / "generalization" / "stack_blocks"
                    / identity["simulation_run_id"] / artifact["filename"]
                ).resolve())},
            ])
            self.assertEqual(fetched["report_path"], record["report_path"])
            self.assertTrue(Path(fetched["report_path"]).is_file())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            service.close()


if __name__ == "__main__":
    unittest.main()
