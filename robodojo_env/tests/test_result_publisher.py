from __future__ import annotations

from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from env.reward_manager.diagnostics import ScoreDiagnostics, score_diagnostics_path
from sim_execution.result_publisher import ResultPublisher, result_files


class ResultUploadHandler(BaseHTTPRequestHandler):
    uploaded = b""
    authorization = ""
    request_path = ""
    video_camera = ""

    def do_PUT(self):  # noqa: N802
        type(self).authorization = self.headers.get("Authorization", "")
        type(self).request_path = self.path
        type(self).video_camera = self.headers.get("X-Video-Camera", "")
        length = int(self.headers["Content-Length"])
        type(self).uploaded = self.rfile.read(length)
        raw = json.dumps({"filename": self.path.rsplit("/", 1)[-1],
                          "kind": self.headers.get("X-Artifact-Kind", "video")}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, _format, *_args):
        return


class ResultPublisherTests(unittest.TestCase):
    def test_upload_streams_binary_file_and_authenticates(self):
        body = bytes(range(256)) * 8192
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_front.mp4"
            path.write_bytes(body)
            server = ThreadingHTTPServer(("127.0.0.1", 0), ResultUploadHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                publisher = ResultPublisher(f"http://127.0.0.1:{server.server_port}", "token")
                result = publisher._upload("batch-1", "sim-1", path, "video")
                self.assertEqual(result["kind"], "video")
                self.assertEqual(ResultUploadHandler.uploaded, body)
                self.assertEqual(ResultUploadHandler.authorization, "Bearer token")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_video_upload_uses_dedicated_endpoint_and_camera_identity(self):
        body = b"video-content"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode_cam_head.mp4"
            path.write_bytes(body)
            server = ThreadingHTTPServer(("127.0.0.1", 0), ResultUploadHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                publisher = ResultPublisher(f"http://127.0.0.1:{server.server_port}", "token")
                result = publisher._upload_video("batch-1", "sim-1", path, "head")
                self.assertEqual(result["filename"], "episode_cam_head.mp4")
                self.assertEqual(ResultUploadHandler.request_path,
                                 "/v1/videos/batch-1/sim-1/head/episode_cam_head.mp4")
                self.assertEqual(ResultUploadHandler.video_camera, "head")
                self.assertEqual(ResultUploadHandler.uploaded, body)
                self.assertEqual(ResultUploadHandler.authorization, "Bearer token")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_result_file_discovery_only_includes_finished_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "_result.json"
            report.write_text("{}", encoding="utf-8")
            video = root / "episode_front.mp4"
            video.write_bytes(b"video")
            (root / "unfinished.tmp.mp4").write_bytes(b"temp")
            discovered = result_files(str(report), str(root / "missing.log"))
            self.assertEqual([(path.name, kind) for path, kind in discovered], [
                ("_result.json", "result"), ("episode_front.mp4", "video"),
            ])

    def test_result_file_discovery_finds_videos_without_native_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "episode_cam_head_fail.mp4"
            video.write_bytes(b"video")

            discovered = result_files(str(root / "_result.json"), str(root / "missing.log"))

            self.assertEqual([(path.name, kind) for path, kind in discovered], [
                ("episode_cam_head_fail.mp4", "video"),
            ])

    def test_score_logs_follow_run_when_a_resident_slot_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            world = SimpleNamespace(num_envs=2, run_id="resident", take_action_cnt=[3, 8],
                                    station_items=[{"simulation_run_id": "sim-a"}, {"simulation_run_id": "sim-b"}],
                                    score_archive_root=root)
            diagnostics = ScoreDiagnostics(world)
            worker_log = StringIO()
            with redirect_stderr(worker_log):
                diagnostics._emit(0, "check")
                diagnostics._emit(1, "check")
                diagnostics._emit(0, "final", score=50)
                world.station_items[:] = [{"simulation_run_id": "sim-c"}, None]
                diagnostics._emit(0, "check")
                diagnostics._emit(1, "check")
            events = [json.loads(line) for line in worker_log.getvalue().splitlines()]
            for run, expected in (("sim-a", [events[0], events[2]]), ("sim-b", [events[1]]),
                                  ("sim-c", [events[3]])):
                path = score_diagnostics_path(root, run)
                archived = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(archived, expected)
                self.assertEqual({event["simulation_run_id"] for event in archived}, {run})
                self.assertEqual(result_files(str(root / "_result.json"), str(root / "missing.log"),
                                              score_log=path), [(path, "log")])
            self.assertFalse(score_diagnostics_path(root, "resident").exists())


if __name__ == "__main__":
    unittest.main()
