from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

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


if __name__ == "__main__":
    unittest.main()
