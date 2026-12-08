"""Rendering and trust-boundary tests. Synthetic inputs stay in temporary dirs."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/render_tableware_validation_report.py"
SPEC = importlib.util.spec_from_file_location("tableware_report", SCRIPT)
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a9p0AAAAASUVORK5CYII=")


class TablewareValidationReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name).resolve()
        self.output = self.directory / "index.html"

    def test_path_traversal_absolute_urls_and_symlink_escape_rejected(self):
        for name in ("../outside.png", "..\\outside.png", "/tmp/image.png", "C:\\secret.png",
                     "C:secret.png", "https://example.com/image.png", "file:///tmp/a.png",
                     "\\\\server\\share\\a.png", "image.png:stream", "bad\x00.png"):
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                REPORT.safe_media_file(self.directory, name)
        with tempfile.TemporaryDirectory() as other:
            target = Path(other) / "outside.png"
            target.write_bytes(PNG)
            link = self.directory / "link.png"
            try:
                link.symlink_to(target)
            except OSError:
                return  # Windows may not grant symlink privileges.
            with self.assertRaises(ValueError):
                REPORT.safe_media_file(self.directory, "link.png")

    def test_image_is_embedded_and_signature_is_checked(self):
        (self.directory / "head.png").write_bytes(PNG)
        url, mime = REPORT.media_source(self.directory, self.output, "head.png", "image")
        self.assertEqual(mime, "image/png")
        self.assertEqual(base64.b64decode(url.partition(",")[2]), PNG)
        (self.directory / "fake.png").write_text("<script>alert(1)</script>")
        with self.assertRaises(ValueError):
            REPORT.media_source(self.directory, self.output, "fake.png", "image")

    def test_video_embed_limit_and_relative_url(self):
        content = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"
        (self.directory / "clip name.mp4").write_bytes(content)
        url, mime = REPORT.media_source(self.directory, self.output, "clip name.mp4", "video")
        self.assertEqual(mime, "video/mp4")
        self.assertTrue(url.startswith("data:video/mp4;base64,"))
        with patch.object(REPORT, "EMBED_LIMIT", 2):
            url, _ = REPORT.media_source(self.directory, self.output, "clip name.mp4", "video")
        self.assertEqual(url, "clip%20name.mp4")

    def test_untrusted_report_is_escaped_and_missing_phase_is_visible(self):
        attack = '</pre><script>alert("x")</script>'
        report = {"kind": "tableware_environment_smoke", "passed": False, "error": attack,
                  "phases": {"initial": {"sample": {"reasons": [attack]}}}}
        page = REPORT.render_report(report, self.directory, self.output)
        self.assertNotIn(attack, page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("报告尚未记录此阶段", page)
        self.assertIn("验证未通过", page)
        self.assertNotIn("<span class=\"fact\">无大模型请求", page)

    def test_incomplete_passed_flag_does_not_display_overall_success(self):
        page = REPORT.render_report({"passed": True, "checks": {"clock_advances": True}},
                                    self.directory, self.output)
        self.assertIn("报告不完整或状态不一致", page)
        self.assertNotIn("环境验证通过", page)

    def test_capture_errors_clock_and_hash_mismatch_are_visible(self):
        (self.directory / "head.png").write_bytes(PNG)
        phase = {"capture_clock": {"before_seconds": 2.0, "after_seconds": 2.0},
                 "capture_errors": {"render": "render failed", "cam_left_wrist": "missing camera"},
                 "images": {"cam_head": {"file": "head.png", "sha256": "wrong"}}}
        page = REPORT.render_report({"phases": {"initial": phase}}, self.directory, self.output)
        self.assertIn("2.000 → 2.000", page)
        self.assertIn("render failed", page)
        self.assertIn("missing camera", page)
        self.assertIn("媒体 SHA-256 与报告记录不一致", page)
        self.assertNotIn("data:image/png;base64,", page)
        phase["images"]["cam_head"]["sha256"] = hashlib.sha256(PNG).hexdigest()
        page = REPORT.render_report({"phases": {"initial": phase}}, self.directory, self.output)
        self.assertIn("data:image/png;base64,", page)

    def test_cli_writes_only_beneath_input_directory(self):
        source = self.directory / "report.json"
        source.write_text(json.dumps({"kind": "tableware_environment_smoke", "phases": {}}))
        REPORT.main(["--input", str(source), "--output", str(self.output)])
        self.assertIn("验证尚未完成", self.output.read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            REPORT.main(["--input", str(source), "--output", str(self.directory.parent / "bad.html")])


if __name__ == "__main__":
    unittest.main()
