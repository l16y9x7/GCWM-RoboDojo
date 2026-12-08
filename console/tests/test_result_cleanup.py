"""Batch overwrite must not wait for unrelated replay catalog construction."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from result_store import ResultStore
from result_store.history import HistoryCatalog, read_json


class ResultCleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, path, document):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")

    def video(self, videos, name, run, batch=None, *, custom=False):
        directory = videos / ("benchmarks/custom10/0.1.0/group/task" if custom else "group/task") / name
        self.write(directory / "manifest.json", {
            "simulation_run_id": run, **({"batch_id": batch} if batch is not None else {}),
        })
        (directory / "head.mp4").write_bytes(b"video")
        return directory

    def test_shared_archive_overwrite_reads_only_selected_batch_metadata(self):
        archive, videos = self.root / "archive", self.root / "videos"
        native = archive / "batch-1/results/native"
        legacy = archive / "batch-1/results/legacy"
        other = archive / "batch-2/results/other"
        self.write(native / "manifest.json", {"identity": {"simulation_run_id": "run-native"}})
        self.write(legacy / "result.json", {"robodojo": {"evaluation_id": "run-legacy"}})
        self.write(other / "result.json", {"robodojo": {"simulation_run_id": "run-other"}})
        (legacy / "messages.json").write_text("must never parse transcript", encoding="utf-8")
        image = legacy / "images" / "deep" / "frame.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"image")
        matched = [self.video(videos, "native", "run-native"),
                   self.video(videos, "legacy", "run-legacy", custom=True),
                   self.video(videos, "orphan", "not-in-records", "batch-1")]
        protected = [self.video(videos, "other", "run-other", "batch-2"),
                     self.video(videos, "collision", "run-native", "batch-2")]
        store = ResultStore(archive, history_root=archive, video_root=videos)

        def metadata_only(path):
            self.assertNotIn("batch-2", path.parts)
            self.assertNotIn(path.name, {"messages.json", "frame.png"})
            return read_json(path)

        with patch.object(store, "list_batch", side_effect=AssertionError("public replay catalog")), \
                patch.object(store.history, "_refresh", side_effect=AssertionError("global history scan")), \
                patch("result_store.history.read_json", side_effect=metadata_only):
            removed = store.delete_batch("batch-1")

        self.assertEqual(removed, {"records": 2, "result_directories": 1, "video_directories": 3})
        self.assertFalse((archive / "batch-1").exists())
        self.assertTrue(other.exists())
        self.assertTrue(all(path.exists() for path in protected))
        self.assertTrue(all(not path.exists() for path in matched))

    def test_separate_history_and_owned_records_are_counted_once(self):
        archive, history, videos = self.root / "owned", self.root / "history", self.root / "videos"
        self.write(archive / "batch-1/results/same/manifest.json",
                   {"identity": {"simulation_run_id": "owned-run"}})
        self.write(history / "batch-1/results/same/batch_runtime.json", {"simulation_run_id": "legacy-run"})
        self.write(history / "batch-1/results/legacy/robodojo.json", {"run_id": "legacy-extra"})
        self.write(history / "batch-1/results/legacy/result.json", {"success": False})
        matched = [self.video(videos, run, run) for run in ("owned-run", "legacy-run", "legacy-extra")]
        store = ResultStore(archive, history_root=history, video_root=videos)
        removed = store.delete_batch("batch-1")
        self.assertEqual(removed, {"records": 2, "result_directories": 2, "video_directories": 3})
        self.assertTrue(all(not path.exists() for path in matched))
        self.assertFalse((archive / "batch-1").exists())
        self.assertFalse((history / "batch-1").exists())

    def test_delete_does_not_wait_for_first_global_refresh(self):
        archive = self.root / "history"
        for operation in ("batch", "record"):
            with self.subTest(operation=operation):
                self.write(archive / "batch-1/results/record/batch_runtime.json", {"simulation_run_id": "run"})
                history = HistoryCatalog(archive)
                finished = threading.Event()
                errors = []

                def remove():
                    try:
                        if operation == "batch":
                            history.delete_batch("batch-1")
                        else:
                            history.delete_record("batch-1", "record")
                    except Exception as exc:
                        errors.append(exc)
                    finally:
                        finished.set()

                history._refresh_lock.acquire()
                worker = threading.Thread(target=remove, daemon=True)
                worker.start()
                try:
                    completed_without_catalog = finished.wait(1)
                finally:
                    history._refresh_lock.release()
                worker.join(5)
                self.assertFalse(errors)
                self.assertTrue(completed_without_catalog, "deletion waited for unrelated global catalog refresh")
                self.assertFalse((archive / "batch-1/results/record").exists())

    def test_invalid_batch_cannot_delete_archive_root(self):
        archive = self.root / "history"
        self.write(archive / "batch-1/results/record/result.json", {"success": True})
        history = HistoryCatalog(archive)
        for batch in (".", "..", "../history", ""):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                history.delete_batch(batch)
        self.assertTrue((archive / "batch-1/results/record/result.json").exists())

    def test_cold_catalog_defers_images_until_selected_replay(self):
        archive, agents = self.root / "history", self.root / "agents"
        for index in range(3):
            directory = archive / f"batch-{index}/results/record"
            self.write(directory / "result.json", {"success": True})
            self.write(directory / "batch_runtime.json", {"simulation_run_id": f"run-{index}"})
            self.write(directory / "images/deep/frame.png", {"image": index})
            agent = agents / f"agent-{index}"
            self.write(agent / "batch_runtime.json", {"batch_id": f"batch-{index}", "simulation_run_id": f"run-{index}"})
            self.write(agent / "steps/0001/cam_head.png", {"agent_image": index})
            (agent / "workspace").mkdir()
            (agent / "workspace/cell_001.py").write_text("print('agent')", encoding="utf-8")
        history = HistoryCatalog(archive, agent_results_root=agents)
        with patch.object(Path, "rglob", side_effect=AssertionError("catalog scanned replay images")):
            rows = history.list()
            summary = history.get("batch-1", "record")
        self.assertEqual(len(rows), 3)
        self.assertFalse(any(a["kind"] == "image" for a in summary["artifacts"]))
        full = history.get_all("batch-1", "record")
        images = [a for a in full["artifacts"] if a["kind"] == "image"]
        self.assertEqual(len(images), 2)
        self.assertIn("cell_001.py", {a["filename"] for a in full["artifacts"]})
        for artifact in images:
            path, _ = history.artifact_path("batch-1", "record", artifact["filename"])
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text()), {"agent_image": 1} if "agent_image_" in artifact["filename"] else {"image": 1})
        self.assertEqual(set(history._details), {("batch-1", "record")})

    def test_delete_during_detail_enumeration_cannot_republish_record(self):
        archive = self.root / "history"
        self.write(archive / "batch-1/results/record/result.json", {"success": True})
        self.write(archive / "batch-1/results/record/images/frame.png", {"image": True})
        history = HistoryCatalog(archive)
        history.list()
        enumerated, release = threading.Event(), threading.Event()
        result = []
        original_record = history._record

        def slow_detail(*args, **kwargs):
            value = original_record(*args, **kwargs)
            enumerated.set()
            release.wait(5)
            return value

        with patch.object(history, "_record", side_effect=slow_detail):
            worker = threading.Thread(target=lambda: result.append(history.get_all("batch-1", "record")), daemon=True)
            worker.start()
            try:
                self.assertTrue(enumerated.wait(2))
                history.delete_batch("batch-1")
            finally:
                release.set()
                worker.join(5)
        self.assertEqual(result, [None])
        self.assertNotIn(("batch-1", "record"), history._details)
        self.assertIsNone(history.get("batch-1", "record"))


if __name__ == "__main__":
    unittest.main()
