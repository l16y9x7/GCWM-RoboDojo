"""Failure/recovery/readiness checks with fake HTTP and Docker; zero policy calls."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from unittest.mock import Mock, patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from custom_benchmark.services.docker_backend import DockerBackend
from custom_benchmark.services.runtime import RuntimeConfig
from custom_benchmark.simulation.recording import save_json


class Contracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.assets = self.root / "assets/releases/custom10-v0.1.0/Assets"
        self.deps = self.root / "runtime/dependencies/custom10-v0.1.0"
        self.assets.mkdir(parents=True)
        (self.deps / "extensions").mkdir(parents=True)
        (self.deps / "material_cache").mkdir()
        self.environment = patch.dict(os.environ, {"CUSTOM_BENCHMARK_ASSETS_ROOT": str(self.assets),
            "CUSTOM_BENCHMARK_DEPENDENCIES_ROOT": str(self.deps), "CUSTOM_BENCHMARK_POLICY_ACCESS_URL": "http://policy.invalid",
            "CUSTOM_BENCHMARK_RESULT_URL": "http://results.invalid", "CUSTOM_BENCHMARK_IMAGE_ID": ""})
        self.environment.start()
        # Exercise this backend contract against an explicit, minimal catalog;
        # production ready-task growth is covered by test_release_integrity.
        catalog = {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "tasks": [{
            "task_id": "arrange_tableware_relations", "status": "ready", "seeds": [0],
            "layouts": {"0": [0]}, "step_limit": 800}]}
        catalog_patch = patch("custom_benchmark.services.release_integrity.load_manifest", return_value=catalog)
        catalog_patch.start()
        self.addCleanup(catalog_patch.stop)
        self.config = RuntimeConfig("node", "1", self.root / "state.sqlite", self.root / "results")
        self.backend = DockerBackend(self.config)
        self.payload = {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "execution_id": "exec1",
                        "simulation_run_id": "sim1", "node_id": "node", "workstation_id": self.config.station_id,
                        "resource_pool_id": self.config.pool_id, "policy_id": "test", "batch_id": "batch1",
                        "item_id": "item1", "task_name": "arrange_tableware_relations", "seed": 0, "layout_id": 0}
        self.run_dir = self.config.results_root / "0.1.0/sim1"
        self.events = []
        self.emit = lambda name, fields: self.events.append((name, fields))

    def tearDown(self):
        self.environment.stop()
        self.temp.cleanup()

    def fake_policy(self, response_edit=None, fail_end=False):
        calls = []
        def request(path, body, **kwargs):
            calls.append((path, body))
            if path.endswith("/end"):
                if fail_end: raise TimeoutError("end temporarily unavailable")
                return {"state": "ended"}
            identity = {**body["identity"], "policy_instance_id": "instance1"}
            if response_edit: response_edit(identity)
            return {"identity": identity}
        self.backend._policy = Mock(side_effect=request)
        return calls

    def test_post_create_setup_failure_always_closes_allocated_session(self):
        calls = self.fake_policy()
        self.backend._run_session = Mock(side_effect=OSError("request write failed"))
        with self.assertRaises(OSError): self.backend.run(self.payload, self.emit, threading.Event())
        allocated = calls[0][1]["identity"]["policy_session_id"]
        self.assertEqual(calls[-1][0], "/v1/policy-sessions/" + allocated + "/end")
        self.assertFalse((self.run_dir / "session_cleanup_pending.json").exists())

    def test_mismatched_response_does_not_close_someone_elses_session(self):
        calls = self.fake_policy(lambda identity: identity.update(policy_session_id="foreign-session"))
        with self.assertRaises(RuntimeError): self.backend.run(self.payload, self.emit, threading.Event())
        self.assertNotIn("foreign-session", calls[-1][0])
        self.assertIn(calls[0][1]["identity"]["policy_session_id"], calls[-1][0])

    def test_nonempty_conflicting_namespace_is_rejected(self):
        calls = self.fake_policy(lambda identity: identity.update(benchmark_id="robodojo"))
        with self.assertRaisesRegex(RuntimeError, "benchmark_id"):
            self.backend.run(self.payload, self.emit, threading.Event())
        self.assertTrue(calls[-1][0].endswith("/end"))

    def test_legacy_missing_namespace_remains_compatible(self):
        self.fake_policy(lambda identity: (identity.pop("benchmark_id"), identity.pop("benchmark_version")))
        self.backend._run_session = Mock(return_value={"success": False, "status": "failed"})
        self.assertEqual(self.backend.run(self.payload, self.emit, threading.Event())["status"], "failed")

    def test_timeout_retains_known_session_cleanup_journal(self):
        self.backend._policy = Mock(side_effect=TimeoutError("server unavailable"))
        with self.assertRaises(TimeoutError): self.backend.run(self.payload, self.emit, threading.Event())
        cleanup = json.loads((self.run_dir / "session_cleanup_pending.json").read_text())
        identity = json.loads((self.run_dir / "identity.json").read_text())
        self.assertEqual(cleanup["policy_session_id"], identity["policy_session_id"])
        self.assertTrue(cleanup["policy_session_id"].startswith("custom10_session_"))

    def publication(self):
        self.run_dir.mkdir(parents=True)
        save_json(self.run_dir / "identity.json", self.payload)
        result = {"success": False, "status": "failed", "benchmark_id": "custom10", "benchmark_version": "0.1.0"}
        save_json(self.run_dir / "result.json", result)
        publisher = Mock()
        publisher.register.return_value = {"result_id": "sim1"}
        publisher.publish_files.return_value = {"status": "partial", "errors": ["upload timeout"]}
        publisher.publish_videos.return_value = {"video_status": "none", "errors": []}
        return result, publisher

    def test_partial_response_is_durable_and_recovery_only_reuploads(self):
        result, publisher = self.publication()
        self.backend.worker_stopped = Mock(return_value=True)
        self.backend._policy = Mock(side_effect=AssertionError("must not create or call policy"))
        with patch("custom_benchmark.services.docker_backend.ResultPublisher", return_value=publisher):
            self.assertFalse(self.backend.publish_result(self.run_dir, self.payload, result, self.emit))
            self.assertTrue((self.run_dir / "publication_pending.json").is_file())
            publisher.publish_files.return_value = {"status": "complete", "errors": []}
            self.assertTrue(self.backend.recover(self.run_dir, self.emit)["recovered"])
        self.assertFalse((self.run_dir / "publication_pending.json").exists())
        self.assertTrue((self.run_dir / "publication.json").is_file())
        self.backend._policy.assert_not_called()

    def test_recovery_does_not_touch_live_worker(self):
        result, publisher = self.publication()
        self.backend.worker_stopped = Mock(return_value=False)
        self.backend.stop = Mock(side_effect=AssertionError("must never stop an active worker"))
        with patch("custom_benchmark.services.docker_backend.ResultPublisher", return_value=publisher):
            self.assertFalse(self.backend.recover(self.run_dir, self.emit)["recovered"])
        publisher.register.assert_not_called()
        self.backend.stop.assert_not_called()

    def test_recovery_rejects_changed_completed_report(self):
        result, publisher = self.publication()
        self.backend.worker_stopped = Mock(return_value=True)
        with patch("custom_benchmark.services.docker_backend.ResultPublisher", return_value=publisher):
            self.backend.publish_result(self.run_dir, self.payload, result, self.emit)
        save_json(self.run_dir / "result.json", {"success": True})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.backend.recover(self.run_dir, self.emit)

    def make_release(self):
        paths = ["Robots/x5/ARX.usd", "Robots/x5/robot_config.yml",
            "Object/CustomBenchmark/Rigid/plate/00002/object.usdz", "Object/CustomBenchmark/Rigid/cup/00006/object.usdz",
            "Object/CustomBenchmark/Rigid/tableware_fork/00000/object.usd", "Object/CustomBenchmark/Rigid/tableware_spoon/00000/object.usd",
            "Object/CustomBenchmark/Geometry/camera_stand/00000/object.usd", "Sensor/Camera/realsense.usd"]
        paths += ["Object/CustomBenchmark/Rigid/plate/00002/metadata.json",
                  "Object/CustomBenchmark/Rigid/plate/00002/description.json",
                  "Eval_Layout/CustomBenchmark/arx_x5/0/arrange_tableware_relations_0.json"]
        for base, names, manifest in [(self.assets, paths, self.assets.parent / "asset_manifest.json"),
                (self.deps, ["extensions/urdf/config/extension.toml", "material_cache/https/cache.bin"], self.deps / "dependency_manifest.json")]:
            files = []
            for name in names:
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = (json.dumps({"Rigid": {"plate": [{"category_idx": 2}]}}).encode()
                        if name.startswith("Eval_Layout/") else b"test")
                path.write_bytes(data)
                files.append({"path": path.relative_to(self.root).as_posix(), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            save_json(manifest, {"benchmark_id": "custom10", "benchmark_version": "0.1.0", "files": files})
        return subprocess.CompletedProcess([], 0, json.dumps([{"Id": "image1", "Config": {"Labels": {
            "org.custombenchmark.id": "custom10", "org.custombenchmark.version": "0.1.0"}}}]), "")

    def test_ready_requires_manifests_and_detects_modified_assets(self):
        inspect = self.make_release()
        with patch("custom_benchmark.services.docker_backend.subprocess.run", return_value=inspect):
            self.assertTrue(self.backend.ready())
            self.assertTrue(self.backend.ready())
            path = self.assets / "Robots/x5/ARX.usd"
            stamp = path.stat().st_mtime_ns
            path.write_bytes(b"edit")
            os.utime(path, ns=(stamp + 1000000, stamp + 1000000))
            self.assertFalse(self.backend.ready())

    def test_ready_rejects_missing_dependency_and_wrong_image(self):
        inspect = self.make_release()
        with patch("custom_benchmark.services.docker_backend.subprocess.run", return_value=inspect):
            (self.deps / "material_cache/https/cache.bin").unlink()
            self.assertFalse(self.backend.ready())
        self.make_release()
        inspect.stdout = json.dumps([{"Id": "image1", "Config": {"Labels": {}}}])
        with patch("custom_benchmark.services.docker_backend.subprocess.run", return_value=inspect):
            self.assertFalse(self.backend.ready())


if __name__ == "__main__":
    unittest.main(verbosity=2)
