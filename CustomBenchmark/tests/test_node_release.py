"""Local temporary-tree checks for the narrow host-agent release helper."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "tools/release_node_files.py"
spec = importlib.util.spec_from_file_location("node_release", SOURCE)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class NodeReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original_root = release.ROOT
        release.ROOT = Path(self.temp.name) / "live"
        self.stage = Path(self.temp.name) / "stage"
        self.stage.mkdir()
        (self.stage / "release_node_files.py").write_bytes(SOURCE.read_bytes())
        files = []
        for relative, old in (("sim_node/agent.py", b"old-agent\n"), ("core/benchmark_registry.py", None)):
            target = release.ROOT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            candidate = self.stage / "candidate" / relative
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"new-file\n")
            if old is not None:
                target.write_bytes(old)
                backup = self.stage / "backup" / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(old)
            files.append({"path": relative, "expected_sha256": hashlib.sha256(old).hexdigest() if old else None,
                          "candidate_sha256": release.digest(candidate), "original_metadata": None})
        self.manifest = {"remote_root": str(release.ROOT), "remote_root_resolved": str(release.ROOT.resolve()),
                         "files": files, "conflicts": [], "apply_script_sha256": release.digest(SOURCE)}
        self.save()

    def save(self):
        (self.stage / "release_manifest.json").write_text(json.dumps(self.manifest))

    def tearDown(self):
        release.ROOT = self.original_root
        self.temp.cleanup()

    def test_check_apply_idempotent_retry_and_rollback(self):
        self.assertEqual(release.apply(self.stage)["changed"], 0)
        self.assertFalse((release.ROOT / "core/benchmark_registry.py").exists())
        self.assertEqual(release.apply(self.stage, "apply")["changed"], 2)
        self.assertEqual(release.apply(self.stage, "apply")["changed"], 0)
        self.assertEqual(release.apply(self.stage, "rollback")["changed"], 2)
        self.assertEqual((release.ROOT / "sim_node/agent.py").read_bytes(), b"old-agent\n")
        self.assertFalse((release.ROOT / "core/benchmark_registry.py").exists())

    def test_drift_aborts_before_any_write(self):
        (release.ROOT / "core/benchmark_registry.py").write_bytes(b"someone-else\n")
        with self.assertRaises(RuntimeError):
            release.apply(self.stage, "apply")
        self.assertEqual((release.ROOT / "sim_node/agent.py").read_bytes(), b"old-agent\n")

    def test_scope_and_payload_hash_are_checked(self):
        self.manifest["files"][1]["path"] = "sim_node/.env"
        self.save()
        with self.assertRaises(ValueError):
            release.apply(self.stage, "apply")
        self.manifest["files"][1]["path"] = "core/benchmark_registry.py"
        self.save()
        (self.stage / "candidate/core/benchmark_registry.py").write_bytes(b"tampered\n")
        with self.assertRaises(ValueError):
            release.apply(self.stage, "apply")


if __name__ == "__main__":
    unittest.main()
