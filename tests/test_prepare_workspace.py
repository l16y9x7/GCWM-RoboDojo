"""Policy setup must work for shared files without changing their owner/mode."""
import importlib.util
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("prepare_workspace", Path(__file__).resolve().parents[1] / "tools/prepare_workspace.py")
workspace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workspace)


class PreparePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "console/policy_xpolicylab/package/example"
        self.target = self.root / "robodojo_env/XPolicyLab/policy/example"
        self.source.mkdir(parents=True)
        (self.source / "model.py").write_bytes(b"new model\n")
        (self.source / "launch.sh").write_bytes(b"#!/bin/sh\nexit 0\n")
        for name, value in (("ROOT", self.root), ("ENV_ROOT", self.root / "robodojo_env"),
                            ("POLICY_PACKAGES", ("example",)), ("POLICY_FILES", ("model.py", "launch.sh"))):
            mock = patch.object(workspace, name, value)
            mock.start()
            self.addCleanup(mock.stop)

    def existing(self, changed=False):
        self.target.mkdir(parents=True)
        for name in workspace.POLICY_FILES:
            target = self.target / name
            target.write_bytes(b"old\n" if changed else (self.source / name).read_bytes())
            target.chmod(0o775 if name.endswith(".sh") else 0o664)

    def test_existing_shared_files_never_require_chmod(self):
        self.existing()
        modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in self.target.iterdir()}
        with patch.object(Path, "chmod", side_effect=PermissionError("not file owner")):
            workspace.prepare_policy()
        self.assertEqual(modes, {p.name: stat.S_IMODE(p.stat().st_mode) for p in self.target.iterdir()})

    def test_changed_existing_files_keep_modes_and_need_no_chmod(self):
        self.existing(changed=True)
        modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in self.target.iterdir()}
        with patch.object(Path, "chmod", side_effect=PermissionError("not file owner")):
            workspace.prepare_policy()
        for name in workspace.POLICY_FILES:
            self.assertEqual((self.target / name).read_bytes(), (self.source / name).read_bytes())
            self.assertEqual(stat.S_IMODE((self.target / name).stat().st_mode), modes[name])

    def test_new_files_receive_default_modes(self):
        original = Path.chmod
        calls = []
        def chmod(path, mode, **kwargs):
            calls.append((path.name, mode))
            return original(path, mode, **kwargs)
        with patch.object(Path, "chmod", chmod):
            workspace.prepare_policy()
        self.assertEqual(calls, [("model.py", 0o644), ("launch.sh", 0o755)])

    def test_check_only_does_not_create_missing_target(self):
        workspace.prepare_policy(check_only=True)
        self.assertFalse(self.target.exists())

    def test_check_only_does_not_update_existing_content(self):
        self.existing(changed=True)
        workspace.prepare_policy(check_only=True)
        self.assertEqual((self.target / "model.py").read_bytes(), b"old\n")

    def denied(self, path, mode):
        actual = os.access
        return patch.object(workspace.os, "access", side_effect=lambda p, m: False if Path(p) == path and m & mode else actual(p, m))

    def test_non_executable_script_fails_before_any_copy(self):
        self.existing(changed=True)
        with self.denied(self.target / "launch.sh", os.X_OK), self.assertRaisesRegex(PermissionError, "script is not executable"):
            workspace.prepare_policy()
        self.assertEqual((self.target / "model.py").read_bytes(), b"old\n")

    def test_unreadable_existing_file_has_explicit_error(self):
        self.existing()
        with self.denied(self.target / "model.py", os.R_OK), self.assertRaisesRegex(PermissionError, "file is not readable"):
            workspace.prepare_policy(check_only=True)

    def test_unchanged_readonly_file_is_allowed(self):
        self.existing()
        with self.denied(self.target / "model.py", os.W_OK):
            workspace.prepare_policy()

    def test_changed_readonly_file_is_rejected_before_writes(self):
        self.existing(changed=True)
        with self.denied(self.target / "launch.sh", os.W_OK), self.assertRaisesRegex(PermissionError, "needs updating but is not writable"):
            workspace.prepare_policy()
        self.assertEqual((self.target / "model.py").read_bytes(), b"old\n")

    def test_missing_file_requires_writable_parent(self):
        with self.denied(self.root, os.W_OK), self.assertRaisesRegex(PermissionError, "parent is not writable"):
            workspace.prepare_policy(check_only=True)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
