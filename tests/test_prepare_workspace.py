import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_workspace_under_test",
    Path(__file__).resolve().parents[1] / "tools/prepare_workspace.py",
)
prepare_workspace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_workspace)


@pytest.fixture
def policy_files(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_workspace, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_workspace, "ENV_ROOT", tmp_path / "robodojo_env")
    monkeypatch.setattr(prepare_workspace, "POLICY_PACKAGES", ("test_policy",))
    monkeypatch.setattr(prepare_workspace, "POLICY_FILES", ("__init__.py", "eval.sh"))
    source = tmp_path / "console/policy_xpolicylab/package/test_policy"
    target = tmp_path / "robodojo_env/XPolicyLab/policy/test_policy"
    source.mkdir(parents=True)
    target.mkdir(parents=True)
    (source / "__init__.py").write_text("# current adapter\n", encoding="utf-8")
    (source / "eval.sh").write_text("#!/bin/sh\necho ready\n", encoding="utf-8")
    return source, target


@pytest.mark.parametrize("needs_update", [False, True])
def test_usable_shared_files_do_not_require_chmod(policy_files, needs_update):
    source, target = policy_files
    for original in source.iterdir():
        (target / original.name).write_bytes(
            b"old contents" if needs_update else original.read_bytes()
        )

    def usable(path, access):
        # Read permission is sufficient for Python files; shell entrypoints also need execution.
        return access == (os.R_OK | os.X_OK if path.suffix == ".sh" else os.R_OK)

    with (
        patch.object(prepare_workspace.os, "access", side_effect=usable),
        patch.object(Path, "chmod", side_effect=PermissionError("owned by another user")) as chmod,
    ):
        prepare_workspace.prepare_policy()
        chmod.assert_not_called()
    for original in source.iterdir():
        assert (target / original.name).read_bytes() == original.read_bytes()


def test_new_files_keep_the_default_permissions(policy_files):
    source, target = policy_files
    original_chmod = Path.chmod
    with patch.object(Path, "chmod", autospec=True, side_effect=original_chmod) as chmod:
        prepare_workspace.prepare_policy()
    assert [call.args for call in chmod.call_args_list] == [
        (target / "__init__.py", 0o644),
        (target / "eval.sh", 0o755),
    ]
    for original in source.iterdir():
        assert (target / original.name).read_bytes() == original.read_bytes()


def test_existing_shell_without_execute_access_is_repaired(policy_files):
    source, target = policy_files
    for original in source.iterdir():
        (target / original.name).write_bytes(original.read_bytes())
    original_chmod = Path.chmod
    with (
        patch.object(
            prepare_workspace.os, "access", side_effect=lambda path, _: path.suffix != ".sh"
        ),
        patch.object(Path, "chmod", autospec=True, side_effect=original_chmod) as chmod,
    ):
        prepare_workspace.prepare_policy()
    chmod.assert_called_once_with(target / "eval.sh", 0o755)


def test_insufficient_permissions_are_not_silently_ignored(policy_files):
    source, target = policy_files
    for original in source.iterdir():
        (target / original.name).write_bytes(original.read_bytes())
    with (
        patch.object(prepare_workspace.os, "access", return_value=False),
        patch.object(Path, "chmod", side_effect=PermissionError("cannot repair permissions")),
        pytest.raises(PermissionError, match="cannot repair permissions"),
    ):
        prepare_workspace.prepare_policy()
