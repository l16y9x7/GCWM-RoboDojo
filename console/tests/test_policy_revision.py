"""A session must inherit the code of its process, including shared imports."""
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import urllib.request

from core.codec import decode_policy_session
from core.models import ExecutionIdentity, PolicyDefinition, PolicyInstance, PolicyInstanceState
from policy_xpolicylab.src.access_service import PolicyAccessError, PolicyAccessService
from policy_xpolicylab.src.catalog import load_policy_manifest
from policy_xpolicylab.src.http_api import create_http_server
from policy_xpolicylab.src.instance_manager import PolicyInstanceManager, PolicyLaunchSpec
from policy_xpolicylab.src.package_revision import package_revision
from policy_xpolicylab.src.validator import validate_policy_package
from result_store import ResultStore


class PolicyRevisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.package = self.root / "adapter"
        self.shared = self.root / "shared"
        self.package.mkdir()
        self.shared.mkdir()
        self.source = self.shared / "model.py"
        self.source.write_text("version = 1")
        (self.package / "model.py").write_text(
            "class Model:\n    def reset(self): pass\n    update_obs = get_action = reset\n")
        self.manifest(["shared"])
        self.definition = PolicyDefinition("adapter", "adapter")
        self.spec = PolicyLaunchSpec(command=(sys.executable, "-c", "pass"), port=28900)
        self.pool = {}
        self.manager = Mock()
        self.manager.list.side_effect = lambda policy_id: list(self.pool.values())
        self.manager.get.side_effect = self.pool.__getitem__
        self.manager.stop.side_effect = lambda key, **kwargs: self.pool.pop(key)
        self.manager.start.side_effect = self.spawn
        self.store = ResultStore(self.root / "results")
        self.service = PolicyAccessService(instance_manager=self.manager, results_root=self.store.root,
                                           client_builder=lambda identity, instance: Mock())
        self.addCleanup(self.service.close)

    def manifest(self, dependencies):
        (self.package / "manifest.json").write_text(json.dumps({
            "policy_name": "adapter", "interface_name": "xpolicylab.robodojo",
            "interface_version": "v1", "entrypoint": "model:Model",
            "code_dependencies": dependencies,
        }))

    def register(self):
        self.service.register_policy(self.definition, package_dir=str(self.package), launch_spec=self.spec)

    def spawn(self, policy, spec):
        key = f"i{self.manager.start.call_count}"
        self.pool[key] = PolicyInstance(key, policy, PolicyInstanceState.READY)
        return self.pool[key]

    def run_session(self, name, client=None):
        identity = ExecutionIdentity(batch_id="b", item_id="item", execution_id=f"exec_{name}",
                                     simulation_run_id=name, workstation_id=name)
        return self.service.create_session("adapter", identity, client=client or Mock())

    def test_dependency_replaces_all_six_idle_instances_and_preserves_old_results(self):
        self.register()
        old = [self.run_session(f"run{n}") for n in range(6)]
        for session in old:
            self.service.end_session(session.policy_session_id)
        self.assertEqual(len(self.pool), 6)
        self.source.write_text("version = 2")
        new = self.run_session("next")
        self.assertEqual(self.manager.stop.call_count, 6)
        self.assertEqual(list(self.pool), [new.policy_instance_id])
        self.assertEqual(new.policy_code["dependencies"], ["shared"])
        self.assertNotEqual(new.policy_code["revision"], old[0].policy_code["revision"])
        # The old result can arrive after the pull and after the process is gone.
        for session in (old[0], new):
            row = self.store.create(dict(identity=session.identity.to_dict(), task_name="stack_blocks",
                                         policy_id="adapter", seed=42, result={"success": False}))
            self.assertEqual(row["policy_code"], session.policy_code)

    def test_active_keeps_its_original_version_and_is_retired_after_release(self):
        self.register()
        active = self.run_session("active")
        self.source.write_text("version = 2")
        other = self.run_session("other")
        self.manager.stop.assert_not_called()
        self.assertEqual(self.service.get_session(active.policy_session_id).policy_code, active.policy_code)
        self.service.end_session(active.policy_session_id)
        self.service.end_session(other.policy_session_id)
        reused = self.run_session("again")
        self.manager.stop.assert_called_once_with(active.policy_instance_id)
        self.assertEqual(reused.policy_instance_id, other.policy_instance_id)

    def test_explicit_start_refreshes_registered_snapshot(self):
        self.register()
        self.source.write_text("version = 2")
        started = self.service.start_instance("adapter", self.spec)
        session = self.run_session("first")
        self.assertEqual(started.policy_instance_id, session.policy_instance_id)
        self.assertEqual(session.policy_code["revision"], package_revision(self.package).revision)

    def test_session_and_instance_api_report_the_same_launch_snapshot(self):
        self.register()
        server = create_http_server("127.0.0.1", 0, self.service)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/v1/"
        identity = dict(batch_id="b", execution_id="exec1", policy_id="adapter",
                        simulation_run_id="sim1", workstation_id="w")
        request = urllib.request.Request(url + "policy-sessions", json.dumps({"identity": identity}).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=5) as response:
            document = json.load(response)
        code = decode_policy_session(document).policy_code
        self.assertEqual(code, document["policy_instance"]["policy_code"])
        self.source.write_text("version = 2")
        with urllib.request.urlopen(url + "policies/adapter/instances", timeout=5) as response:
            self.assertEqual(code, json.load(response)["instances"][0]["policy_code"])
        self.assertNotEqual(code["revision"], package_revision(self.package).revision)

    def test_launch_profile_is_reloaded_and_removal_cannot_use_a_stale_command(self):
        path = self.package / "launch.json"
        path.write_text(json.dumps({"command": ["old"], "port": 28900}))
        self.register()
        path.write_text(json.dumps({"command": ["new"], "port": 28900}))
        self.run_session("first")
        self.assertEqual(self.manager.start.call_args.args[1].command, ("new",))
        path.unlink()
        with self.assertRaisesRegex(PolicyAccessError, "launch.json"):
            self.run_session("bad")

    def test_update_during_start_discards_mixed_process_before_binding(self):
        self.register()
        def interrupted(policy, spec):
            self.source.write_text("version = 2")
            return self.spawn(policy, spec)

        self.manager.start.side_effect = interrupted
        with self.assertRaisesRegex(PolicyAccessError, "changed during startup"):
            self.run_session("first")
        self.assertFalse(self.pool)
        self.assertFalse(self.store.record_dir("b", "first").exists())
        self.manager.start.side_effect = self.spawn
        self.assertEqual(self.run_session("second").policy_code["revision"], package_revision(self.package).revision)

    @unittest.skipUnless(hasattr(os, "killpg"), "policy processes use POSIX process groups")
    def test_real_worker_imports_updated_shared_module_even_with_same_size_and_timestamp(self):
        marker = self.root / "worker_version"
        self.service.instance_manager = PolicyInstanceManager(ready_probe=lambda _: marker.exists())
        self.spec = PolicyLaunchSpec(
            command=(sys.executable, "-c",
                     "from shared.model import version; from pathlib import Path; import time; "
                     "Path('worker_version').write_text(str(version)); time.sleep(30)"),
            port=28900, cwd=str(self.root), ready_timeout_s=5,
            env={"PYTHONPYCACHEPREFIX": str(self.root / "bytecode")})
        self.register()
        # Prime the default CPython cache with a valid timestamp for the old code.
        original = self.source.stat()
        py_compile.compile(str(self.source), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        old = self.run_session("old")
        self.assertEqual(marker.read_text(), "1")
        self.service.end_session(old.policy_session_id)
        marker.unlink()
        self.source.write_text("version = 2")
        os.utime(self.source, ns=(original.st_atime_ns, original.st_mtime_ns))
        new = self.run_session("new")
        self.assertNotEqual(old.policy_instance_id, new.policy_instance_id)
        self.assertEqual(marker.read_text(), "2")

    def test_missing_dependency_does_not_reuse_or_kill_an_existing_process(self):
        self.register()
        first = self.run_session("first")
        self.service.end_session(first.policy_session_id)
        self.manifest(["missing"])
        with self.assertRaisesRegex(PolicyAccessError, "sibling"):
            self.run_session("invalid")
        self.manifest(["shared"])
        self.assertEqual(self.run_session("second").policy_instance_id, first.policy_instance_id)

    def test_invalid_dependencies_are_rejected_before_registration(self):
        for names in ("shared", [None], [".."], ["../shared"], ["x/y"], ["x\\y"],
                      ["/abs"], ["C:\\x"], ["adapter"], ["missing"]):
            with self.subTest(names=names):
                self.manifest(names)
                for check in (load_policy_manifest, validate_policy_package, package_revision):
                    with self.assertRaisesRegex(ValueError, "code_dependencies"):
                        check(self.package)
        with self.assertRaises(ValueError):
            self.register()
        self.assertEqual(self.service.list_policies(), ())

    def test_transitive_imports_and_ignored_caches(self):
        nested = self.root / "base"
        nested.mkdir()
        (self.shared / "manifest.json").write_text('{"code_dependencies":["base"]}')
        original = package_revision(self.package)
        self.assertEqual(original.dependencies, ("base", "shared"))
        (nested / "__pycache__").mkdir()
        (nested / "__pycache__" / "x.json").write_text("ignored")
        self.assertEqual(original, package_revision(self.package))
        (nested / "model.py").write_text("version = 2")
        self.assertNotEqual(original, package_revision(self.package))

    def test_undeclared_sibling_is_ignored_but_local_configuration_reloads(self):
        self.manifest([])
        self.register()
        old = self.run_session("old")
        self.service.end_session(old.policy_session_id)
        self.source.write_text("version = 2")
        same = self.run_session("same")
        self.assertEqual(old.policy_instance_id, same.policy_instance_id)
        self.service.end_session(same.policy_session_id)
        (self.package / ".env").write_text("TOKEN=test-secret")
        new = self.run_session("new")
        self.assertNotEqual(new.policy_instance_id, same.policy_instance_id)
        self.assertNotIn("test-secret", json.dumps(new.policy_code))

    def test_storage_failure_releases_reservation_without_killing_server(self):
        self.register()
        with patch("result_store.policy_code.write_policy_code", side_effect=OSError("storage")):
            with self.assertRaisesRegex(PolicyAccessError, "record policy code"):
                self.run_session("first")
        self.manager.stop.assert_not_called()
        self.run_session("next")
        self.assertEqual(self.manager.start.call_count, 1)

    def test_reset_failure_still_records_the_bound_instance(self):
        self.register()
        client = Mock()
        client.reset.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(PolicyAccessError, "reset failed"):
            self.run_session("bad", client)
        batch = self.store.batch_with_policy_errors({
            "batch_id": "b", "items": [{"item_id": "item", "execution_id": "exec_bad",
                                         "simulation_run_id": "bad"}]})
        self.assertEqual(batch["items"][0]["policy_code"], self.service.instance_code("i1"))

    @unittest.skipUnless(shutil.which("git"), "Git unavailable")
    def test_git_is_frozen_on_launch_and_scoped_to_declared_packages(self):
        def git(*args):
            return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                                            "-c", "commit.gpgsign=false", *args], cwd=self.root, text=True).strip()

        git("init", "-q")
        git("add", "shared", "adapter")
        git("commit", "-qm", "initial")
        initial = git("rev-parse", "HEAD")
        self.register()
        first = self.run_session("a")
        self.assertEqual(first.policy_code["git_commit"], initial)
        self.assertFalse(first.policy_code["git_dirty"])
        self.service.end_session(first.policy_session_id)
        (self.root / "unrelated").write_text("test")
        git("add", "unrelated")
        git("commit", "-qm", "other policy")
        same = self.run_session("b")
        self.assertEqual(same.policy_code, first.policy_code)
        self.source.write_text("version = 2")
        changed = self.run_session("c")
        self.assertEqual(changed.policy_code["git_commit"], git("rev-parse", "HEAD"))
        self.assertEqual(changed.policy_code["git_source_commit"], initial)
        self.assertTrue(changed.policy_code["git_dirty"])
