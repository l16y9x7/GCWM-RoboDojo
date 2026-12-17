"""Code provenance must follow a scheduled attempt, including failed sessions."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from result_store import ResultStore, ResultStoreError, policy_code
from result_store.policy_code import POLICY_CODE_FILE, read_policy_code, write_policy_code


class PolicyCodeStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = ResultStore(self.root)
        self.identity = {
            "batch_id": "b", "item_id": "item", "simulation_run_id": "sim1",
            "execution_id": "exec1", "policy_id": "p", "policy_instance_id": "inst1",
            "policy_session_id": "session1",
        }
        self.code = {
            "revision": "a" * 64, "git_commit": "b" * 40, "git_dirty": False,
            "dependencies": ["shared"], "extra": {"custom": True},
        }
        self.body = {"identity": self.identity, "task_name": "stack_blocks",
                     "seed": 1, "policy_id": "p", "result": {"success": False}}
        self.directory = self.store.record_dir("b", "sim1")

    def test_registration_freezes_host_metadata_for_lists_details_and_duplicates(self):
        write_policy_code(self.root, self.identity, self.code)
        registered = self.store.create({**self.body, "policy_code": {"revision": "forged"}})
        self.assertEqual(registered["policy_code"], self.code)
        # An archived manifest remains self-contained.
        (self.directory / POLICY_CODE_FILE).unlink()
        self.store.create(self.body)
        self.store.finalize("b", "sim1", {"artifact_status": "complete"})
        for row in (json.loads((self.directory / "manifest.json").read_text()),
                    self.store.get("b", "sim1"), self.store.list_batch("b")["results"][0],
                    self.store.list_all()["results"][0]):
            self.assertEqual(row["policy_code"], self.code)

    def test_failure_before_session_bound_and_retry_remain_separate(self):
        second = {**self.identity, "execution_id": "exec2", "simulation_run_id": "sim2",
                  "policy_session_id": "session2", "policy_instance_id": "inst2"}
        new_code = {**self.code, "revision": "c" * 64, "git_commit": None, "git_dirty": None}
        write_policy_code(self.root, self.identity, self.code)
        write_policy_code(self.root, second, new_code)
        attempts = [{"execution_id": "exec1", "simulation_run_id": "sim1", "state": "exception",
                     "policy_instance_id": None, "policy_session_id": None}, dict(second)]
        item = {**second, "attempts": attempts}
        with patch.object(policy_code, "_snapshot", wraps=policy_code._snapshot) as read:
            self.store.batch_with_policy_errors({"batch_id": "b", "items": [item]})
            self.assertEqual(read.call_count, 2)
        self.assertEqual(item["policy_code"], new_code)
        self.assertEqual([row["policy_code"] for row in attempts], [self.code, new_code])
        self.assertEqual(self.store.list_all()["count"], 0)
        identity = {**self.identity, "policy_session_id": None, "policy_instance_id": None}
        self.assertEqual(self.store.create({**self.body, "identity": identity})["policy_code"], self.code)

    def test_stale_bindings_are_never_attributed_to_another_execution_or_session(self):
        write_policy_code(self.root, self.identity, self.code)
        for key in self.identity:
            with self.subTest(key=key):
                other = {**self.identity, key: "different"}
                self.assertIsNone(read_policy_code(self.root, other))
        other = {**self.identity, "execution_id": "different"}
        self.assertNotIn("policy_code", self.store.create({**self.body, "identity": other}))

    def test_legacy_record_is_unchanged_and_client_cannot_forge_provenance(self):
        write_policy_code(self.root, {"simulation_run_id": "standalone"}, self.code)
        self.assertNotIn("policy_code", self.store.create({**self.body, "policy_code": self.code}))
        for name in (POLICY_CODE_FILE, POLICY_CODE_FILE.upper(), POLICY_CODE_FILE + "."):
            with self.assertRaises(ResultStoreError):
                self.store.put_artifact("b", "sim1", name, BytesIO(b"{}"), 2,
                                        kind="other", content_type="application/json")
        self.assertNotIn("policy_code", self.store.get("b", "sim1"))

    def test_polling_observes_new_binding_and_reuses_parsed_json(self):
        self.assertIsNone(read_policy_code(self.root, self.identity))
        write_policy_code(self.root, self.identity, self.code)
        with patch.object(policy_code.json, "loads", wraps=json.loads) as parse:
            read_policy_code(self.root, self.identity)["dependencies"].clear()
            self.assertEqual(read_policy_code(self.root, self.identity), self.code)
            self.assertEqual(parse.call_count, 1)
        (self.directory / POLICY_CODE_FILE).write_text("{")
        self.assertIsNone(read_policy_code(self.root, self.identity))

    def test_same_binding_is_idempotent_and_conflicts_cannot_overwrite_it(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: write_policy_code(self.root, self.identity, self.code), range(8)))
        with self.assertRaises(ValueError):
            write_policy_code(self.root, self.identity, {**self.code, "revision": "c" * 64})
        self.assertEqual(read_policy_code(self.root, self.identity), self.code)
        self.assertEqual([p.name for p in self.directory.iterdir()], [POLICY_CODE_FILE])

    def test_unsafe_paths_do_not_write_or_read_metadata(self):
        for key in ("batch_id", "simulation_run_id"):
            for value in ("..", "../other", "x/y", "x\\y"):
                identity = {**self.identity, key: value}
                with self.assertRaises(ValueError):
                    write_policy_code(self.root, identity, self.code)
                self.assertIsNone(read_policy_code(self.root, identity))
        self.assertFalse(self.directory.exists())

    def test_symbolic_links_cannot_redirect_binding(self):
        target = self.root / "foreign"
        target.mkdir()
        try:
            (self.root / "b").symlink_to(target, target_is_directory=True)
        except OSError:
            self.skipTest("creating directory symlinks is unavailable")
        with self.assertRaises(ValueError):
            write_policy_code(self.root, self.identity, self.code)
        self.assertEqual(list(target.iterdir()), [])
