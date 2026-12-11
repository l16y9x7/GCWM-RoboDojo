"""Storage layout contracts, including compatibility with existing flat logs."""

import ast
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from result_store import ResultStore
from result_store.migrate_layout import apply_moves, plan_moves
from XPolicyLab.utils.result_paths import allocate_result_directory, result_directory


def episode_allocator(model_path):
    # Exercise the real adapter's storage entry point without importing its robot SDK.
    fn = next(node for node in ast.parse(model_path.read_text(encoding="utf-8")).body
              if isinstance(node, ast.FunctionDef) and node.name == "_episode_directory")
    scope = dict(Path=Path, Any=object, tempfile=tempfile)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(model_path), "exec"), scope)
    return scope[fn.name]


class ResultLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.database = self.root / "scheduler.sqlite3"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.executescript(
                "CREATE TABLE batches(batch_id TEXT, config_json TEXT);"
                "CREATE TABLE items(item_id TEXT, batch_id TEXT, ordinal INTEGER, "
                "item_json TEXT, state TEXT DEFAULT 'queued');"
            )
            db.execute(
                "INSERT INTO batches VALUES (?,?)",
                ("batch_abc", json.dumps({"name": "GCWM 碗测试"})),
            )
            db.execute(
                "INSERT INTO items(item_id,batch_id,ordinal,item_json) VALUES (?,?,?,?)",
                (
                    "batch_abc_item_0024",
                    "batch_abc",
                    24,
                    json.dumps({"task_name": "stack_blocks", "layout_id": 1, "seed": 0}),
                ),
            )
        self.runtime = dict(
            batch_id="batch_abc",
            item_id="batch_abc_item_0024",
            simulation_run_id="sim_one",
            execution_id="exec_one",
        )

    def allocate(self, runtime=None, **kwargs):
        return allocate_result_directory(
            self.root / "results",
            runtime if runtime is not None else self.runtime,
            database=self.database,
            **kwargs,
        )

    def test_batch_name_and_instance_are_resolved_without_changing_task_input(self):
        self.runtime["task"] = "unknown"
        directory = self.allocate(task="unknown", layout=-1)
        self.assertEqual(directory.parent.name, "GCWM_碗测试__batch_abc")
        self.assertEqual(directory.name, "0024_stack_blocks_l1_s0__sim_one")
        self.assertEqual(self.runtime["task"], "unknown")
        self.assertEqual(self.runtime["batch_name"], "GCWM 碗测试")
        self.assertEqual(
            self.runtime["result_relative_dir"],
            directory.relative_to(self.root / "results").as_posix(),
        )

    def test_retry_and_concurrent_allocations_never_overwrite(self):
        first = self.allocate()
        (first / "prompt.txt").write_text("original")
        with ThreadPoolExecutor(max_workers=5) as pool:
            paths = list(pool.map(lambda _: self.allocate(dict(self.runtime)), range(8)))
        self.assertEqual(len(set(paths + [first])), 9)
        self.assertEqual((first / "prompt.txt").read_text(), "original")
        other = self.allocate({**self.runtime, "simulation_run_id": "sim_retry"})
        self.assertIn("sim_retry", other.name)

    def test_same_batch_name_different_ids_and_unsafe_names_are_distinct(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute(
                "UPDATE batches SET config_json=?", (json.dumps({"name": "../../测试 / a:b"}),)
            )
            db.execute(
                "INSERT INTO batches VALUES (?,?)",
                ("batch_other", json.dumps({"name": "../../测试 / a:b"})),
            )
        first = self.allocate()
        second = self.allocate({**self.runtime, "batch_id": "batch_other"})
        self.assertNotEqual(first.parent, second.parent)
        for directory in (first, second):
            self.assertEqual(len(directory.relative_to(self.root / "results").parts), 2)
            self.assertTrue(directory.resolve().is_relative_to(self.root / "results"))

    def test_missing_database_falls_back_without_creating_database(self):
        missing = self.root / "missing.sqlite3"
        path, metadata = result_directory(self.runtime, task="stack_bowls", database=missing)
        self.assertFalse(missing.exists())
        self.assertEqual(path.parent.name, "batch_abc__batch_abc")
        self.assertIn("0024_stack_bowls__sim_one", path.name)
        self.assertEqual(metadata["batch_name"], "batch_abc")

    @unittest.skipIf(os.name == "nt", "POSIX shared-directory permissions")
    def test_new_batch_preserves_shared_root_permissions(self):
        root = self.root / "results"
        root.mkdir()
        root.chmod(0o777)
        directory = self.allocate()
        self.assertEqual(directory.parent.stat().st_mode & 0o777, 0o777)

    def test_api_labels_do_not_require_database_access(self):
        metadata = {
            **self.runtime,
            "batch_name": "API batch",
            "log_task_name": "stack_bowls",
            "layout_id": 2,
            "eval_seed": 3,
        }
        with patch("XPolicyLab.utils.result_paths._scheduler_metadata") as lookup:
            directory, _ = result_directory(metadata, database=self.database)
        lookup.assert_not_called()
        self.assertEqual(directory.parent.name, "API_batch__batch_abc")
        self.assertIn("0024_stack_bowls_l2_s3__sim_one", directory.name)

    def test_nested_and_flat_artifacts_and_live_logs_are_both_readable(self):
        root = self.root / "results"
        nested = self.allocate()
        flat = root / "old_flat_run"
        flat.mkdir()
        for directory, run in ((nested, "sim_one"), (flat, "sim_old")):
            runtime = {**self.runtime, "simulation_run_id": run}
            (directory / "batch_runtime.json").write_text(json.dumps(runtime))
            (directory / "prompt.txt").write_text(run)
        store = ResultStore(
            self.root / "uploads", history_root=self.root / "archive", agent_results_root=root
        )
        rows = store.list_agent_result_directories()
        self.assertEqual(
            {r["result_dir"] for r in rows}, {nested.relative_to(root).as_posix(), flat.name}
        )
        self.assertEqual(store.history.live_directory("batch_abc", "sim_one"), nested)
        artifacts, files = store.history.agent_artifacts("batch_abc", "sim_one")
        self.assertEqual(files["prompt.txt"].read_text(), "sim_one")
        self.assertIn("prompt.txt", artifacts)
        self.assertEqual(
            store.history.agent_result_directory("batch_abc", "sim_one"),
            nested.relative_to(root).as_posix(),
        )
        store.history._live_dirs[("batch_abc", "sim_one")] = root / "moved-old-path"
        store.history._live_index_at = 0
        self.assertEqual(store.history.live_directory("batch_abc", "sim_one"), nested)

    def test_linked_batch_directory_is_not_indexed(self):
        root = self.root / "results"
        nested = self.allocate()
        (nested / "batch_runtime.json").write_text(json.dumps(self.runtime))
        store = ResultStore(
            self.root / "uploads", history_root=self.root / "archive", agent_results_root=root
        )
        original = Path.is_symlink
        with patch.object(Path, "is_symlink", lambda path: path == nested.parent or original(path)):
            self.assertEqual(store.history._agent_run_index(), {})

    def test_legacy_copy_does_not_shadow_nested_directory(self):
        root = self.root / "results"
        nested = self.allocate()
        legacy = root / "zz_legacy_copy"
        legacy.mkdir()
        for directory in (nested, legacy):
            (directory / "batch_runtime.json").write_text(json.dumps(self.runtime))
        store = ResultStore(
            self.root / "uploads", history_root=self.root / "archive", agent_results_root=root
        )
        self.assertEqual(store.history._agent_run_index(), {("batch_abc", "sim_one"): nested})

    def test_migration_is_dry_by_default_and_preserves_artifacts(self):
        root = self.root / "results"
        source = root / "old_flat_run"
        source.mkdir(parents=True)
        (source / "batch_runtime.json").write_text(json.dumps(self.runtime))
        (source / "result.json").write_text('{"status":"completed"}')
        (source / "prompt.txt").write_text("prompt and answer")
        (source / "clip.mp4").write_bytes(b"original-video-bytes")
        planned, skipped = plan_moves(root, self.database, min_age_s=0)
        self.assertEqual(len(planned), 1)
        self.assertEqual(skipped, [])
        self.assertTrue(source.is_dir())
        moved, _ = apply_moves(
            root, self.database, journal=self.root / "migration.jsonl", min_age_s=0
        )
        self.assertFalse(source.exists())
        target = root / moved[0]
        self.assertEqual((target / "prompt.txt").read_text(), "prompt and answer")
        self.assertEqual((target / "clip.mp4").read_bytes(), b"original-video-bytes")
        self.assertEqual(
            json.loads((target / "batch_runtime.json").read_text(encoding="utf-8"))["batch_name"],
            "GCWM 碗测试",
        )
        self.assertEqual(plan_moves(root, self.database, min_age_s=0), ([], []))

    def test_migration_skips_running_and_incomplete_logs(self):
        root = self.root / "results"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute(
                "UPDATE items SET state=?,item_json=?", ("running", json.dumps(self.runtime))
            )
        for run in ("sim_one", "sim_incomplete"):
            source = root / run
            source.mkdir(parents=True)
            (source / "batch_runtime.json").write_text(
                json.dumps({**self.runtime, "simulation_run_id": run})
            )
        (root / "sim_one/result.json").write_text('{"status":"completed"}')
        moves, skipped = plan_moves(root, self.database, min_age_s=0)
        self.assertEqual(moves, [])
        self.assertEqual({row["reason"] for row in skipped}, {"active", "not_finished"})

    @unittest.skipIf(os.name == "nt", "Windows symlinks require an elevated developer session")
    def test_opaque_workspace_has_a_readable_alias_without_exposing_batch_in_cwd(self):
        physical = self.allocate(opaque_workspace=True)
        self.assertEqual(physical.parent.name, ".workspaces")
        self.assertNotIn("GCWM", str(physical))
        (physical / "batch_runtime.json").write_text(json.dumps(self.runtime))
        (physical / "prompt.txt").write_text("private workspace")
        root = self.root / "results"
        alias = root / self.runtime["result_relative_dir"]
        self.assertTrue(alias.is_symlink())
        self.assertEqual(alias.resolve(), physical)
        store = ResultStore(
            self.root / "uploads", history_root=self.root / "archive", agent_results_root=root
        )
        self.assertEqual(store.history._agent_run_index(), {("batch_abc", "sim_one"): alias})
        (physical / "openai_events.jsonl").write_text(json.dumps({
            "type": "assistant", "usage": {"prompt": 100, "completion": 20},
        }))
        metrics = store.batch_metrics("batch_abc", {"items": [{
            "item_id": self.runtime["item_id"], "state": "succeeded", "duration_seconds": 1,
        }]})
        self.assertEqual(metrics["input_tokens"], 100)
        artifacts, files = store.history.agent_artifacts("batch_abc", "sim_one")
        self.assertEqual(files["prompt.txt"].read_text(), "private workspace")
        self.assertIn("prompt.txt", artifacts)

    def test_gcwm15_workspace_is_anonymous_and_catalogued_without_symlink_privilege(self):
        path = Path(__file__).resolve().parents[2] / "robodojo_env/XPolicyLab/policy/GCWM_15/model.py"
        _episode_directory = episode_allocator(path)

        root = self.root / "results"
        denied = OSError("directory symlink privilege unavailable")
        denied.winerror = 1314
        with patch("XPolicyLab.utils.result_paths._DEFAULT_DATABASE", self.database), \
                patch.object(Path, "symlink_to", side_effect=denied):
            physical = _episode_directory(root, self.runtime, task="stack_blocks", layout=1, seed=0)
        self.assertEqual(physical.parent, root)
        self.assertNotIn("stack_blocks", physical.name)
        self.assertEqual(root / self.runtime["result_relative_dir"], physical)
        self.assertEqual(self.runtime["log_task_name"], "stack_blocks")
        self.assertFalse(any((root / ".workspaces").iterdir()))
        (physical / "batch_runtime.json").write_text(json.dumps(self.runtime), encoding="utf-8")
        store = ResultStore(self.root / "uploads", history_root=self.root / "archive", agent_results_root=root)
        self.assertEqual(store.history._agent_run_index(), {("batch_abc", "sim_one"): physical})

    def test_policy_episode_allocates_and_persists_platform_identity(self):
        # Run real adapter episode setup with inference stubbed out; no robot/model required.
        repo = Path(
            os.environ.get("RESULT_LAYOUT_TEST_ROOT") or Path(__file__).resolve().parents[2]
        )
        models = list((repo / "robodojo_env/XPolicyLab/policy").glob("*/model.py"))
        tested = []
        for path in models:
            source = path.read_text(encoding="utf-8")
            if "allocate_result_directory" not in source:
                continue
            if os.name == "nt" and "opaque_workspace=True" in source:
                continue
            with self.subTest(policy=path.parent.name):
                fn = next(
                    node
                    for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.FunctionDef) and node.name == "_play"
                )
                fn.body = [node for node in fn.body if not isinstance(node, ast.ImportFrom)]
                captured = {}

                class StopBeforeInference(Exception):
                    pass

                def play(cell, out, captured=captured, **kwargs):
                    captured.update(
                        cell=cell,
                        out=out,
                        trace_run=os.getenv("ROBODOJO_TRACE_SIMULATION_RUN_ID"),
                        trace_execution=os.getenv("ROBODOJO_TRACE_EXECUTION_ID"),
                    )
                    raise StopBeforeInference()

                def allocate(root, runtime, **kwargs):
                    return allocate_result_directory(
                        root, runtime, database=self.database, **kwargs
                    )

                scope = dict(
                    PolicyFeatures=SimpleNamespace(from_mapping=lambda value: value),
                    # _play imports these lazily. This fixture strips imports and stops before inference.
                    Demonstrations=lambda directory, task: None,
                    task_for_episode=lambda runtime, task: task,
                    Any=object,
                    Bridge=object,
                    host=SimpleNamespace(Cell=lambda **kw: SimpleNamespace(**kw)),
                    os=os,
                    json=json,
                    play_episode=play,
                    allocate_result_directory=allocate,
                )
                if any(isinstance(node, ast.Name) and node.id == "_episode_directory" for node in ast.walk(fn)):
                    scope["_episode_directory"] = episode_allocator(path)
                exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
                model = SimpleNamespace(
                    cfg={"task_name": "unknown", "model": "test"},
                    features=SimpleNamespace(demo_brief=False),
                    result_dir=self.root / path.parent.name,
                    results=[],
                )
                bridge = SimpleNamespace(finish=lambda: None)
                info = {"_robodojo_go_identity": dict(self.runtime)}
                args = [model, bridge, info, "test-robot"]
                if len(fn.args.args) == 5:
                    args.append(dict(self.runtime))
                with patch.dict(os.environ, {"ROBODOJO_TRACE_SIMULATION_RUN_ID": "previous-run"}), \
                        patch("XPolicyLab.utils.result_paths._DEFAULT_DATABASE", self.database):
                    with self.assertRaises(StopBeforeInference):
                        scope["_play"](*args)
                    if path.parent.name == "GCWM":
                        self.assertEqual(
                            (captured["trace_run"], captured["trace_execution"]),
                            ("sim_one", "exec_one"),
                        )
                        self.assertEqual(
                            os.environ["ROBODOJO_TRACE_SIMULATION_RUN_ID"], "previous-run"
                        )
                metadata = json.loads(
                    (captured["out"] / "batch_runtime.json").read_text(encoding="utf-8")
                )
                self.assertEqual(metadata["simulation_run_id"], "sim_one")
                self.assertEqual(metadata["batch_name"], "GCWM 碗测试")
                self.assertIn("0024_stack_blocks_l1_s0__sim_one", metadata["result_relative_dir"])
                self.assertEqual(captured["cell"].task, "unknown")
                tested.append(path.parent.name)
        self.assertTrue({"GCWM", "SlimRoboHarness"}.issubset(tested))


if __name__ == "__main__":
    unittest.main()
