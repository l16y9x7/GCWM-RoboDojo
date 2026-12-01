import io
import json
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

from result_store import ResultStore
from result_store.command_archive import CommandArchive
from result_store.command_history import boundaries
from task_scheduler import snapshot_jobs
from task_scheduler.service import SchedulerService


class CommandArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ResultStore(self.root / "results")
        self.store.create(dict(identity=dict(batch_id="b", item_id="i", execution_id="e", simulation_run_id="r"),
                               task_name="stack_blocks", seed=0, layout_id=1, policy_id="p", result={"success":False}))
        self.archive = CommandArchive(self.root/"command_snapshots", self.store)
        self.identity = dict(schema="executed-actions-v1", task="stack_blocks", simulation_run_id="r",
                             seed=0, layout=1, config_name="arx_x5", layout_sha256="a"*64)
        self.attach("actions.json", json.dumps({**self.identity,"actions":[1,2,3]}).encode())

    def attach(self, filename, data):
        return self.store.put_artifact("b","r",filename,io.BytesIO(data),len(data),kind="other",content_type="application/octet-stream")

    def frames(self, **overrides):
        data = io.BytesIO()
        with ZipFile(data, "w") as writer:
            writer.writestr("identity.json", json.dumps({**self.identity,**overrides}))
            for step in range(1,4):
                writer.writestr(f"{step}.json",json.dumps(dict(action_step=step, physics_step=step*10, slot=0,
                    images={"cam_head":str(step)}, robots=[{"positions":[step]}], objects={})))
        row=self.attach("command_frames.zip",data.getvalue())
        return self.store.record_dir("b","r")/("command_frames-"+row["sha256"]+".pending")

    def turns(self):
        self.attach("tool_turns.json",json.dumps([dict(index=i,tool="python",env_steps=n)
                                                for i,n in enumerate((1,0,2))]).encode())

    def test_delayed_policy_boundaries_and_idempotent_save(self):
        path = self.frames()
        with self.assertRaises(ValueError):
            self.archive.import_frames(path)
        self.assertTrue(path.is_file())
        self.turns()
        self.archive.import_frames(path)
        self.archive.import_frames(path)
        reopened = CommandArchive(self.archive.root, self.store)
        self.assertEqual([row["cell"] for row in reopened.history()], [1,3])
        self.assertEqual({(r["seed"], r["layout"]) for r in reopened.history()}, {(0,1)})
        file, _ = reopened.entry(reopened.history()[-1]["job"])
        self.assertEqual(file.parts[-4:], ("generalization","stack_blocks","r","command_0003.json"))
        snap=json.loads(file.read_bytes())
        self.assertEqual(snap["state"]["robots"], [{"positions":[3]}])
        self.assertEqual(snap["state"]["actions"], [1,2,3])
        self.assertEqual(snap["state"]["command"], dict(cell=3,start_step=1,end_step=3))
        self.assertEqual(snap["outcome"]["report"]["method"], "capture")
        self.assertEqual(snap["outcome"]["images"], {"cam_head":"3"})
        self.assertFalse((file.parent/"command_0002.json").exists())
        # Older indexes stored the seed and layout only inside the snapshot itself.
        index = file.parent / "index.json"
        old_rows = json.loads(index.read_bytes())
        for row in old_rows:
            del row["seed"], row["layout"]
        index.write_text(json.dumps(old_rows))
        reloaded = CommandArchive(self.archive.root, self.store)
        self.assertEqual({(r["seed"], r["layout"]) for r in reloaded.history()}, {(0,1)})

    def test_wrong_layout_cannot_be_archived(self):
        self.turns()
        with self.assertRaises(ValueError):
            self.archive.import_frames(self.frames(layout=9))
        self.assertEqual(self.archive.history(), [])

    def test_continuation_batches_keep_source_identity_and_use_normal_policy_dispatch(self):
        self.turns()
        self.archive.import_frames(self.frames())
        jobs = [r["job"] for r in self.archive.history()]
        with closing(SchedulerService(self.root / "scheduler.db")) as scheduler, patch.dict(
                "os.environ", COMMAND_SNAPSHOT_STORAGE_DIR=str(self.archive.root)):
            with self.assertRaises(ValueError):
                snapshot_jobs.continuation_batch(scheduler, self.store, {"jobs": jobs * 2})
            batch = snapshot_jobs.continuation_batch(scheduler, self.store, {"jobs": jobs})
            self.assertEqual(batch["state"], "draft")
            self.assertEqual([i["source_snapshot"]["job"] for i in batch["items"]], jobs)
            scheduler.register_policy("selected")
            started = scheduler.start_batch(batch["batch_id"], "selected")
            self.assertEqual(started["state"], "queued")
            node = {"node_id":"test", "resource_pools":[{"resource_pool_id":"test-gpu-1", "gpu_id":"1",
                    "memory_total_mib":32000, "memory_free_mib":24000, "memory_stable":True}],
                    "workstations":[{"workstation_id":"test-gpu-1-ws-01","resource_pool_id":"test-gpu-1"}]}
            scheduler.register_node(node)
            self.assertEqual(scheduler.poll_commands("test", 0), [])
            scheduler.heartbeat("test", {"resource_pools":node["resource_pools"],
                                          "metadata":{"runtime":{"snapshot_continuation":True}}})
            cmd, = scheduler.poll_commands("test", 0)
            self.assertEqual(cmd["payload"]["policy_id"], "selected")
            self.assertEqual(cmd["payload"]["source_snapshot"]["job"], jobs[0])
            self.assertNotIn("snapshot_job", cmd["payload"])
            for i, job in enumerate(jobs):
                saved = snapshot_jobs.continuation_state(self.store, job)
                self.assertEqual(saved["command"], batch["items"][i]["source_snapshot"]["command"])

    def test_policy_command_steps_begin_after_restored_prefix(self):
        trace = {**self.identity, "actions":[1,2,3,4], "source_snapshot":{"command":{"end_step":3}}}
        result = self.store.get("b","r")
        commands = boundaries(trace, [{"index":0,"tool":"python","env_steps":1}], result)
        self.assertEqual(commands, [{"cell":1,"start_step":3,"end_step":4}])

    def test_saved_alias_resolves_in_the_canonical_archive(self):
        self.turns()
        self.archive.import_frames(self.frames())
        row = self.archive.history()[0]
        file, _ = self.archive.entry(row["job"])
        index = file.parent / "index.json"
        rows = json.loads(index.read_bytes())
        alias = "a" * 32
        rows[0]["aliases"] = [alias]
        index.write_text(json.dumps(rows))
        reopened = CommandArchive(self.archive.root, self.store)
        self.assertEqual(reopened.entry(alias), reopened.entry(rows[0]["job"]))
