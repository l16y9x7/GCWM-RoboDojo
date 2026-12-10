"""No Isaac or API calls. Exercise the real episode loop and inbox lifecycle."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from custom_benchmark.services import shared_worker as sw
from custom_benchmark.simulation.episode import EpisodeConfig
from custom_benchmark.simulation.protocols import PolicyResponse


class World:
    def __init__(self):
        self.owner = threading.get_ident()
        self.free = []
        self.opens = []
        self.builds = []

    def check(self):
        if threading.get_ident() != self.owner:
            raise AssertionError("Isaac off the main thread")

    def prepare(self, configs):
        self.check()
        self.free = [c.task_id for c in configs]
        self.builds.append(list(self.free))

    def can_open(self, cfg):
        self.check()
        return cfg.task_id in self.free

    def open(self, cfg):
        self.check()
        self.free.remove(cfg.task_id)
        self.opens.append(cfg.task_id)
        def close():
            self.check()
            self.free.append(cfg.task_id)
        return SimpleNamespace(actions_executed=0, physics_time=lambda: 0.,
                               observation=lambda: {}, diagnostics=lambda: dict(success=False, score=0),
                               close=close)


class SharedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.world = World()
        self.d = sw.Dispatcher(self.world, lambda c: c.task_id == 'assemble_two_level_shelf',
                               dict(assets_root=str(self.root)), gather_s=.05, control=self.root)

    def until(self, condition):
        end = time.monotonic() + 4
        while not condition():
            self.assertLess(time.monotonic(), end)
            self.d.tick(.005)

    def test_layout_proofs_are_private(self):
        proof = self.d.proof(self.root)
        proof.update(layout="a")
        self.assertNotIn("layout", self.d.proof(self.root))

    def test_independent_entry_still_prints_result_path(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from custom_benchmark.services import worker
        cfg = self.config("a", "retrieve_from_storage_rack")
        path = self.root / "job.json"
        path.write_text("{}")
        output = StringIO()
        with patch.object(worker.sys, "argv", ["worker", str(path)]), patch.object(
                worker, "make_case", return_value=(cfg, None)), patch.object(
                worker, "run_episode", return_value=dict(success=True, status="succeeded")), redirect_stdout(output):
            worker.main()
        self.assertEqual(json.loads(output.getvalue())["result"], str(cfg.output_dir / "result.json"))

    def config(self, name, task):
        path = self.root / 'Eval_Layout/CustomBenchmark/arx_x5/0' / (task + '_0.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        output = self.root / name
        output.mkdir()
        return EpisodeConfig(self.root, path, output, task_id=task, cancel_path=output/'cancel',
                             identity=dict(execution_id=name, simulation_run_id=name, layout_id=0))

    def test_cancel_waiting_solver_without_stopping_peer(self):
        a = self.config('a', 'retrieve_from_storage_rack')
        b = self.config('b', 'assemble_two_level_shelf')
        pool = ThreadPoolExecutor(2)
        self.addCleanup(pool.shutdown, wait=False)
        first = pool.submit(self.d.acquire, a, lambda *_: None)
        self.until(first.done)
        handle, _ = first.result()
        second = pool.submit(self.d.acquire, b, lambda *_: None)
        self.until(lambda: bool(self.d.pending))
        b.cancel_path.touch()
        self.until(second.done)
        self.assertIsNone(second.result()[0])
        self.assertEqual(self.d.active, 1)
        self.until(pool.submit(handle.close).done)
        b.cancel_path.unlink()
        resumed = pool.submit(self.d.acquire, b, lambda *_: None)
        self.until(resumed.done)
        self.until(pool.submit(resumed.result()[0].close).done)
        self.assertEqual(self.world.builds, [[a.task_id], [b.task_id]])

    def test_waiting_for_policy_does_not_block_peer_or_its_result(self):
        slow = threading.Event()
        a = self.config('a', 'retrieve_from_storage_rack')
        b = self.config('b', 'match_containers_and_lids')
        def case(job):
            cfg = a if job['identity']['execution_id']=='a' else b
            def action():
                if cfg is a:
                    slow.wait(5)
                return PolicyResponse('done')
            return cfg, SimpleNamespace(prepare_case=lambda *_: None, reset=lambda: None,
                update_obs=lambda *_: None, get_action=action, on_trial_end=lambda *_: None, close=lambda: None)
        inbox = self.root/'inbox'
        inbox.mkdir()
        for cfg in [a,b]:
            sw.save_json(inbox/(cfg.identity['execution_id']+'.json'),
                         dict(identity=cfg.identity, output_dir=str(cfg.output_dir)))
        stop = threading.Event()
        errors = []
        def watch():
            try:
                end = time.monotonic()+4
                while not (b.output_dir/'shared_done.json').exists():
                    if time.monotonic()>end:
                        raise AssertionError("Sibling result was blocked")
                    time.sleep(.01)
                self.assertFalse((a.output_dir/'shared_done.json').exists())
                self.assertEqual(json.loads((b.output_dir/'result.json').read_text())['status'], 'failed')
            except Exception as exc:
                errors.append(exc)
            finally:
                slow.set()
                stop.set()
        with patch.object(sw,'make_case',side_effect=case), patch(
                'custom_benchmark.simulation.episode.EpisodeRecorder') as recorder:
            recorder.return_value.close.return_value = {}
            thread = threading.Thread(target=watch)
            thread.start()
            sw.serve(self.root,self.d,stop,self.root)
            thread.join()
        if errors:
            raise errors[0]
        self.assertEqual(len(self.world.builds),1)
        self.assertEqual(self.d.active,0)
        self.assertTrue((a.output_dir/'shared_done.json').exists())
