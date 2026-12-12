from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from result_store import ResultStore, ResultStoreError


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.history = self.base / 'history'
        self.videos = self.base / 'videos'
        self.batch = 'batch-old'
        self.record = 'stack_bowls_l0_s2-1795433605'
        self.directory = self.history / self.batch / 'results' / self.record
        self.directory.mkdir(parents=True)
        self.write('result.json', {'task': 'stack_bowls', 'seed': 0, 'system': 'roboskylar',
                                  'environment_success': False, 'status': 'completed'})
        self.write('batch_runtime.json', {'simulation_run_id': 'sim-correct', 'item_id': 'item-reused',
                                         'episode_started_at': '1795433605',
                                         'episode_finished_at': '1795433615',
                                         'episode_duration_seconds': 10})
        self.video('sim-correct', b'correct-video')
        self.video('sim-wrong-retry', b'wrong-video')
        self.store = ResultStore(self.base / 'uploads', history_root=self.history, video_root=self.videos)

    def write(self, name, value):
        (self.directory / name).write_text(json.dumps(value))

    def video(self, run, content):
        directory = self.videos / 'generalization' / 'stack_bowls' / run
        directory.mkdir(parents=True)
        (directory / 'head.mp4').write_bytes(content)
        (directory / 'manifest.json').write_text(json.dumps({
            'simulation_run_id': run, 'batch_id': self.batch, 'item_id': 'item-reused',
            'task': 'stack_bowls', 'videos': [{'filename': 'head.mp4', 'camera': 'head'}],
        }))

    def test_catalog_normalizes_legacy_fields_and_matches_video_by_run_not_item(self):
        catalog = self.store.list_all()
        self.assertEqual(catalog['count'], 1)
        row = self.store.get(self.batch, self.record)
        self.assertEqual(row['seed'], 2)
        self.assertFalse(row['result']['success'])
        self.assertEqual(row['started_at'], '2026-11-23T11:33:25.000Z')
        self.assertEqual(row['duration_seconds'], 10)
        videos = [a for a in row['artifacts'] if a['kind'] == 'video']
        self.assertEqual(len(videos), 1)
        path, _ = self.store.artifact_path(self.batch, self.record, videos[0]['filename'])
        self.assertEqual(videos[0]['storage_path'], str(path.resolve()))
        self.assertEqual(path.read_bytes(), b'correct-video')
        self.assertEqual(self.store.list_batch(self.batch)['count'], 1)
        self.assertFalse((self.directory / 'manifest.json').exists())

    def test_run_id_suffix_keeps_concurrent_same_second_records_distinct(self):
        records_root = self.base / 'agent-results'
        batch = 'batch-concurrent'
        for run in ('sim-first', 'sim-second'):
            suffix = 1 if run == 'sim-first' else 2
            directory = records_root / f'stack_blocks_l0_s0-1795433605-{suffix}'
            directory.mkdir(parents=True)
            (directory / 'batch_runtime.json').write_text(json.dumps({
                'batch_id': batch,
                'simulation_run_id': run,
                'episode_started_at': '1795433605',
                'episode_finished_at': '1795433615',
                'episode_duration_seconds': 10,
            }))
            (directory / 'messages.json').write_text(json.dumps([{'role': 'assistant', 'content': run}]))
            (directory / 'result.json').write_text(json.dumps({
                'task': 'stack_blocks', 'success': True, 'seed': 0,
            }))

            archive = self.history / batch / 'results' / run
            archive.mkdir(parents=True)
            (archive / 'batch_runtime.json').write_text(json.dumps({
                'batch_id': batch, 'simulation_run_id': run,
            }))
            (archive / 'result.json').write_text(json.dumps({'task': 'stack_blocks', 'success': True}))

        store = ResultStore(
            self.base / 'uploads', history_root=self.history,
            video_root=self.videos, agent_results_root=records_root,
        )
        rows = store.list_batch(batch)['results']
        self.assertEqual({row['identity']['simulation_run_id'] for row in rows}, {'sim-first', 'sim-second'})
        for run in ('sim-first', 'sim-second'):
            row = store.replay(batch, run)
            self.assertTrue(row['available'])
            self.assertEqual(row['events'][0]['text'], run)

    def test_lists_agent_directories_before_result_upload_finishes(self):
        agent_root = self.base / 'agent-results'
        directory = agent_root / 'stack_blocks_l0_s0-1795433605-sim-active'
        directory.mkdir(parents=True)
        (directory / 'batch_runtime.json').write_text(json.dumps({
            'batch_id': 'batch-active', 'simulation_run_id': 'sim-active',
        }))
        store = ResultStore(self.base / 'uploads', history_root=self.history,
                            agent_results_root=agent_root)

        rows = store.list_agent_result_directories()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['batch_id'], 'batch-active')
        self.assertEqual(rows[0]['simulation_run_id'], 'sim-active')
        self.assertEqual(rows[0]['result_dir'], directory.name)
        self.assertTrue(rows[0]['updated_at'])

    def test_expired_catalog_serves_cached_record_while_refresh_runs(self):
        history = self.store.history
        self.store.list_all()
        history._expires = 0
        started = threading.Event()
        release = threading.Event()
        original_rebuild = history._rebuild

        def slow_rebuild():
            started.set()
            release.wait(2)
            original_rebuild()

        with patch.object(history, '_rebuild', side_effect=slow_rebuild):
            started_at = time.monotonic()
            record = self.store.get(self.batch, self.record)
            self.assertLess(time.monotonic() - started_at, 0.5)
            self.assertTrue(started.wait(1))
            self.assertEqual(record['result_id'], self.record)
            release.set()
            self.assertTrue(history._refresh_lock.acquire(timeout=2))
            history._refresh_lock.release()

    def test_history_is_not_modified_by_clear_or_uploads(self):
        before = {p: p.read_bytes() for p in self.history.rglob('*') if p.is_file()}
        self.store.list_all()
        self.assertEqual(self.store.clear_records(), 0)
        with self.assertRaises(ResultStoreError):
            self.store.put_artifact(self.batch, self.record, 'messages.json', BytesIO(b'[]'), 2,
                                    kind='other', content_type='application/json')
        self.assertEqual(before, {p: p.read_bytes() for p in self.history.rglob('*') if p.is_file()})
        self.assertEqual(self.store.list_all()['count'], 1)
        shared = ResultStore(self.history, history_root=self.history, video_root=self.videos)
        self.assertEqual(shared.root, shared.history.root)
        with self.assertRaises(ValueError):
            ResultStore(self.history / 'nested', history_root=self.history)

    def test_deleting_one_history_record_removes_only_its_run_video(self):
        removed = self.store.delete_record(self.batch, self.record)

        self.assertEqual(removed, {"result_directories": 1, "video_directories": 1})
        self.assertFalse(self.directory.exists())
        self.assertFalse((self.videos / "generalization/stack_bowls/sim-correct").exists())
        self.assertTrue((self.videos / "generalization/stack_bowls/sim-wrong-retry").exists())
        self.assertEqual(self.store.list_all()["count"], 0)

    def test_deleting_history_batch_removes_batch_videos_and_invalidates_catalog(self):
        other_record = self.history / self.batch / "results" / "stack_blocks_l0_s4-1795433605"
        other_record.mkdir(parents=True)
        (other_record / "result.json").write_text(json.dumps({"task": "stack_blocks", "success": True}))
        (other_record / "batch_runtime.json").write_text(json.dumps({"simulation_run_id": "sim-other"}))
        self.video("sim-other", b"other-video")
        unrelated = self.videos / "generalization" / "stack_blocks" / "sim-unrelated"
        unrelated.mkdir(parents=True)
        (unrelated / "manifest.json").write_text(json.dumps({"simulation_run_id": "sim-unrelated"}))

        removed = self.store.delete_batch(self.batch)

        self.assertEqual(removed["result_directories"], 1)
        self.assertEqual(removed["video_directories"], 3)
        self.assertEqual(removed["records"], 2)
        self.assertFalse((self.history / self.batch).exists())
        self.assertFalse((self.videos / "generalization/stack_bowls/sim-correct").exists())
        self.assertFalse((self.videos / "generalization/stack_bowls/sim-wrong-retry").exists())
        self.assertFalse((self.videos / "generalization/stack_blocks/sim-other").exists())
        self.assertTrue(unrelated.exists())
        self.assertEqual(self.store.list_all()["count"], 0)

    def test_missing_results_are_not_marked_successful_and_paths_stay_scoped(self):
        (self.directory / 'result.json').unlink()
        outside = self.base / 'outside.log'
        outside.write_text('private')
        (self.directory / 'escape.log').symlink_to(outside)
        row = self.store.get(self.batch, self.record)
        self.assertIsNone(row['result'])
        self.assertEqual(row['simulation_status'], 'unknown')
        self.assertNotIn('escape.log', [a['filename'] for a in row['artifacts']])
        for name in ('../outside.log', 'escape.log'):
            with self.assertRaises(ResultStoreError):
                self.store.artifact_path(self.batch, self.record, name)

    def test_real_event_shape_and_cell_files_produce_replay_without_messages(self):
        (self.directory / 'workspace').mkdir()
        (self.directory / 'workspace/cell_001.py').write_text('robo.pick()')
        rows = [
            {'type': 'assistant', 'tool_calls': ['python'], 'tool_call_ids': ['call-1']},
            {'type': 'tool_start', 'tool': 'python', 'call_id': 'call-1', 'wall_time': 100.0},
            {'type': 'tool', 'tool': 'python', 'call_id': 'call-1', 'wall_time': 103.0, 'elapsed_s': 3},
            {'type': 'tool_result', 'call_id': 'call-1', 'content': '{"stdout":"picked"}', 'elapsed_s': 3},
        ]
        (self.directory / 'openai_events.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        (self.directory / 'calls.jsonl').write_text(json.dumps({'tool': 'pick', 'started_at': 101.0, 'ok': True}))
        replay = self.store.replay(self.batch, self.record)
        self.assertTrue(replay['available'])
        self.assertEqual([r['type'] for r in replay['events']], ['function_call', 'tool_output', 'episode_result'])
        self.assertEqual(replay['events'][0]['code'], 'robo.pick()')
        self.assertEqual(replay['events'][0]['steps'][0]['tool'], 'pick')
        self.assertEqual(replay['events'][1]['turn']['elapsed_s'], 3)

    def test_history_images_and_stateful_observation_steps_are_resolved_to_artifacts(self):
        image = self.directory / 'images' / '004_display_1.png'
        image.parent.mkdir()
        image.write_bytes(b'input-image')
        observation = self.directory / 'steps' / '0001' / 'cam_head.png'
        observation.parent.mkdir(parents=True)
        observation.write_bytes(b'observation-image')
        frame = self.directory / 'steps' / '0001' / 'sim_001' / 'cam_head.png'
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b'simulation-frame')
        (self.directory / 'steps' / '0001' / 'frames.json').write_text(json.dumps([
            {'name': 'sim_001', 'seq': 2, 'sim_step': 0, 'tool': 'observe', 'cameras': ['cam_head']},
            {'name': 'sim_002', 'seq': 3, 'sim_step': 1, 'tool': 'observe', 'cameras': ['cam_head']},
        ]))
        second_frame = self.directory / 'steps' / '0001' / 'sim_002' / 'cam_head.png'
        second_frame.parent.mkdir(parents=True)
        second_frame.write_bytes(b'simulation-frame-2')
        (self.directory / 'messages.json').write_text(json.dumps([
            {'role': 'user', 'content': [{'type': 'image', 'image_ref': str(image)}]},
            {'role': 'assistant', 'tool_calls': [{'id': 'call-1', 'function': {
                'name': 'python', 'arguments': json.dumps({'code': 'robo.observe()'})}}]},
        ]))
        (self.directory / 'calls.jsonl').write_text(json.dumps({
            'cell': 1, 'tool': 'observe', 'stateful': True, 'ok': True,
        }))

        detail = self.store.get(self.batch, self.record)
        replay = self.store.replay(self.batch, self.record)
        user_images = replay['events'][0]['images']
        step = replay['events'][1]['steps'][0]

        self.assertFalse(any(row['kind'] == 'image' for row in detail['artifacts']))
        self.assertEqual(len(user_images), 1)
        self.assertIn('/artifacts/image_', user_images[0]['src'])
        self.assertEqual(step['observation_step'], 1)
        self.assertEqual(len(step['observation_images']), 1)
        self.assertIn('/artifacts/image_', step['observation_images'][0]['src'])
        frame_replay = self.store.simulation_frames(self.batch, self.record, 1)['frames']
        self.assertEqual([row['sim_step'] for row in frame_replay], [0, 1])
        self.assertEqual(len(frame_replay[0]['images']), 1)
        self.assertIn('/artifacts/image_', frame_replay[0]['images']['cam_head'])
        artifact_name = step['observation_images'][0]['src'].rsplit('/', 1)[-1]
        path, _ = self.store.artifact_path(self.batch, self.record, artifact_name)
        self.assertEqual(path.read_bytes(), b'observation-image')

    def test_old_observation_without_simulation_step_frames_keeps_only_final_image(self):
        observation = self.directory / 'steps' / '0001' / 'cam_head.png'
        observation.parent.mkdir(parents=True)
        observation.write_bytes(b'observation-image')
        frame = self.directory / 'steps' / '0001' / 'sim_001' / 'cam_head.png'
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b'legacy-frame-without-step-number')
        (self.directory / 'steps' / '0001' / 'frames.json').write_text(json.dumps([
            {'name': 'sim_001', 'cameras': ['cam_head']},
        ]))
        (self.directory / 'messages.json').write_text(json.dumps([
            {'role': 'assistant', 'tool_calls': [{'id': 'call-1', 'function': {
                'name': 'python', 'arguments': json.dumps({'code': 'robo.observe()'})}}]},
        ]))
        (self.directory / 'calls.jsonl').write_text(json.dumps({
            'cell': 1, 'tool': 'observe', 'stateful': True, 'ok': True,
        }))

        step = self.store.replay(self.batch, self.record)['events'][0]['steps'][0]

        self.assertEqual(len(step['observation_images']), 1)
        self.assertEqual(self.store.simulation_frames(self.batch, self.record, 1)['frames'], [])

    def test_live_limit_prefers_station_then_task_and_never_nominal_policy_card(self):
        directory = self.base / 'live'
        directory.mkdir()
        (directory / 'card.json').write_text(json.dumps({'max_env_steps': 700}))
        (directory / 'steps/0001').mkdir(parents=True)
        (directory / 'steps/0001/frames.json').write_text(json.dumps([{'sim_step': 492}]))
        item = dict(state='running', task_name='store_laptop_and_headphones',
                    item_id='item', execution_id='exec', simulation_run_id='sim')
        (directory / 'batch_runtime.json').write_text(json.dumps(item))
        history = self.store.history
        with patch.object(history, 'live_directory', return_value=directory):
            row, = history.live_items('batch', [item])
            self.assertEqual((row['sim_step'], row['step_limit'], row['step_limit_source']), (492, 800, 'task'))
            row, = history.live_items('batch', [dict(item, step_limit=900)])
            self.assertEqual((row['step_limit'], row['step_limit_source']), (900, 'runtime'))
            row, = history.live_items('batch', [dict(item, task_name='unknown')])
            self.assertIsNone(row['step_limit'])
        row, = history.live_items('batch', [dict(item, state='preparing', task_name='deposit_coin')])
        self.assertEqual(row['step_limit'], 300)

    def test_steps_survive_finalization_and_backfill_old_manifests(self):
        agents = self.base / 'agents'
        run = agents / 'deposit_coin_l0_s0-1795607757'
        (run / 'steps/0001').mkdir(parents=True)
        identity = dict(batch_id='batch', item_id='item', execution_id='exec', simulation_run_id='sim')
        (run / 'batch_runtime.json').write_text(json.dumps(identity))
        (run / 'steps/0001/frames.json').write_text('[{"sim_step": 172}]')
        store = ResultStore(self.base / 'uploads', agent_results_root=agents)
        row = store.create(dict(identity=identity, task_name='deposit_coin', policy_id='test', seed=0,
                                result={'success': False}))
        self.assertEqual((row['sim_step'], row['sim_step_source'], row['step_limit']), (172, 'frame', 300))
        path = store.record_dir('batch', 'sim') / 'manifest.json'
        old = json.loads(path.read_text())
        for key in ('sim_step', 'sim_step_source', 'step_limit', 'step_limit_source'):
            old.pop(key)
        path.write_text(json.dumps(old))
        result = run / 'result.json'
        (run / 'workspace').mkdir()
        (run / 'workspace/cell_100.py').touch()
        result.write_text(json.dumps(dict(env_steps_total=217, env_steps=102, max_episode_steps=700,
                                          budget_mode='calls', max_turns=100, tool_turns=102, status='call_budget')))
        row, = store.list_all()['results']
        self.assertEqual((row['sim_step'], row['step_limit'], row['step_limit_source']), (217, 300, 'task'))
        self.assertEqual(row['sim_step_source'], 'policy')
        self.assertEqual((row['python_calls'], row['python_call_limit']), (100, 100))
        self.assertTrue(row['python_budget_exhausted'])
        store.finalize('batch', 'sim', {})
        result.unlink()
        with patch('result_store.history.configured_step_limit', return_value=999):
            row, = store.list_batch('batch')['results']
            self.assertEqual((row['sim_step'], row['step_limit']), (217, 300))
            self.assertEqual(row['python_calls'], 100)

    def test_terminal_station_counters_override_last_observation_and_config(self):
        store = ResultStore(self.base / 'uploads')
        identity = dict(batch_id='batch', item_id='item', execution_id='exec', simulation_run_id='sim')
        store.create(dict(identity=identity, task_name='deposit_coin', policy_id='test', seed=0))
        result = dict(success=False, env_steps_total=319, details={'0': dict(sim_step=320, step_limit=320)})
        store.finalize('batch', 'sim', {'result': result})
        row = store.get('batch', 'sim')
        self.assertEqual((row['sim_step'], row['step_limit']), (320, 320))
        self.assertEqual((row['sim_step_source'], row['step_limit_source']), ('runtime', 'runtime'))

    def test_agent_interaction_artifacts_match_manifest_by_batch_and_simulation_run(self):
        agent_root = self.base / 'agent-results'
        agent_run = agent_root / 'stack_blocks_l0_s1-1795607757'
        image = agent_run / 'images' / 'step.png'
        image.parent.mkdir(parents=True)
        image.write_bytes(b'agent-image')
        (agent_run / 'batch_runtime.json').write_text(json.dumps({
            'batch_id': 'batch-new', 'simulation_run_id': 'sim-new',
        }))
        frame = agent_run / 'steps' / '0001' / 'sim_001' / 'cam_head.png'
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b'agent-frame')
        (agent_run / 'steps' / '0001' / 'frames.json').write_text(json.dumps([
            {'name': 'sim_001', 'sim_step': 17, 'cameras': ['cam_head']},
        ]))
        (agent_run / 'messages.json').write_text(json.dumps([
            {'role': 'user', 'content': [{'type': 'image', 'image_ref': str(image)}]},
            {'role': 'assistant', 'tool_calls': [{'id': 'call-1', 'function': {
                'name': 'python', 'arguments': json.dumps({'code': 'robo.move_pose()'})}}]},
        ]))
        (agent_run / 'calls.jsonl').write_text(json.dumps({
            'cell': 1, 'tool': 'move_pose', 'stateful': True, 'ok': True,
        }))
        (agent_run / 'openai_events.jsonl').write_text(json.dumps({'type': 'assistant', 'content': 'go'}))
        (agent_run / 'workspace').mkdir()
        (agent_run / 'workspace' / 'cell_001.py').write_text('robo.pick()')

        store = ResultStore(self.base / 'uploads', history_root=self.history,
                            video_root=self.videos, agent_results_root=agent_root)
        store.create({
            'identity': {'batch_id': 'batch-new', 'item_id': 'item-new',
                         'execution_id': 'exec-new', 'simulation_run_id': 'sim-new'},
            'task_name': 'stack_blocks', 'policy_id': 'robodojo', 'seed': 1,
            'result': {'success': True},
        })

        detail = store.get('batch-new', 'sim-new', include_all_artifacts=True)
        replay = store.replay('batch-new', 'sim-new')
        self.assertEqual(detail['agent_result_dir'], 'stack_blocks_l0_s1-1795607757')
        names = {artifact['filename'] for artifact in detail['artifacts']}
        self.assertIn('messages.json', names)
        self.assertIn('openai_events.jsonl', names)
        self.assertIn('cell_001.py', names)
        self.assertTrue(replay['available'])
        self.assertIn('agent-image', store.artifact_path(
            'batch-new', 'sim-new', next(
                artifact['filename'] for artifact in detail['artifacts']
                if artifact.get('source_relative_path') == 'images/step.png'
            )
        )[0].read_bytes().decode())
        self.assertTrue(any(event.get('images') for event in replay['events']))
        self.assertEqual(store.simulation_frames('batch-new', 'sim-new', 1)['frames'][0]['sim_step'], 17)

    def test_opening_system_text_stays_separate_from_the_task_and_later_turns(self):
        self.write("messages.json", [
            {"role": "system", "content": "Control the robot."},
            {"role": "user", "content": [{"type": "text", "text": "## Task\nMove the object."}]},
            {"role": "assistant", "content": "Planning."},
            {"role": "user", "content": "New observation."},
        ])
        events = self.store.replay(self.batch, self.record)["events"]
        self.assertEqual(events[0], {"type": "user", "text": "## Task\nMove the object.",
                                     "system_text": "Control the robot.", "images": []})
        self.assertEqual(events[2], {"type": "user", "text": "New observation.", "images": []})

    def test_finished_replay_recovers_prompt_and_picks_up_late_transcript(self):
        agents = self.base / "agents"
        run = agents / "run"
        (run / "images").mkdir(parents=True)
        identity = dict(batch_id="batch-new", item_id="item-new", execution_id="exec-new",
                        simulation_run_id="sim-new")
        (run / "batch_runtime.json").write_text(json.dumps(identity))
        (run / "prompt.txt").write_text("saved opening")
        (run / "images" / "001_step_0000_overview.jpg").write_bytes(b"overview")
        (run / "openai_events.jsonl").write_text(json.dumps(
            {"type": "assistant", "content": "first plan"}))
        store = ResultStore(self.base / "uploads", agent_results_root=agents)
        store.create(dict(identity=identity, task_name="example", policy_id="p", seed=0,
                          result={"success": True}))
        with patch.object(store.history, "_refresh", side_effect=AssertionError("global scan")):
            events = store.replay("batch-new", "sim-new")["events"]
            self.assertEqual([e["type"] for e in events], ["user", "assistant", "episode_result"])
            self.assertEqual(events[0]["source"], "prompt.txt")
            self.assertEqual(events[0]["text"], "saved opening")
            self.assertEqual(len(events[0]["images"]), 1)
            path = run / "messages.json"
            path.write_text("[")
            self.assertEqual(store.replay("batch-new", "sim-new")["events"][0]["text"], "saved opening")
            path.write_text(json.dumps([{"role": "user", "content": "original message"},
                                        {"role": "assistant", "content": "first plan"}]))
            events = store.replay("batch-new", "sim-new")["events"]
            self.assertEqual([e["type"] for e in events], ["user", "assistant", "episode_result"])
            self.assertEqual(events[0]["text"], "original message")
            self.assertNotIn("source", events[0])
            self.assertEqual(store.artifact_path("batch-new", "sim-new", "messages.json")[0], path)
            (run / "batch_runtime.json").write_text(json.dumps({**identity, "execution_id": "other"}))
            self.assertFalse(store.replay("batch-new", "sim-new")["available"])

    def test_agent_artifacts_require_exact_batch_and_simulation_run(self):
        agent_root = self.base / 'agent-results'
        agent_run = agent_root / 'run-one'
        agent_run.mkdir(parents=True)
        (agent_run / 'batch_runtime.json').write_text(json.dumps({
            'batch_id': 'batch-other', 'simulation_run_id': 'sim-other',
        }))
        (agent_run / 'messages.json').write_text('[]')
        store = ResultStore(self.base / 'uploads', history_root=self.history,
                            video_root=self.videos, agent_results_root=agent_root)
        store.create({
            'identity': {'batch_id': 'batch-new', 'item_id': 'item-new',
                         'execution_id': 'exec-new', 'simulation_run_id': 'sim-new'},
            'task_name': 'stack_blocks', 'policy_id': 'robodojo', 'seed': 1,
            'result': {'success': True},
        })
        detail = store.get('batch-new', 'sim-new', include_all_artifacts=True)
        self.assertNotIn('messages.json', {artifact['filename'] for artifact in detail['artifacts']})

    def test_quota_reason_in_batch_and_result_for_current_and_legacy_policy(self):
        agents = self.base / 'agents'
        error = {'type': 'provider_error', 'code': 'NOT_ENOUGH_BALANCE', 'message': 'not enough balance',
                 'http_status': 403, 'retryable': False}
        for run in ('new', 'old', 'recovered'):
            directory = agents / run
            directory.mkdir(parents=True)
            identity = {'batch_id': 'batch', 'simulation_run_id': run,
                        'execution_id': 'exec-' + run, 'item_id': 'item-' + run}
            (directory / 'batch_runtime.json').write_text(json.dumps(identity))
            policy = {'status': 'planner_error', 'error': error}
            if run != 'new':
                attempt = directory / 'model_io/request_0001/attempt_01'
                attempt.mkdir(parents=True)
                (attempt / 'response.json').write_text(json.dumps({
                    'reason': error['code'], 'message': error['message'], 'code': 403}))
                (attempt / 'metadata.json').write_text('{"status_code":403}')
                policy = {'status': 'boot_error', 'tool_turns': 0, 'error': {
                    'type': 'FileExistsError', 'message': f"[Errno 17] File exists: '{attempt}'"}}
                if run == 'recovered':
                    (attempt.parent / 'attempt_02').mkdir()
            (directory / 'result.json').write_text(json.dumps(policy))

        store = ResultStore(self.base / 'uploads', agent_results_root=agents)
        for run in ('new', 'old', 'recovered'):
            identity = json.loads((agents / run / 'batch_runtime.json').read_text())
            native = {'success': False, 'score': 0, 'return_code': 0}
            upload = {'identity': identity, 'task_name': 'stack_bowls', 'policy_id': 'p',
                      'seed': 0, 'result': native}
            store.create(upload)
            store.create(upload)  # The native verdict remains idempotent.
            with patch.object(store.history, '_refresh', side_effect=AssertionError('full artifact scan')):
                result = store.get('batch', run)['result']
                item = {**identity, 'result': native, 'attempts': []}
                batch = store.batch_with_policy_errors({'batch_id': 'batch', 'items': [item]})
            if run == 'recovered':
                self.assertEqual(result, native)
                continue
            self.assertEqual(result['error'], error)
            self.assertEqual(batch['items'][0]['last_error'], error)
            for mismatch in ({**identity, 'execution_id': 'different'}, {**identity, 'batch_id': 'other'}):
                self.assertEqual(store.history.with_provider_error(mismatch['batch_id'], mismatch, native), native)
            for verdict in ({'success': True}, {'success': False, 'error': {'code': 'gpu_unavailable'}}):
                self.assertEqual(store.history.with_provider_error('batch', identity, verdict), verdict)

    def test_primitive_time_windows_do_not_duplicate_steps_between_turns(self):
        events = [
            {'type': 'tool', 'wall_time': 110, 'elapsed_s': 10},
            {'type': 'tool', 'wall_time': 120, 'elapsed_s': 10},
        ]
        calls = [{'started_at': 105, 'tool': 'pick'}, {'started_at': 111, 'tool': 'place'}]
        grouped = self.store._group_calls(calls, events)
        self.assertEqual([s['tool'] for s in grouped[0]], ['pick'])
        self.assertEqual([s['tool'] for s in grouped[1]], ['place'])


if __name__ == '__main__':
    unittest.main()
