from __future__ import annotations

import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

from src.eval_client.wave_eval import eval_wave


class FakeEnv:
    def __init__(self, count):
        self.num_envs = count
        self.end_flag = [False] * count
        self.success = [True] * count
        self.take_action_cnt = [0] * count
        self.step_lim = 4
        self.task_name = "stack_blocks"
        self.env_seeds = list(range(count))
        self.obs_calls = []
        self.action_calls = []
        self.control_remaining = {}
        self.progress_order = []
        self.finalized = []
        self.incomplete = {}

    def get_obs_batch(self, env_idx_list, last_frame=False):
        self.obs_calls.extend(env_idx_list)
        return [{"env_idx": i, "additional_info": {}} for i in env_idx_list]

    def validate_action_dict(self, action):
        if not isinstance(action, dict):
            raise TypeError("action must be a dict")
        if set(action) != {"left_arm", "right_arm"}:
            raise ValueError(f"Unexpected state keys: {list(action)}")

    def _queue_action_batch(self, actions, env_idx_list):
        for action, env_idx in zip(actions, env_idx_list):
            self.validate_action_dict(action)
            self.action_calls.append(env_idx)
            self.take_action_cnt[env_idx] += 1
            self.control_remaining[env_idx] = 1
        return list(env_idx_list)

    def advance_action_batch(self, env_idx_list):
        completed = []
        for env_idx in env_idx_list:
            self.progress_order.append(env_idx)
            self.control_remaining[env_idx] -= 1
            if self.control_remaining[env_idx] == 0:
                completed.append(env_idx)
                self.end_flag[env_idx] = True
        return completed

    def clear_pending_control(self, env_idx):
        self.control_remaining.pop(env_idx, None)

    def finish_env_from_policy(self, env_idx):
        self.finalized.append(env_idx)
        self.success[env_idx] = env_idx == 0
        self.end_flag[env_idx] = True

    def mark_runtime_episode_incomplete(self, env_idx, reason):
        self.incomplete[env_idx] = reason


class FakeClient:
    def __init__(self, wait_first=(), wait_key="__robodojo_control__"):
        self.wait_first = set(wait_first)
        self.wait_key = wait_key
        self.polls = {}
        self.calls = []

    def call(self, func_name, *args, **kwargs):
        env_idx = kwargs.get("env_idx")
        self.calls.append((func_name, env_idx))
        if func_name == "get_action":
            count = self.polls.get(env_idx, 0)
            self.polls[env_idx] = count + 1
            if env_idx in self.wait_first and count == 0:
                return [{self.wait_key: "wait"}]
            return [{"left_arm": [0.0], "right_arm": [0.0]}]
        return None

    def close(self):
        self.closed = True


class PolicyDoneClient(FakeClient):
    def call(self, func_name, *args, **kwargs):
        env_idx = kwargs.get("env_idx")
        self.calls.append((func_name, env_idx))
        if func_name == "get_action":
            return [{"__robodojo_control__": "policy_done"}]
        return None


class ActionChunkClient(FakeClient):
    def __init__(self, chunks):
        super().__init__()
        self.chunks = chunks

    def call(self, func_name, *args, **kwargs):
        env_idx = kwargs.get("env_idx")
        if func_name == "get_action" and env_idx in self.chunks:
            self.calls.append((func_name, env_idx))
            return self.chunks[env_idx]
        return super().call(func_name, *args, **kwargs)


class DelayedClient(FakeClient):
    def call(self, func_name, *args, **kwargs):
        if func_name == "get_action" and kwargs.get("env_idx") == 0:
            time.sleep(0.1)
        return super().call(func_name, *args, **kwargs)


class DelayedObservationClient(FakeClient):
    def call(self, func_name, *args, **kwargs):
        if func_name == "update_obs" and kwargs.get("env_idx") == 0:
            time.sleep(0.1)
        return super().call(func_name, *args, **kwargs)


class InFlightClient(FakeClient):
    def __init__(self, started, release):
        super().__init__()
        self.started = started
        self.release = release

    def call(self, func_name, *args, **kwargs):
        if func_name == "get_action":
            self.started.set()
            self.release.wait(timeout=3)
        return super().call(func_name, *args, **kwargs)


class RejectObservationClient(FakeClient):
    def call(self, func_name, *args, **kwargs):
        env_idx = kwargs.get("env_idx")
        self.calls.append((func_name, env_idx))
        if func_name == "update_obs" and env_idx == 0:
            raise RuntimeError("policy access HTTP 409: session is terminal")
        if func_name == "get_action":
            return [{"left_arm": [0.0], "right_arm": [0.0]}]
        return None


class WaveEvalTests(unittest.TestCase):
    def test_each_environment_uses_its_own_policy_session_and_finishes(self):
        env = FakeEnv(2)
        client = FakeClient(wait_first={0})

        eval_wave(env, client)

        self.assertCountEqual(env.action_calls, [0, 1])
        self.assertIn(("update_obs", 0), client.calls)
        self.assertIn(("update_obs", 1), client.calls)
        self.assertIn(("trial_end", 0), client.calls)
        self.assertIn(("trial_end", 1), client.calls)
        self.assertEqual(client.polls, {0: 2, 1: 1})

    def test_ready_environment_steps_without_waiting_for_slow_policy_slot(self):
        env = FakeEnv(2)

        eval_wave(env, DelayedClient())

        self.assertEqual(env.action_calls[0], 1)

    def test_observation_upload_for_one_env_does_not_block_other_env(self):
        env = FakeEnv(2)

        eval_wave(env, DelayedObservationClient())

        self.assertEqual(env.action_calls[0], 1)

    def test_long_control_sequence_does_not_block_short_station(self):
        env = FakeEnv(2)
        original_queue = env._queue_action_batch

        def queue_with_different_lengths(actions, env_idx_list):
            queued = original_queue(actions, env_idx_list)
            for env_idx in queued:
                env.control_remaining[env_idx] = 5 if env_idx == 0 else 1
            return queued

        env._queue_action_batch = queue_with_different_lengths

        eval_wave(env, FakeClient())

        self.assertLess(
            len(env.progress_order) - 1 - env.progress_order[::-1].index(1),
            len(env.progress_order) - 1 - env.progress_order[::-1].index(0),
        )

    def test_robodojo_wait_marker_is_not_sent_to_simulator_as_an_action(self):
        env = FakeEnv(1)
        client = FakeClient(wait_first={0})

        eval_wave(env, client)

        self.assertEqual(client.polls, {0: 2})
        self.assertEqual(env.action_calls, [0])

    def test_policy_done_uses_simulator_verdict_without_marking_failure_incomplete(self):
        env = FakeEnv(2)
        client = PolicyDoneClient()

        eval_wave(env, client)

        self.assertCountEqual(env.finalized, [0, 1])
        self.assertTrue(env.success[0])
        self.assertFalse(env.success[1])
        self.assertEqual(env.incomplete, {})
        self.assertCountEqual([idx for name, idx in client.calls if name == "trial_end"], [0, 1])
        self.assertTrue(client.closed)

    def test_cancel_waits_for_in_flight_action_poll_before_ending_session(self):
        env = FakeEnv(1)
        started = Event()
        release = Event()
        client = InFlightClient(started, release)
        with tempfile.TemporaryDirectory() as temporary:
            cancel_path = Path(temporary) / "cancel.json"
            manifest_path = Path(temporary) / "wave.json"
            manifest_path.write_text(json.dumps({"items": [{"cancel_path": str(cancel_path)}]}))
            writer = Thread(
                target=lambda: (started.wait(timeout=3), cancel_path.write_text("{}"), release.set()),
            )
            writer.start()
            with patch.dict("os.environ", {"ROBODOJO_WAVE_MANIFEST_PATH": str(manifest_path)}):
                eval_wave(env, client)
            writer.join(timeout=3)

        self.assertEqual(env.action_calls, [])
        self.assertEqual([name for name, _ in client.calls].count("trial_end"), 1)
        self.assertTrue(client.closed)

    def test_observation_conflict_fails_only_its_env_and_ends_its_session(self):
        env = FakeEnv(2)
        client = RejectObservationClient()

        eval_wave(env, client)

        self.assertEqual(client.calls.count(("update_obs", 0)), 1)
        self.assertEqual(client.calls.count(("trial_end", 0)), 1)
        self.assertFalse(env.success[0])
        self.assertEqual(env.action_calls, [1])

    def test_raw_gcwm_wait_fails_only_its_slot_and_clears_pending_control(self):
        env = FakeEnv(2)
        env.control_remaining[0] = 4
        client = ActionChunkClient({0: [{"GCWM": "wait"}]})

        eval_wave(env, client)

        self.assertEqual(env.success, [False, True])
        self.assertEqual(env.action_calls, [1])
        self.assertEqual(env.take_action_cnt, [0, 1])
        self.assertNotIn(0, env.control_remaining)
        self.assertIn("invalid_policy_action", env.incomplete[0])
        self.assertIn("GCWM", env.incomplete[0])
        self.assertEqual(client.calls.count(("trial_end", 0)), 1)
        self.assertEqual(client.calls.count(("trial_end", 1)), 1)

    def test_later_invalid_action_rejects_entire_chunk_before_any_execution(self):
        env = FakeEnv(2)
        client = ActionChunkClient({0: [
            {"left_arm": [0.0], "right_arm": [0.0]},
            {"__robodojo_control__": "wait"},
        ]})

        eval_wave(env, client)

        self.assertEqual(env.action_calls, [1])
        self.assertEqual(env.take_action_cnt, [0, 1])
        self.assertIn("action[1]", env.incomplete[0])
        self.assertEqual(env.success, [False, True])

    def test_invalid_chunk_container_fails_only_its_slot(self):
        import numpy as np

        for chunk in (
            {"GCWM": "wait"}, [], [None], "wait",
            [{"__robodojo_control__": ["wait"]}],
            [{"__robodojo_control__": np.array(["wait", "wait"])}],
        ):
            with self.subTest(chunk=chunk):
                env = FakeEnv(2)

                eval_wave(env, ActionChunkClient({0: chunk}))

                self.assertEqual(env.action_calls, [1])
                self.assertEqual(env.take_action_cnt, [0, 1])
                self.assertIn("invalid_policy_action", env.incomplete[0])

    def test_invalid_slot_does_not_wait_for_other_long_poll_before_healthy_progress(self):
        env = FakeEnv(3)
        slow_started, release_slow, healthy_finished, bad_failed = (Event() for _ in range(4))

        class MixedClient(ActionChunkClient):
            def call(self, func_name, *args, **kwargs):
                if func_name == "get_action":
                    if kwargs["env_idx"] == 2:
                        slow_started.set()
                        release_slow.wait(timeout=3)
                    else:
                        slow_started.wait(timeout=3)
                return super().call(func_name, *args, **kwargs)

        advance = env.advance_action_batch
        mark_incomplete = env.mark_runtime_episode_incomplete

        def advance_and_signal(slots):
            completed = advance(slots)
            if 1 in completed:
                healthy_finished.set()
            return completed

        def fail_and_signal(slot, reason):
            mark_incomplete(slot, reason)
            if slot == 0:
                bad_failed.set()

        env.advance_action_batch = advance_and_signal
        env.mark_runtime_episode_incomplete = fail_and_signal
        progressed_before_release = []

        def release_after_progress():
            progressed_before_release.append(healthy_finished.wait(timeout=2) and bad_failed.wait(timeout=2))
            release_slow.set()

        releaser = Thread(target=release_after_progress)
        releaser.start()
        try:
            eval_wave(env, MixedClient({0: [{"GCWM": "wait"}]}))
        finally:
            release_slow.set()
            releaser.join(timeout=3)

        self.assertEqual(progressed_before_release, [True])
        self.assertEqual(env.action_calls, [1, 2])
        self.assertEqual(env.take_action_cnt, [0, 1, 1])

    def test_shared_simulation_failures_still_escape_the_wave(self):
        for method in ("_queue_action_batch", "advance_action_batch"):
            for error_type in (RuntimeError, ValueError):
                with self.subTest(method=method, error_type=error_type):
                    env = FakeEnv(1)
                    client = FakeClient()
                    with patch.object(env, method, side_effect=error_type("shared PhysX world failed")):
                        with self.assertRaisesRegex(error_type, "shared PhysX world failed"):
                            eval_wave(env, client)
                    self.assertTrue(client.closed)
                    self.assertEqual(env.incomplete, {})


if __name__ == "__main__":
    unittest.main()
