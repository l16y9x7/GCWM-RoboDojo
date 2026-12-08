"""Regression coverage for forwarding policy waits across the HTTP boundary."""

from collections import deque
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.request

from core.models import ExecutionIdentity, ObservationMessage, PolicySession, PolicySessionState, utc_now
from policy_xpolicylab.src.http_api import create_http_server
from policy_xpolicylab.src.session_runtime import PolicySessionRuntime


class ScriptedModel:
    def __init__(self, replies, *, clock=None, poll_seconds=0):
        self.replies = deque(replies)
        self.clock = clock
        self.poll_seconds = poll_seconds
        self.polls = 0
        self.observations = []

    def update_obs(self, observation):
        self.observations.append(observation)

    def get_action(self):
        self.polls += 1
        if self.clock is not None:
            self.clock[0] += self.poll_seconds
        return self.replies.popleft()


def make_runtime(model, marker="robodojo"):
    identity = ExecutionIdentity(
        policy_id="test_policy", policy_instance_id="test_instance",
        simulation_run_id="test_run", workstation_id="test_station",
        policy_session_id="test_session",
    )
    session = PolicySession("test_session", "test_instance", PolicySessionState.READY, identity, utc_now())
    runtime = PolicySessionRuntime(session, model, {"wait": {"key": marker, "value": "wait"}})
    runtime.handle_observation(ObservationMessage(identity, 1, utc_now(), {"state": {}}))
    return runtime


class PolicyActionWaitTests(unittest.TestCase):
    def setUp(self):
        events = patch("policy_xpolicylab.src.session_runtime._event")
        events.start()
        self.addCleanup(events.stop)

    def test_twenty_second_wait_does_not_start_a_second_poll_inside_thirty_second_request(self):
        clock = [0.0]
        model = ScriptedModel(
            [[{"robodojo": "wait"}], [{"robodojo": "wait"}], [{"arm_joint_state": [0.25]}]],
            clock=clock, poll_seconds=20.01,
        )
        runtime = make_runtime(model)
        # Virtual time exercises the former deadline loop without sleeping 40s.
        with patch("policy_xpolicylab.src.session_runtime.monotonic", side_effect=lambda: clock[0], create=True):
            first = runtime.wait_for_action(timeout_s=30)
            self.assertEqual(first.kind, "wait")
            self.assertEqual(model.polls, 1)
            self.assertAlmostEqual(clock[0], 20.01)
            second = runtime.wait_for_action(timeout_s=30)
            self.assertEqual(second.kind, "wait")
            self.assertEqual(model.polls, 2)
            self.assertAlmostEqual(clock[0], 40.02)
        self.assertEqual(len(runtime.queue), 0)

    def test_wait_does_not_consume_or_duplicate_following_actions(self):
        # GCWM's older marker and the robodojo marker used by GCWM_copy/Slim.
        for marker in ("GCWM", "robodojo"):
            with self.subTest(marker=marker):
                first_action = {"arm_joint_state": [0.25]}
                second_action = {"arm_joint_state": [0.5]}
                model = ScriptedModel([[{marker: "wait"}], [first_action], [second_action], []])
                runtime = make_runtime(model, marker)
                self.assertEqual(runtime.wait_for_action(30).kind, "wait")
                self.assertEqual(model.polls, 1)
                self.assertEqual(len(runtime.queue), 0)
                first = runtime.wait_for_action(30)
                second = runtime.wait_for_action(30)
                self.assertEqual((first.kind, second.kind), ("action", "action"))
                self.assertEqual((first.action.sequence, second.action.sequence), (1, 2))
                self.assertEqual(first.action.action, first_action)
                self.assertEqual(second.action.action, second_action)
                self.assertEqual(first.action.identity, runtime.session.identity)
                self.assertEqual(runtime.wait_for_action(30).kind, "policy_done")
                self.assertEqual(model.polls, 4)
                self.assertEqual(len(model.observations), 1)
                self.assertEqual(len(runtime.queue), 0)

    def test_timeout_argument_remains_compatible_and_allows_early_wait(self):
        for timeout in (None, 0, 0.1, 30, 300):
            with self.subTest(timeout=timeout):
                model = ScriptedModel([[{"robodojo": "wait"}]])
                runtime = make_runtime(model)
                self.assertEqual(runtime.wait_for_action(timeout).kind, "wait")
                self.assertEqual(model.polls, 1)

    def test_done_remains_terminal_without_another_model_call(self):
        model = ScriptedModel([[]])
        runtime = make_runtime(model)
        self.assertEqual(runtime.wait_for_action(30).kind, "policy_done")
        self.assertEqual(runtime.wait_for_action(30).kind, "policy_done")
        self.assertEqual(model.polls, 1)
        self.assertTrue(runtime.queue.closed)

    def test_concurrent_polls_keep_model_calls_serial(self):
        first_entered = threading.Event()
        release_first = threading.Event()
        second_entered = threading.Event()
        model = ScriptedModel([[{"robodojo": "wait"}], [{"arm_joint_state": [0.25]}]])
        original_poll = model.get_action

        def blocking_poll():
            if not first_entered.is_set():
                first_entered.set()
                if not release_first.wait(2):
                    raise TimeoutError("test did not release the first model poll")
            else:
                second_entered.set()
            return original_poll()

        model.get_action = blocking_poll
        runtime = make_runtime(model)
        results = []
        errors = []

        def poll():
            try:
                results.append(runtime.wait_for_action(30))
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=poll)
        second = threading.Thread(target=poll)
        first.start()
        try:
            self.assertTrue(first_entered.wait(1))
            second.start()
            self.assertFalse(second_entered.wait(0.05))
        finally:
            release_first.set()
            first.join(2)
            if second.ident is not None:
                second.join(2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(sorted(result.kind for result in results), ["action", "wait"])
        self.assertEqual(model.polls, 2)


class PolicyActionWaitHTTPTests(unittest.TestCase):
    def test_http_wait_then_action_then_done_for_registered_markers(self):
        for marker in ("GCWM", "robodojo"):
            with self.subTest(marker=marker), patch("policy_xpolicylab.src.session_runtime._event"):
                model = ScriptedModel([[{marker: "wait"}], [{"arm_joint_state": [0.5]}], []])
                runtime = make_runtime(model, marker)

                def poll_action(session_id, *, timeout_s):
                    self.assertEqual(session_id, runtime.session.policy_session_id)
                    return runtime.wait_for_action(timeout_s)

                # Use the real HTTP handler and runtime, without spawning a policy process.
                server = create_http_server("127.0.0.1", 0, SimpleNamespace(poll_action=poll_action), token="test-token")
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                url = f"http://127.0.0.1:{server.server_port}/v1/policy-sessions/test_session/actions?timeout_s=30"

                def request():
                    return urllib.request.urlopen(
                        urllib.request.Request(url, headers={"Authorization": "Bearer test-token"}), timeout=2,
                    )

                try:
                    with request() as response:
                        self.assertEqual(response.status, 204)
                        self.assertEqual(response.read(), b"")
                    self.assertEqual(model.polls, 1)
                    with request() as response:
                        self.assertEqual(response.status, 200)
                        action = json.load(response)
                    self.assertEqual(action["action"], {"arm_joint_state": [0.5]})
                    self.assertEqual(action["sequence"], 1)
                    self.assertEqual(action["identity"]["policy_session_id"], "test_session")
                    for _ in range(2):
                        with request() as response:
                            self.assertEqual(json.load(response), {"kind": "policy_done", "policy_session_id": "test_session"})
                    self.assertEqual(model.polls, 3)
                    self.assertEqual(len(model.observations), 1)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(2)


if __name__ == "__main__":
    unittest.main()
