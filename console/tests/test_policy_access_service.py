import socket
import sys
import json
import os
import threading
import urllib.request
import urllib.error
from unittest.mock import Mock, patch
import time
import unittest

from core.models import (
    ExecutionIdentity,
    ObservationMessage,
    PolicySession,
    PolicySessionState,
    PolicyDefinition,
    PolicyInstance,
    PolicyInstanceState,
    utc_now,
)
from policy_xpolicylab.src.access_service import (
    PolicyAccessError, PolicyAccessService, PolicyExecutionError, PolicySessionConflict,
)
from policy_xpolicylab.src.instance_manager import PolicyInstanceManager, PolicyLaunchSpec
from policy_xpolicylab.src.http_api import create_http_server
from policy_xpolicylab.src.session_runtime import InvalidPolicyActionError, PolicySessionRuntime
from policy_xpolicylab.src.xpolicylab_client import XPolicyLabClient, XPolicyLabClientConfig


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.action_responses = [[{"arm_joint_state": [1.0]}]]

    def call(self, name, payload=None):
        self.calls.append((name, payload))
        if name == "get_action":
            return self.action_responses.pop(0)
        return {"status": name}

    def reset(self):
        return self.call("reset")

    def update_obs(self, payload):
        return self.call("update_obs", payload)

    def get_action(self):
        return self.call("get_action")

    def on_trial_end(self, payload=None):
        return self.call("trial_end", payload)

    def close(self):
        self.closed = True


class PolicyActionValidationTests(unittest.TestCase):
    def _runtime(self, responses, control_protocol=None):
        identity = ExecutionIdentity(
            policy_id="test_policy", policy_instance_id="test_instance",
            simulation_run_id="test_run", workstation_id="test_station",
            policy_session_id="test_session",
        )
        session = PolicySession(
            "test_session", "test_instance", PolicySessionState.READY, identity, utc_now(),
        )
        client = FakeClient()
        client.action_responses = responses
        runtime = PolicySessionRuntime(session, client, control_protocol)
        runtime.handle_observation(ObservationMessage(identity, 1, utc_now(), {"state": {}}))
        return runtime

    def test_only_explicitly_registered_wait_is_consumed(self):
        for key in ("GCWM", "robodojo", "custom_policy"):
            with self.subTest(key=key):
                runtime = self._runtime(
                    [[{key: "wait"}], [{"arm_joint_state": [0.25]}]],
                    {"wait": {"key": key, "value": "wait"}},
                )
                with patch.object(runtime.queue, "put", wraps=runtime.queue.put) as enqueue:
                    self.assertEqual(runtime.get_action().kind, "wait")
                    enqueue.assert_not_called()
                self.assertEqual(runtime.get_action().action.sequence, 1)

    def test_missing_or_mismatched_control_protocol_never_produces_an_action(self):
        cases = [
            ([{"GCWM": "wait"}], None),
            ([{"robodojo": "wait"}], None),
            ([{"GCWM": "wait"}], {"wait": {"key": "robodojo", "value": "wait"}}),
            ([{"robodojo": "wait"}], {"wait": {"key": "GCWM", "value": "wait"}}),
            ([{"GCWM": "busy"}], {"wait": {"key": "GCWM", "value": "wait"}}),
            ([{"GCWM": "wait"}], {"wait": {"key": "GCWM"}}),
        ]
        for reply, protocol in cases:
            with self.subTest(reply=reply, protocol=protocol):
                runtime = self._runtime([reply, [{"arm_joint_state": [0.25]}]], protocol)
                with patch.object(runtime.queue, "put", wraps=runtime.queue.put) as enqueue:
                    with self.assertRaisesRegex(InvalidPolicyActionError, "control_protocol.wait"):
                        runtime.get_action()
                    enqueue.assert_not_called()
                self.assertEqual(len(runtime.queue), 0)
                self.assertEqual(runtime.get_action().action.sequence, 1)

    def test_wait_cannot_be_mixed_into_an_action_chunk(self):
        action = {"arm_joint_state": [0.25]}
        for reply in (
            [action, {"GCWM": "wait"}],
            [{"GCWM": "wait"}, action],
            [{**action, "GCWM": "wait"}],
            [{"GCWM": "wait"}, {"GCWM": "wait"}],
        ):
            with self.subTest(reply=reply):
                runtime = self._runtime(
                    [reply, [action]], {"wait": {"key": "GCWM", "value": "wait"}},
                )
                with patch.object(runtime.queue, "put", wraps=runtime.queue.put) as enqueue:
                    with self.assertRaisesRegex(InvalidPolicyActionError, "control_protocol.wait"):
                        runtime.get_action()
                    enqueue.assert_not_called()
                self.assertEqual(runtime.get_action().action.sequence, 1)

    def test_valid_joint_and_pose_actions_preserve_numpy_conversion(self):
        import numpy as np

        actions = [
            {"arm_joint_state": np.array([0.1], dtype=np.float32)},
            {"arm_joint_state": tuple(range(7)), "ee_joint_state": [0.0, 0.1]},
            {"left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [0.0],
             "right_arm_joint_state": [0.0] * 7, "right_ee_joint_state": [0.0] * 3},
            {"ee_pose": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], "ee_joint_state": [0.0]},
            {"left_ee_pose": np.zeros(7), "right_ee_pose": np.zeros(7),
             "left_tcp_pose": np.zeros(7), "right_delta_ee_pose": np.zeros(7)},
        ]
        for action in actions:
            with self.subTest(fields=list(action)):
                delivered = self._runtime([[action]]).get_action().action
                self.assertEqual(delivered.action_type, "joint")
                self.assertEqual(set(delivered.action), set(action))
                json.dumps(delivered.action, allow_nan=False)
                self.assertTrue(all(isinstance(value, list) for value in delivered.action.values()))
        chunk = self._runtime([actions]).get_action().action
        self.assertEqual(chunk.action_type, "joint_chunk")
        self.assertEqual(len(chunk.action["actions"]), len(actions))

    def test_bad_data_rejects_entire_chunk_without_consuming_sequence(self):
        bad_actions = [
            {}, "not an object", {"unknown": [0.0]},
            {"arm_joint_state": "wait"}, {"arm_joint_state": 0.0},
            {"arm_joint_state": []}, {"arm_joint_state": [[0.0]]},
            {"arm_joint_state": [True]}, {"arm_joint_state": ["0.0"]},
            {"arm_joint_state": [float("nan")]},
            {"arm_joint_state": [float("inf")]},
            {"ee_pose": [0.0] * 6},
        ]
        good = {"arm_joint_state": [0.25]}
        for bad in bad_actions:
            with self.subTest(bad=bad):
                runtime = self._runtime([[good, bad], [good]])
                with patch.object(runtime.queue, "put", wraps=runtime.queue.put) as enqueue:
                    with self.assertRaisesRegex(InvalidPolicyActionError, r"chunk\[1\]"):
                        runtime.get_action()
                    enqueue.assert_not_called()
                self.assertEqual(runtime.get_action().action.sequence, 1)

    def test_non_list_reply_is_a_protocol_error_and_empty_list_is_done(self):
        for reply in ({"arm_joint_state": [0.0]}, "wait", ({"arm_joint_state": [0.0]},)):
            with self.subTest(reply=reply):
                with self.assertRaises(InvalidPolicyActionError):
                    self._runtime([reply]).get_action()
        for reply in (None, []):
            with self.subTest(reply=reply):
                self.assertEqual(self._runtime([reply]).get_action().kind, "policy_done")

    def test_bad_control_reply_fails_only_its_session(self):
        # Exercise real Access sessions without depending on OS process management.
        manager = Mock(spec=PolicyInstanceManager)
        manager.list.return_value = [
            PolicyInstance(f"instance_{index}", "test_policy", PolicyInstanceState.READY)
            for index in range(2)
        ]
        service = PolicyAccessService(instance_manager=manager)
        self.addCleanup(service.close)
        service.register_policy(
            PolicyDefinition("test_policy", "test_policy", "model:Model", "package:test_policy"),
            control_protocol={"wait": {"key": "GCWM", "value": "wait"}},
        )
        clients = [FakeClient(), FakeClient()]
        clients[0].action_responses = [[{"robodojo": "wait"}]]
        sessions = []
        for index, client in enumerate(clients):
            session = service.create_session(
                "test_policy",
                ExecutionIdentity(simulation_run_id=f"sim_{index}", workstation_id=f"ws_{index}"),
                client=client,
            )
            sessions.append(session)
            service.handle_observation(ObservationMessage(
                session.identity, 1, utc_now(), {"state": {}},
            ))

        with self.assertRaisesRegex(PolicyExecutionError, "control_protocol.wait") as raised:
            service.poll_action(sessions[0].policy_session_id, timeout_s=0)
        self.assertIsInstance(raised.exception.__cause__, InvalidPolicyActionError)
        self.assertEqual(service.get_session(sessions[0].policy_session_id).state, PolicySessionState.ERROR)
        self.assertTrue(clients[0].closed)
        self.assertFalse(clients[1].closed)
        self.assertEqual(service.get_session(sessions[1].policy_session_id).state, PolicySessionState.WAITING)
        healthy = service.poll_action(sessions[1].policy_session_id, timeout_s=0)
        self.assertEqual(healthy.kind, "action")
        self.assertEqual(healthy.action.sequence, 1)
        self.assertEqual(service.get_session(sessions[1].policy_session_id).state, PolicySessionState.RUNNING)


class PolicyAccessServiceTests(unittest.TestCase):
    def setUp(self):
        self.manager = PolicyInstanceManager(ready_probe=lambda instance: True)
        self.service = PolicyAccessService(
            instance_manager=self.manager,
            client_builder=lambda identity, instance: FakeClient(),
        )
        self.policy = PolicyDefinition(
            policy_id="policy_thin",
            policy_name="thin_smoke",
            entrypoint="model:Model",
            config_ref="thin_smoke/deploy.yml",
        )
        self.service.register_policy(
            self.policy,
            control_protocol={"wait": {"key": "GCWM", "value": "wait"}},
        )

    def tearDown(self):
        self.service.close()

    def _start_instance(self):
        return self.service.start_instance(
            self.policy.policy_id,
            PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30) {policy_port}"),
                host="127.0.0.1",
                port=_free_port(),
                ready_timeout_s=1,
            ),
        )

    def test_instance_limit_uses_platform_capacity_and_ignores_package_capacity(self):
        manager = PolicyInstanceManager(ready_probe=lambda instance: True)
        with patch.dict(os.environ, {"POLICY_INSTANCES_PER_GPU": "2"}):
            service = PolicyAccessService(instance_manager=manager)
        policy = PolicyDefinition(
            policy_id="policy_capacity", policy_name="capacity", entrypoint="model:Model",
        )
        service.register_policy(
            policy,
            launch_spec=PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(), ready_timeout_s=1, max_instances=1,
            ),
        )
        self.assertEqual(service.max_instances_per_gpu(policy.policy_id), 2)
        instances = [
            service.start_instance(policy.policy_id, PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(), ready_timeout_s=1, max_instances=1,
            ))
            for _ in range(2)
        ]
        self.assertEqual(len(instances), 2)
        with self.assertRaisesRegex(PolicyAccessError, "instance limit reached"):
            service.start_instance(policy.policy_id, PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(), ready_timeout_s=1, max_instances=1,
            ))
        service.close()

    def test_policy_access_accepts_thirty_instances_when_package_allows_thirty(self):
        manager = PolicyInstanceManager(ready_probe=lambda instance: True)
        with patch.dict(os.environ, {"POLICY_INSTANCES_PER_GPU": "30"}):
            service = PolicyAccessService(instance_manager=manager)
        policy = PolicyDefinition(
            policy_id="policy_capacity_30", policy_name="capacity", entrypoint="model:Model",
        )
        service.register_policy(
            policy,
            launch_spec=PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)", "{policy_port}"),
                port=50100, port_count=30, ready_timeout_s=1, max_instances=30,
            ),
        )
        self.assertEqual(service.max_instances_per_gpu(policy.policy_id), 30)
        service.close()

    def test_instance_lifecycle_stops_process(self):
        instance = self._start_instance()
        self.assertEqual(instance.state, PolicyInstanceState.READY)
        running = self.manager.mark_running(instance.policy_instance_id)
        self.assertEqual(running.state, PolicyInstanceState.RUNNING)
        stopped = self.manager.stop(instance.policy_instance_id)
        self.assertEqual(stopped.state, PolicyInstanceState.STOPPED)

    def test_instance_chooses_next_free_port_from_profile_range(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            first_port = occupied.getsockname()[1]
            instance = self.service.start_instance(
                self.policy.policy_id,
                PolicyLaunchSpec(
                    command=(sys.executable, "-c", "import sys,time; time.sleep(30)", "{policy_port}"),
                    host="127.0.0.1",
                    port=first_port,
                    port_count=2,
                    ready_timeout_s=1,
                ),
            )
            self.assertEqual(instance.port, first_port + 1)

    def test_registered_package_max_instances_does_not_limit_duplicate_policy_server(self):
        limited = PolicyDefinition(
            policy_id="policy_limited",
            policy_name="thin_smoke",
            entrypoint="model:Model",
        )
        self.service.register_policy(
            limited,
            launch_spec=PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(),
                ready_timeout_s=1,
                max_instances=1,
            ),
        )
        first = self.service.start_instance(
            limited.policy_id,
            PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(),
                ready_timeout_s=1,
            ),
        )
        self.assertEqual(first.state, PolicyInstanceState.READY)
        second = self.service.start_instance(
            limited.policy_id,
            PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(),
                ready_timeout_s=1,
            ),
        )
        self.assertEqual(second.state, PolicyInstanceState.READY)

    def test_session_routes_observation_and_closes_client(self):
        self._start_instance()
        client = FakeClient()
        session = self.service.create_session(
            self.policy.policy_id,
            ExecutionIdentity(simulation_run_id="sim_1", workstation_id="ws_1"),
            client=client,
        )
        self.assertEqual(session.state, PolicySessionState.READY)
        observation = ObservationMessage(
            session.identity,
            1,
            utc_now(),
            {"state": {"arm_joint_state": [0.0]}},
        )
        self.service.handle_observation(observation)
        self.assertNotIn(("get_action", None), client.calls)
        poll_result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(poll_result.kind, "action")
        delivered = poll_result.action
        self.assertEqual(delivered.identity, session.identity)
        self.assertEqual(self.service.get_session(session.policy_session_id).state, PolicySessionState.RUNNING)
        ended = self.service.end_session(session.policy_session_id, {"success": True})
        self.assertEqual(ended.state, PolicySessionState.FINISHED)
        self.assertTrue(client.closed)
        self.assertIn(("reset", None), client.calls)
        self.assertIn(("trial_end", {"success": True}), client.calls)
        self.assertEqual(
            self.manager.list(policy_id=self.policy.policy_id)[0].state,
            PolicyInstanceState.READY,
        )

    def test_wait_reply_returns_before_the_next_action_poll(self):
        self._start_instance()
        client = FakeClient()
        client.action_responses = [
            [{"GCWM": "wait"}],
            [{"arm_joint_state": [0.25]}],
        ]
        session = self.service.create_session(
            self.policy.policy_id,
            ExecutionIdentity(simulation_run_id="sim_wait", workstation_id="ws_wait"),
            client=client,
        )
        observation = ObservationMessage(
            session.identity, 1, utc_now(), {"state": {"arm_joint_state": [0.0]}},
        )

        self.assertEqual(
            self.service.handle_observation(observation),
            {"status": "observation_accepted", "sequence": 1},
        )
        self.assertNotIn(("get_action", None), client.calls)
        result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(result.kind, "wait")
        self.assertEqual([name for name, _ in client.calls].count("get_action"), 1)
        result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(result.kind, "action")
        self.assertEqual(result.action.action, {"arm_joint_state": [0.25]})
        self.assertEqual(
            [name for name, _ in client.calls].count("get_action"),
            2,
        )

    def test_registered_policy_wait_marker_is_consumed_instead_of_queued_as_action(self):
        self._start_instance()
        client = FakeClient()
        client.action_responses = [
            [{"GCWM": "wait"}],
            [{"arm_joint_state": [0.25]}],
        ]
        session = self.service.create_session(
            self.policy.policy_id,
            ExecutionIdentity(simulation_run_id="sim_robodojo_wait", workstation_id="ws_robodojo_wait"),
            client=client,
        )
        observation = ObservationMessage(
            session.identity, 1, utc_now(), {"state": {"arm_joint_state": [0.0]}},
        )

        self.service.handle_observation(observation)
        result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(result.kind, "wait")
        self.assertEqual([name for name, _ in client.calls].count("get_action"), 1)
        result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(result.kind, "action")
        self.assertEqual(result.action.action, {"arm_joint_state": [0.25]})
        self.assertEqual([name for name, _ in client.calls].count("get_action"), 2)

    def test_empty_policy_result_marks_policy_done_until_simulation_ends_session(self):
        self._start_instance()
        client = FakeClient()
        client.action_responses = [[]]
        session = self.service.create_session(
            self.policy.policy_id,
            ExecutionIdentity(simulation_run_id="sim_done", workstation_id="ws_done"),
            client=client,
        )
        self.service.handle_observation(ObservationMessage(
            session.identity, 1, utc_now(), {"state": {"arm_joint_state": [0.0]}},
        ))

        result = self.service.poll_action(session.policy_session_id, timeout_s=0.1)
        self.assertEqual(result.kind, "policy_done")
        self.assertEqual(self.service.get_session(session.policy_session_id).state, PolicySessionState.WAITING)
        with self.assertRaises(PolicySessionConflict):
            self.service.handle_observation(ObservationMessage(
                session.identity, 2, utc_now(), {"state": {"arm_joint_state": [0.0]}},
            ))
        ended = self.service.end_session(session.policy_session_id, {"success": True})
        self.assertEqual(ended.state, PolicySessionState.FINISHED)
        with self.assertRaises(PolicySessionConflict):
            self.service.handle_observation(ObservationMessage(
                session.identity, 3, utc_now(), {"state": {"arm_joint_state": [0.0]}},
            ))
        self.assertEqual(self.service.get_session(session.policy_session_id).state, PolicySessionState.FINISHED)


class XPolicyLabClientTests(unittest.TestCase):
    def test_websocket_request_timeout_allows_slow_policy_turns(self):
        self.assertEqual(
            XPolicyLabClientConfig("ws://127.0.0.1:25051").request_timeout_s,
            300.0,
        )

    def test_adapter_binds_platform_identity_to_official_client(self):
        fake = FakeClient()
        identity = ExecutionIdentity(simulation_run_id="sim_2", policy_session_id="session_2")
        adapter = XPolicyLabClient(identity, XPolicyLabClientConfig("ws://127.0.0.1:25051"), client=fake)
        adapter.reset()
        adapter.update_obs({"state": {}})
        adapter.get_action()
        adapter.on_trial_end({"status": "finished"})
        adapter.close()
        self.assertEqual([name for name, _ in fake.calls], ["reset", "update_obs", "get_action", "trial_end"])
        self.assertTrue(fake.closed)

    def test_adapter_restores_json_rgb_lists_to_uint8_arrays(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is unavailable")
        fake = FakeClient()
        identity = ExecutionIdentity(simulation_run_id="sim_images", policy_session_id="session_images")
        adapter = XPolicyLabClient(identity, XPolicyLabClientConfig("ws://127.0.0.1:25051"), client=fake)
        observation = {"vision": {
            "cam_head": {"color": [[[1, 2, 3], [4, 5, 6]]]},
            "cam_wrist": {"color": [255, 216, 255]},
        }}
        adapter.update_obs(observation)
        sent = fake.calls[-1][1]
        image = sent["vision"]["cam_head"]["color"]
        self.assertIsInstance(image, np.ndarray)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, (1, 2, 3))
        self.assertEqual(sent["vision"]["cam_wrist"]["color"], bytes([255, 216, 255]))

    def test_adapter_restores_json_encoded_frame_sequence(self):
        fake = FakeClient()
        identity = ExecutionIdentity(simulation_run_id="sim_image_frames", policy_session_id="session_image_frames")
        adapter = XPolicyLabClient(identity, XPolicyLabClientConfig("ws://127.0.0.1:25051"), client=fake)
        adapter.update_obs({"vision": {"cam_head": {"color": [list(b"frame-1"), list(b"frame-2")]}}})
        sent = fake.calls[-1][1]
        self.assertEqual(sent["vision"]["cam_head"]["color"], [b"frame-1", b"frame-2"])

    def test_adapter_restores_compressed_image_bytes(self):
        import cv2
        import numpy as np

        image = np.full((24, 32, 3), 127, dtype=np.uint8)
        encoded, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(encoded)
        fake = FakeClient()
        identity = ExecutionIdentity(simulation_run_id="sim_jpeg", policy_session_id="session_jpeg")
        adapter = XPolicyLabClient(identity, XPolicyLabClientConfig("ws://127.0.0.1:25051"), client=fake)

        adapter.update_obs({"vision": {"cam_head": {"color": buffer.reshape(-1).tolist()}}})

        self.assertEqual(fake.calls[-1][1]["vision"]["cam_head"]["color"], bytes(buffer))


class PolicyAccessHTTPTests(unittest.TestCase):
    def setUp(self):
        self.manager = PolicyInstanceManager(ready_probe=lambda instance: True)
        self.service = PolicyAccessService(
            instance_manager=self.manager,
            client_builder=lambda identity, instance: FakeClient(),
        )
        policy = PolicyDefinition("policy_http", "thin_smoke", entrypoint="model:Model")
        self.service.register_policy(
            policy,
            control_protocol={"wait": {"key": "GCWM", "value": "wait"}},
        )
        self.service.start_instance(
            policy.policy_id,
            PolicyLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(30)"),
                port=_free_port(),
                ready_timeout_s=1,
            ),
        )
        self.fake = FakeClient()
        self.session = self.service.create_session(
            policy.policy_id,
            ExecutionIdentity(simulation_run_id="sim_http", workstation_id="ws_http"),
            client=self.fake,
        )
        self.server = create_http_server("127.0.0.1", 0, self.service, token="node-secret")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.service.close()

    def _request(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Authorization": "Bearer node-secret", "Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=2)

    def test_policy_instance_management_http_api(self):
        registered = self._request("POST", "/v1/policies", {
            "policy_id": "policy_api", "policy_name": "thin_smoke", "entrypoint": "model:Model",
        })
        self.assertEqual(registered.status, 201)
        registered.read()
        port = _free_port()
        started = self._request("POST", "/v1/policies/policy_api/instances", {
            "command": [sys.executable, "-c", "import time; time.sleep(30)"],
            "port": port, "ready_timeout_s": 1,
        })
        instance = json.loads(started.read())
        self.assertEqual(started.status, 201)
        self.assertEqual(instance["policy_id"], "policy_api")
        stopped = self._request(
            "POST", f"/v1/policies/policy_api/instances/{instance['policy_instance_id']}/stop", {},
        )
        self.assertEqual(json.loads(stopped.read())["state"], "stopped")

    def test_policy_resource_api_keeps_gpu_when_some_metrics_are_unavailable(self):
        with patch(
            "policy_xpolicylab.src.http_api._policy_gpu_process_ids", return_value={123},
        ), patch(
            "policy_xpolicylab.src.http_api.subprocess.check_output",
            side_effect=[
                "0, GPU-0, 24576, 8192, 16384, N/A\n1, GPU-1, 24576, N/A, N/A, 42\n",
                "GPU-0, 456\nGPU-1, 123\n",
            ],
        ):
            with self._request("GET", "/v1/resources") as response:
                payload = json.loads(response.read())
        self.assertTrue(payload["available"])
        self.assertEqual(len(payload["gpus"]), 1)
        self.assertEqual(payload["gpus"][0]["gpu_index"], "1")
        self.assertEqual(payload["gpus"][0]["memory_total_mib"], 24576)
        self.assertIsNone(payload["gpus"][0]["memory_used_mib"])
        self.assertEqual(payload["gpus"][0]["utilization_percent"], 42)

    def test_observation_action_poll_and_end(self):
        self.fake.action_responses = [
            [{"GCWM": "wait"}],
            [{"arm_joint_state": [0.5]}],
        ]
        observation = ObservationMessage(
            self.session.identity,
            1,
            utc_now(),
            {"state": {"arm_joint_state": [0.0]}},
        ).to_dict()
        response = self._request(
            "POST",
            f"/v1/policy-sessions/{self.session.policy_session_id}/observations",
            observation,
        )
        self.assertEqual(response.status, 202)
        self.assertTrue(json.loads(response.read())["accepted"])
        wait_response = self._request(
            "GET",
            f"/v1/policy-sessions/{self.session.policy_session_id}/actions?timeout_s=0",
        )
        self.assertEqual(wait_response.status, 204)
        action_response = self._request(
            "GET",
            f"/v1/policy-sessions/{self.session.policy_session_id}/actions?timeout_s=0.1",
        )
        action = json.loads(action_response.read())
        self.assertEqual(action["identity"]["policy_session_id"], self.session.policy_session_id)
        self.assertEqual(action["action"], {"arm_joint_state": [0.5]})
        session_path = f"/v1/policy-sessions/{self.session.policy_session_id}"
        with self._request("GET", session_path) as response:
            self.assertIs(json.load(response)["observation_replay"], True)
        with self._request("POST", session_path + "/observations", observation) as replay:
            self.assertTrue(json.load(replay)["accepted"])
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self._request("POST", session_path + "/observations", {**observation, "observation": {}})
        self.assertEqual(conflict.exception.code, 409)
        conflict.exception.close()
        self.assertEqual(sum(call == "update_obs" for call, _ in self.fake.calls), 1)
        self.assertEqual(self.service.get_session(self.session.policy_session_id).state, PolicySessionState.RUNNING)
        self.fake.action_responses = [[]]
        finished_response = self._request(
            "GET",
            f"/v1/policy-sessions/{self.session.policy_session_id}/actions?timeout_s=0.1",
        )
        finished = json.loads(finished_response.read())
        self.assertEqual(finished["kind"], "policy_done")
        ended = self._request(
            "POST",
            f"/v1/policy-sessions/{self.session.policy_session_id}/end",
            {"result": {"success": True}},
        )
        self.assertEqual(json.loads(ended.read())["state"], "finished")
        repeated_end = self._request(
            "POST",
            f"/v1/policy-sessions/{self.session.policy_session_id}/end",
            {"result": {"success": True}},
        )
        self.assertEqual(json.loads(repeated_end.read())["state"], "finished")
        late_observation = ObservationMessage(
            self.session.identity, 2, utc_now(), {"state": {"arm_joint_state": [0.0]}},
        ).to_dict()
        with self.assertRaises(urllib.error.HTTPError) as conflict:
            self._request(
                "POST",
                f"/v1/policy-sessions/{self.session.policy_session_id}/observations",
                late_observation,
            )
        self.assertEqual(conflict.exception.code, 409)
        self.assertEqual(
            self.service.get_session(self.session.policy_session_id).state,
            PolicySessionState.FINISHED,
        )

        identity = ExecutionIdentity(
            batch_id="batch_http", item_id="item_http_0001",
            execution_id="exec_http", simulation_run_id="sim_http_2",
            node_id="node_http", resource_pool_id="node_http-gpu-2",
            workstation_id="ws_http", policy_id="policy_http",
        )
        created = self._request("POST", "/v1/policy-sessions", {"identity": identity.to_dict()})
        session = json.loads(created.read())
        self.assertEqual(created.status, 201)
        self.assertEqual(session["identity"]["policy_id"], "policy_http")
        self.assertEqual(session["identity"]["policy_instance_id"], session["policy_instance_id"])
        self.assertEqual(session["identity"]["policy_session_id"], session["policy_session_id"])
        session_response = self._request(
            "GET", f"/v1/policy-sessions/{session['policy_session_id']}"
        )
        session_details = json.loads(session_response.read())
        self.assertIn("xpl_image_base64", session_details["observation_encodings"])
        self.assertEqual(
            session_details["control_protocol"],
            {"wait": {"key": "GCWM", "value": "wait"}},
        )
        instances = self._request("GET", "/v1/policies/policy_http/instances")
        listed = json.loads(instances.read())
        self.assertEqual(listed["instances"][0]["policy_instance_id"], session["policy_instance_id"])
        self._request(
            "POST",
            f"/v1/policy-sessions/{session['policy_session_id']}/end",
            {"result": {"status": "done"}},
        ).close()
        stopped = self._request(
            "POST",
            f"/v1/policies/policy_http/instances/{session['policy_instance_id']}/stop",
            {},
        )
        self.assertEqual(json.loads(stopped.read())["state"], "stopped")


class SessionCreationFailureHTTPTests(unittest.TestCase):
    """Exercise the real HTTP handler without spawning a policy process."""

    def setUp(self):
        self.service = Mock()
        self.service.list_policies.return_value = []
        self.server = create_http_server("127.0.0.1", 0, self.service, token="test-token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method, path, payload=None):
        request = urllib.request.Request(
            self.base_url + path,
            data=None if payload is None else json.dumps(payload).encode(), method=method,
            headers={"Authorization": "Bearer test-token", "Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=2)

    def test_session_runtime_error_returns_safe_structured_http_500(self):
        identity = ExecutionIdentity(policy_id="policy_http", simulation_run_id="sim_unavailable")
        self.service.create_session.side_effect = RuntimeError("secret=not-for-response")
        with patch("policy_xpolicylab.src.http_api.logging.getLogger") as logger:
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.request("POST", "/v1/policy-sessions", {"identity": identity.to_dict()})
            with raised.exception as error:
                self.assertEqual(error.code, 500)
                self.assertEqual(json.loads(error.read()), {"error": {
                    "code": "policy_runtime_unavailable",
                    "message": "policy runtime is unavailable; check policy-access logs",
                }})
            logger.return_value.exception.assert_called_once_with("Policy session runtime initialization failed")
        with self.request("GET", "/v1/policies") as response:
            self.assertEqual(response.status, 200)

    def test_expected_session_conflict_remains_http_409(self):
        identity = ExecutionIdentity(policy_id="policy_http", simulation_run_id="sim_conflict")
        self.service.create_session.side_effect = PolicyAccessError("policy is busy")
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self.request("POST", "/v1/policy-sessions", {"identity": identity.to_dict()})
        with raised.exception as error:
            self.assertEqual(error.code, 409)
            self.assertEqual(json.loads(error.read())["error"]["code"], "session_create_failed")


if __name__ == "__main__":
    unittest.main()
