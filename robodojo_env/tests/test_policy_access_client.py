from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

import numpy as np

from src.eval_client.policy_access_client import PolicyAccessModelClient


class PolicyAccessModelClientTests(unittest.TestCase):
    def client(self):
        client = PolicyAccessModelClient.__new__(PolicyAccessModelClient)
        client.identity = {
            "policy_session_id": "session-1",
            "execution_id": "exec-1",
            "simulation_run_id": "sim-1",
            "workstation_id": "ws-1",
        }
        client.closed = False
        client.timeout_s = 1
        client.token = ""
        client.session_id = "session-1"
        client.sequence = 0
        return client

    def test_initial_session_request_can_log_before_identity_is_bound(self):
        response = MagicMock()
        response.status = 200
        response.read.return_value = (
            b'{"identity":{"policy_session_id":"session-1",'
            b'"execution_id":"exec-1","simulation_run_id":"sim-1",'
            b'"workstation_id":"ws-1"}}'
        )
        response.__enter__.return_value = response
        with patch("urllib.request.urlopen", return_value=response):
            client = PolicyAccessModelClient("http://policy", "session-1")

        self.assertEqual(client.identity["policy_session_id"], "session-1")

    def test_get_action_rejects_response_for_another_session(self):
        client = self.client()
        other_identity = {**client.identity, "workstation_id": "ws-2", "policy_session_id": "session-2"}
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": other_identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }):
            with self.assertRaisesRegex(RuntimeError, "different policy_session_id"):
                client.call("get_action")

    def test_negotiated_transport_and_action_poll(self):
        from XPolicyLab.utils.process_data import encode_image_bit

        received = []
        identity = self.client().identity

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def reply(self, status, body=b""):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if "/actions?" in self.path:
                    received.append((self.client_address, None))
                    self.reply(204)
                else:
                    self.reply(200, json.dumps(dict(identity=identity,
                        observation_encodings=self.server.encodings)).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.client_address, body))
                self.reply(202, b'{"accepted":true}')

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                rgb = np.zeros((32, 48, 3), dtype=np.uint8)
                for compact in (False, True):
                    server.encodings = ["xpl_image_base64"] if compact else []
                    client = PolicyAccessModelClient(
                        f"http://127.0.0.1:{server.server_port}", "session-1", timeout_s=2)
                    try:
                        client.call("update_obs", obs={"vision": {"cam_head": {"color": rgb}}})
                        self.assertEqual(client.call("get_action"), [{"__robodojo_control__": "wait"}])
                        if client._http is not None:
                            self.assertEqual(received[-1][0], received[-2][0])
                        color = received[-2][1]["observation"]["vision"]["cam_head"]["color"]
                        data = base64.b64decode(color["xpl_image_base64"]) if compact else bytes(color)
                        self.assertEqual(data, bytes(encode_image_bit(rgb, quality=85)))
                    finally:
                        client.close()
            finally:
                server.shutdown()
                thread.join(3)

    def test_only_negotiated_observation_retries_after_a_lost_reply(self):
        client = self.client()
        client._observation_replay = True
        received = {"accepted": True}
        with patch.object(client, "_request", side_effect=[TimeoutError(), received]) as request:
            self.assertEqual(client.call("update_obs", obs={"state": {}}), received)
        first, retry = request.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(first.args[2]["sequence"], 1)
        self.assertLess(first.kwargs["request_timeout_s"], client.timeout_s)
        self.assertLessEqual(retry.kwargs["request_timeout_s"], client.timeout_s)
        with patch.object(client, "_request", side_effect=TimeoutError()) as request:
            with self.assertRaises(TimeoutError):
                client.call("get_action")
            request.assert_called_once()
        client._observation_replay = False
        with patch.object(client, "_request", side_effect=TimeoutError()) as request:
            with self.assertRaises(TimeoutError):
                client.call("update_obs", obs={"state": {}})
            request.assert_called_once()

    def test_get_action_returns_action_when_identity_matches(self):
        client = self.client()
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": client.identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }):
            self.assertEqual(client.call("get_action"), [{"arm": [0.0]}])

    def test_get_action_uses_extended_bounded_poll_window(self):
        client = self.client()
        client.timeout_s = 300
        with patch.object(client, "_request", return_value={
            "kind": "action", "identity": client.identity,
            "action_type": "joint", "action": {"arm": [0.0]},
        }) as request:
            client.call("get_action")

        self.assertEqual(
            request.call_args.args[1],
            "/v1/policy-sessions/session-1/actions?timeout_s=300",
        )
        self.assertEqual(request.call_args.kwargs["request_timeout_s"], 310)

    def test_policy_done_preserves_single_environment_empty_action_contract(self):
        client = self.client()
        with patch.object(client, "_request", return_value={
            "kind": "policy_done", "policy_session_id": "session-1",
        }):
            self.assertEqual(client.call("get_action"), [])

    def test_update_observation_uses_its_bound_session_identity(self):
        client = self.client()
        with patch.object(client, "_request", return_value={}) as request:
            client.call("update_obs", obs={"state": {}})

        method, path, body = request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/policy-sessions/session-1/observations"))
        self.assertEqual(body["identity"], client.identity)

    def test_update_observation_preserves_all_camera_geometry_and_rgb(self):
        from XPolicyLab.utils.process_data import decode_image_bit

        client = self.client()
        colors = {
            "cam_head": (230, 20, 35),
            "cam_left_wrist": (15, 210, 45),
            "cam_right_wrist": (25, 40, 220),
        }
        intrinsic = [[288.1325, 0.0, 320.0], [0.0, 288.1325, 240.0], [0.0, 0.0, 1.0]]
        observation = {
            "vision": {
                name: {
                    "color": np.full((480, 640, 3), rgb, dtype=np.uint8),
                    "shape": [480, 640, 3],
                    "intrinsic_matrix": intrinsic,
                    "extrinsic_matrix": np.eye(4),
                    "depth": np.full((480, 640), 1.25, dtype=np.float32),
                }
                for name, rgb in colors.items()
            },
        }
        with patch.object(client, "_request", return_value={}) as request:
            client.call("update_obs", obs=observation)

        sent_observation = request.call_args.args[2]["observation"]
        self.assertEqual(set(sent_observation["vision"]), set(colors))
        for name, rgb in colors.items():
            camera = sent_observation["vision"][name]
            encoded = bytes(camera["color"])
            self.assertTrue(encoded.startswith(b"\xff\xd8"))
            self.assertIn(b"XPL-RGB1", encoded)
            self.assertLess(len(encoded), 480 * 640 * 3 // 10)
            decoded = decode_image_bit(encoded)
            self.assertEqual(decoded.shape, (480, 640, 3))
            np.testing.assert_allclose(decoded[240, 320], rgb, atol=3)
            self.assertEqual(camera["shape"], [480, 640, 3])
            self.assertEqual(camera["intrinsic_matrix"], intrinsic)
            np.testing.assert_array_equal(camera["extrinsic_matrix"], np.eye(4))
            np.testing.assert_array_equal(camera["depth"], observation["vision"][name]["depth"])
            original = observation["vision"][name]["color"]
            self.assertIsInstance(original, np.ndarray)
            self.assertEqual(original.shape, (480, 640, 3))
            np.testing.assert_array_equal(original[240, 320], rgb)

    def test_missing_head_camera_does_not_remove_other_cameras(self):
        from XPolicyLab.utils.process_data import decode_image_bit

        client = self.client()
        observation = {"vision": {
            "cam_left_wrist": {"color": np.zeros((96, 128, 3), dtype=np.uint8)},
            "cam_right_wrist": {"color": None, "shape": [96, 128, 3]},
        }}
        with patch.object(client, "_request", return_value={}) as request:
            client.call("update_obs", obs=observation)

        vision = request.call_args.args[2]["observation"]["vision"]
        self.assertEqual(set(vision), {"cam_left_wrist", "cam_right_wrist"})
        self.assertEqual(decode_image_bit(bytes(vision["cam_left_wrist"]["color"])).shape, (96, 128, 3))
        self.assertEqual(vision["cam_right_wrist"], {"color": None, "shape": [96, 128, 3]})

    def test_update_observation_accepts_tensor_and_encoded_buffer_inputs(self):
        from XPolicyLab.utils.process_data import decode_image_bit, encode_image_bit

        image = np.full((48, 64, 3), (235, 25, 40), dtype=np.uint8)
        encoded = encode_image_bit(image, quality=85)
        # Recreate the old unmarked, channel-reversed JPEG format without
        # introducing a second encoder in this transport test.
        legacy = encode_image_bit(image[..., ::-1], quality=85).replace(
            b"\xff\xfe\x00\x0aXPL-RGB1", b"", 1,
        )
        tensor = MagicMock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = image
        inputs = {
            "tensor": tensor,
            "bytes": encoded,
            "legacy_bytes": legacy,
            "bytearray": bytearray(encoded),
            "memoryview": memoryview(encoded),
            "byte_list": list(encoded),
            "byte_array": np.frombuffer(encoded, dtype=np.uint8),
            "column_buffer": np.frombuffer(encoded, dtype=np.uint8).reshape(-1, 1),
        }
        for name, value in inputs.items():
            with self.subTest(input=name):
                client = self.client()
                observation = {"vision": {"cam_head": {"color": value}}}
                with patch.object(client, "_request", return_value={}) as request:
                    client.call("update_obs", obs=observation)
                sent = bytes(request.call_args.args[2]["observation"]["vision"]["cam_head"]["color"])
                decoded = decode_image_bit(sent)
                self.assertEqual(decoded.shape, image.shape)
                np.testing.assert_allclose(decoded[24, 32], image[24, 32], atol=4)
                self.assertIs(observation["vision"]["cam_head"]["color"], value)

    def test_empty_or_absent_camera_observations_are_preserved(self):
        for vision in ({}, {"cam_left_wrist": None, "cam_right_wrist": {}}):
            with self.subTest(vision=vision):
                client = self.client()
                with patch.object(client, "_request", return_value={}) as request:
                    client.call("update_obs", obs={"vision": vision})
                self.assertEqual(request.call_args.args[2]["observation"]["vision"], vision)

    def test_image_encoding_failure_is_reported_before_submission(self):
        invalid_inputs = {
            "float_rgb": np.zeros((48, 64, 3), dtype=np.float32),
            "broken_jpeg": b"not an image",
            "invalid_byte_list": [0, 256, 20],
            "empty_buffer": b"",
            "empty_list": [],
            "empty_frame": np.empty((0, 64, 3), dtype=np.uint8),
        }
        for name, value in invalid_inputs.items():
            with self.subTest(input=name):
                client = self.client()
                with patch.object(client, "_request") as request:
                    with self.assertRaisesRegex(ValueError, "cam_left_wrist.*color"):
                        client.call("update_obs", obs={"vision": {"cam_left_wrist": {"color": value}}})
                request.assert_not_called()
                self.assertEqual(client.sequence, 0)

    def test_http_conflict_preserves_policy_access_error_body(self):
        client = self.client()
        client.base_url = "http://policy"
        error = urllib.error.HTTPError(
            "http://policy/v1/policy-sessions/session-1/observations",
            409,
            "Conflict",
            {},
            BytesIO(b'{"error":{"code":"policy_session_conflict","message":"session is terminal"}}'),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "HTTP 409.*session is terminal"):
                client._request("POST", "/v1/policy-sessions/session-1/observations", {})


if __name__ == "__main__":
    unittest.main()
