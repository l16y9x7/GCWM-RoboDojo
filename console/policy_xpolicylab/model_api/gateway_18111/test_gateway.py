"""Local, provider-free regression tests with a real loopback HTTP client."""

import http.client
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("gateway", Path(__file__).with_name("gateway.py"))
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


class Response(io.BytesIO):
    def __init__(self, status=200, data=b'{"ok":true}', mime="application/json"):
        super().__init__(data)
        self.status = status
        self.headers = {
            "Content-Type": mime,
            "Retry-After": "1",
            "Set-Cookie": "never-forward",
            "Authorization": "sensitive",
        }

    def getheader(self, name):
        return self.headers.get(name)


class TestHighway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = proxy.ThreadingHTTPServer(("127.0.0.1", 0), proxy.Gateway)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.join()
        cls.httpd.server_close()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        (path / "local.token").write_text("local-only-test", encoding="ascii")
        self.keyfile = path / "highway.env"
        config = patch.object(proxy, "CONFIG", path)
        config.start()
        self.addCleanup(config.stop)
        mock = patch.object(proxy, "connect")
        self.connect = mock.start()
        self.addCleanup(mock.stop)
        self.up = self.connect.return_value
        self.up.getresponse.side_effect = Response
        self.body = json.dumps(
            {
                "model": "test-vision",
                "reasoning_effort": "high",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AA=="},
                            }
                        ],
                    }
                ],
                "tools": [{"type": "function", "function": {"name": "python"}}],
            }
        ).encode()

    def local(self, path="/v1/chat/completions", data=None, key="local-only-test", method="POST"):
        client = http.client.HTTPConnection(*self.httpd.server_address, timeout=4)
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        client.request(method, path, None if method == "GET" else data or self.body, headers)
        r = client.getresponse()
        payload = r.read()
        client.close()
        return r, payload

    def test_catalog_uses_only_gateway_key(self):
        self.keyfile.write_text("HIGHWAY_API_KEY=api-test")
        self.assertEqual(self.local("/v1/models", key="invalid", method="GET")[0].status, 401)
        r, _ = self.local("/v1/models", method="GET")
        self.assertEqual(r.status, 200)
        request = self.up.request.call_args.args
        self.assertEqual(request[:3], ("GET", "/openai/v1/models", None))
        self.assertEqual(request[-1]["Authorization"], "Bearer api-test")

    def test_absent_and_empty_config_fail_locally(self):
        self.assertEqual(self.local()[0].status, 503)
        self.keyfile.write_text("DMXAPI_TOKEN=other\nHIGHWAY_API_KEY=\n")
        self.assertEqual(self.local()[0].status, 503)
        self.assertFalse(json.loads(self.local("/healthz", method="GET")[1])["key_configured"])
        self.connect.assert_not_called()

    def test_other_gateway_credential_and_routes_rejected(self):
        self.keyfile.write_text("HIGHWAY_API_KEY=api-test")
        self.assertEqual(self.local(key="wrong")[0].status, 401)
        self.assertEqual(self.local("/v1/other")[0].status, 404)
        self.assertEqual(self.local(data=b"not JSON")[0].status, 400)
        self.assertEqual(self.local(data=b'{"model":"x"}')[0].status, 400)
        self.connect.assert_not_called()

    def test_payload_unchanged_and_key_reload(self):
        self.assertEqual(proxy.HOST, "api.highwayapi.ai")
        self.assertEqual(json.loads(self.body)["reasoning_effort"], "high")
        self.assertNotIn("temperature", json.loads(self.body))
        for key in ["test-a", "test-b"]:
            self.keyfile.write_text('HIGHWAY_API_KEY="' + key + '"\n')
            r, raw = self.local()
            self.assertEqual((r.status, raw), (200, b'{"ok":true}'))
            method, path, data, headers = self.up.request.call_args.args
            self.assertEqual(
                (method, path, data), ("POST", "/openai/v1/chat/completions", self.body)
            )
            self.assertEqual(headers["Authorization"], "Bearer " + key)
            self.assertIsNone(r.getheader("Set-Cookie"))
            self.assertIsNone(r.getheader("Authorization"))
            self.assertNotIn(key.encode(), self.local("/healthz", method="GET")[1])

    def test_rate_limit_and_events(self):
        self.keyfile.write_text("HIGHWAY_API_KEY=api-test")
        self.up.getresponse.side_effect = [
            Response(429),
            Response(data=b"data: [DONE]\n\n", mime="text/event-stream"),
        ]
        r, _ = self.local()
        self.assertEqual((r.status, r.getheader("Retry-After")), (429, "1"))
        r, data = self.local()
        self.assertEqual(
            (r.getheader("Content-Type"), data), ("text/event-stream", b"data: [DONE]\n\n")
        )

    def test_no_redirect_or_connection_detail(self):
        self.keyfile.write_text("HIGHWAY_API_KEY=api-test")
        self.up.getresponse.side_effect = [Response(307), TimeoutError("do not echo")]
        self.assertEqual(self.local()[0].status, 502)
        r, data = self.local()
        self.assertEqual(r.status, 504)
        self.assertNotIn(b"do not echo", data)


if __name__ == "__main__":
    unittest.main()
