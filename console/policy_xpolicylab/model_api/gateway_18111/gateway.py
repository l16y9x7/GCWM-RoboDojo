"""Local OpenAI-compatible bridge for Highway. No shell, SDK or third-party packages."""

import hmac
import http.client
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HOST = "api.highwayapi.ai"
UPSTREAM = "/openai/v1"
CONFIG = Path("/etc/robodojo-gateway-18111")
LISTEN = ("127.0.0.1", 18111)
MAX_REQUEST = 64 * 1024 * 1024


def api_key():
    # A data file, never sourced. Re-read on every request so key changes are immediate.
    try:
        rows = (CONFIG / "highway.env").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return ""
    for line in reversed(rows):
        name, sep, value = line.partition("=")
        if sep and name.strip() == "HIGHWAY_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if value and all(32 < ord(c) < 127 for c in value):
                return value
            return ""
    return ""


def authorized(header):
    try:
        token = (CONFIG / "local.token").read_text("ascii").strip()
        return bool(token) and hmac.compare_digest(header, "Bearer " + token)
    except (OSError, UnicodeError, TypeError):
        return False


def connect():
    # Fixed HTTPS host and paths. Do not follow redirects or pass local headers.
    return http.client.HTTPSConnection(HOST, timeout=300)


class Gateway(BaseHTTPRequestHandler):
    server_version = "HighwayLocal/1"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(45)

    def log_message(self, *args):
        # No request paths, payloads or credentials in the journal.
        pass

    def reply(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "type": "highway_gateway"}})

    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/")
        if path == "/healthz":
            self.reply(200, {"service": "highway", "key_configured": bool(api_key())})
        elif path == "/v1/models":
            if not authorized(self.headers.get("Authorization", "")):
                return self.error(401, "Local gateway authorization required")
            key = api_key()
            if not key:
                return self.error(503, "HIGHWAY_API_KEY is not configured on the gateway")
            self.forward("/models", key=key)
        else:
            self.error(404, "Unknown route")

    def do_POST(self):
        if urlsplit(self.path).path.rstrip("/") != "/v1/chat/completions":
            return self.error(404, "Unknown route")
        if not authorized(self.headers.get("Authorization", "")):
            return self.error(401, "Local gateway authorization required")
        key = api_key()
        if not key:
            return self.error(503, "HIGHWAY_API_KEY is not configured on the gateway")
        sizes = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(sizes) != 1 or not sizes[0].isdecimal():
            return self.error(411, "Expected a single Content-Length")
        if len(sizes[0]) > 12 or int(sizes[0]) > MAX_REQUEST:
            return self.error(413, "Request too large")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Expected application/json")
        raw = self.rfile.read(int(sizes[0]))
        try:
            data = json.loads(raw)
            if (
                len(raw) != int(sizes[0])
                or not isinstance(data, dict)
                or not isinstance(data.get("model"), str)
                or not data["model"].strip()
                or not isinstance(data.get("messages"), list)
                or not data["messages"]
            ):
                raise ValueError
        except (ValueError, RecursionError):
            return self.error(400, "Expected a chat request with model and messages")
        self.forward("/chat/completions", raw, key)

    def forward(self, path, body=None, key=None):
        headers = {"Accept": "application/json, text/event-stream"}
        if key:
            headers.update({"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        upstream = connect()
        started = False
        try:
            upstream.request(self.command, UPSTREAM + path, body, headers)
            response = upstream.getresponse()
            if 300 <= response.status < 400:
                return self.error(502, "Unexpected provider redirect")
            started = True
            self.send_response(response.status)
            for name in ("Content-Type", "Retry-After", "X-Request-ID", "Content-Length"):
                value = response.getheader(name)
                if value is not None and "\r" not in value and "\n" not in value:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            if not started:
                self.error(
                    504 if isinstance(exc, socket.timeout) else 502, "Highway connection failed"
                )
        finally:
            upstream.close()


if __name__ == "__main__":
    with ThreadingHTTPServer(LISTEN, Gateway) as server:
        server.serve_forever()
