"""Run on 33 as skylar or root. Only --probe or --stdin submits inference."""

import argparse
import http.client
import json
import sys
from pathlib import Path

CONFIG = Path("/etc/robodojo-gateway-18111")
PORT = 18111


def call(path, data=None):
    headers = {}
    if path != "/healthz":
        token = (CONFIG / "local.token").read_text("ascii").strip()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=320)
    try:
        conn.request("GET" if data is None else "POST", path, data, headers)
        response = conn.getresponse()
        result = response.read()
        if response.status >= 400:
            raise SystemExit(
                f"HTTP {response.status} on {path}. Check configuration and model access."
            )
        return result
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--models", action="store_true", help="List model IDs visible to this gateway"
    )
    group.add_argument("--probe", metavar="MODEL", help="Send a short, billable text request")
    group.add_argument(
        "--stdin", action="store_true", help="Submit a Chat Completions JSON request"
    )
    args = parser.parse_args()
    status = json.loads(call("/healthz"))
    if not args.probe and not args.stdin and not args.models:
        print(json.dumps(status))
        return
    if not status["key_configured"]:
        raise SystemExit("Configure HIGHWAY_API_KEY in /etc/robodojo-gateway-18111/highway.env")
    if args.models:
        for item in json.loads(call("/v1/models"))["data"]:
            print(item["id"])
        return
    if args.probe:
        data = json.dumps(
            {
                "model": args.probe,
                "reasoning_effort": "high",
                "messages": [{"role": "user", "content": "Reply only with OK."}],
                "max_tokens": 8192,
                "stream": False,
            }
        ).encode()
    else:
        data = sys.stdin.buffer.read()
    raw = call("/v1/chat/completions", data)
    if args.probe:
        result = json.loads(raw)
        choice = result["choices"][0]
        print(
            json.dumps(
                {
                    "model": result.get("model"),
                    "reply": choice["message"].get("content"),
                    "finish_reason": choice.get("finish_reason"),
                },
                ensure_ascii=False,
            )
        )
    else:
        sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    main()
