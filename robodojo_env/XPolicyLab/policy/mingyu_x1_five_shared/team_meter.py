import json
import os
import socket
from pathlib import Path
from robodojo import openai_runtime

BASE = Path("/data4/mingyu/RoboDojo/x1-five-team-access")
ORIGINAL = openai_runtime.httpx_transport

def meter_call(payload):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(140)
        conn.connect(str(BASE / "budget.sock"))
        conn.sendall(json.dumps(payload).encode()+b"\n")
        reply = json.loads(conn.makefile("rb").readline(8192))
    if not reply["ok"]:
        raise RuntimeError("X1 budget: "+reply["error"])
    return reply["value"]

def bind(item, execution):
    def transport(key):
        send = ORIGINAL(key)
        count = 0
        consecutive = 0
        def post(url,body,timeout):
            nonlocal count, consecutive
            if count >= 100 or consecutive >= 3 or body.get("model") != "gpt-6.2-sol":
                raise RuntimeError("X1 request limit or model mismatch")
            count += 1
            base = dict(item=item,exec=execution,call=count,maximum=body.get("max_tokens") or body.get("max_completion_tokens"))
            meter_call(dict(base,op="reserve"))
            # A request without a response retains its full reservation.
            code, response = send(url,body,timeout)
            data = response if isinstance(response,dict) else {}
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            normalized = dict(input_tokens=usage.get("prompt_tokens"),output_tokens=usage.get("completion_tokens"),input_tokens_details=dict(cached_tokens=details.get("cached_tokens")))
            meter_call(dict(base,op="settle",code=code,model=data.get("model"),usage=normalized if usage else None))
            consecutive = 0 if code==200 else consecutive+1
            if code in (401,403,404):
                consecutive=3
            return code,response
        return post
    openai_runtime.httpx_transport = transport
