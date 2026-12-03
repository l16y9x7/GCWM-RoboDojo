# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""RoboDojoGo shared SAM3 client, matching the deployed 211 model API."""

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np

from robodojo.hosts.sam3_local import Segmented


def _timing_event(event: str, **fields: Any) -> None:
    print(json.dumps({
        "event": event,
        "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **fields,
    }, ensure_ascii=False, separators=(",", ":")), flush=True)


class RemoteSam3:
    """Client for the policy host's shared SAM3 model process."""

    def __init__(self, api_url: str, timeout_s: float = 180.0) -> None:
        self.api_url = api_url.rstrip("/")
        self.timeout_s = timeout_s

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> Segmented:
        from PIL import Image

        request_id = uuid.uuid4().hex
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        encode_started = time.perf_counter()
        image_buffer = io.BytesIO()
        Image.fromarray(pixels, mode="RGB").save(image_buffer, format="PNG")
        payload = {
            "image_png": base64.b64encode(image_buffer.getvalue()).decode("ascii"),
            "text_prompt": text_prompt,
            "point": point,
            "min_score": min_score,
        }
        encoded_payload = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        encode_ms = round((time.perf_counter() - encode_started) * 1000, 3)
        request = urllib.request.Request(
            f"{self.api_url}/v1/sam3/segment",
            data=encoded_payload,
            headers={
                "Content-Type": "application/json",
                "X-Request-ID": request_id,
                **{
                    f"X-RoboDojo-{key.replace('_', '-').title()}": os.environ.get(f"ROBODOJO_TRACE_{key.upper()}", "")
                    for key in ("simulation_run_id", "execution_id", "policy_session_id", "workstation_id")
                    if os.environ.get(f"ROBODOJO_TRACE_{key.upper()}")
                },
            },
            method="POST",
        )
        request_started = time.perf_counter()
        status = 200
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            status = exc.code
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"shared SAM3 inference failed ({exc.code}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            status = 0
            raise RuntimeError(f"shared SAM3 service is unavailable: {exc}") from exc
        finally:
            _timing_event(
                "sam3_client_timing", request_id=request_id,
                prompt_kind="text" if isinstance(text_prompt, str) and text_prompt.strip() else "point",
                image_width=int(pixels.shape[1]), image_height=int(pixels.shape[0]),
                encode_ms=encode_ms, request_bytes=len(encoded_payload),
                http_roundtrip_ms=round((time.perf_counter() - request_started) * 1000, 3),
                http_status=status,
            )
        mask_data = result.get("mask_png")
        mask = None
        if mask_data:
            with Image.open(io.BytesIO(base64.b64decode(mask_data))) as decoded:
                mask = np.asarray(decoded.convert("L")) > 0
        return Segmented(
            found=bool(result.get("found")),
            score=result.get("score"),
            box=result.get("box"),
            mask=mask,
            reason=result.get("reason"),
        )
