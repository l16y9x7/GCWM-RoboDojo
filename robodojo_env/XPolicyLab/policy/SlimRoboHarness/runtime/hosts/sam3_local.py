# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""SAM3 in this process, behind the interface the RoboDojo tools segment through.

The host (:mod:`.xpolicylab_robodojo`) loads the model here: the ``sam3`` package and its
interactive point head (every candidate kept, bfloat16 autocast, the best-scoring instance
returned), so one picture and one prompt give one mask.  ``segment`` takes exactly one of a
text prompt and a ``[row, col]`` pixel and answers with a :class:`Segmented`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import time
import uuid
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Segmented:
    """One mask, or none."""

    found: bool
    score: float | None = None
    box: list[float] | None = None
    mask: np.ndarray | None = None
    reason: str | None = None


def _timing_event(event: str, **fields: Any) -> None:
    print(json.dumps({
        "event": event,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        **fields,
    }, ensure_ascii=False, separators=(",", ":")), flush=True)


def _array(value: Any) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else value.detach().float().cpu().numpy()


def select_top(masks: Any, scores: Any, boxes: Any, min_score: float) -> Segmented:
    """The best-scoring candidate, if it reaches ``min_score`` and its mask is not empty."""

    if masks is None or scores is None:
        return Segmented(False, reason="SAM3 returned no candidate")
    masks, scores = _array(masks), _array(scores).reshape(-1)
    if masks.size == 0 or scores.size == 0:
        return Segmented(False, reason="SAM3 returned no candidate")
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None]
    if masks.ndim != 3 or masks.shape[0] != scores.shape[0]:
        raise RuntimeError(
            f"unexpected SAM3 candidate shapes: masks={masks.shape}, scores={scores.shape}"
        )
    index = int(np.argmax(scores))
    score = float(scores[index])
    box: list[float] | None = None
    if boxes is not None:
        boxes = _array(boxes)
        if boxes.ndim >= 2 and index < boxes.shape[0]:
            box = [float(value) for value in boxes[index].reshape(-1)[:4]]
    if score < min_score:
        return Segmented(
            False,
            score=score,
            box=box,
            reason=f"top score {score:.3f} is below min_score {min_score:.3f}",
        )
    mask = np.asarray(masks[index]) > 0
    if mask.ndim != 2 or not mask.any():
        return Segmented(False, score=score, box=box, reason="SAM3 returned an empty mask")
    return Segmented(True, score=score, box=box, mask=mask)


class LocalSam3:
    """SAM3 loaded on one GPU of this process."""

    def __init__(self, checkpoint: str | None = None, cuda_device: int | None = None) -> None:
        checkpoint = checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
        if not checkpoint:
            raise RuntimeError("SAM3_CHECKPOINT_PATH is not set")
        resolved = Path(checkpoint).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {resolved}")
        if cuda_device is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
            # the model takes device 0 of what is visible; nothing has touched CUDA yet
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "SAM3 in this process needs torch and the sam3 package "
                "(https://github.com/facebookresearch/sam3)"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 in this process needs a CUDA-capable GPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_sam3_image_model(
                device="cuda",
                checkpoint_path=str(resolved),
                load_from_HF=False,
                enable_inst_interactivity=True,
            )
        self._torch = torch
        self._model = model
        # every candidate is kept: the caller's min_score decides
        self._processor = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        self._lock = threading.Lock()
        self._digest: str | None = None
        self._state: dict[str, Any] | None = None

    def _autocast(self) -> Any:
        return self._torch.autocast("cuda", dtype=self._torch.bfloat16)

    def _state_for(self, pixels: np.ndarray, digest: str | None = None) -> dict[str, Any]:
        """The image features, computed once for as many prompts as are put to one picture."""

        from PIL import Image

        digest = digest or hashlib.sha256(repr(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        if digest != self._digest or self._state is None:
            with self._autocast():
                self._state = self._processor.set_image(Image.fromarray(pixels, mode="RGB"))
            self._digest = digest
        return self._state

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
        request_id: str | None = None,
    ) -> Segmented:
        request_id = request_id or uuid.uuid4().hex
        total_started = time.perf_counter()
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        if has_text == (point is not None):
            raise ValueError("provide exactly one of text_prompt or point")
        if point is not None and (not isinstance(point, (list, tuple)) or len(point) != 2):
            raise ValueError("point must be [row, col]")
        try:
            min_score = float(min_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"min_score must be a number, got {min_score!r}") from exc
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1")
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        lock_started = time.perf_counter()
        self._lock.acquire()
        lock_wait_ms = round((time.perf_counter() - lock_started) * 1000, 3)
        cache_hit = False
        image_hash_ms = 0.0
        feature_ms = 0.0
        inference_ms = 0.0
        outcome = "ok"
        try:
            with warnings.catch_warnings():
                # the model runs inside the program's own process here: what it warns about (a
                # skipped post-processing kernel on a new GPU) is not the program's to read
                warnings.simplefilter("ignore")
                hash_started = time.perf_counter()
                digest = hashlib.sha256(repr(pixels.shape).encode() + pixels.tobytes()).hexdigest()
                image_hash_ms = round((time.perf_counter() - hash_started) * 1000, 3)
                cache_hit = digest == self._digest and self._state is not None
                feature_started = time.perf_counter()
                state = self._state_for(pixels, digest)
                feature_ms = round((time.perf_counter() - feature_started) * 1000, 3)
                inference_started = time.perf_counter()
                if has_text:
                    assert text_prompt is not None
                    with self._autocast():
                        out = self._processor.set_text_prompt(prompt=text_prompt.strip(), state=state)
                    result = select_top(out.get("masks"), out.get("scores"), out.get("boxes"), min_score)
                else:
                    assert point is not None
                    row, col = int(point[0]), int(point[1])
                    height, width = int(state["original_height"]), int(state["original_width"])
                    if row < 0 or col < 0 or row >= height or col >= width:
                        raise ValueError(
                            f"point [row, col] {list(point)} is outside image shape [{height}, {width}]"
                        )
                    if getattr(self._model, "inst_interactive_predictor", None) is None:
                        raise RuntimeError("SAM3 instance interactivity is not enabled")
                    with self._autocast():
                        masks, scores, _ = self._model.predict_inst(
                            state,
                            point_coords=np.asarray([[col, row]], dtype=np.float32),
                            point_labels=np.asarray([1], dtype=np.int64),
                            multimask_output=True,
                        )
                    result = select_top(masks, scores, None, min_score)
                inference_ms = round((time.perf_counter() - inference_started) * 1000, 3)
                return result
        except Exception as exc:
            outcome = type(exc).__name__
            raise
        finally:
            self._lock.release()
            _timing_event(
                "sam3_backend_timing", request_id=request_id,
                prompt_kind="text" if has_text else "point",
                image_width=int(pixels.shape[1]), image_height=int(pixels.shape[0]),
                lock_wait_ms=lock_wait_ms, image_hash_ms=image_hash_ms,
                image_features_ms=feature_ms,
                image_features_cache_hit=cache_hit, prompt_inference_ms=inference_ms,
                backend_total_ms=round((time.perf_counter() - total_started) * 1000, 3),
                outcome=outcome,
            )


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


_SHARED: dict[tuple[str, str], Any] = {}
_SHARED_LOCK = threading.Lock()


def shared(checkpoint: str | None = None, cuda_device: int | None = None) -> LocalSam3 | RemoteSam3:
    """The process's one :class:`LocalSam3` for a checkpoint and the cards it may see.

    When configured, all policy processes delegate to one host-level SAM3 service. Standalone
    RoboDojo use retains the process-local model.
    """

    api_url = os.environ.get("ROBODOJO_SAM3_API_URL", "").strip()
    if api_url:
        key = ("remote", api_url.rstrip("/"))
        with _SHARED_LOCK:
            if key not in _SHARED:
                timeout_s = float(os.environ.get("ROBODOJO_SAM3_API_TIMEOUT_S", "180"))
                _SHARED[key] = RemoteSam3(api_url, timeout_s)
            return _SHARED[key]
    path = checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH") or ""
    key = (path, os.environ.get("CUDA_VISIBLE_DEVICES") or str(cuda_device))
    with _SHARED_LOCK:
        if key not in _SHARED:
            _SHARED[key] = LocalSam3(checkpoint, cuda_device)
        return _SHARED[key]


__all__ = ["LocalSam3", "RemoteSam3", "Segmented", "select_top", "shared"]
