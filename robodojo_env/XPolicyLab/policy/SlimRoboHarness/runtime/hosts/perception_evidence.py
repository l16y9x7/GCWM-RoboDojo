"""Episode-local audit records for actual SAM calls and their input pixels."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np


def _rgb(image: Any) -> np.ndarray:
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] < 3:
        raise ValueError("perception evidence requires an RGB image")
    return np.ascontiguousarray(pixels[..., :3].astype(np.uint8))


def image_fingerprint(image: Any) -> str:
    """Fingerprint canonical uint8 RGB pixels, including their dimensions."""
    pixels = _rgb(image)
    header = f"RGB8:{pixels.shape[0]}:{pixels.shape[1]}:".encode("ascii")
    return hashlib.sha256(header + pixels.tobytes()).hexdigest()


def _png(pixels: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _plain(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    return str(value)


class PerceptionEvidence:
    """Wrap one episode's client without changing a shared SAM client object."""

    def __init__(
        self,
        client: Any,
        root: Path,
        observation: Callable[[], dict[str, Any] | None],
    ) -> None:
        self._client = client
        self.root = Path(root).resolve()
        self._observation = observation
        self._scope: ContextVar[dict[str, Any] | None] = ContextVar(
            f"perception_scope_{id(self)}", default=None,
        )
        self._records: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @contextmanager
    def scope(self, **fields: Any) -> Iterator[None]:
        try:
            context = _plain(fields)
        except Exception as error:
            context = {
                "tool": fields.get("tool"),
                "native_step": fields.get("native_step"),
                "context_error": f"{type(error).__name__}: {error}",
            }
        token = self._scope.set(context)
        try:
            yield
        finally:
            self._scope.reset(token)

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._records)

    def _input(self, record: dict[str, Any], image: Any) -> None:
        pixels = _rgb(image)
        fingerprint = image_fingerprint(pixels)
        record["image_sha256"] = fingerprint
        record["image_shape"] = list(pixels.shape)
        matches = []
        for camera, view in ((self._observation() or {}).get("vision") or {}).items():
            if not isinstance(camera, str) or not isinstance(view, dict):
                continue
            color = view.get("color")
            if color is not None:
                try:
                    if image_fingerprint(color) == fingerprint:
                        matches.append(camera)
                except (TypeError, ValueError):
                    continue
        record["camera_matches"] = matches
        record["camera"] = matches[0] if len(matches) == 1 else None
        self.root.mkdir(parents=True, exist_ok=True)
        image_path = self.root / f"{record['id']}_input.png"
        image_path.write_bytes(_png(pixels))
        record["input_image_ref"] = str(image_path)

    def _result(self, record: dict[str, Any], result: Any) -> None:
        summary = {
            "found": bool(result.found),
            "score": _plain(getattr(result, "score", None)),
            "box": _plain(getattr(result, "box", None)),
            "area_px": 0,
            "centroid_rc": None,
            "mask_ref": None,
            "reason": _plain(getattr(result, "reason", None)),
        }
        record["result"] = summary
        mask = getattr(result, "mask", None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            rows, columns = np.nonzero(mask)
            summary["area_px"] = int(rows.size)
            if rows.size:
                summary["centroid_rc"] = [int(rows.mean()), int(columns.mean())]
            self.root.mkdir(parents=True, exist_ok=True)
            mask_path = self.root / f"{record['id']}_mask.png"
            mask_path.write_bytes(_png(mask.astype(np.uint8) * 255))
            summary["mask_ref"] = str(mask_path)

    def _commit(self, record: dict[str, Any]) -> None:
        with self._lock:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                with (self.root / "records.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            except Exception as error:  # Evidence failures must not change SAM behaviour.
                record.setdefault("recording_errors", []).append(
                    f"persist: {type(error).__name__}: {error}"
                )
            self._records.append(record)

    def segment(self, image: Any, *args: Any, **kwargs: Any) -> Any:
        record = {
            "tool": None,
            "arguments": {},
            "native_step": None,
            "observation_step": None,
            "milestone_hint": None,
            **copy.deepcopy(self._scope.get() or {}),
            "id": f"sam3_{uuid.uuid4().hex}",
            "camera": None,
            "camera_matches": [],
            "image_sha256": None,
            "input_image_ref": None,
            "prompt": _plain(kwargs.get("text_prompt")),
            "point": _plain(kwargs.get("point")),
            "min_score": _plain(kwargs.get("min_score", 0.2)),
            "result": None,
            "error": None,
            "started_at": time.time(),
        }
        try:
            self._input(record, image)
        except Exception as error:
            record.setdefault("recording_errors", []).append(
                f"input: {type(error).__name__}: {error}"
            )
        started = time.perf_counter()
        try:
            result = self._client.segment(image, *args, **kwargs)
        except BaseException as error:
            record["error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            try:
                self._result(record, result)
            except Exception as error:
                record.setdefault("recording_errors", []).append(
                    f"result: {type(error).__name__}: {error}"
                )
            return result
        finally:
            record["elapsed_s"] = round(time.perf_counter() - started, 6)
            self._commit(record)


__all__ = ["PerceptionEvidence", "image_fingerprint"]
