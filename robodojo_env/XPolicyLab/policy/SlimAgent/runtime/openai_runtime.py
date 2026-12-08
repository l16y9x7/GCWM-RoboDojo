# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The agent loop: an OpenAI chat-completions conversation that calls the robot's tools.

The loop talks to *any* OpenAI-compatible ``/v1/chat/completions`` endpoint (a gateway, a
local SGLang / vLLM server) with function calling, and executes the tools in-process through
:class:`robodojo.arms.ArmToolkit` (no subprocess).

Protocol (one episode):

1. The first user message carries the full prompt text and the task card
   images as ``image_url`` data URIs.
2. Each assistant reply may carry ``tool_calls``; they are executed in order
   through ``ArmToolkit.execute_tool`` and answered with one ``tool`` message
   each.  Images returned by a tool (``on-motion`` or ``robo.show()``) cannot
   travel in a ``tool`` message under the OpenAI schema, so they follow in one
   extra ``user`` message that names the tool call they belong to.
3. The episode ends when the agent calls ``finish``, when it replies without
   a tool call (after ``nudges`` reminders), when the decision budget is
   spent (``ArmToolkit`` refuses further ``python`` calls), when the wall
   clock ``budget_s`` runs out, or when the provider keeps failing.

Everything the model saw and said is written to ``messages.json`` (images
replaced by references to PNG files under ``images/``), every request to
``openai_events.jsonl``, and the ``generation`` record (``input_tokens`` includes cached
tokens) goes into
``result.json`` by :mod:`robodojo.play`.

Each provider attempt is also archived immediately under
``model_io/request_NNNN/attempt_NN/``: the full request body, unmodified response
payload, raw HTTP response body (with the default transport), and timing/status metadata.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arms import ArmResult, ArmToolkit
from .context_budget import ContextBudget

#: Retries of one chat request on transport / 5xx / 429 errors (env override).
DEFAULT_RETRIES = int(os.environ.get("ROBODOJO_OPENAI_RETRIES", "10"))
#: A rate limit (HTTP 429) is waited out, not counted against ``retries``: backoff doubling from
#: 5 s to RATE_LIMIT_MAX_WAIT_S, with jitter, for as long as the episode's own time allows.  With
#: many episodes sharing one gateway key, counting 429s against ``retries`` ended episodes at
#: their first request.
RATE_LIMIT_MAX_WAIT_S = float(os.environ.get("ROBODOJO_RATE_LIMIT_MAX_WAIT_S", "120"))
#: Seconds one chat request may take (a 40-call episode on a slow model needs it).
DEFAULT_TIMEOUT_S = float(os.environ.get("ROBODOJO_OPENAI_TIMEOUT_S", "180"))
#: Reminders sent when the model replies without a tool call before the episode is over.
DEFAULT_NUDGES = 2
NUDGE_TEXT = (
    "The episode is not over: the simulator has not reported success and you have not "
    "called `finish`. Continue by calling the `python` tool, or call `finish`."
)
#: One message carries every image the turn produced; ``sources`` names the calls they came from.
IMAGE_NOTE = "Images returned by tools follow; each image has its own source and camera label."

#: ``post(url, json_body, timeout_s) -> (status_code, parsed_json_or_text)``.
Transport = Callable[[str, dict[str, Any], float], tuple[int, Any]]


class OpenAIRuntimeError(RuntimeError):
    """The provider failed for good (after the retries)."""


# -- images ---------------------------------------------------------------------


def _resize_png(data: bytes, max_side: int) -> tuple[bytes, float]:
    """Downscale ``data`` so its longer side is ``max_side``; returns (png, scale)."""

    if not max_side:
        return data, 1.0
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    longest = max(image.size)
    if longest <= max_side:
        return data, 1.0
    scale = max_side / longest
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    )
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return buffer.getvalue(), scale


def image_part(data: bytes) -> dict[str, Any]:
    """An OpenAI ``image_url`` content part holding a PNG as a data URI."""

    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")},
    }


def openai_tools(spec: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the toolkit's tool specs (``input_schema``) to OpenAI ``tools``."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in spec
    ]


# -- transport ------------------------------------------------------------------


class _HTTPTransport:
    """Keep the response bytes alongside the existing (status, payload) interface."""

    def __init__(self, api_key: str | None) -> None:
        import httpx

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(headers=headers, timeout=None, trust_env=True)
        self.response_body: bytes | None = None

    def __call__(self, url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, Any]:
        self.response_body = None
        response = self.client.post(url, json=body, timeout=timeout_s)
        self.response_body = response.content
        try:
            payload: Any = response.json()
        except ValueError:
            payload = response.text
        return response.status_code, payload


def httpx_transport(api_key: str | None) -> Transport:
    """The default transport: one ``httpx`` client, bearer auth, JSON in and out."""

    return _HTTPTransport(api_key)


def _provider_error(status: int, payload: Any) -> dict[str, Any]:
    details = payload if isinstance(payload, dict) else {}
    error = details.get("error", payload)
    if isinstance(error, dict):
        details = error
    codes = [str(details[k]) for k in ("reason", "code", "type") if details.get(k)]
    quota = next((c for c in codes if c.lower() in {
        "not_enough_balance", "insufficient_quota", "billing_hard_limit_reached",
    }), None)
    return {
        "type": "provider_error",
        "code": quota or next((c for c in codes if not c.isdecimal()), "provider_error"),
        "http_status": status,
        "message": str(details.get("message") or (error if isinstance(error, str) else "")
                       or f"Model request failed (HTTP {status})")[:1000],
        "retryable": not quota and (status in (0, 408, 409, 425, 429) or status >= 500),
    }


class _ModelExchange:
    """Persist one request/response pair before the transcript can be changed."""

    @staticmethod
    def reserve_request(out_dir: Path, previous: int) -> int:
        # A restarted planner shares this episode's archive. Keep earlier requests intact.
        while True:
            previous += 1
            try:
                (out_dir / "model_io" / f"request_{previous:04d}").mkdir(parents=True)
                return previous
            except FileExistsError:
                continue

    def __init__(
        self, out_dir: Path, request: int, attempt: int, body: dict[str, Any]
    ) -> None:
        self.path = out_dir / "model_io" / f"request_{request:04d}" / f"attempt_{attempt:02d}"
        self.path.mkdir(parents=True)
        self.metadata: dict[str, Any] = {
            "request": request,
            "attempt": attempt,
            "started_at": time.time(),
            "state": "pending",
        }
        self._write_json("request.json", body)
        self._write_json("metadata.json", self.metadata)

    def _write_json(self, filename: str, value: Any) -> None:
        (self.path / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def complete(
        self, status_code: int, payload: Any, latency_s: float, *,
        raw_body: bytes | None, error: dict[str, str] | None,
    ) -> None:
        if raw_body is not None:
            (self.path / "response.raw.txt").write_bytes(raw_body)
        if error is None:
            self._write_json("response.json", payload)
        else:
            self._write_json("error.json", error)
        self.metadata.update(
            state="transport_error" if error else "received",
            completed_at=time.time(),
            status_code=status_code,
            latency_s=round(latency_s, 3),
            raw_response_available=raw_body is not None,
        )
        self._write_json("metadata.json", self.metadata)


# -- the loop -------------------------------------------------------------------


def _model_image_context(context: dict[str, Any]) -> dict[str, Any]:
    """Keep checkpoint meaning in the prompt; leave detailed SAM3 traces in archives."""
    projected = {key: value for key, value in context.items() if key != "sam3_detections"}
    detections = context.get("sam3_detections")
    if isinstance(detections, list):
        projected["sam3_count"] = len(detections)
    return projected


@dataclass
class _ContextImage:
    sent: dict[str, Any]
    recorded: dict[str, Any]
    camera: str | None
    context: dict[str, Any] | None = None
    annotation: dict[str, Any] | None = None
    label: dict[str, Any] | None = None
    batch: int = 0

    def milestone_key(self) -> str | None:
        context = self.context or {}
        milestone = context.get("milestone")
        if not isinstance(milestone, dict) or not context.get("checkpoint_id"):
            return None
        name = milestone.get("name")
        if (
            self.camera == "cam_head" and isinstance(name, str) and name.strip()
            and milestone.get("status") in {"confirmed", "failed", "blocked"}
        ):
            return name
        return None


class _Transcript:
    """The messages the model sees, plus a copy with images swapped for file references."""

    def __init__(
        self, out_dir: Path, *, history_image_cameras: list[str] | tuple[str, ...] | None = None,
        history_milestones_only: bool = False,
    ) -> None:
        if history_image_cameras is not None and (
            not isinstance(history_image_cameras, (list, tuple))
            or any(not isinstance(camera, str) or not camera for camera in history_image_cameras)
        ):
            raise ValueError("history_image_cameras must be a list of camera names or None")
        self._history_image_cameras = (
            frozenset(history_image_cameras) if history_image_cameras is not None else None
        )
        self._history_milestones_only = history_milestones_only
        self.messages: list[dict[str, Any]] = []  # what is sent to the model
        self.recorded: list[dict[str, Any]] = []  # same, images as {"image_ref": path}
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0
        self._image_batch = 0
        self._image_parts: list[_ContextImage] = []
        self._image_manifest = out_dir / "image_manifest.jsonl"

    def _save_image(self, data: bytes, name: str) -> str:
        self._image_index += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        path = self.images_dir / f"{self._image_index:03d}_{safe}"
        if not path.suffix:
            path = path.with_suffix(".png")
        path.write_bytes(data)
        return str(path)

    def add(
        self, message: dict[str, Any], images: list[tuple[str, bytes]] | None = None,
        *, image_cameras: list[str | None] | None = None,
        image_contexts: list[dict[str, Any] | None] | None = None,
        image_tool_calls: list[str | None] | None = None,
    ) -> None:
        """Append a message; a new image batch makes earlier images historical.

        Camera identity comes from the producer, never from display labels or
        filenames. Text-only messages and request retries do not age images.
        """

        sent = dict(message)
        recorded = dict(message)
        if images:
            cameras = image_cameras if image_cameras is not None else [None] * len(images)
            if len(cameras) != len(images):
                raise ValueError("image_cameras must match the number of images")
            if any(camera is not None and not isinstance(camera, str) for camera in cameras):
                raise ValueError("image_cameras must contain camera names or None")
            contexts = image_contexts if image_contexts is not None else [None] * len(images)
            if len(contexts) != len(images):
                raise ValueError("image_contexts must match the number of images")
            if any(context is not None and not isinstance(context, dict) for context in contexts):
                raise ValueError("image_contexts must contain checkpoint objects or None")
            tool_calls = image_tool_calls if image_tool_calls is not None else [None] * len(images)
            if len(tool_calls) != len(images):
                raise ValueError("image_tool_calls must match the number of images")
            if any(call is not None and not isinstance(call, str) for call in tool_calls):
                raise ValueError("image_tool_calls must contain tool-call IDs or None")
            # Freeze metadata before saving it or exposing it in a future request.
            contexts = json.loads(json.dumps(contexts, ensure_ascii=False, allow_nan=False))
            self._image_batch += 1
            if self._history_image_cameras is not None or self._history_milestones_only:
                self._remove_images([
                    part for part in self._image_parts
                    if (
                        self._history_image_cameras is not None
                        and part.camera not in self._history_image_cameras
                    ) or (self._history_milestones_only and part.milestone_key() is None)
                ])
            parts_sent: list[dict[str, Any]] = []
            parts_recorded: list[dict[str, Any]] = []
            text = message.get("content")
            if isinstance(text, str) and text:
                parts_sent.append({"type": "text", "text": text})
                parts_recorded.append({"type": "text", "text": text})
            elif isinstance(text, list):
                parts_sent.extend(text)
                parts_recorded.extend(text)
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
            self.messages.append(sent)
            self.recorded.append(recorded)
            for (name, data), camera, context, tool_call in zip(
                images, cameras, contexts, tool_calls, strict=True,
            ):
                sent_part = image_part(data)
                image_ref = self._save_image(data, name)
                recorded_part = {"type": "image_ref", "image_ref": image_ref, "camera": camera}
                entry = _ContextImage(sent_part, recorded_part, camera, context, batch=self._image_batch)
                key = entry.milestone_key()
                if self._history_milestones_only and key is not None:
                    self._remove_images([part for part in self._image_parts
                                         if part.milestone_key() == key])
                if tool_call is not None:
                    entry.label = {
                        "type": "text",
                        "text": f"Image: tool_call={tool_call}; name={name}; camera={camera or 'display/unknown'}",
                    }
                    parts_sent.append(entry.label)
                    parts_recorded.append(entry.label)
                if context is not None:
                    recorded_part["context"] = context
                    recorded_part["camera"] = camera
                    entry.annotation = {
                        "type": "text",
                        "text": "Milestone image context: " + json.dumps(
                            _model_image_context(context), ensure_ascii=False,
                        ),
                    }
                    parts_sent.append(entry.annotation)
                    parts_recorded.append(entry.annotation)
                parts_sent.append(sent_part)
                parts_recorded.append(recorded_part)
                self._image_parts.append(entry)
                with self._image_manifest.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "image_ref": image_ref, "camera": camera, "context": context,
                    }, ensure_ascii=False) + "\n")
            return
        self.messages.append(sent)
        self.recorded.append(recorded)

    def enforce_image_limit(self, limit: int) -> int:
        """Retain the newest images in future requests, dropping oldest first."""

        overflow = max(0, len(self._image_parts) - limit)
        self._remove_images(self._image_parts[:overflow])
        return overflow

    def _remove_images(
        self, parts: list[_ContextImage],
    ) -> None:
        """Remove live context references while keeping archived PNGs and text."""
        if not parts:
            return
        annotations = {id(annotation) for part in parts
                       for annotation in (part.annotation, part.label) if annotation is not None}
        sent_ids = {id(part.sent) for part in parts} | annotations
        recorded_ids = {id(part.recorded) for part in parts} | annotations
        for transcript, removed_ids in (
            (self.messages, sent_ids), (self.recorded, recorded_ids),
        ):
            for message in transcript:
                content = message.get("content")
                if isinstance(content, list):
                    content[:] = [part for part in content if id(part) not in removed_ids]
        self._image_parts[:] = [part for part in self._image_parts if id(part.sent) not in sent_ids]

    def request_projection(self) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Separate stable dialogue text from the changing visual context.

        The archive and retention policy keep their original ordering. Only the
        wire request moves surviving images to the end; retiring a camera frame
        therefore never rewrites an early text message in the request prefix.
        """
        metadata = {id(part) for image in self._image_parts
                    for part in (image.annotation, image.label) if part is not None}
        text_messages = []
        for original in self.messages:
            message = dict(original)
            content = message.get("content")
            if isinstance(content, list):
                parts = [part for part in content
                         if part.get("type") != "image_url" and id(part) not in metadata
                         and not (part.get("type") == "text" and part.get("text") == IMAGE_NOTE)]
                message["content"] = parts or ""
            if message.get("role") == "user" and not message.get("content"):
                continue
            text_messages.append(message)
        if not self._image_parts:
            return text_messages, None
        parts = [{"type": "text", "text": (
            "Visual context for this decision. Source labels identify each image; "
            "checkpoint images are historical policy self-checks, not current observations "
            "or environment success verdicts."
        )}]
        for entry in self._image_parts:
            kind = ("historical checkpoint" if entry.context is not None else
                    "latest observation/display" if entry.batch == self._image_batch else
                    "historical image")
            parts.append({"type": "text", "text": (
                f"{kind}; camera={entry.camera or 'display/unknown'}; "
                f"archive={Path(entry.recorded['image_ref']).name}"
            )})
            if entry.label is not None:
                parts.append(entry.label)
            if entry.annotation is not None:
                parts.append(entry.annotation)
            parts.append(entry.sent)
        return text_messages, {"role": "user", "content": parts}

    def request_manifest(
        self, request: int, attempt: int, *, wire_messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Describe this request's transcript without copying message or image data."""

        messages = []
        references = {id(entry.sent): entry.recorded for entry in self._image_parts}
        for index, message in enumerate(self.recorded if wire_messages is None else wire_messages):
            content = message.get("content")
            images = []
            if isinstance(content, list):
                for part_index, part in enumerate(content):
                    reference = part if part.get("type") == "image_ref" else references.get(id(part))
                    if reference is not None:
                        images.append({
                            "part": part_index, "image_ref": reference["image_ref"],
                            "camera": reference.get("camera"),
                            **({"context": reference["context"], "camera": reference.get("camera")}
                               if reference.get("context") is not None else {}),
                        })
            messages.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "images": images,
                }
            )
        return {
            "request": request,
            "attempt": attempt,
            "recorded_at": time.time(),
            "messages": messages,
        }

def _usage_fields(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


def _tool_result_text(result: ArmResult) -> str:
    """The text block of a tool result."""

    # ContextBudget archives the full JSON and bounds the model-facing copy.
    # Slicing ArmResult.content_blocks here would lose the original stdout and
    # could turn the JSON into an unparsable fragment before compaction sees it.
    return json.dumps(result.result, ensure_ascii=False, default=str)


def _execute_with_deadline(
    arm_toolkit: ArmToolkit,
    name: str,
    arguments: dict[str, Any],
    remaining_s: float,
    on_timeout: Callable[[], None] | None,
) -> ArmResult:
    """Run one tool call, stopping the episode if it is still running at the deadline.

    A cell can loop over primitives for minutes; this loop *is* the host thread, so without a
    timer the wall-clock budget would only be noticed after the cell returned.  The timer fires
    ``on_timeout``, which makes the next primitive raise ``EpisodeFinished``.
    """

    if on_timeout is None:
        return arm_toolkit.execute_tool(name, arguments)
    if remaining_s <= 0:
        # Already out of budget: stop first, so the cell's very first primitive raises instead of
        # running unbounded (a timer with a non-positive delay is the same as none at all).
        on_timeout()
        return arm_toolkit.execute_tool(name, arguments)
    timer = threading.Timer(remaining_s, on_timeout)
    timer.daemon = True
    timer.start()
    try:
        return arm_toolkit.execute_tool(name, arguments)
    finally:
        timer.cancel()


def _parse_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"tool arguments are not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "tool arguments must be a JSON object"
    return parsed, None


def run_openai_agent(
    prompt_text: str,
    image_paths: list[str | Path],
    arm_toolkit: ArmToolkit,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    max_turns: int | None,
    budget_s: float,
    out_dir: str | Path,
    temperature: float | None = None,
    max_tokens: int | None = 4096,
    extra_body: dict[str, Any] | None = None,
    tool_choice: str = "auto",
    image_max_side: int = 0,
    max_context_images: int = 40,
    history_image_cameras: list[str] | tuple[str, ...] | None = None,
    history_milestones_only: bool = False,
    context_max_chars: int = 48_000,
    context_keep_rounds: int = 8,
    tool_result_max_chars: int = 3_200,
    initial_image_cameras: list[str | None] | None = None,
    nudges: int = DEFAULT_NUDGES,
    retries: int = DEFAULT_RETRIES,
    request_timeout_s: float = DEFAULT_TIMEOUT_S,
    transport: Transport | None = None,
    on_timeout: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run one episode's agent loop; returns the ``generation`` record.

    ``status`` is ``completed`` (the agent finished, stopped calling tools, or
    spent its decision budget), ``timeout`` (``budget_s`` expired:
    ``on_timeout`` is called first) or ``error`` (the provider failed after
    ``retries``); ``returncode`` is 0 clean, 2 after a provider error, ``None`` on
    timeout.  ``extra_body`` is merged into
    every request (``reasoning_effort``, ``chat_template_kwargs`` ...).
    ``tool_choice`` is OpenAI's: ``auto`` lets the model answer in text,
    ``required`` makes every reply a tool call (``python`` or ``finish``),
    which small thinking models need (they otherwise think and emit nothing).
    ``image_max_side`` downscales every image the model receives (0 keeps the
    native 1024 px that the prompt's pixel coordinates refer to).
    ``max_context_images`` bounds images retained in each request; oldest
    images are removed first when the limit is exceeded.
    ``history_image_cameras`` optionally keeps only the named camera views from
    earlier image batches. The latest batch keeps all views, subject to the same
    total image limit. Unknown sources (including explicit displays) are latest-only.
    ``initial_image_cameras`` identifies the task-card images in ``image_paths`` order.
    ``history_milestones_only`` retains only the latest confirmed/failed/blocked
    head-camera checkpoint per milestone in history. Its milestone metadata and
    detection status/count travel with that image and are evicted from context
    with it. Detailed SAM3 records remain in image/checkpoint archives and are
    omitted from the model's image annotation.
    Surviving images and their source metadata are projected to the request's
    final user message, keeping the text prefix independent of image retirement.
    ``context_max_chars`` bounds serialized dialogue text (not image tokens or
    tool schemas). On overflow, a deterministic workspace checkpoint replaces
    old complete turns, keeping up to ``context_keep_rounds`` recent rounds.
    ``tool_result_max_chars`` bounds ordinary tool output in that projection;
    full outputs remain readable inside ``workspace/context_history``.
    ``should_stop`` is asked between requests, between retries and during a rate
    limit's wait: once it answers true the loop ends there (``completed``) without
    another request.  It is how a host says that whoever owns the environment has
    ended the episode, so that nothing the model could still write would count.
    """

    out_dir = Path(out_dir)
    if max_context_images < 1:
        raise ValueError("max_context_images must be at least 1")
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "openai_events.jsonl"
    request_log_dir = out_dir / "request_log"
    request_log_dir.mkdir(parents=True, exist_ok=True)
    request_log_path = request_log_dir / "requests.jsonl"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    post = transport or httpx_transport(api_key)
    # The deadline can be noticed by the tool timer and again by the loop; the robot is stopped
    # once either way, so make the hook itself fire once.
    timeout_fired = False

    def stop_once() -> None:
        nonlocal timeout_fired
        if timeout_fired or on_timeout is None:
            return
        timeout_fired = True
        on_timeout()

    tools = openai_tools(arm_toolkit.get_tools_spec())
    # Each invocation starts a fresh transcript, including outer retry attempts.
    # API request retries inside this invocation reuse the same delivered documents.
    reset_skills = getattr(arm_toolkit, "reset_skill_context", None)
    if callable(reset_skills):
        reset_skills()
    transcript = _Transcript(
        out_dir, history_image_cameras=history_image_cameras,
        history_milestones_only=history_milestones_only,
    )
    context = ContextBudget(
        arm_toolkit.workspace, out_dir, max_chars=context_max_chars,
        keep_rounds=context_keep_rounds, tool_max_chars=tool_result_max_chars,
    )
    context_profile: list[dict[str, Any]] = []
    started = time.perf_counter()

    def event(kind: str, **fields: Any) -> None:
        with open(events_path, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        # ``t`` is kept as the compact monotonic offset used by
                        # existing replays.  ``wall_time`` lets a live viewer
                        # calculate an in-progress tool duration without
                        # confusing that offset with an epoch timestamp.
                        "t": round(time.perf_counter() - started, 3),
                        "wall_time": time.time(),
                        "type": kind,
                        **fields,
                    },
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )

    # 1. The prompt + the card images, as one user message.
    card_images: list[tuple[str, bytes]] = []
    scales: list[float] = []
    for path in image_paths:
        data, scale = _resize_png(Path(path).read_bytes(), image_max_side)
        card_images.append((Path(path).name, data))
        scales.append(scale)
    text = prompt_text
    if any(s != 1.0 for s in scales):
        factor = min(scales)
        text += (
            f"\n\nNote: every image you receive is downscaled by {factor:.3f} "
            "(multiply pixel coordinates you read off an image by "
            f"{1 / factor:.3f} before using them as 1024x1024 coordinates)."
        )
    transcript.add(
        {"role": "user", "content": text}, card_images, image_cameras=initial_image_cameras,
    )
    transcript.enforce_image_limit(max_context_images)

    totals = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    request_profile: list[int] = []
    request_latency: list[float] = []
    tool_calls: dict[str, int] = {}
    tool_requests: list[dict[str, Any]] = []
    request_rounds = 0
    provider_error = None
    errors: list[str] = []
    warnings: list[str] = []
    requests = 0
    nudges_left = max(0, nudges)
    malformed_streak = 0
    max_malformed_streak = 3
    status = "completed"
    returncode: int | None = 0
    last_text = ""
    finish_reasons: list[str | None] = []
    #: Replies allowed after the decision budget ended the episode on the robot
    #: (the refused call told the model to call ``finish``; give it one reply to do so).
    post_budget_replies = 1

    def remaining() -> float:
        return budget_s - (time.perf_counter() - started)

    def over() -> bool:
        return bool(should_stop is not None and should_stop())

    def wait(seconds: float) -> None:
        """Sleep, in slices short enough to notice that the episode has been ended."""

        if should_stop is None:
            sleep(seconds)
            return
        until = time.perf_counter() + seconds
        while not over():
            left = until - time.perf_counter()
            if left <= 0:
                break
            sleep(min(1.0, left))

    def chat() -> dict[str, Any] | None:
        """One chat request with retries; ``None`` when the provider is down for good."""

        nonlocal requests, request_rounds, provider_error
        text_messages, visual_context = transcript.request_projection()
        skill_state = getattr(arm_toolkit, "skill_context_state", lambda: None)()
        try:
            wire_messages = context.prepare(text_messages, skill_state=skill_state)
        except (ValueError, OSError) as exc:
            # Stop before another request/action if feedback cannot be retained or
            # archived. Return the already-recorded usage instead of losing it to
            # the episode driver's outer exception handler.
            provider_error = {
                "type": "context_budget_error", "code": "context_budget_error",
                "message": str(exc), "retryable": False,
            }
            errors.append(f"context preparation failed: {exc}")
            context_profile.append({**context.last_metrics, "error": str(exc)})
            event("context_budget_error", **provider_error, context=context.last_metrics)
            return None
        if (context.did_compact or context.invalidated_skills) and callable(reset_skills):
            reset_skills()
        context_profile.append(dict(context.last_metrics))
        if context.did_compact:
            event("context_compaction", **context.last_metrics)
        if visual_context is not None:
            wire_messages = [*wire_messages, visual_context]
        body: dict[str, Any] = {
            "model": model,
            "messages": wire_messages,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens:  # 0 / None: do not send the field at all (o-series reject max_tokens)
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)
        attempt = 0
        transport_attempt = 0
        limited = 0
        while True:
            attempt += 1
            left = remaining()
            if left <= 0 or over():
                return None
            transport_attempt += 1
            if transport_attempt == 1:
                request_rounds = _ModelExchange.reserve_request(out_dir, request_rounds)
            exchange = _ModelExchange(out_dir, request_rounds, transport_attempt, body)
            exchange_path = exchange.path.relative_to(out_dir).as_posix()
            with request_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            **transcript.request_manifest(
                                request_rounds, transport_attempt, wire_messages=body["messages"],
                            ),
                            "context": context.last_metrics,
                            "model_io": exchange_path,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                handle.flush()
            t0 = time.perf_counter()
            transport_error = None
            try:
                code, payload = post(url, body, min(request_timeout_s, left))
            except Exception as exc:  # noqa: BLE001 - transport errors are retried
                code, payload = 0, f"{type(exc).__name__}: {exc}"
                transport_error = {"type": type(exc).__name__, "message": str(exc)}
            latency = time.perf_counter() - t0
            exchange.complete(
                code, payload, latency,
                raw_body=post.response_body if isinstance(post, _HTTPTransport) else None,
                error=transport_error,
            )
            requests += 1
            ok = code == 200 and isinstance(payload, dict) and payload.get("choices")
            event(
                "request",
                request_round=request_rounds,
                transport_attempt=transport_attempt,
                model_io=exchange_path,
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(body["messages"]),
                ok=bool(ok),
                error=None if ok else str(payload)[:2000],
            )
            if ok:
                request_latency.append(round(latency, 3))
                return payload
            message = f"request {requests} attempt {attempt}: HTTP {code}: {str(payload)[:500]}"
            failure = _provider_error(code, payload)
            if code == 429 and failure["retryable"]:
                # rate limited: wait it out (only the episode's time limit ends this)
                if limited < 5:
                    warnings.append(message)
                limited += 1
                attempt -= 1
                pause = min(RATE_LIMIT_MAX_WAIT_S, 5.0 * 2.0 ** min(limited - 1, 5))
                wait(max(0.0, min(pause * (0.5 + random.random()), remaining())))
                continue
            if not failure["retryable"] or attempt > retries:
                provider_error = failure
                errors.append(message)
                return None
            # Recovered by a retry: recorded, but not held against the episode.
            warnings.append(message)
            wait(max(0.0, min(60.0, 2.0 * attempt, remaining())))

    try:
        while True:
            if remaining() <= 0:
                status, returncode = "timeout", None
                break
            if over():
                break  # the episode was ended from outside: nothing more to write
            if arm_toolkit.turn_budget_exhausted and arm_toolkit.finish is None:
                if post_budget_replies <= 0:
                    break
                post_budget_replies -= 1
            response = chat()
            if response is None:
                if over():
                    pass  # ended from outside while a request was being retried
                elif remaining() <= 0:
                    status, returncode = "timeout", None
                else:
                    status, returncode = "error", 2
                break
            usage = _usage_fields(response.get("usage"))
            for key in totals:
                totals[key] += usage[key]
            request_profile.append(totals["prompt"])  # cumulative
            choice = response["choices"][0]
            finish_reasons.append(choice.get("finish_reason"))
            message = choice.get("message") or {}
            begin_round = getattr(arm_toolkit, "begin_decision_round", None)
            if callable(begin_round):
                # One slot for the entire assistant reply, including multiple
                # Python tools. chat() retries happen before this boundary.
                begin_round()
            calls = message.get("tool_calls") or []
            content = message.get("content")
            # A reply with no tool calls must replay with a string content: providers reject
            # {"role": "assistant", "content": null} without tool_calls (a thinking model that
            # spent its whole budget reasoning produces exactly that).
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": content if (calls or isinstance(content, str)) else "",
            }
            if calls:
                assistant["tool_calls"] = calls
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            recorded_extra = {"reasoning_content": reasoning} if reasoning else {}
            transcript.messages.append(assistant)
            transcript.recorded.append({**assistant, **recorded_extra})
            if isinstance(assistant["content"], str) and assistant["content"]:
                last_text = assistant["content"]
            event(
                "assistant",
                tool_calls=[c.get("function", {}).get("name") for c in calls],
                tool_call_ids=[c.get("id") for c in calls],
                text_chars=len(assistant["content"] or "")
                if isinstance(assistant["content"], str)
                else 0,
                reasoning_chars=len(reasoning or ""),
                reasoning_content=reasoning or "",
                finish_reason=choice.get("finish_reason"),
                usage=usage,
            )
            if not calls:
                if tool_choice == "required":
                    warnings.append(
                        f"request {requests}: no tool call despite tool_choice=required "
                        f"(finish_reason={choice.get('finish_reason')!r})"
                    )
                done = (
                    arm_toolkit.finish is not None
                    or arm_toolkit.robo._reported_success()
                    or arm_toolkit.turn_budget_exhausted
                )
                if done or nudges_left == 0:
                    break
                nudges_left -= 1
                transcript.add({"role": "user", "content": NUDGE_TEXT})
                event("nudge", left=nudges_left)
                continue
            # Images cannot ride in a `tool` message, and a `tool` message may not be separated
            # from its `tool_calls` by another role, so every call's images wait until the last
            # tool reply has been appended and then travel together in one `user` message.
            pending_images: list[tuple[str, bytes]] = []
            pending_cameras: list[str | None] = []
            pending_contexts: list[dict[str, Any] | None] = []
            pending_tool_calls: list[str] = []
            required_observations: set[int] = set()
            malformed = 0
            reads_skills = any(
                (call.get("function") or {}).get("name") == "read_skill" for call in calls
            )
            skill_reads = 0
            for index, call in enumerate(calls):
                function = call.get("function") or {}
                name = function.get("name") or ""
                call_id = call.get("id") or f"call_{requests}_{index}"
                call["id"] = call_id  # the replayed assistant message must carry the id we answer
                tool_calls[name] = tool_calls.get(name, 0) + 1
                event("tool_start", tool=name, call_id=call_id)
                arguments, problem = _parse_arguments(function.get("arguments"))
                t0 = time.perf_counter()
                if problem:
                    malformed += 1
                    result = ArmResult({"error": problem})
                elif name == "read_skill" and skill_reads:
                    result = ArmResult({"error": (
                        "Read one current-stage guide per reply. Inspect the first result and "
                        "continue the current stage; do not preload future guides."
                    )})
                elif name == "python" and reads_skills:
                    result = ArmResult({"error": (
                        "Read the requested skill instructions before writing robot code. "
                        "This python call was not executed; issue it in a later response "
                        "after inspecting read_skill results."
                    )})
                else:
                    if name == "read_skill":
                        skill_reads += 1
                    result = _execute_with_deadline(
                        arm_toolkit, name, arguments or {}, remaining(), stop_once
                    )
                elapsed = time.perf_counter() - t0
                tool_requests.append(
                    {"request": requests, "tool": name, "elapsed_s": round(elapsed, 3)}
                )
                transcript.add(
                    {"role": "tool", "tool_call_id": call_id, "content": _tool_result_text(result)}
                )
                names = result.result.get("images") or []
                call_images: list[tuple[str, bytes]] = []
                for position, data in enumerate(result.images):
                    label = names[position] if position < len(names) else f"image_{position}"
                    png, _ = _resize_png(data, image_max_side)
                    call_images.append(
                        (f"{label}.png" if not label.endswith(".png") else label, png)
                    )
                if call_images:
                    required_observations.update(
                        len(pending_images) + position
                        for position in getattr(result, "observation_image_indices", [])
                        if 0 <= position < len(call_images)
                    )
                    pending_tool_calls.extend([call_id] * len(call_images))
                    pending_images.extend(call_images)
                    cameras = result.image_cameras or [None] * len(call_images)
                    if len(cameras) != len(call_images):
                        raise ValueError("tool image_cameras must match the number of images")
                    pending_cameras.extend(cameras)
                    contexts = result.image_contexts or [None] * len(call_images)
                    if len(contexts) != len(call_images):
                        raise ValueError("tool image_contexts must match the number of images")
                    # A later tool in this same batch may reuse mutable metadata.
                    pending_contexts.extend(json.loads(json.dumps(
                        contexts, ensure_ascii=False, allow_nan=False,
                    )))
                event(
                    "tool",
                    tool=name,
                    call_id=call_id,
                    elapsed_s=round(elapsed, 3),
                    ok="error" not in result.result,
                    images=len(call_images),
                    terminated=arm_toolkit.robo._reported_success(),
                )
                # Keep the completed tool payload available before the final
                # messages.json flush.  The web console can therefore render
                # stdout and image references during a live run.
                event(
                    "tool_result",
                    tool=name,
                    call_id=call_id,
                    content=_tool_result_text(result),
                    # ``names`` is the authoritative list of image names
                    # returned by the primitive.  ``attached`` was never
                    # defined here and caused the whole episode to end with a
                    # NameError after the first successful tool call.
                    images=names,
                    elapsed_s=round(elapsed, 3),
                    ok="error" not in result.result,
                    terminated=arm_toolkit.robo._reported_success(),
                )
            if pending_images:
                # Later display/checkpoint images in the same assistant reply
                # must not evict every post-action camera under the image cap.
                # Preserve the image/context pairs and keep required cameras last.
                order = sorted(range(len(pending_images)), key=lambda i: i in required_observations)
                pending_images = [pending_images[i] for i in order]
                pending_cameras = [pending_cameras[i] for i in order]
                pending_contexts = [pending_contexts[i] for i in order]
                pending_tool_calls = [pending_tool_calls[i] for i in order]
                transcript.add(
                    {
                        "role": "user",
                        "content": IMAGE_NOTE,
                    },
                    pending_images,
                    image_cameras=pending_cameras,
                    image_contexts=pending_contexts,
                    image_tool_calls=pending_tool_calls,
                )
                transcript.enforce_image_limit(max_context_images)
            # `finish` only ends the episode when the toolkit actually recorded it: a call whose
            # arguments did not parse never reached the tool, and the agent must see the error.
            if arm_toolkit.finish is not None:
                break
            if malformed and malformed == len(calls):
                malformed_streak += 1
                if malformed_streak > max_malformed_streak:
                    warnings.append(
                        f"{malformed_streak} consecutive replies whose tool arguments did not parse"
                    )
                    status, returncode = "malformed", 2
                    break
            else:
                malformed_streak = 0
    finally:
        if status == "timeout":
            stop_once()
        (out_dir / "messages.json").write_text(
            json.dumps(transcript.recorded, indent=1, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        (out_dir / "last_message.md").write_text(last_text or "", encoding="utf-8")

    return {
        "runtime": "openai",
        "model": model,
        "models": [model],
        "base_url": base_url,
        "input_tokens": totals["prompt"],
        "cached_input_tokens": totals["cached"],
        "output_tokens": totals["completion"],
        "reasoning_output_tokens": totals["reasoning"],
        "total_tokens": totals["prompt"] + totals["completion"],
        "requests": requests,
        "request_profile": request_profile,
        "request_latency_s": request_latency,
        "finish_reasons": finish_reasons,
        "turns": len(arm_toolkit.turns),
        "tool_calls": tool_calls,
        "tool_requests": tool_requests,
        "errors": errors,
        "provider_error": provider_error,
        "warnings": warnings,
        "compactions": context.compactions,
        "context_profile": context_profile,
        "max_turns_hit": False,
        "status": status,
        "returncode": returncode,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "messages": len(transcript.recorded),
        "images_sent": transcript._image_index,
        "options": {
            "model": model,
            "max_turns": max_turns,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": extra_body or {},
            "tool_choice": tool_choice,
            "image_max_side": image_max_side,
            "max_context_images": max_context_images,
            "context_max_chars": context_max_chars,
            "context_keep_rounds": context_keep_rounds,
            "tool_result_max_chars": tool_result_max_chars,
            "images_at_request_end": True,
            "history_image_cameras": (
                list(history_image_cameras) if history_image_cameras is not None else None
            ),
            "history_milestones_only": history_milestones_only,
            "context_images_retained": len(transcript._image_parts),
            "nudges": nudges,
            "retries": retries,
            "request_timeout_s": request_timeout_s,
            "images": len(image_paths),
        },
    }


__all__ = [
    "DEFAULT_NUDGES",
    "DEFAULT_RETRIES",
    "DEFAULT_TIMEOUT_S",
    "IMAGE_NOTE",
    "NUDGE_TEXT",
    "OpenAIRuntimeError",
    "httpx_transport",
    "image_part",
    "openai_tools",
    "run_openai_agent",
]
