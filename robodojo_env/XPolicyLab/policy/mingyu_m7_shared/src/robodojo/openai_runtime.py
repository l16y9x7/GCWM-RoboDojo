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
from pathlib import Path
from typing import Any

from .arms import ArmResult, ArmToolkit
from .features import DEFAULT_FEATURES
from .image_manager import ImageInfo, ImageManager, ImageSettings, camera_name, thumbnail

#: Retries of one chat request on transport / 5xx / 429 errors (env override).
DEFAULT_RETRIES = int(os.environ.get("ROBODOJO_OPENAI_RETRIES", "10"))
#: A rate limit (HTTP 429) is waited out, not counted against ``retries``: backoff doubling from
#: 5 s to RATE_LIMIT_MAX_WAIT_S, with jitter, for as long as the episode's own time allows.  With
#: many episodes sharing one gateway key, counting 429s against ``retries`` ended episodes at
#: their first request.
RATE_LIMIT_MAX_WAIT_S = float(os.environ.get("ROBODOJO_RATE_LIMIT_MAX_WAIT_S", "120"))
#: Seconds one chat request may take (a 40-call episode on a slow model needs it).
DEFAULT_TIMEOUT_S = float(os.environ.get("ROBODOJO_OPENAI_TIMEOUT_S", "900"))
#: Reminders sent when the model replies without a tool call before the episode is over.
DEFAULT_NUDGES = 2
NUDGE_TEXT = (
    "The episode is not over: the simulator has not reported success and you have not "
    "called `finish`. Continue by calling the `python` tool, or call `finish`."
)
AUTO_END_NUDGE_TEXT = (
    "The episode is still running, so the task is not complete yet (it ends by "
    "itself the moment it is). Continue with the `python` tool; call `finish` "
    "only if nothing you can still do would raise the score."
)


def _nudge_text(toolkit: ArmToolkit) -> str:
    features = getattr(toolkit, "_features", DEFAULT_FEATURES)
    return AUTO_END_NUDGE_TEXT if features.auto_end else NUDGE_TEXT


#: One message carries every image the turn produced; ``sources`` names the calls they came from.
IMAGE_NOTE = "Camera observations from {sources}, in call order. Each image follows its label."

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


def httpx_transport(api_key: str | None) -> Transport:
    """The default transport: one ``httpx`` client, bearer auth, JSON in and out."""

    import httpx

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    client = httpx.Client(headers=headers, timeout=None, trust_env=True)

    def post(url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, Any]:
        response = client.post(url, json=body, timeout=timeout_s)
        try:
            payload: Any = response.json()
        except ValueError:
            payload = response.text
        return response.status_code, payload

    return post


# -- the loop -------------------------------------------------------------------


class _Transcript:
    """The messages the model sees, plus a copy with images swapped for file references."""

    def __init__(self, out_dir: Path, image_manager: ImageManager | None = None) -> None:
        self.messages: list[dict[str, Any]] = []  # what is sent to the model
        self.recorded: list[dict[str, Any]] = []  # same, images as {"image_ref": path}
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0
        self._opening: set[int] = set()
        self._endpoint: set[int] = set()
        self._image_parts: list[tuple[dict, dict, dict | None]] = []
        self.image_manager = image_manager
        self._managed_parts: dict[int, tuple[dict, dict]] = {}

    def _save_image(self, data: bytes, name: str) -> str:
        self._image_index += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        path = self.images_dir / f"{self._image_index:03d}_{safe}"
        if not path.suffix:
            path = path.with_suffix(".png")
        path.write_bytes(data)
        return str(path)

    def add(self, message: dict[str, Any], images: list[tuple[str, bytes]] | None = None,
            *, label_images: bool = False, opening: bool = False,
            endpoint_indices: tuple[int, ...] = (), call_ids: list[str] | None = None,
            captions: dict[str, str] | None = None, image_infos: list[ImageInfo] | None = None) -> None:
        """Append ``message``; ``images`` (name, png) become content parts of a user message."""

        sent = dict(message)
        recorded = dict(message)
        if images:
            parts_sent: list[dict[str, Any]] = []
            parts_recorded: list[dict[str, Any]] = []
            text = message.get("content")
            if isinstance(text, str) and text:
                parts_sent.append({"type": "text", "text": text})
                parts_recorded.append({"type": "text", "text": text})
            elif isinstance(text, list):
                parts_sent.extend(text)
                parts_recorded.extend(text)
            if endpoint_indices:
                self._endpoint.clear()
            for index, (name, data) in enumerate(images):
                caption_text = f"{call_ids[index]}: {name}" if call_ids else name
                explicit_caption = (captions or {}).get(name)
                identifier = self._image_index + 1
                if self.image_manager is not None:
                    info = image_infos[index]
                    pixels = (thumbnail(data, self.image_manager.settings.thumbnail_side)
                              if info.kind == "endpoint" and info.camera else None)
                    duplicate = self.image_manager.admit(identifier, info, pixels)
                    if duplicate is not None:
                        placeholder = {"type": "text", "text": duplicate}
                        parts_sent.append(placeholder)
                        parts_recorded.append(placeholder)
                        continue
                    if info.kind == "endpoint":
                        caption_text = f"#{identifier} {caption_text}"
                caption = (
                    {"type": "text", "text": explicit_caption or caption_text}
                    if explicit_caption or label_images else None
                )
                if caption is not None:
                    parts_sent.append(caption)
                    parts_recorded.append(caption)
                sent_part = image_part(data)
                parts_sent.append(sent_part)
                image_ref = self._save_image(data, name)
                recorded_part = {"type": "image_ref", "image_ref": image_ref}
                parts_recorded.append(recorded_part)
                if self.image_manager is not None:
                    self._managed_parts[identifier] = (sent_part, recorded_part)
                    continue
                self._image_parts.append((parts_sent[-1], recorded_part, caption))
                if opening:
                    self._opening.add(id(recorded_part))
                if index in endpoint_indices:
                    self._endpoint.add(id(recorded_part))
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
        self.messages.append(sent)
        self.recorded.append(recorded)

    def enforce_image_limit(self, limit: int, *, protect_opening_images: bool = True) -> int:
        """Keep the current endpoint and opening views, then the newest process evidence."""
        if self.image_manager is not None:
            removed = self.image_manager.compact()
            for image in removed:
                for part in self._managed_parts.pop(image.identifier):
                    part.clear()
                    part.update(type="text", text=image.placeholder())
            return len(removed)
        overflow = len(self._image_parts) - limit
        if overflow <= 0:
            return 0

        def priority(entry):
            key = id(entry[1])
            if key in self._endpoint:
                return 2
            return 1 if key in self._opening else 0

        ordered = sorted(self._image_parts, key=priority) if protect_opening_images else self._image_parts
        removed = ordered[:overflow]
        drop = {id(part) for entry in removed for part in entry if part is not None}
        for transcript in (self.messages, self.recorded):
            for message in transcript:
                content = message.get("content")
                if isinstance(content, list):
                    content[:] = [part for part in content if id(part) not in drop]
        self._image_parts[:] = [entry for entry in self._image_parts if id(entry[1]) not in drop]
        self._opening.difference_update(drop)
        self._endpoint.difference_update(drop)
        return overflow

    def request_manifest(self, request: int, attempt: int) -> dict[str, Any]:
        """Describe this request's transcript without copying message or image data."""

        messages = []
        for index, message in enumerate(self.recorded):
            content = message.get("content")
            images = []
            if isinstance(content, list):
                images = [
                    {"part": part_index, "image_ref": part["image_ref"]}
                    for part_index, part in enumerate(content)
                    if isinstance(part, dict) and part.get("type") == "image_ref"
                ]
            messages.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "images": images,
                }
            )
        manifest = {
            "request": request,
            "attempt": attempt,
            "recorded_at": time.time(),
            "messages": messages,
        }
        if self.image_manager is not None:
            manifest["image_management"] = self.image_manager.request_stats()
        return manifest

def _usage_fields(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


def _tool_result_text(result: ArmResult) -> str:
    """The text block of a tool result."""

    return result.text_content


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
    protect_opening_images: bool = True,
    image_manager_settings: dict[str, Any] | None = None,
    demo_images: tuple | list = (),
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
    ``max_context_images`` bounds each request. Keep the current endpoint, opening
    views, and then the newest process evidence in that order of priority.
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
    features = getattr(arm_toolkit, "_features", DEFAULT_FEATURES)
    manager = (ImageManager(max_context_images, ImageSettings(**(image_manager_settings or {})))
               if features.image_manager else None)
    transcript = _Transcript(out_dir, manager)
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
    captions = {}
    image_infos = [ImageInfo(camera_name(name), "opening", 0, 0, "开场图")
                   for name, _ in card_images] if manager is not None else None
    if demo_images:
        for name, caption, raw in demo_images:
            data, _ = _resize_png(raw, image_max_side)
            card_images.append((name, data))
            captions[name] = caption
            if image_infos is not None:
                image_infos.append(ImageInfo(None, "other", 0, 0, "示范图"))
        protect_opening_images = True
    transcript.add({"role": "user", "content": text}, card_images,
                    captions=captions, opening=True, image_infos=image_infos)
    transcript.enforce_image_limit(max_context_images, protect_opening_images=protect_opening_images)

    totals = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    request_profile: list[int] = []
    request_latency: list[float] = []
    tool_calls: dict[str, int] = {}
    tool_requests: list[dict[str, Any]] = []
    request_rounds = 0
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

        nonlocal requests, request_rounds
        request_rounds += 1
        body: dict[str, Any] = {
            "model": model,
            "messages": transcript.messages,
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
            with request_log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        transcript.request_manifest(request_rounds, transport_attempt),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                handle.flush()
            t0 = time.perf_counter()
            try:
                code, payload = post(url, body, min(request_timeout_s, left))
            except Exception as exc:  # noqa: BLE001 - transport errors are retried
                code, payload = 0, f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - t0
            requests += 1
            ok = code == 200 and isinstance(payload, dict) and payload.get("choices")
            event(
                "request",
                request_round=request_rounds,
                transport_attempt=transport_attempt,
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(transcript.messages),
                ok=bool(ok),
                error=None if ok else str(payload)[:2000],
            )
            if ok:
                request_latency.append(round(latency, 3))
                return payload
            message = f"request {requests} attempt {attempt}: HTTP {code}: {str(payload)[:500]}"
            if code == 429:
                # rate limited: wait it out (only the episode's time limit ends this)
                if limited < 5:
                    warnings.append(message)
                limited += 1
                attempt -= 1
                pause = min(RATE_LIMIT_MAX_WAIT_S, 5.0 * 2.0 ** min(limited - 1, 5))
                wait(max(0.0, min(pause * (0.5 + random.random()), remaining())))
                continue
            # 4xx other than 408/429 is our fault (bad request, context overflow): no retry.
            retryable = code in (0, 408, 409, 425) or code >= 500
            if not retryable or attempt > retries:
                # Fatal: the episode ends on a provider failure (``errors`` is
                # what play.py judges as planner_error).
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
                transcript.add({"role": "user", "content": _nudge_text(arm_toolkit)})
                event("nudge", left=nudges_left)
                continue
            # Images cannot ride in a `tool` message, and a `tool` message may not be separated
            # from its `tool_calls` by another role, so every call's images wait until the last
            # tool reply has been appended and then travel together in one `user` message.
            pending_images: list[tuple[str, bytes]] = []
            pending_infos: list[ImageInfo] = []
            endpoint_indices: tuple[int, ...] = ()
            image_sources: list[str] = []
            image_call_ids: list[str] = []
            malformed = 0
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
                else:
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
                review = result.result.get("review") or {}
                error_packet = bool(result.review_indices and review.get("error_signals"))
                action = result.image_action
                if manager is not None:
                    manager.advance_cell(result.result.get("cell", manager.cell))
                    if action is not None:
                        manager.advance(action, has_error_packet=error_packet)
                call_images: list[tuple[str, bytes]] = []
                for position, data in enumerate(result.images):
                    label = names[position] if position < len(names) else f"image_{position}"
                    png, _ = _resize_png(data, image_max_side)
                    call_images.append(
                        (f"{label}.png" if not label.endswith(".png") else label, png)
                    )
                    if manager is not None:
                        is_review = position in result.review_indices
                        if position in result.endpoint_indices:
                            kind = "endpoint"
                        elif is_review:
                            kind = "review"
                        elif label.startswith(("display_", "requested_")):
                            kind = "display"
                        else:
                            kind = "other"
                        description = action.description if action else name
                        pending_infos.append(ImageInfo(camera_name(label), kind, manager.cell,
                                                       manager.action, description, error_packet and is_review))
                if call_images:
                    image_sources.append(call_id)
                    image_call_ids.extend([call_id] * len(call_images))
                    if result.endpoint_indices:
                        endpoint_indices = tuple(len(pending_images) + i for i in result.endpoint_indices)
                    pending_images.extend(call_images)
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
                transcript.add(
                    {"role": "user", "content": IMAGE_NOTE.format(sources=", ".join(image_sources))},
                    pending_images, label_images=True, endpoint_indices=endpoint_indices,
                    call_ids=image_call_ids if len(image_sources) > 1 else None, image_infos=pending_infos,
                )
                transcript.enforce_image_limit(max_context_images, protect_opening_images=protect_opening_images)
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
        "warnings": warnings,
        "compactions": 0,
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
