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
:class:`GCWM.arms.ArmToolkit` (no subprocess).

Protocol (one episode):

1. The first user message carries the actor's fixed instructions, task card,
   opening views and optional demo, in that order.
2. Each assistant reply may carry ``tool_calls``; they are executed in order
   through ``ArmToolkit.execute_tool`` and answered with one ``tool`` message
   each.  Images returned by a tool (``on-motion`` or ``robo.show()``) cannot
   travel in a ``tool`` message under the OpenAI schema, so they follow in one
   extra ``user`` message that names the tool call they belong to.
3. The actor reports success with ``finish`` or requests ``give_up``. An approved
   early stop finishes after homing. The environment, decision budget, deadline
   and provider or protocol errors can also end the episode.

Everything the model saw and said is written to ``messages.json`` (images
replaced by references to PNG files under ``images/``), every request to
``openai_events.jsonl``, and the ``generation`` record (``input_tokens`` includes cached
tokens) goes into
``result.json`` by :mod:`GCWM.play`.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from ._backend import EVIDENCE_PAUSES
from .arms import MAX_TEXT_CHARS, STDOUT_LIMIT, ArmResult, ArmToolkit
from .distance_review import DISTANCE_PROMPT, DistanceReview, distance_limits
from .feedback import compact_display, compact_feedback_output
from .lite_feedback import prioritize
from .gateway_pacing import GatewayPacer, retry_after_seconds
from .execution_review import (
    GIVE_UP_PROMPT, STATIONARY_REVIEW_PROMPT, MILESTONE_PROMPT, FailedApproaches,
    blocked_home_evidence, compact_review_context, current_measurements,
    loss_candidate, parse_give_up, parse_milestone, parse_review, recent_actions, review_messages, reviewed_plan,
    visual_request,
)
from .milestone_status import milestone_status, milestone_summary, review_reason
from .pose_review import FACE_PROMPT, pose_review
from .release_review import release_review
from .views import frame_label

#: Retries of one chat request on transport / 5xx / 429 errors (env override).
DEFAULT_RETRIES = int(os.environ.get("GCWM_OPENAI_RETRIES", "10"))
#: A rate limit (HTTP 429) is waited out, not counted against ``retries``: backoff doubling from
#: 5 s to RATE_LIMIT_MAX_WAIT_S, with jitter, for as long as the episode's own time allows.  With
#: many episodes sharing one gateway key, counting 429s against ``retries`` ended episodes at
#: their first request.
RATE_LIMIT_MAX_WAIT_S = float(os.environ.get("GCWM_RATE_LIMIT_MAX_WAIT_S", "120"))
#: Seconds one chat request may take (a 40-call episode on a slow model needs it).
DEFAULT_TIMEOUT_S = float(os.environ.get("GCWM_OPENAI_TIMEOUT_S", "180"))
#: Reminders sent when the model replies without a tool call before the episode is over.
DEFAULT_NUDGES = 2
NUDGE_TEXT = (
    "The episode is not over: the simulator has not reported success and you have not "
    "called `finish`. Continue with `python`, report observed success with `finish`, "
    "or request an independently reviewed stop with `give_up`."
)

#: ``post(url, json_body, timeout_s) -> (status_code, parsed_json_or_text)``.
Transport = Callable[[str, dict[str, Any], float], tuple[int, Any]]
# Keep the two-value transport contract and isolate concurrent episodes/retries.
_trace: ContextVar[dict | None] = ContextVar("gcwm_request_trace", default=None)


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
    """Preserve the preview or original's actual media type in the outgoing request."""

    mime = "image/jpeg" if data.startswith(b"\xff\xd8") else "image/png"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")},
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
        trace = _trace.get()
        if trace is None:
            response = client.post(url, json=body, timeout=timeout_s)
        else:
            trace["client_request_id"] = uuid.uuid4().hex
            request = client.build_request("POST", url, json=body, timeout=timeout_s,
                                           headers={"X-Client-Request-Id": trace["client_request_id"]})
            try:
                response = client.send(request)
            finally:
                trace["prompt_page"] = request.extensions.get("robodojo_prompt_page")
            if response.status_code == 429:
                trace["retry_after_s"] = retry_after_seconds(response.headers.get("retry-after"))
            for header in ("x-request-id", "request-id", "openai-request-id", "x-dmxapi-request-id",
                           "x-oneapi-request-id", "x-new-api-request-id"):
                if response.headers.get(header):
                    trace.update(request_id=response.headers[header], request_id_source=header)
                    break
        try:
            payload: Any = response.json()
        except ValueError:
            payload = response.text
        return response.status_code, payload

    return post


def _is_image_policy_block(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    error = payload.get("error", payload)
    if not isinstance(error, dict) or error.get("code") != "content_policy_violation":
        return False
    message = error.get("message")
    return isinstance(message, str) and message.casefold().startswith("image processing blocked")


# -- the loop -------------------------------------------------------------------


def _milestone_caption(context: dict[str, Any], reported_reviews: Sequence[dict[str, Any]] = ()) -> str:
    """Only task evidence belongs next to the image. Keep archive metadata on disk."""
    milestone = context["milestone"]
    source = context.get("source") or {}
    step = source.get("native_step")
    status = milestone_status(milestone["status"])
    number = milestone.get("id")
    heading = f"Milestone {number}" if number is not None else "Milestone"
    name = milestone.get("name")
    if name and name != milestone.get("target"):
        heading += f" | {name}"
    lines = [f"{heading} | {status}"]
    if context.get("also_action"):
        lines.append(_view_caption(context["also_action"]))
    elif step is not None:
        lines.append(frame_label(step))
    if issue := review_reason(milestone):
        lines.append(f"Check — {issue}")
    verification = milestone.get("verification") or {}
    decision = verification.get("acceptance") or {}
    if completion := milestone.get("completion"):
        from .completion_memory import label

        lines[0] += f" [{label(completion)}]"
    if decision.get("source") == "policy_self_check" and decision.get("verdict") == "approved":
        # The actor's own claim is already the evidence. Never label it as an expert review.
        decision = {}
    evidence_label = "Claim" if decision or completion else ("Evidence" if verification else "Criterion")
    fields = [
        ("Target", milestone.get("target")),
        (evidence_label, verification.get("evidence") or milestone.get("evidence")),
    ]
    if (number is not None and decision.get("milestone_id") == number
            and decision.get("verdict") and decision in reported_reviews):
        fields.append(("Review", decision["verdict"]))
    else:
        fields.extend(((f"Review ({decision.get('verdict')})", decision.get("reason")),
                       ("Next check", decision.get("next_check"))))
    fields.append(("Note", milestone.get("note")))
    seen = set()
    for label, value in fields:
        text = " ".join(str(value or "").split())
        if text and text not in seen:
            lines.append(f"{label} — {text}")
            seen.add(text)
    return "\n".join(lines)


def _view_caption(name: str) -> str:
    match = re.fullmatch(r"step_(\d+)_(?:sim_(\d+)|final)_overview\.jpg", name)
    if match:
        return frame_label(*match.groups())
    match = re.fullmatch(r"step_(\d+)_error_review\.jpg", name)
    if match:
        return frame_label(match[1])
    match = re.fullmatch(r"original_step_(\d+)_(initial|final|sim_\d+)_cam_(.+)\.png", name)
    if match:
        camera = match[3].replace("_", " ").upper()
        frame = match[2][4:] if match[2].startswith("sim_") else None
        return f"{camera} | {frame_label(match[1], frame)}"
    return f"Tool image | {name}"


@dataclass
class _ContextImage:
    sent: dict[str, Any]
    recorded: dict[str, Any]
    camera: str | None
    context: dict[str, Any] | None = None
    annotation: dict[str, Any] | None = None
    on_sent: Callable[[], None] | None = None
    opening: bool = False
    action_frame: tuple[int, str] | None = None
    raw_source: tuple[int, str] | None = None
    published: bool = False
    can_reference: bool = False
    name: str = ""

    def milestone_key(self) -> int | str | None:
        context = self.context or {}
        milestone = context.get("milestone")
        if not isinstance(milestone, dict) or not context.get("checkpoint_id"):
            return None
        name = milestone.get("name")
        if (
            self.camera in {"overview", "cam_head"} and isinstance(name, str) and name.strip()
            and milestone.get("status") in {"active", "completed", "confirmed", "failed", "blocked"}
        ):
            return milestone.get("id") or name
        return None

    def merge_same_frame(self, previous: _ContextImage) -> bool:
        """A plan mark can follow verification of the exact same observation."""
        old, new = previous.context or {}, self.context or {}
        before, after = old.get("source") or {}, new.get("source") or {}
        if (
            before.get("native_step") != after.get("native_step")
            or milestone_status(old["milestone"]["status"]) != milestone_status(new["milestone"]["status"])
            or review_reason(old["milestone"]) != review_reason(new["milestone"])
            or self.sent != previous.sent
        ):
            return False
        milestone = dict(new["milestone"])
        for field in ("verification", "note", "target"):
            if not milestone.get(field):
                milestone[field] = old["milestone"].get(field)
        self.context = {**new, "milestone": milestone}
        return True


def _project_view_batch(content, views, seen):
    """Replace only exact copies whose source is still an image in this request."""
    projected = content
    sheets = {}
    full = []
    batch = [views.get(id(item)) for item in content]
    endpoints = {
        int(m[1]) for p in batch if p and
        (m := re.fullmatch(r"step_(\d+)_(?:sim_\d+|final)_overview\.jpg", p.name))
    }
    for pos, image in enumerate(batch):
        if image is None:
            continue
        note = None
        if image.raw_source is not None:
            step, camera = image.raw_source
            prior = seen.setdefault(camera, [])
            if image.can_reference:
                # Across steps the current overview and native label are mandatory.
                for source in reversed(prior):
                    if source.sent != image.sent:
                        continue
                    origin = source.raw_source[0]
                    if origin == step:
                        note = f"Same RGB as {camera} at step {step} above."
                        break
                    if (origin < step and step in endpoints
                            and source.annotation and image.annotation):
                        note = (f"\nSame RGB as {camera} at step {origin} above. "
                                f"Use step {step} for geometry.\n")
                        break
            if note is None and image.published:
                full.append(image)
        elif image.annotation and not image.opening:
            # Only fold identical inspection sheets and checkpoint images in
            # this delivery. Keep every decision, label and callback separately.
            scope = title = None
            if not image.context and re.fullmatch(r"inspection_\d+\.jpg", image.name):
                scope, title = "inspection", image.name
            elif image.milestone_key() is not None:
                native = (image.context.get("source") or {}).get("native_step")
                if native is not None:
                    scope = ("checkpoint", native)
                    title = f"milestone {image.milestone_key()} in this set"
            if scope is not None:
                key = scope, image.sent["image_url"]["url"]
                if key in sheets:
                    note = f"\nSame pixels as {sheets[key]} above.\n"
                else:
                    sheets[key] = title
        if note:
            if projected is content:
                projected = list(content)
            projected[pos] = {"type": "text", "text": note}
    for image in full:
        seen[image.raw_source[1]].append(image)
    return projected


class _Transcript:
    """The messages the model sees, plus a copy with images swapped for file references."""

    def __init__(
        self, out_dir: Path, *, history_image_cameras: list[str] | tuple[str, ...] | None = None,
        history_milestones_only: bool = False, lite_mode: bool = False,
    ) -> None:
        if history_image_cameras is not None and (
            not isinstance(history_image_cameras, (list, tuple))
            or any(not isinstance(camera, str) or not camera for camera in history_image_cameras)
        ):
            raise ValueError("history_image_cameras must be a list of camera names or None")
        self.messages: list[dict[str, Any]] = []  # full public exchanges before stage selection
        self.recorded: list[dict[str, Any]] = []  # same, images as {"image_ref": path}
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0
        self._history_image_cameras = (
            frozenset(history_image_cameras) if history_image_cameras is not None else None
        )
        self._history_milestones_only = history_milestones_only
        self._reuse_originals = lite_mode
        self._doc_spans = {}
        self._recall_cache = {}
        self._archive = None
        self._read_history = {}
        self._image_parts: list[_ContextImage] = []
        self.compactions = 0
        self._archived_turns = 0
        self.strategy_memory: tuple[int, str] | None = None
        self.strategy_basis = ()
        self._stage: dict[str, str] | None = None
        self._images_trimmed = False

    def record_lite_plan(self, memory, before, result, turn, code, note):
        """A plan edit may persist before a later Python error. A failed note must not replace a good one."""
        from .lite_lookahead import change, window
        from .lite_summary import STRATEGY_FIELD

        after = window(memory)
        if ahead := change(before, after, memory, cell=result.result.get("cell")):
            result.result["plan_ahead"] = ahead
        if (isinstance(note, str) and note.strip() and len(note) <= STRATEGY_FIELD["maxLength"]
                and result.ok and result.result.get("cell") and isinstance(code, str) and code.strip()):
            self.strategy_memory = (turn, note.strip())
            self.strategy_basis = before or after

    def trim_lite_history(self, prompt_tokens: int, *, toolkit=None) -> None:
        """Freeze a stage at an existing prefix break, or in long uninterrupted runs."""
        images_trimmed, self._images_trimmed = self._images_trimmed, False
        if not images_trimmed and 0 < prompt_tokens < 60_000:
            return
        turns = [i for i, m in enumerate(self.messages) if m["role"] == "assistant"]
        end = len(turns) - 9
        if end - self._archived_turns < (8 if images_trimmed else 24):
            return
        from .lite_summary import build_summary
        from .lite_workspace import workspace_index

        # The parallel audit record contains private reasoning and host metadata.
        # Use only messages already shown to the actor, never that record.
        old = self.messages[turns[0]:turns[end]]
        summary = build_summary(old, toolkit=toolkit, strategy=self.strategy_memory,
                                strategy_basis=self.strategy_basis)
        index = workspace_index(toolkit, old, recent=self.messages[turns[end]:])
        header = ""
        if toolkit is not None:
            from .lite_history import HistoryIndex

            path = toolkit.workspace / f"history_R{end}.json"
            public = _public_history(old)
            with path.open("x", encoding="utf-8") as out:
                json.dump(public, out, ensure_ascii=False)
            archive = getattr(toolkit, "_history_index", None)
            if not isinstance(archive, HistoryIndex):
                archive = toolkit._history_index = HistoryIndex({})
            archive.rows = public
            self._archive = archive
            lookup = ""
            bound = getattr(toolkit, "_lite_recall", None)
            if bound is not None and getattr(toolkit, "_globals", {}).get("recall") is bound:
                lookup = ("recall(2,5) pairs code+feedback by R. recall(match='move_both') searches "
                          "the archive. full=True returns decoded args/result. ")
            header = (f"Reload R1–R{end} (old dicts stay stale): "
                      f"{lookup}"
                      f"h=json.load(open('{path.name}', encoding='utf-8'))['R1'] (replace R1). "
                      "json.loads(h['calls'][i]['arguments']) has code/optional strategy_memory, "
                      "json.loads(h['results'][i]) has output. Views: robo.show(camera, step=n).")
        self._stage = {"role": "user", "content": "\n".join(filter(None, (summary, index, header)))}
        self._archived_turns = end
        self.compactions += 1
        self._trim_stage_images(toolkit)
        self._images_trimmed = False

    def _measured_pickers(self, toolkit) -> set[int]:
        features = getattr(getattr(toolkit, "robo", None), "_features", None)
        if not self._reuse_originals or features is None:
            return set()
        return {id(p.sent) for p in self._image_parts
                if p.published and not p.context and p.name.startswith("features_")
                and features.measured_overlay(p.name)}

    def _trim_stage_images(self, toolkit=None) -> None:
        """Keep paired views together, plus the latest action if the last views were overlays."""
        batches = [m["content"] for m in self.messages if isinstance(m.get("content"), list)
                   and any(p.get("type") == "image_url" for p in m["content"])]
        # Retire consumed pickers only at an existing prefix cut. Never retire
        # the newest delivery, or count a numeric re-query as a measurement.
        keep = {id(p) for batch in batches[-2:] for p in batch}
        if len(batches) >= 2:
            keep.difference_update(self._measured_pickers(toolkit))
            keep.update(id(p) for p in batches[-1])
        latest = self._latest_checkpoints()
        last_action = next((p for p in reversed(self._image_parts) if p.action_frame), None)
        self._remove_images([
            p for p in self._image_parts
            if not p.opening and id(p.sent) not in keep and p is not last_action
            and latest.get(p.milestone_key()) is not p
        ])

    def _visible_entries(self):
        """Project whole assistant/tool groups. Image eviction can change message indices."""
        remaining = self._archived_turns
        for i, msg in enumerate(self.messages):
            if self._stage is None:
                yield i, msg
            elif i == 0:
                yield i, msg
                yield None, self._stage
            else:
                if msg["role"] == "assistant":
                    remaining -= 1
                if remaining < 0 or (
                    msg["role"] == "user" and isinstance(msg.get("content"), list)
                ):
                    yield i, msg

    def _request_entries(self, tool_edits=None):
        """Reference only delivered originals still present in this exact request.

        Never edit the stored transcript. If an older image is evicted, the
        next request includes the full surviving copy, even after compaction.
        """
        if not self._reuse_originals:
            yield from self._visible_entries()
            return
        from .lite_recall_display import RecallWindow

        recall = RecallWindow(self._recall_cache, self._archived_turns)
        originals = {id(p.sent): p for p in self._image_parts}
        seen = {}
        visible_docs = set()
        for index, msg in self._visible_entries():
            content = msg.get("content")
            if msg.get("role") == "assistant":
                recall.assistant(msg)
            if msg.get("role") == "tool" and isinstance(content, str):
                from .lite_display import doc_spans, project_docs

                if content not in self._doc_spans:
                    self._doc_spans[content] = doc_spans(content)
                edits = project_docs(self._doc_spans[content], visible_docs)
                for a, b, ref in self._read_history.get(id(msg), ()):
                    if not any(i < b and a < j for i, j, _ in self._doc_spans[content]):
                        edits.append((a, b, ref))
                edits.extend(recall.edits(msg, edits))
                if edits:
                    edits.sort()
                    projected = content
                    for start, end, ref in reversed(edits):
                        projected = projected[:start] + ref + projected[end:]
                    msg = dict(msg, content=projected)
                    if tool_edits is not None:
                        tool_edits[index] = edits
            if msg.get("role") == "user" and isinstance(content, list):
                parts = _project_view_batch(content, originals, seen)
                if parts is not content:
                    msg = dict(msg, content=parts)
            yield index, msg

    def request_messages(self) -> list[dict[str, Any]]:
        return [msg for _, msg in self._request_entries()]

    def _save_image(self, data: bytes, name: str) -> str:
        self._image_index += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        path = self.images_dir / f"{self._image_index:03d}_{safe}"
        if data.startswith(b"\xff\xd8"):
            path = path.with_suffix(".jpg")
        elif not path.suffix or path.suffix in (".jpg", ".jpeg"):
            path = path.with_suffix(".png")
        path.write_bytes(data)
        return str(path)

    def publish(self) -> None:
        """Allow lookup only for views that survived filtering in a successful request."""
        # Only retire the delivered tail. Never rewrite history behind later
        # images or tools, or change a request still awaiting a successful retry.
        if self._reuse_originals and self._archive and self.messages:
            last = self.messages[-1]
            if last.get("role") == "tool" and "History excerpts." in str(last.get("content")):
                from .lite_recall_display import archive_edits

                if edits := archive_edits(last["content"], self._archive):
                    self._read_history[id(last)] = edits
        for image in self._image_parts:
            image.published = True
            if image.on_sent is not None:
                image.on_sent()
                image.on_sent = None

    def add(
        self, message: dict[str, Any], images: list[tuple[str, bytes]] | None = None,
        *, image_cameras: list[str | None] | None = None,
        image_contexts: list[dict[str, Any] | None] | None = None,
        caption_views: bool = False,
        captions: dict[str, str] | None = None,
        reported_reviews: Sequence[dict[str, Any]] = (),
        overview_sources: dict[tuple[int, str], str] | None = None,
        on_sent: dict[str, Callable[[], None]] | None = None,
        opening: bool = False,
        image_limit: int | None = None,
    ) -> None:
        """Append ``message``; ``images`` (name, png) become content parts of a user message."""

        sent = dict(message)
        recorded = dict(message)
        superseded: list[_ContextImage] = []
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
            cameras = image_cameras if image_cameras is not None else [None] * len(images)
            contexts = image_contexts if image_contexts is not None else [None] * len(images)
            if any(len(values) != len(images) for values in (cameras, contexts)):
                raise ValueError("image metadata must match the number of images")
            previous_count = len(self._image_parts)
            frames = {name: key for key, name in (overview_sources or {}).items()}
            # Only point back to an earlier picture when this request cannot
            # evict it for capacity. Keep the original wire prefix unchanged.
            reuse = self._history_milestones_only and (
                image_limit is None or previous_count + len(images) <= image_limit
            )
            latest = {}
            history = self._latest_checkpoints() if self._history_milestones_only else {}
            completion = None
            if not self._history_milestones_only:
                for part in self._image_parts:
                    if (self._history_image_cameras is not None
                            and part.camera not in self._history_image_cameras):
                        superseded.append(part)
                    elif (key := part.milestone_key()) is not None:
                        latest[key] = part
            # The latest diagnosed view also survives a one-image context limit.
            diagnosed = captions if not opening and captions else {}
            batch = zip(images, cameras, contexts, strict=True)
            for (name, data), camera, context in sorted(
                batch, key=lambda item: (item[0][0] in diagnosed,
                                         bool((item[2] or {}).get("grasp_review")), item[2] is None)
            ):
                sent_part = image_part(data)
                if (reuse and name.startswith("official_demo_") and
                        any(p.opening and p.sent == sent_part for p in self._image_parts)):
                    note = {"type": "text", "text": "Same official demo grid as in the opening message."}
                    parts_sent.append(note)
                    parts_recorded.append(note)
                    continue
                recorded_part = {"type": "image_ref"}
                entry = _ContextImage(sent_part, recorded_part, camera, context, name=name,
                                      on_sent=(on_sent or {}).get(name), opening=opening,
                                      action_frame=frames.get(name))
                if self._reuse_originals and not context and not opening and name not in diagnosed:
                    match = re.fullmatch(
                        r"original_step_(\d+)_(?:initial|final|sim_\d+)_(cam_\w+)\.png", name)
                    if match and camera in (None, match[2]):
                        entry.raw_source = (int(match[1]), match[2])
                        # Freeze eligibility on arrival. Publishing a whole batch
                        # must never rewrite that batch in the next request.
                        entry.can_reference = any(
                            p.published and p.raw_source and p.raw_source[1] == match[2]
                            and p.sent == sent_part for p in self._image_parts
                        )
                key = entry.milestone_key()
                if key is not None:
                    if key in latest and entry.merge_same_frame(latest[key]):
                        superseded.append(latest[key])
                    elif key not in latest and key in history:
                        # Carry verification into a repeated mark without editing
                        # the previously sent message during an active stage.
                        entry.merge_same_frame(history[key])
                    latest[key] = entry
                    if milestone_status(context["milestone"]["status"]) == "completed":
                        completion = context
                    source = context.get("source") or {}
                    frame = (source.get("native_step"), source.get("frame_sha256"))
                    if reuse and frame[1] and (key not in history or history[key].action_frame == frame):
                        prior = next((p for p in reversed(self._image_parts[:previous_count])
                                      if p.action_frame == frame and p.milestone_key() in (None, key)
                                      and p.on_sent is None), None)
                        if prior is not None:
                            # Same observed pixels, even if the JPEG step labels
                            # differ. Retain that view as the milestone picture.
                            prior.context = entry.context
                            prior.camera = camera
                            prior.on_sent = entry.on_sent
                            latest[key] = prior
                            caption = _milestone_caption(entry.context, reported_reviews)
                            note = {"type": "text", "text": caption + "\nView above at step " + str(frame[0]) + "."}
                            parts_sent.append(note)
                            parts_recorded.append(note)
                            continue
                recorded_part["image_ref"] = self._save_image(data, name)
                if context is not None:
                    recorded_part["context"] = entry.context
                    recorded_part["camera"] = camera
                review = (context or {}).get("grasp_review")
                forecast = (context or {}).get("forecast")
                label = (captions or {}).get(name)
                if key is not None or caption_views or review or label or forecast:
                    caption = (
                        _milestone_caption(entry.context, reported_reviews)
                        if key is not None and entry.context is not None
                        else label or review or forecast or _view_caption(name)
                    )
                    entry.annotation = {"type": "text", "text": caption}
                    parts_sent.append(entry.annotation)
                    parts_recorded.append(entry.annotation)
                parts_recorded.append(recorded_part)
                parts_sent.append(sent_part)
                self._image_parts.append(entry)
            if self._history_milestones_only and completion is not None:
                # Near the end, rewriting earlier messages can lose the cached prefix
                # for the last few calls. Only defer with a known multi-stage plan.
                total = completion.get("plan_total", 0)
                remaining = completion.get("plan_remaining", total)
                defer = (total >= 2 and remaining <= 2 and remaining * 3 <= total
                         and image_limit is not None and len(self._image_parts) <= image_limit)
                superseded.extend(self._finished_stage_images(previous_count, defer=defer))
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
        self.messages.append(sent)
        self.recorded.append(recorded)
        # Now both transcripts contain this batch, including any same-call duplicates.
        self._remove_images(superseded)

    def _latest_checkpoints(self) -> dict[int | str, _ContextImage]:
        return {
            key: part for part in self._image_parts if (key := part.milestone_key()) is not None
        }

    def _finished_stage_images(self, previous_count: int, *, defer: bool = False) -> list[_ContextImage]:
        """Discard old previews while keeping this call's new action feedback."""
        latest = self._latest_checkpoints()
        opening = [part.sent for part in self._image_parts if part.opening]
        discard = []
        for index, part in enumerate(self._image_parts):
            if defer and index < previous_count:
                continue
            key = part.milestone_key()
            if key is None:
                if index < previous_count and not part.opening:
                    discard.append(part)
            elif latest[key] is not part:
                discard.append(part)
            elif (
                index >= previous_count and part.annotation is not None
                and ((part.context or {}).get("source") or {}).get("native_step") == 0
                and part.sent in opening
            ):
                # The opening cameras are already published. Keep the evidence
                # as text without resending an identical overview every turn.
                part.annotation["text"] += "\nView — same as the opening image."
                part.annotation = None
                discard.append(part)
        return discard

    def enforce_image_limit(self, limit: int, *, toolkit=None) -> int:
        """Make room in batches so a long stage does not rewrite history every turn."""
        parts = self._image_parts
        if len(parts) <= limit:
            return 0
        if not self._history_milestones_only or limit <= 0:
            dropped = parts[:len(parts) - max(0, limit)]
        else:
            # Under an unusually small hard limit the newest observation must
            # remain visible. Then prefer the opening and recent checkpoints.
            checkpoints = self._latest_checkpoints()
            protected = [parts[-1], *(p for p in parts if p.opening)]
            protected.extend(p for p in reversed(parts) if checkpoints.get(p.milestone_key()) is p)
            # Keep a large new batch (e.g. explicitly requested frames) up to
            # the hard limit even when it exceeds the usual post-trim target.
            current = self.messages[-1].get("content")
            if isinstance(current, list):
                current_ids = {id(item) for item in current}
                protected.extend(p for p in reversed(parts) if id(p.sent) in current_ids)
            keep = set()
            for part in protected:
                if len(keep) >= limit:
                    break
                keep.add(id(part))
            target = max(len(keep), limit * 3 // 5)
            measured = self._measured_pickers(toolkit)
            for part in reversed(parts):
                if len(keep) >= target:
                    break
                if id(part.sent) not in measured:
                    keep.add(id(part))
            dropped = [part for part in parts if id(part) not in keep]
        self._remove_images(dropped)
        return len(dropped)

    def _remove_images(self, parts: list[_ContextImage]) -> None:
        if not parts:
            return
        self._images_trimmed = True
        sent_ids = {id(part.sent) for part in parts}
        recorded_ids = {id(part.recorded) for part in parts}
        annotation_ids = {id(part.annotation) for part in parts if part.annotation is not None}
        for transcript, removed in (
            (self.messages, sent_ids | annotation_ids),
            (self.recorded, recorded_ids | annotation_ids),
        ):
            for message in transcript:
                content = message.get("content")
                if isinstance(content, list):
                    content[:] = [part for part in content if id(part) not in removed]
            transcript[:] = [
                m for m in transcript if not (m.get("role") == "user" and m.get("content") == [])
            ]
        self._image_parts[:] = [part for part in self._image_parts if id(part.sent) not in sent_ids]

    def request_manifest(self, request: int, attempt: int) -> dict[str, Any]:
        """Describe this request's transcript without copying message or image data."""

        messages = []
        tool_edits = {}
        for index, projected in self._request_entries(tool_edits):
            if index is None:
                messages.append({"index": None, "role": "user", "images": [],
                                 "stage_through": self._archived_turns})
                continue
            message = self.recorded[index]
            content = message.get("content")
            images = []
            image_edits = []
            if isinstance(content, list):
                for pos, part in enumerate(content):
                    if not isinstance(part, dict) or part.get("type") != "image_ref":
                        continue
                    wire = projected["content"][pos]
                    if wire.get("type") == "image_url":
                        images.append({"part": pos, "image_ref": part["image_ref"]})
                    elif wire.get("type") == "text":
                        image_edits.append({"part": pos, "text": wire["text"]})
            messages.append(
                {
                    "index": index,
                    "role": message.get("role"),
                    "images": images,
                    **({"image_edits": image_edits} if image_edits else {}),
                    **({"tool_edits": tool_edits[index]} if index in tool_edits else {}),
                }
            )
        return {
            "request": request,
            "attempt": attempt,
            "recorded_at": time.time(),
            "messages": messages,
        }


def _public_history(messages):
    """Visible code and replies by round, without image payloads or host fields."""
    rows = {}
    for message in messages:
        if message["role"] == "assistant":
            row = {"calls": [call.get("function", {}) for call in message.get("tool_calls", [])],
                   "results": []}
            if isinstance(message.get("content"), str):
                row["text"] = message["content"]
            rows[f"R{len(rows) + 1}"] = row
        elif message["role"] == "tool":
            row["results"].append(message["content"])
    return rows


def _usage_fields(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


_TRACEBACK = "Traceback (most recent call last):"
_FILE_PATH = re.compile(
    r"""(?P<quote>['"])(?:[A-Za-z]:[\\/]|[/\\]|\.\.?[/\\]|[\w.-]+[/\\])"""
    r"""[^\r\n]*?(?P=quote)|(?<![\w/])(?:[A-Za-z]:[\\/]|\\\\|/|\.\.?[/\\])[^\s'"),;]+"""
)


def _compact_python_error(text: str) -> str:
    """Keep the final exception and the innermost line in the agent's Python code."""
    if _TRACEBACK in text:
        trace = text.rsplit(_TRACEBACK, 1)[1]
        cells = re.findall(r'(?m)^[ \t]*File "<cell \d+>", line (\d+)', trace)
        # Frame locations, source excerpts and caret markers are indented.
        # The exception starts at column zero and may span several lines.
        frames = list(re.finditer(r'(?m)^[ \t]+File ".+?", line \d+.*$', trace))
        tail = trace[frames[-1].end():] if frames else trace
        error = re.search(r"(?m)^[\w.]+(?::|$)", tail)
        text = tail[error.start():].strip() if error else tail.strip()
        if cells:
            text = f"line {cells[-1]} | {text}"
    text = re.sub(r"\(<cell \d+>, line (\d+)\)", r"(line \1)", text)
    return _FILE_PATH.sub("<path>", text)


def _tool_result_text(result: ArmResult, *, lite=False, opening="") -> str:
    """Send compact feedback. The event log keeps the original tool payload."""
    payload = dict(result.result)
    payload.pop("cell", None)
    payload.pop("elapsed_s", None)
    # Keep the stop explanation on the pause. The ledger and review keep both records.
    motion = payload.get("motion")
    pause = payload.get("motion_pause")
    if (
        isinstance(motion, dict) and isinstance(pause, dict)
        and motion.get("action") and motion.get("step") is not None and motion.get("reason")
        and all(motion[key] == pause.get(key) for key in ("action", "step", "reason"))
    ):
        payload["motion"] = {k: v for k, v in motion.items() if k != "reason"}
    for stream in ("stdout", "stderr"):
        if payload.get(stream) == "":
            del payload[stream]
        elif isinstance(payload.get(stream), str) and _TRACEBACK in payload[stream]:
            before, _, trace = payload[stream].partition(_TRACEBACK)
            payload[stream] = before + _compact_python_error(_TRACEBACK + trace)
    if isinstance(payload.get("stderr"), str):
        payload["stderr"] = _FILE_PATH.sub("<path>", payload["stderr"])
    for key in ("exception", "error", "milestone_capture_error"):
        if isinstance(payload.get(key), str):
            payload[key] = _compact_python_error(payload[key])
    if result.images:
        payload.pop("images", None)
    if lite:
        from .lite_display import compact_feedback, compact_print

        # Cross-reference exact duplicates only inside this same reply.
        references = dict(notices=payload.get("milestone_notices") or (),
                          stopped_before_motion=result.stopped_before_motion,
                          pause=payload.get("motion_pause"),
                          warnings=payload.get("grasp_warnings"),
                          insert=payload.get("insert_observation"))

        for key in ("stdout", "value"):
            if not isinstance(payload.get(key), str):
                continue
            if key == "stdout" and result.uncut_stdout and _TRACEBACK not in result.uncut_stdout:
                short = compact_print(result.uncut_stdout, opening, **references)
                if len(short) <= STDOUT_LIMIT:
                    payload[key] = short
                    continue
            payload[key] = compact_print(payload[key], opening, **references)
        if result.stopped_before_motion:
            for key in ("stdout", "value"):
                if isinstance(payload.get(key), str) and not payload[key].strip():
                    del payload[key]
        payload = prioritize(compact_feedback(payload, stopped_before_motion=result.stopped_before_motion),
                             result.handoff_notice)
    for key in ("stdout", "value"):
        if isinstance(payload.get(key), str):
            payload[key] = compact_display(payload[key])
    text = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
    if not lite and len(text) > MAX_TEXT_CHARS:
        # A long printout must not displace compact action feedback.
        first = ("motion_pause", "motion", "lift_observation", "placement_check", "handoff_hint")
        if any(k in payload for k in first):
            payload = {k: payload[k] for k in first if k in payload} | payload
            text = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
    if (result.handoff_notice and not _includes_handoff(text[:MAX_TEXT_CHARS], result.handoff_notice)
            and not payload.keys() & {"motion_pause", "episode_finished", "exception", "error"}):
        # A full print can also be shortened by compaction or the wire cap.
        payload = {"handoff_hint": result.handoff_notice[1], **payload}
        text = json.dumps(payload, ensure_ascii=False, default=str, separators=(",", ":"))
    return text if len(text) <= MAX_TEXT_CHARS else text[:MAX_TEXT_CHARS] + "\n[truncated]"


def _includes_handoff(text, notice):
    # The object name in a tool message may contain JSON escapes.
    return json.dumps(notice[1], ensure_ascii=False)[1:-1] in text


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


_REVIEW_TOOL_ROUNDS = 2


def _review_followup(robo, step, reply, tools, record, remaining, distances=None):
    """Keep tool results and original images in the verifier's private conversation."""
    from . import review_math, review_vision

    calls = reply["tool_calls"]
    if not isinstance(calls, list) or not 1 <= len(calls) <= 4:
        raise ValueError("Invalid review tool count")
    allowed = {tool["function"]["name"] for tool in tools}
    assistant = {"role": "assistant", "content": reply.get("content") or "", "tool_calls": []}
    messages, pictures, seen = [assistant], [], set()
    for call in calls:
        if remaining() <= 0:
            raise TimeoutError("review deadline exceeded")
        key, fn = call.get("id"), call["function"]
        name = fn["name"]
        if (not isinstance(key, str) or not key or key in seen or name not in allowed
                or call.get("type", "function") != "function"):
            raise ValueError("Invalid review tool")
        seen.add(key)
        raw = fn.get("arguments", "{}")
        if isinstance(raw, dict):
            raw = json.dumps(raw)
        if not isinstance(raw, str) or len(raw) > 8192:
            raise ValueError("Invalid review arguments")
        assistant["tool_calls"].append(dict(id=key, type="function",
                                              function=dict(name=name, arguments=raw)))
        args, problem = _parse_arguments(raw)
        try:
            if problem:
                raise ValueError(problem)
            if name == "calculate":
                result, images = review_math.calculate(**args), []
            else:
                result, images = review_vision.execute(robo, name, args, step, remaining=remaining)
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
            if len(text) > 6000:
                raise ValueError("Select a smaller measurement")
        except Exception as exc:
            result, images = {"error": _FILE_PATH.sub("<path>", str(exc))[:300]}, []
            text = json.dumps(result)
        if distances is not None and name == "approach_gap":
            distances.observe(args or {}, result)
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        record(tool=name, review_tool_call_id=key, arguments=args, result=result,
               ok="error" not in result, images=len(images))
        messages.append(dict(role="tool", tool_call_id=key, content=text))
        if images:
            pictures.append(dict(type="text", text=f"Original images for {name} {key}: {text}"))
            pictures.extend(image_part(data) for data in images)
    if pictures:
        messages.append(dict(role="user", content=pictures))
    return messages


def _requests_give_up(call: dict) -> bool:
    function = call.get("function") or {}
    if function.get("name") == "finish":
        arguments, _ = _parse_arguments(function.get("arguments"))
        return (arguments or {}).get("status") in ("failure", "stuck")
    return function.get("name") == "give_up"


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
    system_prompt: str = "",
    temperature: float | None = None,
    max_tokens: int | None = 4096,
    extra_body: dict[str, Any] | None = None,
    tool_choice: str = "auto",
    image_max_side: int = 0,
    max_context_images: int = 40,
    history_image_cameras: list[str] | tuple[str, ...] | None = None,
    history_milestones_only: bool = False,
    lite_mode: bool = False,
    lite_milestone_reviews: int = 0,
    execution_reviewer: bool = False,
    execution_reviewer_model: str | None = None,
    execution_reviewer_reasoning_effort: str | None = None,
    execution_reviewer_max_tokens: int | None = None,
    execution_reviewer_timeout_s: float = 90.0,
    review_plan: Callable[[], dict[str, Any]] | None = None,
    initial_image_cameras: list[str | None] | None = None,
    opening_demo: tuple[str, bytes] | None = None,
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
    every actor request (``reasoning_effort``, ``chat_template_kwargs`` ...).
    ``tool_choice`` is OpenAI's: ``auto`` lets the model answer in text,
    ``required`` makes every reply a tool call (``python`` or ``finish``),
    which small thinking models need (they otherwise think and emit nothing).
    ``image_max_side`` downscales every image the model receives (0 keeps the
    native 1024 px that the prompt's pixel coordinates refer to).
    ``max_context_images`` bounds images retained in each request. In milestone
    mode, append within a stage and prune on completion or capacity overflow.
    Near the end of a known plan, preserve the existing prefix up to the limit.
    ``lite_mode`` disables continuous execution reviews and lets the actor decide
    when to stop. ``lite_milestone_reviews`` optionally budgets one independent
    check per critical goal, only after the local completion checks pass.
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
    pacer = (GatewayPacer.create(url, (extra_body or {}).get("model", model), api_key)
             if lite_mode and transport is None else None)
    if lite_mode:
        execution_reviewer = False
        if type(lite_milestone_reviews) is not int or lite_milestone_reviews < 0:
            raise ValueError("lite_milestone_reviews must be a non-negative integer")
    reviewer_model = execution_reviewer_model or model
    extra = extra_body or {}
    reviewer_effort = execution_reviewer_reasoning_effort or extra.get("reasoning_effort")
    reviewer_token_field = "max_completion_tokens" if "max_completion_tokens" in extra else "max_tokens"
    reviewer_tokens = (extra.get(reviewer_token_field, max_tokens) if execution_reviewer_max_tokens is None
                       else execution_reviewer_max_tokens)
    if (not lite_mode or lite_milestone_reviews) and (
        execution_reviewer_timeout_s <= 0 or (reviewer_tokens is not None and reviewer_tokens < 0)
    ):
        raise ValueError("Review timeout must be positive and token limit non-negative.")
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
    has_give_up = any(tool["function"]["name"] == "give_up" for tool in tools)
    if lite_mode:
        from .lite_summary import STRATEGY_FIELD
        from .lite_lookahead import window as plan_window

        for tool in tools:
            if tool["function"]["name"] == "python":
                schema = tool["function"]["parameters"]
                tool["function"]["parameters"] = {
                    **schema, "properties": {**schema.get("properties", {}), "strategy_memory": STRATEGY_FIELD},
                }
            if tool["function"]["name"] == "give_up":
                tool["function"]["description"] = (
                    "Stop an unattainable task. This tool automatically attempts a checked return home for both arms."
                )
    transcript = _Transcript(
        out_dir, history_image_cameras=history_image_cameras,
        history_milestones_only=history_milestones_only, lite_mode=lite_mode,
    )
    pending_handoffs: dict[str, tuple[str, str]] = {}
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

    # 1. Keep the full actor prompt and opening images in one user message.
    card_images: list[tuple[str, bytes]] = []
    scales: list[float] = []
    capture = getattr(getattr(arm_toolkit.robo, "_backend", None), "_capture", None)
    opening_sent = {}
    for path in image_paths:
        original_data = Path(path).read_bytes()
        data, scale = _resize_png(original_data, image_max_side)
        card_images.append((Path(path).name, data))
        scales.append(scale)
    from .views import CAMERAS, overview

    if (initial_image_cameras and set(initial_image_cameras).issubset(CAMERAS)
            and len(initial_image_cameras) == len(card_images)):
        original = dict(zip(initial_image_cameras, (data for _, data in card_images)))
        card_images = [("step_0000_overview.jpg", overview(original, step=0))]
        if capture is not None:
            opening_sent["step_0000_overview.jpg"] = capture.on_delivery([dict(step=0, images=original)])
        initial_image_cameras = [None]
    # Older direct callers may still pass the fixed prefix separately.
    text = f"{system_prompt}\n\n{prompt_text}" if system_prompt else prompt_text
    if any(s != 1.0 for s in scales):
        factor = min(scales)
        text += (
            f"\n\nNote: live opening images are downscaled by {factor:.3f} "
            "(multiply pixel coordinates you read off an image by "
            f"{1 / factor:.3f} before using them as 1024x1024 coordinates)."
        )
    captions = {}
    if opening_demo and len(card_images) < max_context_images:
        # The reference has its own timeline. Only live cameras get a delivery
        # callback for step 0, even when both images persist through cleanup.
        captions = {name: "LIVE opening scene (step 0)." for name, _ in card_images}
        captions[opening_demo[0]] = (
            "OFFICIAL DEMO (example 1). Study this sequence before writing milestones. "
            "Its frames and poses belong to a separate episode."
        )
        card_images.append(opening_demo)
        if initial_image_cameras is not None:
            initial_image_cameras = [*initial_image_cameras, None]
    transcript.add(
        {"role": "user", "content": text}, card_images,
        image_cameras=initial_image_cameras, captions=captions, on_sent=opening_sent, opening=True,
    )
    transcript.enforce_image_limit(max_context_images)

    totals = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    request_profile: list[int] = []
    request_latency: list[float] = []
    tool_calls: dict[str, int] = {}
    tool_requests: list[dict[str, Any]] = []
    request_rounds = 0
    errors: list[str] = []
    warnings: list[str] = []
    requests = 0
    review_requests = 0
    give_up_requests = 0
    denied_home = None
    blocked_reason = None
    milestone_requests = 0
    lite_receipts = {}
    lite_history = []
    recorder = getattr(arm_toolkit, "milestone_recorder", None)
    declined_evidence: dict[int, dict[bytes, dict]] = {}
    used_models = [model]
    require_action = False
    reviewed_steps: set[int] = set()
    failures = FailedApproaches(arm_toolkit.workspace) if execution_reviewer else None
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
        robot = getattr(arm_toolkit, "robo", None)
        return bool((should_stop is not None and should_stop()) or
                    (lite_mode and (getattr(robot, "_truncated", False)
                                    or getattr(robot, "_done", False)
                                    or getattr(robot, "_stop_reason", None) is not None)))

    cache_unreported = False

    def account_usage(raw: dict | None) -> dict[str, int]:
        nonlocal cache_unreported
        usage = _usage_fields(raw)
        details = (raw or {}).get("prompt_tokens_details") or {}
        if usage["prompt"] and details.get("cached_tokens") is None:
            cache_unreported = True
        for key in totals:
            totals[key] += usage[key]
        request_profile.append(totals["prompt"])
        return usage

    def current_plan() -> dict:
        try:
            return review_plan() if review_plan else {}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            event("review_plan_unavailable", error=type(exc).__name__)
            return {}

    active_plan = current_plan() if failures is not None else {}

    def send(body, timeout, role, trace, attempt=1):
        # Only copy identifiers and usage. Never archive credentials or all headers.
        trace.update(request_id=None, response_id=None)
        token = _trace.set(trace)
        started_at = time.time()
        code, usage = 0, None
        try:
            code, payload = post(url, body, timeout)
            if isinstance(payload, dict):
                if trace.get("review_id"):
                    trace["response_model"] = payload.get("model")
                error = payload.get("error")
                for source, obj in (("body", payload), ("error", error)):
                    if not isinstance(obj, dict):
                        continue
                    rid = obj.get("request_id") or obj.get("_request_id")
                    if not trace["request_id"] and isinstance(rid, str) and rid:
                        trace.update(request_id=rid, request_id_source=source)
                if isinstance(payload.get("id"), str) and payload["id"] != "resp-proxied":
                    trace["response_id"] = payload["id"]
                usage = payload.get("usage")
            return code, payload
        finally:
            _trace.reset(token)
            try:
                row = dict(started_at=started_at, request_round=request_rounds, attempt=attempt,
                           role=role, model=body["model"], status_code=code, **trace)
                if isinstance(usage, dict):
                    row.update(_usage_fields(usage))
                with (request_log_dir / "request_ids.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
            except (OSError, TypeError, ValueError, AttributeError) as exc:
                warnings.append(f"Could not index request ID: {type(exc).__name__}")

    def ask_expert(messages: list[dict], step: int, call_id: str, label: str, *, give_up: bool = False,
                   stationary: bool = False,
                   milestone_id: int | None = None, distances=None, pending_release=(), pose=None, review_id=None):
        nonlocal review_requests, give_up_requests, milestone_requests
        timeout = min(execution_reviewer_timeout_s, request_timeout_s, remaining() / 2)
        if timeout <= 0 or over():
            return "", None
        if milestone_id is not None:
            role, start_event = "milestone_verifier", "milestone_review_start"
            if lite_mode:
                from .lite_review import parse_expert as parse
            else:
                parse = partial(parse_milestone, distances=distances, pending_release=pending_release, pose=pose)
            milestone_requests += 1
        elif give_up:
            role, start_event = "give_up_reviewer", "give_up_review_start"
            parse = partial(parse_give_up, stationary=stationary)
            give_up_requests += 1
        else:
            role, start_event = "execution_reviewer", "execution_review_start"
            parse = parse_review
            review_requests += 1
        if reviewer_model not in used_models:
            used_models.append(reviewer_model)
        body = {"model": reviewer_model, "messages": messages}
        if reviewer_tokens:
            body[reviewer_token_field] = reviewer_tokens
        if reviewer_effort:
            body["reasoning_effort"] = reviewer_effort
        metadata = dict(model=reviewer_model, reasoning_effort=reviewer_effort, request_round=request_rounds,
                        step=step, call_id=call_id, image=label)
        if milestone_id is not None:
            metadata["milestone_id"] = milestone_id
        review_trace = {"review_id": review_id} if review_id else {}
        event(start_event, **metadata, **review_trace, token_limit=reviewer_tokens, timeout_s=timeout)
        started_review = time.perf_counter()
        deadline = started_review + timeout
        tools = []
        if milestone_id is not None and not lite_mode:
            from . import review_math, review_vision

            tools = [*review_vision.specs(), review_math.spec()]
        rounds = _REVIEW_TOOL_ROUNDS if tools else 0
        for index in range(rounds + 1):
            left = min(deadline - time.perf_counter(), remaining())
            if left <= 0 or over():
                return "", None
            if index:
                milestone_requests += 1
            # A fresh body per request also keeps previously archived prompts immutable.
            request = dict(body)
            if index < rounds:
                request.update(tools=tools, tool_choice="auto")
            elif index:
                request["messages"] = [*body["messages"], {
                    "role": "user", "content": [{"type": "text", "text":
                        "Return the verdict now using available evidence."}]}]
            trace = {"review_round": index + 1} if tools else review_trace
            code, advice, error, usage, detail, calls = 0, "", None, {}, None, None
            start = time.perf_counter()
            try:
                code, payload = send(request, left, role, trace)
                if code == 200 and isinstance(payload, dict):
                    usage = account_usage(payload.get("usage"))
                    choices = payload.get("choices") or []
                    choice = choices[0] if choices else {}
                    reply = choice.get("message") or {}
                    content = reply.get("content")
                    valid = not reply.get("refusal") and choice.get("finish_reason") not in ("length", "content_filter")
                    if valid and reply.get("tool_calls") and index < rounds:
                        calls = reply["tool_calls"]
                    elif valid and not reply.get("tool_calls") and isinstance(content, str):
                        advice, detail = parse(content)
                    if not advice and not calls:
                        error = "invalid review response"
                        metadata.update(choice_count=len(choices), finish_reason=choice.get("finish_reason"),
                                        content_chars=len(content) if isinstance(content, str) else None,
                                        has_tool_calls=bool(reply.get("tool_calls")))
                else:
                    error = f"HTTP {code}"
            except Exception as exc:
                error = type(exc).__name__
            elapsed = round(time.perf_counter() - start, 3)
            if (give_up or milestone_id is not None) and time.perf_counter() > deadline:
                advice, detail, calls, error = "", None, None, "review deadline exceeded"
            if code == 200:
                request_latency.append(elapsed)
            if give_up:
                metadata["stop_in_place" if stationary else "approved"] = detail
            if milestone_id is not None and detail:
                metadata.update(detail)
            event("request", role=role, **metadata, **trace, latency_s=elapsed, status_code=code,
                  ok=bool(advice or calls), error=error, usage=usage, advice=advice,
                  review_tool_count=len(calls) if isinstance(calls, list) else 0)
            if not calls:
                return advice, detail
            try:
                followup = _review_followup(
                    arm_toolkit.robo, step, reply, tools,
                    partial(event, "milestone_review_tool", step=step, milestone_id=milestone_id,
                            call_id=call_id, review_round=index + 1),
                    lambda: 0. if over() else min(remaining(), deadline - time.perf_counter()),
                    distances,
                )
            except Exception as exc:
                event("milestone_review_tool_error", milestone_id=milestone_id, step=step,
                      call_id=call_id, review_round=index + 1, error=type(exc).__name__)
                return "", None
            body["messages"] = [*body["messages"], *followup]
        return "", None

    def self_check(payload: dict, *, call_id: str, reports: list) -> dict:
        # Only explicit completion claims reach this callback. A successful primitive
        # alone never completes a milestone, and plan.recheck still revokes it.
        state = arm_toolkit.robo._summary_dict()
        decision = {"milestone_id": payload["milestone"]["id"], "step": state["step"],
                    "source": "policy_self_check"}
        if state.get("truncated") or over() or remaining() <= 0:
            return {**decision, "verdict": "insufficient_evidence", "reason": "Episode ended."}
        from .placement import check_outcome, edge_requirement

        robo = arm_toolkit.robo
        item = payload["milestone"]
        task = current_plan().get("task_instruction") or robo.task
        mid, step = item["id"], state["step"]
        local = check_outcome(robo._ledger, item, task, step, payload.get("checks"))
        if local["verdict"] == "approved" and (limits := edge_requirement(item, task)):
            local["edge_limits_mm"] = limits
        if local["verdict"] == "approved" and local["evidence_source"] == "self_report":
            from .placement import outline_advice

            if note := outline_advice(robo, item, task, step):
                local["outline_advice"] = note
        decision = {**decision, "reason": payload.get("claim", ""), **local}
        if not (lite_milestone_reviews and item.get("critical", True) and decision["verdict"] == "approved"):
            return decision
        from . import lite_review

        prior = lite_receipts.get(mid)
        if prior is None and milestone_requests >= lite_milestone_reviews:
            event("milestone_review_skipped", milestone_id=mid, step=step, reason="episode_limit")
            return decision
        if prior is not None and (prior[0] != step or prior[2]["verdict"] != "not_met"):
            event("milestone_review_skipped", milestone_id=mid, step=step, reason="already_reviewed")
            return decision
        review_id = f"R{request_rounds}-M{mid}-S{step}"
        try:
            facts = lite_review.evidence(robo._ledger.records, step, mid)
            pairs = lite_review.valid_pairs(step, facts["measurements"])
            if prior is not None:
                if pairs - prior[1]:
                    event("milestone_review_skipped", milestone_id=mid, step=step, reason="changed_evidence")
                    return decision
                receipt = dict(prior[2], reused=True)
                event("milestone_review_reused", call_id=call_id, milestone_id=mid, step=step,
                      review_id=receipt["review_id"])
            else:
                target = item.get("target") or item["name"]
                frames = lite_review.endpoint_frames(robo, step)
                messages = lite_review.build_messages(task=task, target=target, step=step, frames=frames,
                                                      history=lite_history if robo._ledger.cell_endpoint is None else (),
                                                      **facts)
                label = ", ".join(f"step_{n:04d} RGB" for n, _ in frames)
                reason, detail = ask_expert(messages, step, call_id, label,
                                            milestone_id=mid, review_id=review_id)
                if not detail:
                    raise ValueError("No usable review")
                receipt = dict(review_id=review_id, reason=reason, **detail)
                lite_receipts[mid] = (step, pairs, receipt)
        except Exception as exc:
            event("milestone_review_unavailable", review_id=review_id, call_id=call_id, milestone_id=mid,
                  step=step, error=type(exc).__name__)
            if prior is not None:
                receipt = dict(prior[2], reused=True)
            else:
                receipt = dict(review_id=review_id, verdict="unavailable", reason="Independent review unavailable.")
                lite_receipts[mid] = (step, set(), receipt)
        if over() or remaining() <= 0:
            return {**decision, "verdict": "insufficient_evidence", "reason": "Episode ended."}
        reports.append(dict(milestone_id=mid, step=step, **receipt))
        return lite_review.merge_decision(decision, receipt)

    def actor_give_up(reason: str, avoid: list | None) -> dict:
        # ArmToolkit still runs the checked home motion and requires measured arrival.
        return {"approved": True, "reason": reason, "source": "policy_self_check"}

    def assess_milestone(payload: dict, *, call_id: str, reports: list) -> dict:
        from .views import snapshot

        item = payload["milestone"]
        decision = {"milestone_id": item["id"], "verdict": "insufficient_evidence",
                    "reason": "No valid review decision.", "next_check": "Retry verification with a current view."}
        robo = arm_toolkit.robo
        try:
            state = robo._summary_dict()
            step = state["step"]
            cameras = snapshot(robo, step)
            if not cameras or state["truncated"] or over() or remaining() <= 0:
                raise ValueError("A current live camera observation is required.")
            context = {"task": current_plan().get("task_instruction") or robo.task, "goal": payload.get("goal"),
                       "milestone": milestone_summary(item),
                       "actor_claim": payload.get("claim"), "state": state, "live_cameras": list(cameras),
                       "recent_actions": recent_actions(robo._ledger.records, step)}
            if item.get("recheck"):
                context["disturbance_to_recheck"] = item["recheck"]
            release = release_review(robo, item, step)
            if release:
                context["release_evidence"] = release
            memory = getattr(robo._ledger, "memory", None)
            if item.get("refs") and memory is not None:
                context["scene"] = memory.review_context(item["id"])
            risk = (memory.pose_risk(item["id"], target=item.get("target"))
                    if memory is not None else None)
            pose = pose_review(item, risk, step, cameras)
            if pose is not None:
                context["face_review"] = pose.context()
            measurements = current_measurements(robo._ledger.records, step=step)
            limits = distance_limits(item, context["task"])
            distances = None
            if limits:
                context["distance_limits"] = limits
                distances = DistanceReview(step, limits, measurements)
            if measurements:
                context["current_rgb_measurements"] = measurements
            panels = payload.get("panels")
            extra = None
            if panels is not None:
                info, extra = robo._inspection_sheet(panels)
                if extra is None or info.get("unavailable"):
                    raise ValueError(f"Use available, previously shown panels: {info}")
                context["additional_panels"] = panels
            live = overview(cameras, step=step)
            prompt = MILESTONE_PROMPT
            if distances is not None:
                prompt += DISTANCE_PROMPT
            if pose is not None:
                prompt += FACE_PROMPT
            if item.get("recheck"):
                prompt += " Reassess the affected outcome using evidence from after the disturbance."
            messages = visual_request(prompt, context, image_part(live))
            if extra is not None:
                messages[-1]["content"].append(image_part(extra))
            # Remember declined evidence for this episode, including earlier submissions.
            # A reordered dictionary is not new evidence. The key still includes the
            # target, claim, physical state, measurements and actual image bytes.
            evidence = dict(context)
            if measurements:
                evidence["current_rgb_measurements"] = [
                    {k: v for k, v in m.items() if k not in ("measurement_id", "ref")}
                    for m in measurements
                ]
            digest = hashlib.sha256(json.dumps(evidence, ensure_ascii=False, sort_keys=True,
                                               default=str).encode())
            digest.update(live)
            if extra is not None:
                digest.update(extra)
            signature = digest.digest()
            previous = declined_evidence.get(item["id"], {}).get(signature)
            if previous is not None:
                decision = {**previous, "reused": True}
                event("milestone_review_reused", call_id=call_id, milestone_id=item["id"], step=step)
            else:
                reason, detail = ask_expert(messages, step, call_id, f"step_{step:04d}_overview.jpg",
                                            milestone_id=item["id"], distances=distances,
                                            pending_release=release.get("pending", ()), pose=pose)
                if detail and not over() and remaining() > 0:
                    decision = {"milestone_id": item["id"], "step": step,
                                "reason": reason, **detail}
                    if detail["verdict"] == "approved":
                        declined_evidence.pop(item["id"], None)
                    else:
                        history = declined_evidence.setdefault(item["id"], {})
                        history[signature] = decision
                        if len(history) > 16:
                            history.pop(next(iter(history)))
        except (TypeError, ValueError, IndexError) as exc:
            decision["reason"] = str(exc)[:400]
        except Exception as exc:
            event("milestone_review_unavailable", call_id=call_id, milestone_id=item["id"], error=type(exc).__name__)
        reports.append(decision)
        return decision

    def assess_give_up(reason: str, avoid: list | None, *, call_id: str, explicit: bool) -> dict:
        from .views import frame_digest, snapshot

        nonlocal denied_home
        previous, denied_home = denied_home, None
        robo = arm_toolkit.robo
        decision = {"approved": False}
        try:
            state = robo._summary_dict()
            step = state["step"]
            task = robo.task
            cameras = snapshot(robo, step)
            if not task or not cameras or state["truncated"]:
                return {**decision, "reason": "A current task and live camera observation are required."}
            plan = current_plan()
            context = {
                "task": task, "give_up_reason": reason, "plan": compact_review_context(plan, task), "state": state,
                "recent_actions": recent_actions(robo._ledger.records, step),
                "prior_failures": failures.entries(plan.get("milestone_id"))[-5:] if failures else [],
                "preview_history": robo._ledger.review_previews(plan, allow_unassigned=True),
                "home_avoid": avoid or [],
            }
            image = overview(cameras, step=step)
            evidence = blocked_home_evidence(robo._ledger, state, avoid) if explicit else None
            if evidence:
                # Rewording the request is not new physical evidence. A changed view,
                # plan, graph, preview or motion must go through ordinary review again.
                scope = {k: v for k, v in context.items() if k != "give_up_reason"}
                evidence = (evidence, frame_digest(cameras), json.dumps(scope, default=str))
            stationary = evidence is not None and previous == evidence
            prompt = STATIONARY_REVIEW_PROMPT if stationary else GIVE_UP_PROMPT
            messages = visual_request(prompt, context, image_part(image))
            advice, approved = ask_expert(messages, step, call_id, f"step_{step:04d}_overview.jpg",
                                          give_up=True, stationary=stationary)
        except Exception as exc:
            event("give_up_review_unavailable", call_id=call_id, error=type(exc).__name__)
            return {**decision, "reason": "Could not verify the current scene. Continue or inspect it again."}
        if over() or remaining() <= 0:
            return {**decision, "reason": "The episode ended during review."}
        if stationary:
            return {**decision, "stop_in_place": approved is True, "reason": advice or "No valid review decision."}
        if approved is False:
            denied_home = evidence
        return {**decision, "approved": approved is True, "reason": advice or "No valid review decision."}

    def diagnose(result: ArmResult, images: list[tuple[str, bytes]], intent: str,
                 call_id: str, before: dict, after: dict, actor_code=None) -> tuple[str, str] | None:
        if (result.result.get("episode_finished") or getattr(arm_toolkit.robo, "_truncated", False)
                or arm_toolkit.finish is not None or arm_toolkit.turn_budget_exhausted
                or arm_toolkit.robo._reported_success() or over()):
            return None
        ledger = arm_toolkit.robo._ledger
        records = ledger.records
        pause = result.result.get("motion_pause")
        stall = result.preview_stall
        review_result = result
        if pause and (pause.get("action") == "milestone_assignment" or pause.get("kind") in EVIDENCE_PAUSES):
            # A request for evidence alone does not indicate a failed motion.
            if not result.review_images:
                return None
            pause = None
            review_result = replace(result, result={k: v for k, v in result.result.items() if k != "motion_pause"})
        if pause or stall:
            step = pause.get("step") if pause else None
            label = result.review_images.get(step)
            if step is None:
                # Use the last observation as a timeline anchor only. The failed call returned no frame.
                step = next((r.summary["step"] for r in reversed(records)
                             if r.stateful and r.summary.get("step") is not None), 0)
            elif step in reviewed_steps and pause["action"] in ("verify.check", "plan.mark"):
                return None
        else:
            candidates = result.review_images.keys() - reviewed_steps
            if not candidates:
                return None
            step = max(candidates)
            label = result.review_images[step]
        if label:
            reviewed_steps.add(step)
        try:
            # No action was dispatched for a planning stall. The last physical
            # action may belong to a different hand or an earlier milestone.
            plan = after if stall else reviewed_plan(review_result, step, before, after, records)
            milestone_id = plan.get("milestone_id")
            if scene := ledger.memory.review_context(milestone_id):
                scene["release_checks"] = arm_toolkit.robo._release_check_summary()
                plan = dict(plan, scene=scene)
            data = dict(images).get(label)
            if stall:
                if milestone_id != stall["milestone_id"]:
                    return None
                history = ledger.preview_history.summary(stall["target"], stall["purpose"],
                                                         milestone_id=milestone_id, limit=3)
                if scene and (geometry := ledger.memory.preview_geometry(milestone_id, history)):
                    scene["geometry"] = geometry
                if capture is not None:
                    try:
                        if cameras := capture.snapshot(step):
                            data = overview(cameras, step=step)
                    except (OSError, IndexError, KeyError, ValueError, RuntimeError):
                        pass  # The blocked previews still support a text-only diagnosis.
            else:
                history = ledger.review_previews(plan)
            loss_arm = None
            if data and not stall and label and label.startswith("grasp_") and label.endswith(f"_{step:04d}_review.jpg"):
                loss_arm = loss_candidate(records, step)
            messages = review_messages(review_result, step, label, image_part(data) if data else None, intent, plan,
                                       records, failures.entries(milestone_id),
                                       preview_history=history, loss_arm=loss_arm, actor_code=actor_code)
        except Exception as exc:
            event("execution_review_skipped", step=step, call_id=call_id, error=type(exc).__name__)
            return None
        advice, failure = ask_expert(messages, step, call_id, label or "")
        if not advice:
            if pause or stall:
                result.result["execution_review"] = {"step": step, "status": "unavailable",
                                                     "next": "Change the blocked approach before retrying." if stall
                                                     else "Inspect the outcome before retrying."}
            return None
        feedback = {"step": step, "advice": advice}
        if loss_arm and failure and failure.get("empty_after_loss") == loss_arm:
            record_loss = getattr(arm_toolkit.robo, "_record_loss", None)
            if record_loss and record_loss(loss_arm, step):
                feedback["confirmed_empty"] = loss_arm
                feedback["next"] = "Clear the dropped payload before reopening in place. Protect its new location."
        if stall:
            feedback["blocked_preview_cells"] = stall["blocked_cells"]
            ledger.memory.remember_search(stall, history, advice)
        elif failure and type(milestone_id) is int:
            entry = failures.remember(milestone_id, step, failure)
            feedback.update(milestone_id=milestone_id, failed_approach=entry)
            try:
                failures.save()
            except OSError as exc:
                event("review_memory_write_failed", step=step, error=type(exc).__name__)
        result.result = {"execution_review": feedback, **result.result}
        return (label, f"Execution review | step {step}") if label else None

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
            "messages": transcript.request_messages(),
            "tools": tools,
            "tool_choice": tool_choice,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens:  # 0 / None: do not send the field at all (o-series reject max_tokens)
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)
        if require_action:
            body["tool_choice"] = "required"
        attempt = 0
        transport_attempt = 0
        limited = 0
        failed_at = retry_at = queued = 0.
        image_block_retried = False
        while True:
            left = remaining()
            if left <= 0 or over():
                return None
            if pacer:
                delay = pacer.reserve(min(request_timeout_s, left), failed_at, retry_at)
                if delay:
                    queued += min(delay, left)
                    wait(min(delay, left))
                    continue
                left = remaining()
                if left <= 0 or over():
                    pacer.complete(0, 0.)
                    return None
            attempt += 1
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
            trace = {}
            if queued:
                trace["pacing_wait_s"] = round(queued, 3)
            failed_at = retry_at = queued = 0.
            code = 0
            try:
                code, payload = send(body, min(request_timeout_s, left), "main", trace, transport_attempt)
            except Exception as exc:  # noqa: BLE001 - transport errors are retried
                code, payload = 0, f"{type(exc).__name__}: {exc}"
            finally:
                latency = time.perf_counter() - t0
                if pacer:
                    pacer.complete(code, trace.get("retry_after_s", 0.))
            requests += 1
            ok = code == 200 and isinstance(payload, dict) and payload.get("choices")
            event(
                "request",
                model=body["model"],
                request_round=request_rounds,
                transport_attempt=transport_attempt,
                **trace,
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(body["messages"]),
                ok=bool(ok),
                error=None if ok else str(payload)[:2000],
            )
            if ok:
                transcript.publish()
                if pending_handoffs:
                    # Only acknowledge complete advice in this turn's delivered tool messages.
                    for msg in reversed(body["messages"]):
                        if msg.get("role") == "assistant":
                            break
                        notice = pending_handoffs.get(msg.get("tool_call_id"))
                        if notice and _includes_handoff(msg.get("content") or "", notice):
                            arm_toolkit.robo._exchange_notices.add(notice[0])
                    pending_handoffs.clear()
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
                pause *= .5 + random.random()
                hint = trace.get("retry_after_s", 0.)
                if hint:
                    pause = max(hint + random.uniform(.05, .5), pause)
                elif pacer and limited >= 3 and pause > 10.:
                    # After the first ten seconds, let a successful peer retry
                    # shorten a long backoff. Never bypass an explicit Retry-After.
                    failed_at = time.monotonic()
                    retry_at = failed_at + pause
                    pause = 10.
                wait(max(0.0, min(pause, remaining())))
                continue
            retryable = code in (0, 408, 409, 425) or code >= 500
            # Replay the unchanged request once for this specific image-processing error.
            if code == 400 and not image_block_retried and _is_image_policy_block(payload):
                image_block_retried = True
                retryable = True
            if not retryable or attempt > retries:
                # Fatal: the episode ends on a provider failure (``errors`` is
                # what play.py judges as planner_error).
                errors.append(message)
                return None
            # Recovered by a retry: recorded, but not held against the episode.
            warnings.append(message)
            wait(max(0.0, min(60.0, 2.0 * attempt, remaining())))

    last_prompt = 0
    archive_errors = {}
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
            if lite_mode:
                previous_stage = transcript.compactions
                try:
                    transcript.trim_lite_history(last_prompt, toolkit=arm_toolkit)
                except Exception as exc:
                    # Compaction is optional. Never lose a decision to a failed snapshot.
                    event("history_error", error=str(exc)[:300])
                if previous_stage != transcript.compactions:
                    event("history_stage", through=transcript._archived_turns,
                          memory=transcript._stage["content"], images=len(transcript._image_parts))
            response = chat()
            if response is None:
                if over():
                    pass  # ended from outside while a request was being retried
                elif remaining() <= 0:
                    status, returncode = "timeout", None
                else:
                    status, returncode = "error", 2
                break
            usage = account_usage(response.get("usage"))
            last_prompt = usage["prompt"]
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
                model=model,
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
            # Account for a late answer, but never dispatch its tools after trial_end.
            if over():
                break
            if remaining() <= 0:
                status, returncode = "timeout", None
                break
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
                if done:
                    break
                if nudges_left == 0:
                    if not has_give_up:
                        break
                    if require_action or tool_choice == "required":
                        errors.append("Actor returned no action after a required tool request.")
                        status, returncode = "malformed", 2
                        break
                    require_action = True
                else:
                    nudges_left -= 1
                nudge = ("Continue with `python`, report observed success with `finish`, "
                         "or stop with `give_up`." if lite_mode else NUDGE_TEXT)
                transcript.add({"role": "user", "content": nudge})
                event("nudge", left=nudges_left)
                continue
            # Images cannot ride in a `tool` message, and a `tool` message may not be separated
            # from its `tool_calls` by another role, so every call's images wait until the last
            # tool reply has been appended and then travel together in one `user` message.
            pending_images: list[tuple[str, bytes]] = []
            pending_cameras: list[str | None] = []
            pending_contexts: list[dict[str, Any] | None] = []
            pending_callbacks = {}
            pending_overviews = {}
            review_captions = {}
            reported_reviews = []
            malformed = 0
            mixed_give_up = len(calls) > 1 and any(_requests_give_up(call) for call in calls)
            stopped_call = None
            for index, call in enumerate(calls):
                if over() or remaining() <= 0:
                    break
                function = call.get("function") or {}
                name = function.get("name") or ""
                call_id = call.get("id") or f"call_{requests}_{index}"
                call["id"] = call_id  # the replayed assistant message must carry the id we answer
                tool_calls[name] = tool_calls.get(name, 0) + 1
                event("tool_start", tool=name, call_id=call_id)
                arguments, problem = _parse_arguments(function.get("arguments"))
                t0 = time.perf_counter()
                if mixed_give_up:
                    malformed += 1
                    message = ("Send the give_up request alone." if lite_mode else
                               "Send the give_up request alone for review of the current scene.")
                    result = ArmResult({"error": message})
                elif stopped_call is not None:
                    result = ArmResult({"skipped_after": stopped_call, "reason": "Read that tool result before continuing."})
                elif problem:
                    malformed += 1
                    result = ArmResult({"error": problem})
                else:
                    if has_give_up:
                        arm_toolkit.review_give_up = actor_give_up if lite_mode else partial(
                            assess_give_up, call_id=call_id, explicit=name == "give_up"
                        )
                    reports, notices = [], []
                    if recorder is not None:
                        recorder.review_completion = partial(self_check if lite_mode else assess_milestone,
                                                             call_id=call_id, reports=reports)
                        recorder.review_notice = notices.append
                    # The note belongs to the actor. Never pass it to Python, the graph or motion checks.
                    note = None
                    memory = (getattr(getattr(arm_toolkit.robo, "_ledger", None), "memory", None)
                              if lite_mode and name == "python" else None)
                    start_plan = plan_window(memory) if memory is not None else ()
                    if lite_mode and name == "python" and arguments and "strategy_memory" in arguments:
                        arguments = arguments.copy()
                        note = arguments.pop("strategy_memory")
                    result = _execute_with_deadline(
                        arm_toolkit, name, arguments or {}, remaining(), stop_once
                    )
                    if lite_mode and name == "python":
                        transcript.record_lite_plan(memory, start_plan, result, request_rounds,
                                                    (arguments or {}).get("code"), note)
                    decision = result.result.get("give_up_review") or {}
                    if name == "give_up" and decision.get("stop_in_place") is True:
                        blocked_reason = decision["reason"]
                    elif lite_mode and _requests_give_up(call) and decision.get("approved") is True:
                        # End the actor loop after a failed checked return. Only measured
                        # arrival lets ArmToolkit record an abandoned finish.
                        home = result.result.get("home")
                        if (home and not home["truncated"] and (home["blocked"] or not home["reached"])
                                and remaining() > 0 and not over()):
                            obstacle = home.get("reason") or "both arms did not reach home"
                            blocked_reason = f"{decision['reason']} Home failed ({obstacle})."
                    if reports:
                        result.result = {"milestone_reviews": reports, **result.result}
                    if notices:
                        result.result = {"milestone_notices": notices, **result.result}
                    if name == "python":
                        result.result = compact_feedback_output(result.result)
                        if lite_mode and index + 1 < len(calls) and result.ok and result.images:
                            # All pictures wait for the last tool. A guide alone
                            # could otherwise skip later calls or be obsolete.
                            result.defer_to_queued_tools()
                if pause := result.result.get("motion_pause"):
                    result.result["motion_pause"] = {**pause, "reason": _compact_python_error(pause["reason"])[:600]}
                # An empty Lite input never entered Python or affected the scene.
                # Expose the mistake without stopping other calls in this response.
                if stopped_call is None and (
                    result.images or (not result.ok and "python_input_error" not in result.result)
                    or pause or result.review_images or result.result.get("preview_search")
                    or (failures is not None and result.preview_stall)
                ):
                    stopped_call = call_id
                elapsed = time.perf_counter() - t0
                tool_requests.append(
                    {"request": requests, "tool": name, "elapsed_s": round(elapsed, 3)}
                )
                names = result.result.get("images") or []
                call_images: list[tuple[str, bytes]] = []
                call_cameras: list[str | None] = []
                call_contexts: list[dict[str, Any] | None] = []
                cameras = result.image_cameras or [None] * len(result.images)
                contexts = result.image_contexts or [None] * len(result.images)
                if len(cameras) != len(result.images) or len(contexts) != len(result.images):
                    raise ValueError("tool image metadata must match the number of images")
                for position, data in enumerate(result.images):
                    label = names[position] if position < len(names) else f"image_{position}"
                    # Explicit original requests keep the camera's native pixel coordinates.
                    png = data if label.startswith("original_step_") else _resize_png(data, image_max_side)[0]
                    call_images.append(
                        (label if label.endswith((".png", ".jpg")) else f"{label}.png", png)
                    )
                    call_cameras.append(cameras[position])
                    call_contexts.append(contexts[position])
                if failures is not None and name == "python":
                    before, active_plan = active_plan, current_plan()
                    active_id = active_plan.get("milestone_id")
                    if active_id != before.get("milestone_id") and (prior := failures.entries(active_id)):
                        recent = sorted(prior, key=lambda e: e["last_step"], reverse=True)[:5]
                        reminder = {"milestone_id": active_id, "total": len(prior),
                                    "entries": [{k: e[k] for k in ("step", "approach", "retry_if")} for e in recent]}
                        result.result = {"prior_failed_approaches": reminder, **result.result}
                    if result.review_images or result.result.get("motion_pause") or result.preview_stall:
                        intent = content if isinstance(content, str) else ""
                        caption = diagnose(result, call_images, intent, call_id, before, active_plan,
                                           actor_code=(arguments or {}).get("code"))
                        if caption:
                            review_captions[caption[0]] = caption[1]
                audit_ledger = getattr(getattr(arm_toolkit, "robo", None), "_ledger", None)
                if getattr(audit_ledger, "audit", None):
                    audit_ledger.audit.reply(audit_ledger, requests, call_id, name, arguments or {}, result)
                feedback_text = _tool_result_text(result, lite=lite_mode, opening=text)
                if lite_mode and lite_milestone_reviews and name == "python":
                    lite_history.append({k: result.result.get(k) for k in
                                         ("cell", "motion", "stdout", "error", "exception")})
                    del lite_history[:-6]
                transcript.add({"role": "tool", "tool_call_id": call_id, "content": feedback_text})
                if result.handoff_notice:
                    pending_handoffs[call_id] = result.handoff_notice
                # A truncated tool message cannot stand in for the full image caption.
                if len(feedback_text) <= MAX_TEXT_CHARS:
                    reported_reviews.extend(result.result.get("milestone_reviews", []))
                if call_images:
                    pending_callbacks.update(result.on_sent)
                    pending_overviews.update(result.overview_sources)
                    result.on_sent.clear()
                    pending_images.extend(call_images)
                    pending_cameras.extend(call_cameras)
                    pending_contexts.extend(call_contexts)
                event(
                    "tool",
                    tool=name,
                    call_id=call_id,
                    elapsed_s=round(elapsed, 3),
                    ok=result.ok,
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
                    content=result.text,
                    # ``names`` is the authoritative list of image names
                    # returned by the primitive.  ``attached`` was never
                    # defined here and caused the whole episode to end with a
                    # NameError after the first successful tool call.
                    images=names,
                    elapsed_s=round(elapsed, 3),
                    ok=result.ok,
                    terminated=arm_toolkit.robo._reported_success(),
                )
            if pending_images:
                transcript.add(
                    {"role": "user"},
                    pending_images,
                    image_cameras=pending_cameras,
                    image_contexts=pending_contexts,
                    caption_views=True,
                    captions=review_captions,
                    reported_reviews=reported_reviews,
                    on_sent=pending_callbacks,
                    overview_sources=pending_overviews,
                    image_limit=max_context_images,
                )
                pending_callbacks.clear()
                transcript.enforce_image_limit(max_context_images, toolkit=arm_toolkit)
            # `finish` only ends the episode when the toolkit actually recorded it: a call whose
            # arguments did not parse never reached the tool, and the agent must see the error.
            if blocked_reason:
                status = "blocked"
                break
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
        if recorder is not None:
            recorder.review_completion = None
            recorder.review_notice = None
        if has_give_up:
            arm_toolkit.review_give_up = None
        if status == "timeout":
            stop_once()
        for name, render in (
            ("messages.json", lambda: json.dumps(transcript.recorded, indent=1, ensure_ascii=False, default=str)),
            ("last_message.md", lambda: last_text or ""),
        ):
            try:
                (out_dir / name).write_text(render(), encoding="utf-8")
            except (OSError, TypeError, ValueError, RecursionError) as exc:
                archive_errors[name] = f"{type(exc).__name__}: {exc}"[:500]

    cache_known = bool(totals["prompt"]) and not cache_unreported
    return {
        "runtime": "openai",
        "model": model,
        "models": used_models,
        "base_url": base_url,
        "input_tokens": totals["prompt"],
        "cached_input_tokens": totals["cached"],
        "uncached_input_tokens": totals["prompt"] - totals["cached"] if cache_known else None,
        "cache_hit_rate": totals["cached"] / totals["prompt"] if cache_known else None,
        "output_tokens": totals["completion"],
        "reasoning_output_tokens": totals["reasoning"],
        "total_tokens": totals["prompt"] + totals["completion"],
        "requests": requests + review_requests + give_up_requests + milestone_requests,
        "milestone_review_requests": milestone_requests,
        "review_requests": review_requests,
        "give_up_requests": give_up_requests,
        "request_profile": request_profile,
        "request_latency_s": request_latency,
        "finish_reasons": finish_reasons,
        "turns": len(arm_toolkit.turns),
        "tool_calls": tool_calls,
        "tool_requests": tool_requests,
        "errors": errors,
        **({"archive_errors": archive_errors} if archive_errors else {}),
        "warnings": warnings,
        "compactions": transcript.compactions,
        "max_turns_hit": False,
        "status": status,
        **({"blocked_reason": blocked_reason} if status == "blocked" else {}),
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
            "lite_mode": lite_mode,
            **({"lite_milestone_reviews": lite_milestone_reviews, "lite_review_model": reviewer_model}
               if lite_mode and lite_milestone_reviews else {}),
            "execution_reviewer": execution_reviewer,
            "execution_reviewer_model": None if lite_mode else reviewer_model,
            "execution_reviewer_reasoning_effort": None if lite_mode else reviewer_effort,
            "execution_reviewer_max_tokens": None if lite_mode else reviewer_tokens,
            "execution_reviewer_timeout_s": None if lite_mode else execution_reviewer_timeout_s,
            "image_max_side": image_max_side,
            "max_context_images": max_context_images,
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
    "NUDGE_TEXT",
    "OpenAIRuntimeError",
    "httpx_transport",
    "image_part",
    "openai_tools",
    "run_openai_agent",
]
