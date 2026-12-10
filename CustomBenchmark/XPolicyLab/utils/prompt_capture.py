"""Save model inputs from managed policy processes, independently of the policy implementation."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, partial, wraps
from itertools import count
import json
import logging
import os
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .prompt_archive import store_image
from .prompt_html import render_request_html

_LOG = logging.getLogger(__name__)
_directory: ContextVar[Path | None] = ContextVar("model_prompt_directory", default=None)
_evaluation: ContextVar[str] = ContextVar("model_prompt_evaluation", default="")
_known_runs: OrderedDict[str, Path] = OrderedDict()
_fallback: Path | None = None
_lock = Lock()


def bind_result_directory(directory: Path, runtime: dict) -> None:
    """Bind the real result folder on the episode worker, including an opaque workspace."""
    if _fallback is None:
        return
    directory = directory / "request_log"
    _directory.set(directory)
    runs = (runtime.get("simulation_run_id"), runtime.get("run_id"), runtime.get("evaluation_id"),
            _evaluation.get())
    with _lock:
        for run in filter(None, runs):
            _known_runs[str(run)] = directory
            _known_runs.move_to_end(str(run))
        while len(_known_runs) > 256:
            _known_runs.popitem(last=False)


@contextmanager
def evaluation_scope(evaluation_id: str):
    """WebSocket requests run in separate tasks; asyncio.to_thread inherits this context."""
    if _fallback is None or not evaluation_id:
        yield
        return
    run_token = _evaluation.set(evaluation_id)
    dir_token = _directory.set(None)
    try:
        yield
    finally:
        _directory.reset(dir_token)
        _evaluation.reset(run_token)


def _output_directory() -> Path:
    if bound := _directory.get():
        return bound
    from .result_paths import _identity_component

    run = _evaluation.get()
    with _lock:
        if run in _known_runs:
            return _known_runs[run]
    assert _fallback is not None
    return _fallback / (_identity_component(run) if run else "_instance") / "request_log"


@lru_cache(maxsize=128)
def _sequence(directory: Path):
    used = (p.stem[5:] for p in directory.glob("call_*.html"))
    return count(1 + max((int(s) for s in used if s.isascii() and s.isdigit()), default=0))


def save_request(directory: Path, body: dict) -> Path:
    """Publish only complete pages, without overwriting calls from another worker or a restart."""
    directory.mkdir(parents=True, exist_ok=True)
    with _lock:
        seq = _sequence(directory)
        for n in seq:
            path = directory / f"call_{n:06d}.html"
            pending = path.with_suffix(".html.part")
            try:
                handle = pending.open("x", encoding="utf-8", newline="\n")
            except FileExistsError:
                continue
            if not path.exists():
                break
            handle.close()
            pending.unlink()
    try:
        with handle:
            handle.write(render_request_html(body, f"第 {n} 次模型调用", image_source=partial(store_image, directory)))
        pending.replace(path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    return path


def _is_model_request(method: str, path: str, headers) -> bool:
    path = path.rstrip("/")
    return method == "POST" and (
        path.endswith(("/chat/completions", "/responses"))
        or (path.endswith("/messages") and "anthropic-version" in headers)
    )


def _capture(raw) -> Path | None:
    if not isinstance(raw, (bytes, bytearray, str)) or _fallback is None:
        return
    try:
        body = json.loads(raw)
        if isinstance(body, dict) and ("messages" in body or "input" in body or "previous_response_id" in body):
            return save_request(_output_directory(), body)
    except Exception as exc:
        # Recording must not cause a provider retry or stop an otherwise valid policy request.
        _LOG.warning("Could not archive model input (%s): %s", type(exc).__name__, exc)


def _install_httpx(httpx) -> None:
    def record(request):
        if _is_model_request(request.method, request.url.path, request.headers):
            try:
                content = request.content
            except httpx.RequestNotRead:
                return  # A streaming upload must remain available to the original transport.
            page = _capture(content)
            if page is not None:
                request.extensions["robodojo_prompt_page"] = page.name

    async def record_async(request):
        if _is_model_request(request.method, request.url.path, request.headers):
            await asyncio.to_thread(record, request)

    # HTTPX hooks run on prepared requests, including OpenAI SDK requests. Preserve user hooks.
    def attach(cls, hook):
        original = cls.__init__

        @wraps(original)
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self.event_hooks["request"].append(hook)

        cls.__init__ = init

    attach(httpx.Client, record)
    attach(httpx.AsyncClient, record_async)


def _install_requests(requests) -> None:
    # Requests exposes response hooks only. Session.send receives the final PreparedRequest.
    original = requests.Session.send

    @wraps(original)
    def send(self, request, *args, **kwargs):
        if _is_model_request(request.method, urlsplit(request.url).path, request.headers):
            _capture(request.body)
        return original(self, request, *args, **kwargs)

    requests.Session.send = send


def install_prompt_capture(config: dict) -> None:
    """Install once, before the XPolicyLab server imports a strategy or creates its clients."""
    global _fallback
    if _fallback is not None:
        return
    from .result_paths import _identity_component

    root = (os.environ.get("ROBODOJO_RESULT_DIR") or os.environ.get("GCWM_RESULT_DIR")
            or config.get("result_dir") or os.environ.get("AGENT_RESULTS_ROOT") or "results")
    instance = _identity_component(f"{config.get('policy_name', 'policy')}-{config.get('port', 'local')}")
    _fallback = Path(root).expanduser().resolve() / "_model_requests" / instance
    try:
        import httpx
    except ImportError:
        pass
    else:
        _install_httpx(httpx)
    try:
        import requests
    except ImportError:
        pass
    else:
        _install_requests(requests)
