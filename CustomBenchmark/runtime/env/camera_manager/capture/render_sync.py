"""Make ``annotator.get_data()`` return the frame for the current physics state.

``get_data()`` hands back whatever the SDG graph last wrote; it never waits.
How many ``env.render()`` calls it takes for a physics change to reach that
buffer depends on Kit's update order:

* With ``/app/updateOrder/checkForHydraRenderComplete=1000`` plus
  ``/app/renderer/waitIdle`` and ``/app/hydraEngine/waitIdle`` (the settings
  Isaac Lab ships in its ``*.rendering.kit`` experiences under "Avoids frame
  offset issue"), an app update blocks until its own frame is rendered and
  dispatched. One render after the physics step is then exactly current,
  regardless of how many render products exist.
* Without them the frame produced by an update reflects the state of the
  previous update, and under load frames are dropped or queued, so the buffer
  can be several frames old. A fixed render count cannot fix that reliably.

This project launches with ``isaaclab.python.kit``, which lacks those settings,
so the entrypoints append them through :func:`add_zero_delay_kit_args`.

:func:`wait_for_latest_cameras` renders until the SDG ``PostProcessDispatcher``
has delivered the required number of new frames. It counts deliveries by
watching the dispatcher's reference time change, which is the same clock
``rep.orchestrator.step(wait_for_render=True)`` polls; it is *not* comparable
with PhysX ``current_time``, so no absolute comparison is made. ``env.render()``
does not advance physics.
"""

from __future__ import annotations

import json
import math
import time
from typing import Callable

_DISPATCHER_PATH = "/Render/PostProcess/SDGPipeline/PostProcessDispatcher"

# Kit settings that make each app update wait for its own rendered frame.
ZERO_DELAY_KIT_SETTINGS = {
    "/app/updateOrder/checkForHydraRenderComplete": "1000",
    "/app/renderer/waitIdle": "true",
    "/app/hydraEngine/waitIdle": "true",
}

_warned_missing_settings = False
_reported_active = False


class CameraFrameUnavailable(RuntimeError):
    """The configured annotator has not populated its buffer yet."""


def zero_delay_kit_args() -> str:
    """Kit command-line overrides for the zero-delay render settings."""
    return " ".join(f"--{key}={value}" for key, value in ZERO_DELAY_KIT_SETTINGS.items())


def add_zero_delay_kit_args(args) -> None:
    """Append the zero-delay overrides to an ``AppLauncher`` argparse namespace.

    Must run before ``AppLauncher(args)``; the update-order setting is read at
    startup and cannot be changed afterwards.
    """
    current = getattr(args, "kit_args", None) or ""
    missing = [
        f"--{key}={value}"
        for key, value in ZERO_DELAY_KIT_SETTINGS.items()
        if f"--{key}=" not in current
    ]
    if missing:
        args.kit_args = (current + " " + " ".join(missing)).strip()


def zero_delay_active() -> bool:
    """True when the running Kit app has the zero-delay settings applied."""
    try:
        import carb.settings

        settings = carb.settings.get_settings()
    except Exception:
        return False
    order = settings.get("/app/updateOrder/checkForHydraRenderComplete")
    try:
        if order is None or int(order) < 1000:
            return False
    except (TypeError, ValueError):
        return False
    return _truthy(settings.get("/app/renderer/waitIdle")) and _truthy(
        settings.get("/app/hydraEngine/waitIdle")
    )


def _truthy(value) -> bool:
    """Command-line overrides may arrive as strings; ``bool("false")`` is True."""
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def dispatcher_time() -> float | None:
    """Reference time of the last frame the SDG pipeline dispatched."""
    try:
        import omni.graph.core as og

        node = og.get_node_by_path(_DISPATCHER_PATH)
        if node is None:
            return None
        den = node.get_attribute("outputs:referenceTimeDenominator").get()
        if not den:
            return None
        stamp = float(node.get_attribute("outputs:referenceTimeNumerator").get()) / float(den)
        return stamp if math.isfinite(stamp) else None
    except Exception:
        return None


def _warn_missing_settings() -> None:
    global _warned_missing_settings
    if _warned_missing_settings:
        return
    _warned_missing_settings = True
    print(
        "[render_sync] zero-delay Kit settings are not active; camera frames "
        "lag physics by at least one render. Launch with: " + zero_delay_kit_args(),
        flush=True,
    )


def _report_active() -> None:
    global _reported_active
    if _reported_active:
        return
    _reported_active = True
    print("[render_sync] zero-delay Kit settings active; one delivered frame per capture.", flush=True)


def wait_for_latest_cameras(
    env,
    capture_manager=None,
    min_passes: int = 1,
    max_passes: int = 16,
    frame_ready: Callable[[], bool] | None = None,
    startup_timeout_s: float | None = None,
    diagnostics: Callable[[], dict] | None = None,
) -> int:
    """Render until the dispatcher has delivered ``min_passes`` new frames.

    With the zero-delay settings one delivered frame carries the current
    physics state. Without them the pipeline is one frame deep, so one more
    delivery is required. Returns the number of ``env.render()`` calls made.

    Startup can wait beyond ``max_passes`` for RTX/SDG initialization using a
    separate wall-time budget. A blocking native render cannot be interrupted
    here; the caller's process watchdog still bounds that case. Missing clocks
    or readable but stale buffers never count as delivered frames.
    """
    del capture_manager  # kept for call compatibility; the fence is global
    required = max(1, int(min_passes))
    if not zero_delay_active():
        _warn_missing_settings()
        required += 1
    else:
        _report_active()
    max_passes = max(required, int(max_passes))
    if startup_timeout_s is not None:
        startup_timeout_s = float(startup_timeout_s)
        if not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be finite and positive")

    last_stamp = dispatcher_time()
    delivered = 0
    passes = 0
    started = time.monotonic()
    deadline = None if startup_timeout_s is None else started + startup_timeout_s
    next_report = started + 5.0
    clock_state = "missing" if last_stamp is None else "stalled"

    def report(event):
        details = {
            "event": event, "render_passes": passes, "frame_deliveries": delivered,
            "wall_s": round(time.monotonic() - started, 3),
            "clock": clock_state, "dispatcher_time": last_stamp,
        }
        if diagnostics is not None:
            try:
                details["buffers"] = diagnostics()
            except Exception as exc:
                # A pre-render diagnostic must not abort asynchronous startup.
                # The fresh-frame validation remains authoritative below.
                details["buffers"] = {"error": f"{type(exc).__name__}: {exc}"}
        print("[render_sync] " + json.dumps(details, sort_keys=True), flush=True)
        return details

    if deadline is not None:
        report("startup_wait")
    while (passes < max_passes if deadline is None else time.monotonic() < deadline):
        env.render()
        passes += 1
        stamp = dispatcher_time()
        fresh = stamp is not None and last_stamp is not None and stamp != last_stamp
        clock_state = "missing" if stamp is None else "advancing" if fresh else "stalled"
        if fresh:
            delivered += 1
        last_stamp = stamp
        if deadline is not None and time.monotonic() >= deadline:
            break
        if fresh and delivered >= required and (frame_ready is None or frame_ready()):
            if deadline is not None:
                report("startup_ready")
            return passes
        if deadline is not None:
            now = time.monotonic()
            if now >= next_report:
                report("startup_wait")
                next_report = now + 5.0
            if not fresh:
                # Yield while asynchronous initialization runs; never step physics.
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
    details = report("timeout")
    raise TimeoutError(
        f"No valid fresh camera observation after {passes} renders "
        f"({delivered} frame deliveries); {json.dumps(details, sort_keys=True)}"
    )
