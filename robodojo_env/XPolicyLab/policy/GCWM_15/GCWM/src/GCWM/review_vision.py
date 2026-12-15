"""Read-only milestone evidence from an action endpoint and delivered history."""
from __future__ import annotations

import io
import math
from types import SimpleNamespace

from .views import CAMERAS


def _vector(n, item=None):
    return dict(type="array", items=item or {"type": "number"}, minItems=n, maxItems=n)


def _object(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


_CAM = dict(type="string", enum=list(CAMERAS))
_RC, _XYZ = _vector(2), _vector(3)
_N = {"type": "number"}
_TOOLS = {
    "show": ("Original RGB, default current head. Earlier steps and numbered sim_step frames must "
             "have been shown. Use original [row,col] pixels for measurements.",
             _object(dict(camera=_CAM, step=dict(type="integer"), sim_step=dict(type="integer")))),
    "locate": ("Segment a visible object in current RGB. Check identity and view count. "
               "A single-view height is an estimate. Default head.",
               _object(dict(text_prompt=dict(type="string"), camera=_CAM, min_score=_N), ["text_prompt"])),
    "triangulate": ("World xyz (m) from the same point in two or more current originals. "
                    "views maps each camera to [row,col]. Check reprojection error.",
                    _object(dict(views=_object(dict.fromkeys(CAMERAS, _RC))), ["views"])),
    "approach_gap": ("Signed (to − from) along a world direction. Match the same two landmarks "
                     "in at least two current originals as [[from_row,col],[to_row,col]]. "
                     "For seating use support then edge, [0,0,1] for height. Optional expected_gap_m "
                     "gives residual = gap − expected. Bounds reflect pixel error only. "
                     "Status describes the raw gap relative to zero.",
                     _object(dict(views=_object(dict.fromkeys(CAMERAS, _vector(2, _RC))),
                                  direction=_XYZ, pixel_error_px=_N, expected_gap_m=_N,
                                  limit_index=dict(type="integer")), ["views", "direction"])),
    "project": ("World xyz (m) to current original [row,col]. Default head.",
                _object(dict(xyz=_XYZ, camera=_CAM), ["xyz"])),
    "intersect_plane": ("Current original [row,col] to world xyz assuming a known horizontal "
                        "plane at z (m). Default head.",
                        _object(dict(rc=_RC, z=_N, camera=_CAM), ["rc", "z"])),
}


def specs():
    return [dict(type="function", function=dict(name=k, description=description, parameters=schema))
            for k, (description, schema) in _TOOLS.items()]


def _validate(value, schema):
    """Enforce the same small schema locally even when a gateway ignores it."""
    kind = schema["type"]
    if kind == "object":
        fields = schema["properties"]
        if not isinstance(value, dict) or value.keys() - fields.keys() or set(schema["required"]) - value.keys():
            raise ValueError(f"Expected fields {list(fields)}, required {schema['required']}")
        for key, item in value.items():
            _validate(item, fields[key])
    elif kind == "array":
        if not isinstance(value, list) or len(value) != schema["minItems"]:
            raise ValueError(f"Expected {schema['minItems']} entries")
        for item in value:
            _validate(item, schema["items"])
    elif kind == "string":
        if not isinstance(value, str) or not value.strip() or len(value) > 256 or (
                "enum" in schema and value not in schema["enum"]):
            raise ValueError("Invalid camera or search phrase")
    elif kind == "integer":
        if type(value) is not int:
            raise ValueError("Expected an integer step")
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")


def _show(capture, current, camera, step=-1, sim_step=None):
    target = current if step == -1 else step
    if not 0 <= target <= current:
        raise ValueError("Unknown action step")
    if sim_step is not None:
        frames = capture.sim_frames(target, sim_step=sim_step, only_camera=camera)
        data = frames[0]["images"].get(camera) if frames else None
    elif target == current:
        # This endpoint is already in the verifier's live overview. Never grant
        # history access to the actor as a side effect of inspecting its original.
        data = capture.snapshot(target).get(camera)
    else:
        data = capture.load_bytes(f"{camera}.png", target)
        # A delivered endpoint can refer to its last numbered sim frame.
        source = getattr(capture, "_defaults", {}).get((target, camera))
        if source is not None and source.parent.name.startswith("sim_"):
            sim_step = int(source.parent.name[4:])
    if not data:
        raise ValueError("Requested camera/frame is unavailable or was not shown")
    return dict(camera=camera, step=target, sim_step=sim_step), [data]


def _time_left(remaining):
    seconds = remaining() if remaining else math.inf
    if not seconds > 0:
        raise TimeoutError("Vision review deadline expired")
    return seconds


def _segmenter(client, remaining):
    from .hosts.sam3_local import RemoteSam3

    if client is None:
        raise ValueError("SAM3 unavailable")

    def segment(image, **kwargs):
        seconds = _time_left(remaining)
        local = (RemoteSam3(client.api_url, min(seconds, client.timeout_s))
                 if isinstance(client, RemoteSam3) else client)
        result = local.segment(image, **kwargs)
        _time_left(remaining)
        return result

    return SimpleNamespace(segment=segment)


def execute(robo, name, args, step, *, remaining=None):
    """Use fixed observations. Never dispatch model-supplied names to the robot."""
    _time_left(remaining)
    if name not in _TOOLS:
        raise ValueError("Unknown read-only vision tool")
    _validate(args, _TOOLS[name][1])
    backend = robo._backend
    capture = getattr(backend, "_capture", None)
    if capture is None or capture.index(-1) != step:
        raise ValueError("Review endpoint unavailable or stale")
    cam = args.get("camera", "cam_head")
    if name == "show":
        return _show(capture, step, cam, args.get("step", -1), args.get("sim_step"))

    import numpy as np
    from PIL import Image

    from . import geometry
    from .hosts import robodojo_tools as tools
    from .hosts.robodojo_native import _plain

    images = capture.snapshot(step)
    state = capture.records[step]["state"]

    def view(camera):
        result = tools._view(camera, state) if camera in images else None
        if result is None:
            raise ValueError(f"No calibrated current view for {camera}")
        return result

    projections = getattr(robo, "_projections", None)
    if name == "locate":
        if not 0 <= args.get("min_score", .2) <= 1:
            raise ValueError("min_score must be between zero and one")
        # locate normally updates the actor's height and region caches. Give it
        # separate scratch state and a frozen RGB observation with no step API.
        vision = {}
        for camera, data in images.items():
            with Image.open(io.BytesIO(data)) as image:
                vision[camera] = {"color": np.array(image.convert("RGB"))}
        scratch = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: dict(state=state, vision=vision)),
                                  sam3_client=_segmenter(backend.toolkit._primitives.sam3_client, remaining))
        result = tools.locate(scratch, **args)
        if "error" in result:
            raise ValueError(result["error"])
    elif name == "project":
        result = geometry.check_projection(view(cam), args["xyz"], None, None)
        if projections is not None:
            projections.remember(cam, result["rc"])
    elif name == "intersect_plane":
        result = dict(xyz=geometry.intersect_plane(view(cam), args["rc"], args["z"], None, None))
    else:
        observations = {camera: (view(camera), rc) for camera, rc in args["views"].items()}
        if len(observations) < 2:
            raise ValueError("Supply at least two current camera views")
        if name == "triangulate":
            result = geometry.triangulate(list(observations.values()))
            copied = [k for k, (_, rc) in observations.items()
                      if projections is not None and projections.copied(k, rc)]
            if copied:
                result.update(provenance="projection", projected_views=copied)
        else:
            from .measurements import measure_gap

            result = measure_gap(observations, args["direction"], args.get("pixel_error_px", 2.),
                                 projections=projections)
            if "expected_gap_m" in args and "gap_m" in result:
                # The raw gap's status describes separation from zero, not fit.
                residual = result["gap_m"] - args["expected_gap_m"]
                error = result["error_m"]
                result.update(expected_gap_m=args["expected_gap_m"], residual_m=residual,
                              residual_bounds_m=[residual - error, residual + error])
    return dict(step=step, **_plain(result)), []
