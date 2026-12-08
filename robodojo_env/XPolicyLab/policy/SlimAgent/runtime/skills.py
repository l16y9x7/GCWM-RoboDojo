"""Read-only operation guides for one model conversation.

Names select packaged resources, never filesystem paths. Read only the guide
needed for the current stage. Compact guides are the default; full API prose
is available explicitly. Reset delivery state when the transcript is compacted,
so a reference never points to a guide that has been removed from context.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, fields, is_dataclass
from importlib import resources
from typing import Any

from .prompt import _annotation, _format_parameters, _public_members, api_reference

MAX_RESPONSE_CHARS = 19_500
MAX_COMPACT_RESPONSE_CHARS = 9_000
_VERSION = "2"
_MODE = (
    "Current SlimAgent mode: motion_safety is enabled and gripper feedback "
    "is command_target. API documentation below also describes optional library "
    "modes; they are not enabled here. In this policy auto never falls back to a "
    "joint swing or substitutes a nearby pose, implicit half-turns are disabled, "
    "and gripper targets cannot measure holding or finger width."
)


@dataclass(frozen=True)
class _Skill:
    description: str
    methods: tuple[str, ...]
    results: tuple[str, ...]
    primitives: tuple[str, ...]


_SKILLS = {
    "perception": _Skill(
        "Identify/localize objects or supports, choose camera views, interpret SAM3 uncertainty.",
        ("image", "show", "camera_meta", "segment", "back_project", "locate"),
        ("ObjectSight", "Segment", "SeenPoint"), ("find", "relocalize"),
    ),
    "grasp": _Skill(
        "Approach, close and verify a grasp; choose top/side pose or recover a pending hold.",
        ("state", "move_to", "set_gripper"), ("Gripper",),
        ("approach_top", "descend_grasp", "close", "open", "lift", "holding"),
    ),
    "transport": _Skill(
        "Carry/place a held object in raise/translate/descend stages, then decide whether to release.",
        ("move_to", "set_gripper", "check_reachability"), ("Move",),
        ("goto", "lift", "place_at", "place_on", "open", "check_reachability"),
    ),
    "insertion": _Skill(
        "Align a held object with an opening and insert in observed small stages.",
        ("move_to", "back_project"), ("Move", "SeenPoint"), ("goto",),
    ),
    "handoff": _Skill(
        "Transfer an object between hands without releasing its supporting grasp prematurely.",
        ("move_to", "set_gripper"), ("Gripper",), ("goto", "close", "open", "holding"),
    ),
    "recovery": _Skill(
        "Respond to unreachable/partial/blocked moves, poor views, lost objects or final homing.",
        ("state", "move_to", "home", "sim_frames", "artifact", "check_reachability"),
        ("Move", "Home", "State", "ArmState"),
        ("goto", "home", "snapshot", "push_along", "check_reachability"),
    ),
}


def skill_catalog() -> str:
    """Only discovery metadata; no skill body or complete API reference."""

    return "\n".join([
        "Operation guides (read_skill is read-only; it does not move the robot):",
        *[f"- {name}: {skill.description}" for name, skill in _SKILLS.items()],
        "Read exactly one guide for the next operation, not the whole episode plan. "
        "Do not preload future stages or automatically read the remaining catalogue. "
        "Use detail='compact' (default); request detail='full' only when a specific API "
        "detail is missing. Repeated reads return references while that context remains; "
        "after context compaction, guides can be read again.",
    ])


def _primitive_reference(names: tuple[str, ...]) -> str:
    # Import the package's source API, not the episode's mutable sandbox copy.
    # No Skills object is constructed and no robot/primitive is called.
    from ..workspace_seed.primitives.api import Skills
    lines = ["Preferred primitive signatures (bind once: sk = primitives.bind(robo)):"]
    for name in names:
        member = getattr(Skills, name)
        signature = inspect.signature(member)
        result = _annotation(signature.return_annotation)
        lines.append(f"sk.{name}({', '.join(_format_parameters(signature))}) -> {result}")
    return "\n".join(lines)


# Compact guides keep the operational semantics that signatures alone cannot
# communicate. Full method prose remains available through detail='full'.
_METHOD_NOTES = {
    "camera_meta": "shape; intrinsic_matrix 3x3; extrinsic_matrix 4x4 camera-to-world, -z forward/+y up.",
    "back_project": "Use row, col from this camera's current image. surface='table' may be a fallback, not measured object height.",
    "locate": "RGB/SAM3 table-supported estimate only; inspect identity, geometry_quality, source and nullable center_xyz.",
    "segment": "A mask/score is a candidate match, not proof of identity, contact or holding.",
    "move_to": "XYZ metres; orientation degrees, None preserves it. KEEP retains grip. Check reached/blocked/partial/ik_error/stop_reason; no scene collision guarantee.",
    "set_gripper": "OPEN=-1, CLOSE=1; optional opening in (0,1] only with OPEN. Targets are not measured gaps; holding/width_m may be None.",
    "home": "Joint swing after an initial lift; preserves grip. Inspect clearance and reached; this is not a collision-free escape.",
    "state": "step=-1 is current; older state is historical. Positions metres, joints radians, pitch/yaw/roll degrees; gripper is a command target.",
    "sim_frames": "Recorded frames only; never treat replayed images as current observation.",
    "check_reachability": "Read-only strict IK/path/table preflight for up to 8 explicit candidates. No motion; success is not scene or held-object clearance.",
}
_COMMON = (
    "Primitives return Result: .status/.action_ok/.evidence/.data/.error; "
    "needs_verification is pending even when ok=False. Robot results use attributes. "
    "Unknown holding/geometry remains unknown. ToolError reports rejection/service failure; "
    "EpisodeFinished ends the episode. Command completion is not physical success."
)


def _compact_api(robot_cls: type, methods: tuple[str, ...], results: tuple[str, ...]) -> str:
    public = _public_members(robot_cls)
    lines = []
    for name in methods:
        member = public[name]
        if isinstance(member, property):
            head = f"robo.{name} (read-only)"
            doc = inspect.getdoc(member.fget) or ""
        else:
            sig = inspect.signature(member)
            head = f"robo.{name}({', '.join(_format_parameters(sig))})"
            ret = _annotation(sig.return_annotation)
            if ret:
                head += f" -> {ret}"
            doc = inspect.getdoc(member) or ""
        note = _METHOD_NOTES.get(name) or (doc.splitlines()[0] if doc else "")
        lines.append(head + ("\n  " + note if note else ""))
    available = {cls.__name__: cls for cls in getattr(robot_cls, "RESULT_TYPES", ())}
    for name in results:
        cls = available[name]
        if is_dataclass(cls):
            descriptions = [f"{f.name}: {_annotation(f.type)}" for f in fields(cls)]
            lines.append(f"{name} fields: " + "; ".join(descriptions))
            for attr, member in vars(cls).items():
                if not attr.startswith("_") and isinstance(member, property):
                    first = (inspect.getdoc(member.fget) or "").splitlines()
                    lines.append(f"{name}.{attr} (read-only): " + (first[0] if first else ""))
    return "\n".join(lines)


class SkillLibrary:
    """Per-context guide/API delivery state; never inspects the robot instance."""

    def __init__(self, robot_cls: type | None = None) -> None:
        self.robot_cls = robot_cls
        self._loaded: dict[tuple[str, str], dict[str, Any]] = {}
        self._api_loaded: dict[str, int] = {}

    def catalog(self) -> str:
        return skill_catalog()

    def reset(self) -> None:
        """Forget all delivery references after starting or compacting context."""
        self._loaded.clear()
        self._api_loaded.clear()

    def context_state(self) -> list[dict[str, str]]:
        """Metadata only, suitable for an archival context-compaction record."""
        return [
            {key: entry[key] for key in ("id", "detail", "sha256")}
            for entry in self._loaded.values()
        ]

    def _document(self, name: str, detail: str) -> tuple[dict[str, Any], dict[str, int]]:
        spec = _SKILLS[name]
        robot_cls = self.robot_cls
        if robot_cls is None:
            from .robots import get_adapter

            robot_cls = get_adapter("robodojo_xpl_rgb").robot_cls
        body = resources.files(__package__).joinpath("skills_data", f"{name}.md").read_text(
            encoding="utf-8"
        )
        level = 1 if detail == "compact" else 2
        delivered: dict[str, int] = {}
        reused: list[str] = []

        def needed(symbol: str, required: int) -> bool:
            if self._api_loaded.get(symbol, 0) >= required:
                reused.append(symbol)
                return False
            delivered[symbol] = required
            return True

        sections = [body.strip()]
        if needed("policy_mode", 2):
            sections.extend([_MODE, _COMMON])
        primitives = tuple(n for n in spec.primitives if needed("sk." + n, 2))
        if primitives:
            sections.append(_primitive_reference(primitives))
        methods = tuple(n for n in spec.methods if needed("robo." + n, level))
        results = tuple(n for n in spec.results if needed(n, level))
        if methods or results:
            sections.append(
                _compact_api(robot_cls, methods, results) if detail == "compact" else
                api_reference(robot_cls, methods=methods, result_types=results,
                              include_overview=False)
            )
        if reused:
            sections.append("Already present in this context: " + ", ".join(reused) + ".")
        content = "\n\n".join(sections)
        return {
            "id": name, "detail": detail,
            "version": _VERSION,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "content": content,
        }, delivered

    @staticmethod
    def _length(value: dict[str, Any]) -> int:
        return len(json.dumps(value, ensure_ascii=False, indent=2))

    def read(self, names: Any, *, detail: str = "compact") -> dict[str, Any]:
        """Deliver one current-stage guide; commit dedup state only after it fits."""

        if not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str):
            return {"error": "Choose exactly one skill for the current operation. "
                             "Do not preload the episode plan or queue other guides.",
                    "skills": []}
        name = names[0]
        if name not in _SKILLS:
            return {"error": "unknown skill ID; choose one from the catalogue", "skills": []}
        if detail not in ("compact", "full"):
            return {"error": "detail must be 'compact' or 'full'", "skills": []}
        response: dict[str, Any] = {
            "skills": [],
            "note": "Guides are reference material, not observations or evidence. "
                    "Apply this guide to the current operation; load another only when "
                    "the next operation needs it. Full API prose is available with detail='full'.",
        }
        previous = self._loaded.get((name, detail))
        if previous is None and detail == "compact":
            previous = self._loaded.get((name, "full"))
        if previous is not None:
            response["skills"] = [{**previous, "status": "already_loaded"}]
            return response
        try:
            document, delivered = self._document(name, detail)
        except Exception as exc:
            # No arbitrary file paths or loader exception contents enter the prompt.
            return {"error": f"skill {name} could not be loaded ({type(exc).__name__})",
                    "skills": []}
        response["skills"] = [{**document, "status": "loaded"}]
        limit = MAX_COMPACT_RESPONSE_CHARS if detail == "compact" else MAX_RESPONSE_CHARS
        if self._length(response) > limit:
            return {"error": "guide exceeds the response budget; no content was marked loaded",
                    "skills": []}
        self._loaded[(name, detail)] = {k: v for k, v in document.items() if k != "content"}
        self._api_loaded.update(delivered)
        return response
