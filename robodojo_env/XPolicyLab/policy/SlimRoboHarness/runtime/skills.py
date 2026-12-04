"""Read-only operation guides for one model conversation.

Names select packaged resources, never filesystem paths. A complete guide is
delivered once per content hash; references are safe because phase one retains
all text messages. Reset the library when starting a fresh transcript.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from importlib import resources
from typing import Any

from .prompt import api_reference

MAX_RESPONSE_CHARS = 18_000
_VERSION = "1"
_MODE = (
    "Current SlimRoboHarness mode: motion_safety is enabled and gripper feedback "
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
        ("move_to", "set_gripper"), ("Move",),
        ("goto", "lift", "place_at", "place_on", "open"),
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
        ("state", "move_to", "home", "sim_frames", "artifact"),
        ("Move", "Home", "State", "ArmState"), ("goto", "home", "snapshot", "push_along"),
    ),
}


def skill_catalog() -> str:
    """Only discovery metadata; no skill body or complete API reference."""

    return "\n".join([
        "Operation guides (read_skill is read-only; it does not move the robot):",
        *[f"- {name}: {skill.description}" for name, skill in _SKILLS.items()],
        "Read the relevant guide before first use. You may request several names; "
        "retry any deferred names separately. Loaded content remains in this conversation; "
        "repeated reads return a reference, not another copy.",
    ])


def _primitive_reference(names: tuple[str, ...]) -> str:
    # Import the package's source API, not the episode's mutable sandbox copy.
    # No Skills object is constructed and no robot/primitive is called.
    from ..workspace_seed.primitives.api import Skills
    from .prompt import _annotation, _format_parameters

    lines = ["Preferred primitive signatures (bind once: sk = primitives.bind(robo)):"]
    for name in names:
        member = getattr(Skills, name)
        signature = inspect.signature(member)
        result = _annotation(signature.return_annotation)
        lines.append(f"sk.{name}({', '.join(_format_parameters(signature))}) -> {result}")
    lines.append(
        "Primitives return Result: access .status/.action_ok/.evidence/.data/.error. "
        "needs_verification is pending even when ok=False; command completion is not a physical verdict."
    )
    return "\n".join(lines)


class SkillLibrary:
    """Per-transcript delivery state; the robot type is used only for inspection."""

    def __init__(self, robot_cls: type | None = None) -> None:
        self.robot_cls = robot_cls
        self._loaded: dict[str, str] = {}

    def catalog(self) -> str:
        return skill_catalog()

    def reset(self) -> None:
        """A new transcript needs its own copies of previously delivered guides."""
        self._loaded.clear()

    def _document(self, name: str) -> dict[str, str]:
        spec = _SKILLS[name]
        body = resources.files(__package__).joinpath("skills_data", f"{name}.md").read_text(
            encoding="utf-8"
        )
        content = "\n\n".join([
            body.strip(), _MODE, _primitive_reference(spec.primitives),
            api_reference(self.robot_cls, methods=spec.methods, result_types=spec.results,
                          include_overview=False),
        ])
        return {
            "id": name,
            "version": _VERSION,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "content": content,
        }

    @staticmethod
    def _length(value: dict[str, Any]) -> int:
        return len(json.dumps(value, ensure_ascii=False, indent=2))

    def read(self, names: Any) -> dict[str, Any]:
        """Return complete guides, bounded before recording any as delivered."""

        if (not isinstance(names, list) or not names or len(names) > len(_SKILLS)
                or any(not isinstance(name, str) for name in names)):
            return {"error": "names must be a non-empty list of at most six skill IDs",
                    "skills": [], "deferred": []}
        # Reject the entire request before reading a resource or changing state.
        if any(name not in _SKILLS for name in names):
            return {"error": "unknown skill ID; choose a name from the skill catalogue",
                    "skills": [], "deferred": []}
        names = list(dict.fromkeys(names))
        response: dict[str, Any] = {
            "skills": [], "deferred": [],
            "note": "Guides are reference material, not observations or evidence. "
                    "Deferred guides were not loaded; request them separately.",
        }
        delivered: dict[str, str] = {}
        for index, name in enumerate(names):
            try:
                document = self._document(name)
            except Exception as exc:
                # Do not expose arbitrary loader paths or exception contents to the model.
                response["error"] = f"skill {name} could not be loaded ({type(exc).__name__})"
                response["deferred"].extend(names[index:])
                break
            if self._loaded.get(name) == document["sha256"]:
                entry = {key: value for key, value in document.items() if key != "content"}
                entry["status"] = "already_loaded"
            else:
                entry = {**document, "status": "loaded"}
            candidate = {**response, "skills": [*response["skills"], entry],
                         "deferred": [*response["deferred"], *names[index + 1:]]}
            if self._length(candidate) > MAX_RESPONSE_CHARS:
                response["deferred"].append(name)
                continue
            response["skills"].append(entry)
            delivered[name] = document["sha256"]
        if not response["skills"] and response["deferred"] and "error" not in response:
            response["error"] = "requested guide exceeds the response budget; no content was marked loaded"
        # The small error/deferred metadata is also bounded; no partial docs ever escape.
        if self._length(response) > MAX_RESPONSE_CHARS:
            return {"error": "skill response exceeds the response budget",
                    "skills": [], "deferred": names}
        self._loaded.update(delivered)
        return response
