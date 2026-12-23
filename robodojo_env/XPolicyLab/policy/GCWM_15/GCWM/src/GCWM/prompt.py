# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Model-facing prompt built from the live library.

The API reference is generated from the robot class's signatures and
docstrings (``inspect``), so the model always sees exactly the functions the
host will inject. The default robot is ``robodojo_xpl_rgb``. The operating
knowledge is a hand-written markdown file, the same for every task, for an agent that writes
code against the robot.
"""

from __future__ import annotations

import inspect
import json
import re
import textwrap
from dataclasses import dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from ._robot import RobotBase

_HOST_ONLY = frozenset({"ledger", "backend"})
_LINE = 88


def _annotation(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, type):
        return value.__name__
    return str(value).replace("typing.", "")


def _format_parameters(sig: inspect.Signature, *, compact: bool = False) -> list[str]:
    parts: list[str] = []
    seen_kw_only = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not seen_kw_only:
            parts.append("*")
            seen_kw_only = True
        text = name
        annotation = "" if compact else _annotation(param.annotation)
        if annotation:
            text += f": {annotation}"
        if param.default is not inspect.Parameter.empty:
            text += f" = {param.default!r}" if annotation else f"={param.default!r}"
        parts.append(text)
    return parts


def _doc(obj: Any, compact: bool) -> str:
    """Use the public summary in the prompt. Full docs remain available via inspect."""
    doc = inspect.getdoc(obj) or ""
    return doc.partition("\n\n")[0] if compact else doc


def _render_callable(owner: str, name: str, fn: Any, *, compact: bool) -> str:
    sig = inspect.signature(fn)
    params = _format_parameters(sig, compact=compact)
    # The v125 compact guide still requests an explicit exit plan (or None).
    # Keep its cached prefix stable while the full API exposes the omission default.
    if compact and name == "preview_transport" and "retreat=None" in params:
        params[params.index("retreat=None")] = "retreat"
    if compact and name == "held_tip" and "feature=None" in params:
        params.remove("feature=None")  # Optional reference selection is explained on demand.
    ret = _annotation(sig.return_annotation)
    suffix = f" -> {ret}" if ret else ""
    head = f"{owner}.{name}({', '.join(params)}){suffix}"
    if compact:
        return head
    if not compact and len(head) > _LINE:
        joined = ",\n    ".join(params)
        head = f"{owner}.{name}(\n    {joined},\n){suffix}"
    doc = _doc(fn, compact)
    return head + "\n" + textwrap.indent(doc, "    ") if doc else head


def _render_property(owner: str, name: str, prop: property, *, compact: bool) -> str:
    fn = prop.fget
    ret = ""
    if fn is not None:
        ret = _annotation(inspect.signature(fn).return_annotation)
    head = f"{owner}.{name}" + (f" -> {ret}" if ret else "") + "  (read-only attribute)"
    if compact:
        return head
    doc = _doc(fn, compact) if fn is not None else ""
    return head + ("\n" + textwrap.indent(doc, "    ") if doc else "")


def _render_result_type(cls: type, *, compact: bool) -> str:
    parts = []
    for item in fields(cls):
        parts.append(item.name if compact else f"{item.name}: {_annotation(item.type)}")
    head = f"class {cls.__name__}({', '.join(parts)})"
    if not compact and len(head) > _LINE:
        head = f"class {cls.__name__}(\n    " + ",\n    ".join(parts) + ",\n)"
    extra = []
    for name, member in vars(cls).items():
        if isinstance(member, property) and not name.startswith("_"):
            ret = _annotation(inspect.signature(member.fget).return_annotation)
            doc = _doc(member.fget, compact)
            extra.append(f"    .{name} -> {ret}: {doc}")
    doc = "" if compact else (inspect.getdoc(cls) or "")
    body = textwrap.indent(doc, "    ") if doc else ""
    return "\n".join(part for part in [head, body, *extra] if part)


def _public_members(robot_cls: type) -> dict[str, Any]:
    """Public methods and properties in definition order, base classes first.

    An override keeps the position of the member it overrides, so a robot
    that re-documents ``image`` for its own cameras does not reorder the
    reference.  ``RobotBase``'s configuration attributes never show, and
    neither do the members the robot declares absent (``ABSENT_MEMBERS``).
    """

    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    members: dict[str, Any] = {}
    for klass in reversed(robot_cls.__mro__):
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name in _HOST_ONLY or name in absent:
                continue
            if isinstance(member, property) or inspect.isfunction(member):
                members[name] = member
    return members


def _constants(robot_cls: type, var: str) -> list[str]:
    # Base-class configuration, ``RESULT_TYPES`` (rendered as the result-type
    # section below) and ``ClassVar``-annotated configuration are not
    # constants the policy needs.
    hidden = set(vars(RobotBase)) | {"RESULT_TYPES"}
    # A robot class may build on another robot's (the same robot on another host): what it
    # inherits from that one is as much its API as what it defines itself.
    lineage = [cls for cls in reversed(robot_cls.__mro__) if not issubclass(RobotBase, cls)]
    defined: dict[str, Any] = {}
    for cls in lineage:
        hidden |= {
            name
            for name, annotation in inspect.get_annotations(cls).items()
            if str(annotation).replace("typing.", "").startswith("ClassVar")
        }
        defined.update(vars(cls))
    return [
        f"{var}.{name} = {value!r}"
        for name, value in defined.items()
        if name.isupper() and not name.startswith("_") and name not in hidden
    ]


def _signatures(
    robot_cls: type, var: str, *, compact: bool, include_on_demand: bool = False
) -> dict[str, str]:
    signatures = {}
    for name, member in _public_members(robot_cls).items():
        if name == "solve_transport":
            continue  # Explained on demand in the transport feedback only.
        if name in {"handoff", "preview_home"}:
            continue  # Compatibility names used by saved cells.
        if compact and not include_on_demand and name in {
            "memory", "preview_transport", "preview_grasps", "preview_pick", "payload_world", "edges", "contours", "measure",
            "solve_moves", "run_moves", "measure_candidates",
        }:
            continue  # On-demand scene tools. Keep the shared system prefix stable.
        render = _render_property if isinstance(member, property) else _render_callable
        signatures[name] = render(var, name, member, compact=compact)
    return signatures


def _results(robot_cls: type, *, compact: bool) -> str:
    sep = "\n" if compact else "\n\n"
    result_types = tuple(getattr(robot_cls, "RESULT_TYPES", ()))
    results = [_render_result_type(cls, compact=compact) for cls in result_types if is_dataclass(cls)]
    # A robot without ``done`` never ends an episode as "terminated".
    absent = frozenset(getattr(robot_cls, "ABSENT_MEMBERS", ()))
    reasons = "truncated | timeout | cancelled"
    if "done" not in absent:
        reasons = "terminated | " + reasons
    return (
        "These Python attributes may be omitted from summaries. On failure, check `reason` when available.\n"
        + sep.join(results) + "\n\n"
        "Exceptions:\n"
        "    ToolError(RuntimeError) indicates rejection or service failure.\n"
        "    ValueError indicates an invalid argument. Check state before retrying.\n"
        "    EpisodeFinished(BaseException): the episode is over "
        f"({reasons}). Stop."
    )


def api_reference(
    robot_cls: type | None = None, *, var: str = "robo", compact: bool = False
) -> str:
    """Render the complete standalone reference for CLI and library callers."""
    if robot_cls is None:
        from .robots import get_adapter

        robot_cls = get_adapter("robodojo_xpl_rgb").robot_cls
    if compact:
        intro = "For details use `import inspect` and `print(inspect.getdoc(method_or_type))`."
    else:
        class_doc = inspect.getdoc(robot_cls) or ""
        intro = f"class {robot_cls.__name__}\n{textwrap.indent(class_doc, '    ')}"
    sections = [intro]
    constants = _constants(robot_cls, var)
    if constants:
        sections.append("Constants:\n" + "\n".join(f"    {c}" for c in constants))
    members = _signatures(robot_cls, var, compact=compact)
    skills = [members.pop(name) for name in ("hold", "transfer", "insert", "home") if name in members]
    if skills:
        sections.append("Executable skills:\n" + "\n".join(skills))
    sep = "\n" if compact else "\n\n"
    sections.append("Motion, sensing and state:\n" + sep.join(members.values()))
    sections.append(_results(robot_cls, compact=compact))
    return "\n\n".join(sections)


# Each method has a single reference entry, next to its use. Generate parameter
# lists from the same class as the CLI, including overrides and absent members.
_SECTION_APIS = {
    "## Observation API": ("", ("task", "state", "image", "show", "inspect_views", "sim_frames", "artifact")),
    "## Fixed camera intrinsics": ("", ("intrinsics", "camera_meta")),
    "## Measuring a scene": ("### Measurement API", (
        "segment", "locate", "back_project", "intersect_plane", "project",
        "check_projection", "triangulate", "approach_gap",
    )),
    "## Demo API": ("", ("demo",)),
    "## Scene objects": ("", ("objects", "observe")),
    "## Motion calls": ("### Motion API", ("move_to", "move_both", "set_gripper")),
    "## Contact views": ("### Contact API", ("contact_view", "contact_check")),
    "## Path checks": ("### Scene API", ("scene", "protect", "unprotect", "payload", "clear_payload")),
    "### Preview API": ("", ("preview_focus", "preview_history", "preview_both", "preview_routes", "preview_layouts")),
    "## Motion rules": ("", ("wait",)),
    "### Grasp": ("", ("grasp_check",)),
    "### Hold": ("", ("hold",)),
    "### Transfer": ("", ("transfer",)),
    "### Insert": ("", ("held_tip", "insert")),
    "### Home": ("", ("home",)),
}


def with_robot_details(guide: str, robot_cls: type, knowledge: str) -> str:
    """Attach robot-specific notes and live signatures to the fixed guide only."""
    headings = re.compile(r"(?m)(?=^#{1,3} )")
    notes = {}
    for block in headings.split(knowledge.strip()):
        title, _, body = block.partition("\n")
        if not block or title == "# Operating knowledge":
            continue
        if title in notes:
            raise ValueError(f"Duplicate robot notes for {title!r}")
        notes[title] = textwrap.dedent(body).strip()

    members = _signatures(robot_cls, "robo", compact=True)

    def entry(name: str) -> str:
        # A method heading supplies only usage notes. Its live signature is
        # shared with the CLI, so defaults and return types cannot diverge.
        signature = members.pop(name)
        detail = notes.pop(f"### robo.{name}", "")
        return signature + "\n" + textwrap.indent(detail, "  ") if detail else signature

    sections = []
    for block in headings.split(guide):
        title = block.partition("\n")[0]
        sections.append(block.strip())
        if title in notes:
            sections.append(notes.pop(title))
        if title == "# Controls and observations":
            sections.append("\n".join(_constants(robot_cls, "robo")))
        if title in _SECTION_APIS:
            label, names = _SECTION_APIS[title]
            lines = [entry(name) for name in names if name in members]
            if lines:
                separator = "\n\n" if any("\n" in line for line in lines) else "\n"
                sections.extend((label, separator.join(lines)))

    if members:
        # Keep new adapter methods discoverable until assigned to a section.
        sections.extend(("## Additional robot methods", "\n".join(entry(name) for name in list(members))))
    if notes:
        raise ValueError(f"Unmatched robot notes: {list(notes)}")
    sections.extend(("# Class definitions and exceptions", _results(robot_cls, compact=True)))
    return "\n\n".join(part for part in sections if part)


def knowledge_text(name: str = "robodojo_xpl_rgb") -> str:
    """Return the packaged operating-knowledge markdown (``knowledge/<name>.md``) for a backend."""

    path = resources.files("GCWM").joinpath(f"knowledge/{name}.md")
    return path.read_text(encoding="utf-8")


@dataclass
class TaskCard:
    """What the policy author is told about one evaluation cell.

    Everything here is what the robot's own first ``view_env_state`` shows, plus the
    task's official description; nothing privileged such as object poses is included.
    """

    suite: str
    task: int | str
    seed: int
    task_language: str
    object_names: list[str]
    images: dict[str, str] = field(default_factory=dict)
    max_env_steps: int = 10000  # Host metadata only. May be a nominal fallback.
    #: Which robot the card describes (one of :data:`GCWM.robots.ROBOTS`).
    robot: str = "robodojo_xpl_rgb"
    #: Robot-specific initial facts such as both arms' opening poses.
    facts: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path: str | Path) -> TaskCard:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def render(self) -> str:
        """The card as the agent reads it: robot, facts, images, then the task description.

        The description is the benchmark's text as it came (for RoboDojo the official Detail
        Description, :func:`GCWM.hosts.robodojo_native.instruction_of`). Its internal
        line breaks and quotes are preserved.

        The task's identity and its seed (the layout) stay out: RoboDojo's
        Agent Track allows no task-conditioned text but the official task
        description (rule sections 1 and 6).  ``task`` and ``seed`` remain on
        the card for the episode's records.
        """

        lines = ["# Task card"]
        if self.suite:
            lines.append(f"- variant: {self.suite}")
        if self.object_names:
            lines.append(f"- objects named by the benchmark: {', '.join(self.object_names)}")
        for key, value in self.facts.items():
            # Older saved cards also put the nominal limit in facts.
            if key in {"native action budget", "simulator step budget"}:
                continue
            lines.append(f"- {key}: {value}")
        if self.images:
            lines.append(
                f"- Opening overview, step 0. Available cameras: {', '.join(self.images)}. "
                "Use `robo.show(camera, step=0)` to inspect an original."
            )
        lines.extend(["", "## Task", "", self.task_language.strip()])
        return "\n".join(lines)


__all__ = [
    "TaskCard",
    "api_reference",
    "knowledge_text",
]
