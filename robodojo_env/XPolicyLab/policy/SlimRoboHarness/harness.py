"""Code-as-harness scaffolding for SlimRoboHarness.

Implements the survey view of *code as agent harness*: episode-local, executable,
inspectable, and stateful artifacts that mediate planning, memory, and verification.
All artifacts are created at test time inside the episode workspace and never reused
across episodes.
"""

from __future__ import annotations

import importlib
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

#: Files seeded into the agent's sandbox workspace before the first model turn.
HARNESS_PACKAGE = "harness"
HARNESS_FILES: dict[str, str] = {
    f"{HARNESS_PACKAGE}/events.py": textwrap.dedent(
        '''\
        """Synchronous milestone events bound to the episode's host recorder."""

        from __future__ import annotations

        import json
        from pathlib import Path

        _sink = None


        def bind(callback) -> None:
            global _sink
            _sink = callback


        def plan_snapshot() -> dict:
            try:
                value = json.loads((Path("harness") / "plan.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            return value if isinstance(value, dict) else {}


        def emit(kind: str, payload: dict):
            if _sink is None:
                return None
            try:
                return _sink(kind, payload)
            except Exception as exc:
                # Evidence capture must not undo an already recorded verification.
                return {"capture_error": f"{type(exc).__name__}: {exc}"}
        '''
    ),
    f"{HARNESS_PACKAGE}/__init__.py": textwrap.dedent(
        '''\
        """Episode-local code harness: plan, memory, verify.

        Import with ``import harness``.  All state lives as files under
        ``harness/`` in the workspace so later cells can read, revise, and
        verify progress through executable artifacts rather than latent text.
        """

        from .ledger import Ledger
        from .memory import Memory
        from .plan import Plan
        from .verify import Verify

        __all__ = ["Plan", "Memory", "Verify", "Ledger"]
        '''
    ),
    f"{HARNESS_PACKAGE}/plan.py": textwrap.dedent(
        '''\
        """Executable plan artifact (Plan-Execute-Verify)."""

        from __future__ import annotations

        import json
        from pathlib import Path

        from .events import emit

        _PATH = Path("harness") / "plan.json"


        class Plan:
            """Structured milestones the agent revises through the episode."""

            def __init__(self, path: Path | None = None) -> None:
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self._write({"goal": "", "milestones": [], "next": None, "notes": []})

            def _read(self) -> dict:
                return json.loads(self.path.read_text(encoding="utf-8"))

            def _write(self, data: dict) -> None:
                self.path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\\n",
                    encoding="utf-8",
                )

            def set_goal(self, goal: str) -> dict:
                data = self._read()
                data["goal"] = str(goal)
                self._write(data)
                return data

            def add_milestone(
                self,
                name: str,
                *,
                target: str = "",
                evidence: str = "",
                status: str = "not_started",
            ) -> dict:
                data = self._read()
                data["milestones"].append(
                    {
                        "name": str(name),
                        "target": str(target),
                        "evidence": str(evidence),
                        "status": str(status),
                    }
                )
                if data.get("next") is None:
                    data["next"] = str(name)
                self._write(data)
                return data

            def mark(self, name: str, status: str, *, note: str = "") -> dict:
                data = self._read()
                for item in data["milestones"]:
                    if item["name"] == name:
                        item["status"] = str(status)
                        if note:
                            item["last_note"] = str(note)
                        break
                else:
                    raise KeyError(f"unknown milestone: {name!r}")
                self._write(data)
                if str(status).lower() in {"confirmed", "failed", "blocked"}:
                    checkpoint = emit("plan.mark", {
                        "plan": data,
                        "milestone": dict(item),
                        "goal": data.get("goal", ""),
                        "name": str(name),
                        "status": str(status),
                        "target": item.get("target", ""),
                        "evidence": item.get("evidence", ""),
                        "note": str(note),
                    })
                    if checkpoint is not None:
                        data["checkpoint"] = checkpoint
                return data

            def set_next(self, name: str | None) -> dict:
                data = self._read()
                data["next"] = name
                self._write(data)
                return data

            def note(self, text: str) -> dict:
                data = self._read()
                data.setdefault("notes", []).append(str(text))
                self._write(data)
                return data

            def show(self) -> dict:
                return self._read()
        '''
    ),
    f"{HARNESS_PACKAGE}/memory.py": textwrap.dedent(
        '''\
        """Episode-local memory artifact for reusable notes and helpers."""

        from __future__ import annotations

        import json
        from pathlib import Path

        _PATH = Path("harness") / "memory.json"


        class Memory:
            """Short-lived notes and skills for *this episode only*."""

            def __init__(self, path: Path | None = None) -> None:
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self._write({"facts": [], "skills": [], "failures": []})

            def _read(self) -> dict:
                return json.loads(self.path.read_text(encoding="utf-8"))

            def _write(self, data: dict) -> None:
                self.path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\\n",
                    encoding="utf-8",
                )

            def remember_fact(self, fact: str) -> dict:
                data = self._read()
                data["facts"].append(str(fact))
                self._write(data)
                return data

            def remember_skill(self, name: str, how: str) -> dict:
                data = self._read()
                data["skills"].append({"name": str(name), "how": str(how)})
                self._write(data)
                return data

            def remember_failure(self, what: str, fix: str = "") -> dict:
                data = self._read()
                data["failures"].append({"what": str(what), "fix": str(fix)})
                self._write(data)
                return data

            def show(self) -> dict:
                return self._read()
        '''
    ),
    f"{HARNESS_PACKAGE}/verify.py": textwrap.dedent(
        '''\
        """Verification artifact: record evidence after each action phase."""

        from __future__ import annotations

        import json
        from pathlib import Path

        from .events import emit, plan_snapshot

        _PATH = Path("harness") / "verify.jsonl"


        class Verify:
            """Append-only evidence log used by the Plan-Execute-Verify loop."""

            def __init__(self, path: Path | None = None) -> None:
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self.path.write_text("", encoding="utf-8")

            def check(
                self,
                milestone: str,
                *,
                ok: bool,
                evidence: str,
                observation: str = "",
            ) -> dict:
                """Record an explicit evidence-based milestone verdict, not command success."""
                if not isinstance(ok, bool):
                    raise TypeError("ok must be a verified bool; use check_result for pending outcomes")
                record = {
                    "milestone": str(milestone),
                    "ok": ok,
                    "evidence": str(evidence),
                    "observation": str(observation),
                }
                return self._append(record, capture=True)

            def check_result(self, milestone: str, result, *, observation: str = "") -> dict:
                """Log primitive progress without turning command success into a milestone verdict.

                Use the returned ``plan_status`` with Plan.mark. Confirm completion
                separately with check(ok=True, ...) after inspecting the evidence.
                """
                status = result.status
                if status not in {"passed", "failed", "needs_verification"}:
                    raise ValueError(f"invalid primitive result status: {status!r}")
                pending = status == "needs_verification"
                record = {
                    "milestone": str(milestone),
                    "kind": "primitive_result",
                    "primitive": str(result.primitive),
                    "status": status,
                    "ok": None if pending else status == "passed",
                    "action_ok": result.action_ok,
                    "plan_status": "failed" if status == "failed" else "in_progress",
                    "evidence": str(result.evidence),
                    "observation": str(observation or result.observation),
                    "error": result.error,
                }
                return self._append(record, capture=status == "failed")

            def _append(self, record: dict, *, capture: bool) -> dict:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
                if capture:
                    checkpoint = emit("verify.check", {
                        "record": dict(record), "plan": plan_snapshot(),
                    })
                    if checkpoint is not None:
                        record["checkpoint"] = checkpoint
                return record

            def recent(self, n: int = 5) -> list:
                lines = [
                    line
                    for line in self.path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                return [json.loads(line) for line in lines[-max(0, int(n)) :]]
        '''
    ),
    f"{HARNESS_PACKAGE}/ledger.py": textwrap.dedent(
        '''\
        """Episode-local scene ledger: coordinates and checkpoints kept as text.

        Images leave the model's context as a run grows; lines printed into a cell
        stay.  Record measured object positions and arm poses here, print
        ``summary()`` after each milestone, and check stacking with ``aligned()``.
        """

        from __future__ import annotations

        import json
        import math
        from pathlib import Path
        from typing import Any

        _PATH = Path("harness") / "ledger.json"
        ALIGN_XY_M = 0.015  # the benchmark's stacking tolerance


        def _arm_fields(state: Any, arm: str) -> dict:
            handle = state.arm(arm)
            tcp = [round(float(v), 4) for v in handle.tcp_pos]
            return {
                "tcp": tcp,
                "gripper": round(float(handle.gripper), 3),
                "gripper_feedback_source": getattr(handle, "gripper_feedback_source", "unspecified"),
            }


        class Ledger:
            """Object estimates and arm checkpoints for *this episode only*."""

            def __init__(self, path: Path | None = None) -> None:
                self.path = Path(path) if path is not None else _PATH
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if not self.path.exists():
                    self._write({"objects": {}, "checkpoints": []})

            def _read(self) -> dict:
                return json.loads(self.path.read_text(encoding="utf-8"))

            def _write(self, data: dict) -> None:
                self.path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\\n",
                    encoding="utf-8",
                )

            def set_object(
                self,
                name: str,
                xyz: Any,
                *,
                source: str = "",
                step: Any = None,
                note: str = "",
            ) -> dict:
                """Record a world-frame estimate (metres) for a named object."""
                point = [round(float(v), 4) for v in xyz]
                if len(point) != 3:
                    raise ValueError("xyz needs exactly three values")
                data = self._read()
                data["objects"][str(name)] = {
                    "xyz": point,
                    "source": str(source),
                    "step": step,
                    "note": str(note),
                }
                self._write(data)
                return data["objects"][str(name)]

            def forget_object(self, name: str) -> None:
                data = self._read()
                data["objects"].pop(str(name), None)
                self._write(data)

            def checkpoint(
                self,
                name: str,
                state: Any,
                *,
                arms: tuple = ("left", "right"),
                note: str = "",
            ) -> dict:
                """Record arm poses and source-labelled gripper values, plus object estimates."""
                data = self._read()
                record = {
                    "name": str(name),
                    "step": getattr(state, "step", None),
                    "arms": {arm: _arm_fields(state, arm) for arm in arms},
                    "objects": {key: value["xyz"] for key, value in data["objects"].items()},
                    "note": str(note),
                }
                data["checkpoints"].append(record)
                self._write(data)
                return record

            def aligned(self, upper: str, lower: str, *, xy_threshold: float = ALIGN_XY_M) -> dict:
                """Is ``upper`` stacked over ``lower`` within ``xy_threshold`` metres?"""
                data = self._read()
                for name in (upper, lower):
                    if name not in data["objects"]:
                        raise KeyError(f"no estimate recorded for {name!r}")
                top = data["objects"][upper]["xyz"]
                base = data["objects"][lower]["xyz"]
                dxy = math.hypot(top[0] - base[0], top[1] - base[1])
                return {
                    "upper": str(upper),
                    "lower": str(lower),
                    "dxy_m": round(dxy, 4),
                    "dz_m": round(top[2] - base[2], 4),
                    "threshold_m": float(xy_threshold),
                    "ok": dxy <= xy_threshold,
                }

            def summary(self) -> str:
                """Short text to print after a milestone; printed text stays in context."""
                data = self._read()
                lines = ["LEDGER objects:"]
                for name, item in sorted(data["objects"].items()):
                    x, y, z = item["xyz"]
                    lines.append(
                        f"  {name}: x={x:.3f} y={y:.3f} z={z:.3f} "
                        f"({item['source'] or 'unknown source'}, step {item['step']})"
                    )
                if data["checkpoints"]:
                    last = data["checkpoints"][-1]
                    lines.append(f"LEDGER last checkpoint: {last['name']} at step {last['step']}")
                    for arm, fields in sorted(last["arms"].items()):
                        source = fields.get("gripper_feedback_source", "unspecified")
                        lines.append(
                            f"  {arm}: tcp={fields['tcp']} gripper={fields['gripper']} "
                            f"(feedback_source={source})"
                        )
                return "\\n".join(lines)

            def show(self) -> dict:
                return self._read()
        '''
    ),
}


PRIMITIVES_CONTRACT = textwrap.dedent(
    """\
    # Embodied Primitives (preferred action syntax)

    An episode-local package `primitives` wraps the low-level `robo` API as
    task-agnostic skills. Bind once, then prefer staged primitives over raw
    `robo.move_to` / `robo.set_gripper` for ordinary pick-place work:

    ```python
    import harness, primitives
    plan, verify = harness.Plan(), harness.Verify()
    plan.add_milestone("grasp", target="the red cube held", evidence="object follows fingers")
    sk = primitives.bind(robo)

    obj = sk.find("the red cube")                 # perceive → Result
    sk.approach_top("right", obj)                 # accepts find Result; INSPECT
    sk.descend_grasp("right", obj)                # descend; INSPECT alignment
    grip = sk.close("right")                      # command completion is not proof of holding
    progress = verify.check_result("grasp", grip)
    plan.mark("grasp", progress["plan_status"], note=progress["evidence"])
    # End this cell. Inspect current images before choosing the next action.
    ```


    Primitive catalogue (all return `Result` with `ok`, `status`, `action_ok`,
    `evidence`, `data` and `error`):

    | Primitive | Role |
    | --- | --- |
    | `find(query)` / `relocalize(query, arm)` | perceive / wrist re-measure |
    | `goto(arm, xyz, ...)` | atomic move |
    | `approach_top(arm, obj)` | move above object, pitch=90 |
    | `descend_grasp(arm, obj)` | descend to grasp height (no close) |
    | `close(arm)` / `open(arm)` | gripper |
    | `lift(arm, dz=...)` | lift while keeping hold |
    | `place_at(arm, xyz)` / `place_on(arm, support)` | carry and descend (no open) |
    | `push_along(arm, start, end)` | contact push |
    | `home(arm=\"both\")` | return to start pose |
    | `holding(arm)` / `snapshot()` | readonly evidence helpers |

    Grammar rules:
    - Keep observe → approach → descend → close → lift → place → open → home
      in **separate cells** whenever the next action depends on new evidence.
    - After each motion-bearing primitive, use `verify.check_result(milestone, result)`
      and its `plan_status` for `plan.mark(...)`. A passed primitive means that
      primitive's own check passed, not that the whole milestone is confirmed.
    - `status="needs_verification"` is pending, not failed. `ok=False` in that
      case is a conservative guard; `action_ok=True` only means the command completed.
      Do not pass that `ok` to `verify.check` as a physical verdict. `require()`
      blocks unverified outcomes as well as failures.
    - Composites like `place_on` still do **not** open the gripper; release is
      always an explicit `open` cell.
    - Low-level `robo.*` remains available for unusual motions; prefer primitives
      for the common path.
    - Primitives are general skills, not task recipes: choose arguments from the
      current official description and live observations only.

    Gripper feedback in this SlimRoboHarness episode:
    - Official XPolicyLab gripper observations are control targets. With
      `feedback_source="command_target"`, raw `Gripper.opening` and
      `state().arm(arm).gripper` are reported targets, not measured finger openings.
      Zero does not prove an empty grasp; a nonzero value does not prove a hold.
    - `holding=None`, `grasp_status="unknown"`, and `width_m=None` express missing
      physical evidence. `close`, `open`, and `holding` return `needs_verification`.
      Unknown or unavailable sources must also stay unverified.
    - Use current permitted images and object motion to verify the outcome.
      SAM3 detection/segmentation can locate an object, but is not contact or holding
      proof. Keep gripper commands while gathering evidence; do not reopen a gripper
      or release supporting fingers solely because of a zero target or pending result.
      During a handoff, uncertainty is a reason to inspect before releasing support.
    - Raw `robo.*`, snapshots and the ledger carry the same source semantics.
    """
)


HARNESS_CONTRACT = textwrap.dedent(
    """\
    # Code as Agent Harness

    You are SlimRoboHarness. Code is not only the action you emit — it is the harness
    that keeps reasoning, acting, and environment state executable, inspectable,
    and stateful across cells.

    An episode-local Python package `harness` is already in your workspace:

    ```python
    import harness
    import primitives

    plan = harness.Plan()
    memory = harness.Memory()
    verify = harness.Verify()
    ledger = harness.Ledger()
    sk = primitives.bind(robo)
    ```

    Follow a closed Plan-Execute-Verify loop using these artifacts:

    1. **Plan (first `python` cell, before any motion).**
       - `plan.set_goal(...)` from the official task description and current images.
       - Add ordered milestones with `plan.add_milestone(name, target=..., evidence=...)`.
       - Each milestone needs observable evidence of completion (images / gripper /
         robot state). A successful command alone is not evidence.
       - Call `plan.show()` so later cells can reload the same plan from disk.
       - Bind primitives once: `sk = primitives.bind(robo)`.

    2. **Execute (bounded action phase).**
       - Advance only the plan's current `next` milestone.
       - Call `plan.set_next(name)` before working on a different milestone so
         perception recorded before a move stays associated with the right goal.
       - Prefer `primitives` staged skills (find / approach_top / descend_grasp /
         close / lift / place_on / open / home).
       - Keep observe → approach → confirm → irreversible-action in separate cells.

    3. **Verify (after every motion-bearing cell).**
       - Inspect returned images and state.
       - Log primitive progress with `progress = verify.check_result(milestone, result)`
         and `plan.mark(milestone, progress["plan_status"], note=progress["evidence"])`.
         Passed commands and pending evidence keep the milestone `in_progress`.
       - After inspecting evidence for the actual milestone target, explicitly use
         `verify.check(milestone, ok=True_or_False, evidence=..., observation=...)`,
         then `plan.mark(milestone, "confirmed"|"failed"|"blocked", note=...)`.
         If the evidence is still uncertain, keep `in_progress` and gather evidence.
       - `verify.check(...)` and confirmed/failed/blocked `plan.mark(...)` capture
         the current head-camera image immediately, even if the same cell later moves.
         The return value's `checkpoint` identifies that evidence. These are your
         self-checks, not the simulator's final success verdict.
       - Record checks when a phase is confirmed or fails;
         `in_progress` does not create a checkpoint.
       - Checkpoints include actual SAM3 evidence when it exists. `same_image` is
         a head detection on that exact step/image; `same_native_step_other_camera`
         means another camera within the same native primitive stage, not proof of the
         same observation. Earlier evidence is labelled separately. `not_run` means
         no SAM3 call was recorded, not success.
         Capture does not trigger an extra SAM3 call. Read `harness/checkpoints.jsonl`
         to recover the structured evidence and its source references.
       - On an actual failure: `memory.remember_failure(...)`, recover, then continue.
         `needs_verification` alone is not a failure or a reason to open/retry a grasp.
       - On useful reusable procedure: `memory.remember_skill(name, how=...)`.

    4. **Finish.**
       - Call `finish` only after the final milestone is confirmed by evidence, or
         when stuck after recovery attempts. Summarize remaining uncertainty.

    5. **Ledger (coordinates, not only pictures).**
       - Images leave your context as the run grows; numbers printed into a cell stay.
       - After each confirmed milestone, record object positions with
         `ledger.set_object(name, xyz, source=..., step=...)` and the arm state with
         `ledger.checkpoint(milestone, robo.state(), note=...)`, then print `ledger.summary()`.
       - Before stacking, check alignment numerically with `ledger.aligned(upper, lower)`.
       - Ledger values are estimates with error, not ground truth; confirm them with images.

    Harness rules:
    - Treat `harness/plan.json`, `harness/memory.json`, and `harness/verify.jsonl`
      as the source of truth across cells — reload with `Plan().show()` /
      `Memory().show()` / `Verify().recent()` / `Ledger().show()` when needed.
    - Do not invent task-specific recipes prepared before this episode. Build the
      plan from the current official description and live observations only.
    - Do not reuse notes from other episodes; this workspace is episode-local.
    """
)


def _package_dir() -> Path:
    return Path(__file__).resolve().parent


def _copy_tree(src: Path, dst: Path, prefix: str) -> list[str]:
    written: list[str] = []
    if not src.is_dir():
        return written
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "__pycache__" or path.suffix == ".pyc":
            continue
        rel = path.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        written.append(f"{prefix}/{rel.as_posix()}")
    return written


def seed_workspace(workspace: Path) -> list[str]:
    """Write harness + primitives packages into ``workspace``."""

    root = Path(workspace)
    written: list[str] = []
    for relative, source in HARNESS_FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        written.append(relative.replace("\\", "/"))

    seed_root = _package_dir() / "workspace_seed"
    written.extend(_copy_tree(seed_root / "primitives", root / "primitives", "primitives"))

    marker = {
        "system": "slimroboharness",
        "harness": "plan-execute-verify",
        "primitives": "embodied-skills-v1",
        "files": written,
    }
    (root / HARNESS_PACKAGE / "meta.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    written.append(f"{HARNESS_PACKAGE}/meta.json")
    (root / "primitives" / "meta.json").write_text(
        json.dumps(
            {
                "system": "slimroboharness",
                "primitives": "embodied-skills-v1",
                "api": [
                    "find",
                    "relocalize",
                    "goto",
                    "approach_top",
                    "descend_grasp",
                    "close",
                    "open",
                    "lift",
                    "place_at",
                    "place_on",
                    "push_along",
                    "home",
                    "holding",
                    "snapshot",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append("primitives/meta.json")
    return written


#: Packages ``seed_workspace`` writes into the episode workspace.
SEEDED_PACKAGES = ("harness", "primitives")


def _drop_seeded_modules() -> None:
    for name in SEEDED_PACKAGES:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def expose_seeded_packages(workspace: Path) -> None:
    """Make the seeded packages importable from inside the policy sandbox.

    The sandbox's import guard accepts workspace modules, but the interpreter
    only finds them when the workspace is on ``sys.path``.  The workspace is
    appended, not prepended, so installed and standard-library modules keep
    priority.  Modules left over from an earlier episode are dropped so each
    episode imports its own copy.
    """

    _drop_seeded_modules()
    root = str(Path(workspace).resolve())
    if root not in sys.path:
        sys.path.append(root)
    importlib.invalidate_caches()


def release_seeded_packages(workspace: Path) -> None:
    """Undo ``expose_seeded_packages`` once the episode has finished."""

    root = str(Path(workspace).resolve())
    while root in sys.path:
        sys.path.remove(root)
    _drop_seeded_modules()


def build_slimroboharness_prompt(base_prompt: str) -> str:
    """Prepend harness + primitives contracts to the standard robot prompt."""

    return (
        "\n\n".join(
            [
                HARNESS_CONTRACT.strip(),
                PRIMITIVES_CONTRACT.strip(),
                base_prompt.strip(),
            ]
        )
        + "\n"
    )


def harness_result_fields(written: list[str]) -> dict[str, Any]:
    """Extra fields recorded into ``result.json`` for SlimRoboHarness episodes."""

    return {
        "system": "slimroboharness",
        "harness": {
            "paradigm": "code-as-agent-harness",
            "loop": "plan-execute-verify",
            "primitives": "embodied-skills-v1",
            "seeded_files": list(written),
        },
    }
