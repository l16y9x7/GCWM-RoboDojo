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

    Bind `sk = primitives.bind(robo)` once. Prefer these task-agnostic primitives;
    low-level `robo.*` remains available. Read the matching skill guide before
    first use for parameters, geometry, staged execution and recovery details.

    | Primitive | Purpose |
    | --- | --- |
    | `find(query)` / `relocalize(query, arm)` | locate / wrist re-measure |
    | `goto(arm, xyz, ...)` | one pose move |
    | `approach_top(arm, obj)` / `descend_grasp(arm, obj)` | approach / descend; neither closes |
    | `close(arm)` / `open(arm)` | explicit gripper command |
    | `lift(arm, dz=...)` | vertical line; retain orientation and gripper command |
    | `place_at(arm, xyz, stage=...)` / `place_on(arm, support, stage=...)` | one transport stage; never opens |
    | `push_along(arm, start, end, stage=...)` | one explicit approach/prepare/push stage |
    | `home(arm="both")` | return to initial joints; check clearance |
    | `holding(arm)` / `snapshot()` | read-only evidence helpers |

    Each returns a `Result` with attributes `ok`, `status`, `action_ok`,
    `evidence`, `data` and `error`.
    `status="needs_verification"` is pending with conservative `ok=False`;
    `action_ok=True` means a command completed, not that grasp/placement succeeded.
    `require()` rejects pending outcomes as well as failures. Do not use pending
    `ok` as the physical verdict for `verify.check`.

    `approach_top`/`descend_grasp` accept a find Result, locate object or xyz;
    `place_on` requires support `center_xyz` and `top_z` (directly or in a Result).
    Transport calls perform only `raise` (default), `translate`, or `descend`.
    Reuse the target and returned `data["transit_z"]`; inspect each completed stage
    before choosing the next. Rotation and release require separate explicit calls.
    A failed or partial stage does not authorize advancing.

    `push_along` requires an explicit `stage`: approach, inspect, prepare, inspect,
    then push. Reuse the bound `sk` and the same route arguments. Each call does
    one action; changed start/orientation/grip requires inspection and re-approach.
    Read the recovery guide for its full contract.

    After a single motion primitive, record progress in that same cell, then stop:

    ```python
    r = sk.close(arm)  # only after approach/alignment were inspected in earlier calls
    progress = verify.check_result(milestone, r)
    plan.mark(milestone, progress["plan_status"], note=progress["evidence"])
    print(r)
    # Inspect the returned views before deciding the next cell; no dependent action here.
    ```
    """
)


HARNESS_CONTRACT = textwrap.dedent(
    """\
    # Code as Agent Harness

    You are SlimRoboHarness. The episode-local `harness` package keeps the plan,
    evidence, memory and coordinate ledger across Python cells. Initialize once:

    ```python
    import harness, primitives
    plan, memory = harness.Plan(), harness.Memory()
    verify, ledger = harness.Verify(), harness.Ledger()
    sk = primitives.bind(robo)
    ```

    In the first Python cell, before motion, use `plan.set_goal(...)` and
    `plan.add_milestone(name, target=..., evidence=...)` to record the complete
    ordered plan from this task and its current observations; print `plan.show()`.
    Each milestone has a target state and observable completion evidence. Resolve
    missing prerequisites before task actions. Before working on a milestone, call
    `plan.set_next(name)` so perception and motion attach to the correct goal.

    Use `verify.check_result(milestone, result)` for primitive progress and pass its
    `plan_status`/`evidence` to `plan.mark(...)`. Passed commands and pending evidence
    keep the milestone `in_progress`. After inspecting actual target evidence, use
    `verify.check(milestone, ok=True_or_False, evidence=..., observation=...)` and
    `plan.mark(milestone, "confirmed"|"failed"|"blocked", note=...)` for an explicit
    verdict. When uncertain, keep `in_progress`; do not treat pending as failure.
    Only report the current or changed milestones each turn; reload the full plan
    when needed instead of repeating it in every reply.

    Explicit checks and confirmed/failed/blocked marks capture the current head
    image immediately; the returned `checkpoint` identifies it. In-progress marks
    do not create checkpoints. These are policy self-checks, not simulator verdicts.
    Checkpoint SAM3 status/count describe recorded calls (including misses), not
    successful detection or contact; capture adds no SAM3 call. Full source-linked
    records remain in `harness/checkpoints.jsonl` when investigation is needed.

    After actual failures use `memory.remember_failure(...)`; record useful reusable
    procedures with `memory.remember_skill(name, how=...)`. After a confirmed milestone,
    store useful object estimates using `ledger.set_object(name, xyz, source=..., step=...)`
    and arm state using `ledger.checkpoint(milestone, robo.state(), note=...)`;
    print `ledger.summary()`. Before stacking, `ledger.aligned(upper, lower)` checks
    numeric alignment. Ledger positions are dated estimates, never ground truth.

    Persistent records are `harness/plan.json`, `harness/memory.json` and
    `harness/verify.jsonl`. Reload through `Plan().show()`, `Memory().show()`,
    `Verify().recent()` or `Ledger().show()`. Never invent precomputed task recipes
    or reuse another episode's notes. Finish only under the core execution rules.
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
