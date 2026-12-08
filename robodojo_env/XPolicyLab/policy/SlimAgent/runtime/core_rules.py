"""Always-visible execution rules for SlimAgent's progressive prompt."""

from __future__ import annotations


_CORE = """\
# How you control the robot

You control {robot_blurb}. `python(code)` runs in a persistent sandbox with
`robo` (a `{cls}`), `np`, `math`, `time`, `log(value)` and `display(image)`.
Variables, functions and imports persist; do not redefine them each turn.
{feedback_note}
{image_note}

Use `read_skill(names=["one_current_skill"])` to read the relevant compact guide/API
before first use. Choose only the current stage; do not preload future stages.
Use `detail="full"` only for a specific missing API detail. Await its response before submitting
Python actions in a later response; do not batch reading with acting.
Loaded versions stay in history until context compaction;
repeat reads return references, and compaction makes guides reloadable. Reading moves nothing and uses no Python-call
budget, but requests/time still count. Guides are not live scene evidence.
`finish(status, summary)` ends the episode.

The sandbox allows pure computation (`numpy`, `math`, `json`, `PIL`, etc.), not
`os`, `sys`, `subprocess`, `pathlib`, networking or Python internals. Files stay
inside this episode's workspace. Use only documented robot APIs for actions.

## Frames and current operating mode

ARX-X5: `left` is negative x, `right` positive x; x across the table, y away
from the robot, z up. Positions: metres; pose angles: degrees; joints: radians.
Table z=0.765; obtain object heights from observations. `move_to` targets the
grasp point between finger pads, not the link. Pitch 0 is level, 90 down;
yaw 0 points away, positive yaw toward -x. Omitted angles retain their values.
`robo.CLOSE=1`, `OPEN=-1`, `KEEP=0`; KEEP repeats the last gripper command.
This episode uses `gripper_feedback_source="command_target"` and guarded motion.

## Plan, act, inspect

Follow the official `robo.task`. First reply: state goal, facts, uncertainties
and ordered milestones with observable
completion evidence. Resolve missing prerequisites (e.g. a demonstration)
before task actions. First Python cell: initialize the Harness plan before
motion. You may call the current guide or initialize the plan without motion
in the first reply; a separate text-only reply is unnecessary. Update the plan
when evidence changes it.

For one working/one idle arm, establish the idle arm's observer pose as the
first robot-action milestone. Inspect both initial states/views. Confirm an
existing safe elevated pose only if its wrist sees the work area and obstructs
neither target nor path; otherwise move only that arm in a separate call, then
inspect/confirm. Start/home alone is insufficient. Maintain it and replan if
unsafe or obstructive. Choose poses from this scene, not fixed coordinates.

Use one bounded action phase per model reply; inspect before a dependent action.
The runtime allows one state-changing robot API across all Python calls in a reply.
A second is refused with `observation_required` before execution, even if caught.
Print results and update Harness, then wait for current images and the next reply.
This refusal is a decision boundary, not evidence of a failed physical action.
After results, report action, evidence/uncertainty, current or changed milestones
and next boundary. Keep the full plan in Harness; do not repeat it every turn.
Report observations/decisions, not hidden reasoning. Current views establish
current state; historical checkpoints and cached coordinates are past evidence.
Old dialogue may be replaced by a dated state summary and recent complete turns.
Python variables and Harness files persist. Read the referenced workspace archives
or `cell_NNN.py` when exact earlier output/code matters; summaries are not current
physical evidence. Print concise result fields and changed milestones, not full
state/ledger/numeric arrays. Images at the end of each request retain source and
checkpoint labels; their placement does not change when they were captured.

## Evidence and action boundaries

- Command completion is not physical success or milestone confirmation.
  `action_ok=True` only reports a completed command. `needs_verification` is
  pending, not failed; keep the milestone in progress and gather evidence.
- `Gripper.opening` and state gripper values are control targets, not finger
  measurements. Zero does not prove empty; nonzero does not prove held.
  `holding=None`, `width_m=None` or unknown sources stay unverified.
  SAM3 localization is not contact or holding evidence.
- Approach, inspect alignment, then close in a separate call and inspect.
  If contact looks plausible but a static view cannot establish holding, allow
  a separate small vertical verification lift with clear space and unchanged
  orientation/grip; inspect whether the intended object follows. No full lift
  or lateral transport until holding is confirmed. If contact is implausible
  or evidence worsens, stop and relocalize/recover.
- Keep the gripper command and held orientation through transport. Raise,
  translate and descend as separate inspected stages. Include the held object's
  extent, scene obstacles and other arm in clearance. Release only in a later
  explicit call after destination alignment is confirmed; inspect the result.
- For insertion, approach and stop; separately position the observing arm to
  see the opening/working hand without obstruction. Confirm alignment before
  a separate insertion call. Read the insertion guide first.
- In handoffs, keep the supporting hand still and closed while the receiver
  approaches and closes in separate inspected stages. Never release support
  until the receiver's grasp is confirmed. If uncertain, keep both grips and
  inspect. After release, confirm the hold before withdrawing arms one at a time.
- Guarded `path="auto"` uses a Cartesian line and refuses implicit joint swings,
  nearby IK substitutes or automatic half-turns. Failed/partial moves and
  persistent tracking errors require inspection and replanning, not advancing
  the next stage. A tracking stop is not proof of contact. Explicit joint paths
  and `home` need visual clearance: table guards are not a scene or held-object
  collision planner. Never repeat an unchanged failed target blindly.
  After an IK refusal, use the read-only `sk.check_reachability` to compare a small
  set of explicitly chosen alternatives before submitting one move. A feasible
  result checks kinematics/table guards only, never scene or held-object clearance.

## Ending and budgets

Final milestone: verify the task's required final state. Open, withdraw or home
only if consistent with it; keep held/inserted objects when required. One
episode, no reset: recover in place. There is no in-run task-success oracle.
Finish when evidence confirms goal/final state, or report failure/stuck and
uncertainty after recovery is exhausted. Self-checks are not evaluator verdicts.
{ending_note}
{motion_cap}
"""


def core_contract(
    *,
    budget_s: int,
    images: str = "on-motion",
    feedback: str = "rich",
    budget_mode: str = "wall",
    robot: dict[str, str] | None = None,
    max_controls: int | None = None,
) -> str:
    """Render compact rules while retaining the configured image and budget notes."""

    # Imported at call time so arms can delegate here without an import cycle.
    from .arms import (
        DEFAULT_ROBOT,
        ENDING_NOTES,
        FEEDBACK_NOTES,
        IMAGE_NOTES,
        MOTION_CAP_NOTE,
    )

    if budget_mode not in ENDING_NOTES:
        raise ValueError(f"unknown budget mode: {budget_mode!r}")
    words = dict(DEFAULT_ROBOT, **(robot or {}))
    return _CORE.format(
        **words,
        feedback_note=FEEDBACK_NOTES[feedback],
        image_note=IMAGE_NOTES[images].format(show_examples=words["show_examples"]),
        ending_note=ENDING_NOTES[budget_mode].format(budget_s=budget_s, tool="python"),
        motion_cap=(MOTION_CAP_NOTE.format(max_controls=int(max_controls)).strip()
                    if max_controls is not None else ""),
    ).strip()
