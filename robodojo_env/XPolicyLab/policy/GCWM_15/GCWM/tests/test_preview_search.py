"""Exercise per-cell preview limits through the policy's Python tool."""
import json
from types import SimpleNamespace

import pytest

from GCWM import robodojo
from GCWM.arms import ArmToolkit
from GCWM.openai_runtime import run_openai_agent
from GCWM.preview_search import PreviewSearch
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot


class PreviewBackend:
    """Deterministic geometry outcomes. Positive x encounters the same fixture."""

    def __init__(self):
        self.candidates = 0
        self.moves = []
        self.obstacles = {}

    def env_steps(self):
        return len(self.moves)

    def solved(self):
        return False

    def preview(self, segments):
        self.candidates += 1
        for index, segment in enumerate(segments):
            xyz = segment["right"].get("xyz")
            if xyz and xyz[0] > 0:
                collision = dict(arm="right", body="gripper", obstacle="fixture",
                                 clearance_mm=-1., path_progress=.6)
                return dict(feasible=False, reason="fingers overlap fixture",
                            failed_segment=index, collision=collision)
        return dict(feasible=True, paired_targets=len(segments))

    def execute_tool(self, name, args):
        if name == "preview_both":
            return self.preview([args])
        if name == "preview_routes":
            return {"routes": [self.preview(route) for route in args["candidates"]]}
        if name in {"preview_home", "preview_insert"}:
            self.candidates += 1
            return {"feasible": True, "planned_steps": 3}
        if name == "scene":
            if args["op"] == "protect":
                self.obstacles[args["name"]] = args["center"]
            return dict(obstacles=self.obstacles.copy(), payloads={})
        if name == "move_both":
            self.moves.append(args)
            return dict(step=len(self.moves), state={}, log={"result": dict(
                reached=True, blocked=False, steps_used=1, left=None, right=None)})
        if name == "view_env_state":
            return dict(step=len(self.moves), state={})
        if name == "wait":
            return dict(step=len(self.moves), state={}, log={"result": {"steps_used": args["steps"]}})
        raise AssertionError(name)


_CLEAR = dict(left={"hold": True}, right={"gripper": -1, "gap_mm": 34})
_BLOCKED = dict(left={"hold": True}, right={"xyz": [.2, .1, .9]})


@pytest.fixture
def station(tmp_path):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")

    def cell(code):
        result = tools.execute_tool("python", {"code": code}).result
        assert not (result.keys() & {"error", "exception", "motion_pause"}), result
        return result

    cell(f"clear = {_CLEAR!r}\nblocked = {_BLOCKED!r}")
    return cell, backend


@pytest.mark.parametrize("preview", [
    "robo.preview_both(**clear)",
    "robo.preview_routes([[clear]])",
    "robo.preview_routes([dict(name='open', segments=[clear])])",
])
def test_preview_apis_share_collision_count_and_return_executable_route(station, preview):
    cell, backend = station
    result = cell(f"""{preview}
for i in range(8):
    robo.preview_both(**blocked)
batch = robo.preview_routes([[blocked] for _ in range(4)])
assert len(batch["routes"]) == 4
robo.preview_both(**blocked)
robo.move_both(**clear)
""")
    search = result["preview_search"]
    assert search["candidates_checked"] == backend.candidates == 13
    assert any((b["arm"], b["body"], b["obstacle"]) == ("right", "gripper", "fixture")
               for b in search["blockers"])
    assert search["feasible_route"] == [_CLEAR]
    assert not backend.moves
    result = cell(f"""for segment in {search['feasible_route']!r}:
    if robo.preview_both(**segment)["feasible"]:
        assert robo.move_both(**segment).reached
""")
    assert len(backend.moves) == 1
    assert "preview_search" not in result


def test_mixed_route_formats_keep_order_and_input(station):
    cell, backend = station
    cell("""
options = [dict(name='detour', segments=[clear, blocked]), [clear], dict(segments=[blocked])]
batch = robo.preview_routes(options)
assert batch == robo.preview_routes([[clear, blocked], [clear], [blocked]])
assert batch["routes"][0]["failed_segment"] == 1
assert batch["routes"][1]["feasible"]
assert batch["routes"][2]["failed_segment"] == 0
assert options[0]["name"] == "detour" and options[0]["segments"][0]["right"]["gap_mm"] == 34
""")
    assert backend.candidates == 6 and not backend.moves


@pytest.mark.parametrize("bad", [
    {"name": "missing segments"}, {"segments": [], "name": "empty"},
    {"segments": [_CLEAR] * 5}, {"segments": _CLEAR},
    {"segments": [_CLEAR], "contact": {}}, {"segments": [_CLEAR], "name": 1},
    {"segments": [{"left": {"hold": True}}]},
])
def test_invalid_route_wrapper_rejected_before_dispatch(bad):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    with pytest.raises(ValueError):
        robot.preview_routes([[_CLEAR], bad])
    assert not backend.candidates and not backend.moves


@pytest.mark.parametrize("change", ["robo.move_both(**clear)",
                                    "robo.protect('new', [.2, .1, .9], [.02] * 3)"])
def test_start_or_scene_change_invalidates_cached_feasible_route(station, change):
    cell, backend = station
    result = cell(f"""robo.preview_routes([[clear]])
{change}
for i in range(16):
    robo.preview_both(**blocked)
robo.move_both(**clear)
""")
    assert not result["preview_search"].get("feasible_route")
    assert len(backend.moves) == int(change.startswith("robo.move_both"))


def test_feasible_candidates_also_count_toward_per_cell_limit(station):
    cell, backend = station
    result = cell("""for i in range(8):
    batch = robo.preview_routes([[clear] for _ in range(4)])
    assert all(r["feasible"] for r in batch["routes"])
robo.preview_both(**clear)
robo.move_both(**clear)
""")
    assert result["preview_search"]["candidates_checked"] == backend.candidates == 32
    assert result["preview_search"]["feasible_route"] == [_CLEAR]
    assert not backend.moves


@pytest.mark.parametrize("include_pass", [False, True])
def test_search_counts_but_never_recommends_predicted_misses(station, monkeypatch, include_pass):
    cell, backend = station

    def preview(segments):
        backend.candidates += 1
        if "xyz" not in segments[-1]["right"]:
            return dict(feasible=True, predicted_reached=True)
        return dict(feasible=True, predicted_reached=False, failed_segment=len(segments) - 1,
                    reason="pose outside tolerance")

    monkeypatch.setattr(backend, "preview", preview)
    monkeypatch.setattr(PreviewSearch, "MAX_CANDIDATES", 2 + int(include_pass))
    result = cell(f"""robo.transfer("left", "approach", blocked["right"], preview=True)
routes = [[clear, blocked]]
if {include_pass}:
    routes.append([clear])
robo.preview_routes(routes)
robo.preview_both(**clear)
""")
    search = result["preview_search"]
    assert search["candidates_checked"] == backend.candidates == PreviewSearch.MAX_CANDIDATES
    assert search["last_failure"]["failed_segment"] == 1
    assert search["last_failure"]["reason"] == "pose outside tolerance"
    assert not search["blockers"] and "feasible_skill" not in search
    if include_pass:
        assert search["feasible_route"] == [_CLEAR]
    else:
        assert "feasible_route" not in search and "pose" in search["next"]


def test_time_limit_yields_after_completed_preview(station, monkeypatch):
    cell, backend = station
    times = iter([100., 145.])
    monkeypatch.setattr(robodojo, "time", SimpleNamespace(monotonic=lambda: next(times)))
    result = cell("""robo.preview_both(**clear)
robo.preview_routes([[clear]])
robo.move_both(**clear)
""")
    assert result["preview_search"]["candidates_checked"] == backend.candidates == 1
    assert result["preview_search"]["preview_seconds"] == 45
    assert not backend.moves


@pytest.mark.parametrize(("skill", "preview"), [
    ("transfer", "robo.transfer('left', 'release', preview=True)"),
    ("home", "robo.home('both', preview=True)"),
    ("home", "robo.preview_home('right')"),
    ("insert", "robo.insert([.1, .1, .9], [0, 1, 0], .02, preview=True)"),
])
def test_skill_preview_respects_shared_limit_and_preserves_skill_checks(station, skill, preview):
    cell, backend = station
    # 'release' can be previewed before grasp verification, but its motion must
    # still pass Transfer's release gate in a later cell.
    result = cell(f"""assert {preview}["feasible"]
for i in range(3):
    robo.preview_routes([[blocked] for _ in range(4)])
{preview}
robo.move_both(**clear)
""")
    search = result["preview_search"]
    assert search["candidates_checked"] == backend.candidates == 13
    assert search["reason"] == "repeated_collision"
    assert search["feasible_skill"] == skill
    assert "feasible_route" not in search
    assert not backend.moves


def test_last_allowed_batch_can_still_execute_its_clear_segment(station):
    cell, backend = station
    result = cell("""for i in range(11):
    robo.preview_both(**blocked)
checks = robo.preview_routes([[blocked], [clear]])["routes"]
if checks[1]["feasible"]:
    robo.move_both(**clear)
""")
    assert "preview_search" not in result and len(backend.moves) == 1


def test_lite_repeated_obstacle_does_not_preempt_a_different_move(tmp_path):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    robot._lite_mode = True
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    result = tools.execute_tool("python", {"code": f"""
for i in range(13):
    robo.preview_both(**{_BLOCKED!r})
robo.move_both(**{_CLEAR!r})
"""}).result
    assert "preview_search" not in result and len(backend.moves) == 1, result


def test_stopped_preview_cannot_move_in_finally(station):
    cell, backend = station
    result = cell("""try:
    for i in range(40):
        robo.preview_both(**blocked)
finally:
    robo.move_both(**clear)
""")
    assert result["preview_search"]["reason"] == "repeated_collision"
    assert not backend.moves


def test_actor_and_reviewer_recall_predicted_routes_by_focus(tmp_path):
    robot = RobodojoOfficialColourRobot(PreviewBackend())
    toolkit = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    plan = dict(milestone_id=2, milestone_target="move both parts", milestone_hint="placed")
    toolkit.milestone_recorder = SimpleNamespace(context=lambda: plan)

    def run(code):
        report = toolkit.execute_tool("python", {"code": code}).result
        assert "exception" not in report and "error" not in report, report
        return report

    run(f"blocked = {_BLOCKED!r}\nrobo.preview_focus('part A', 'pinch')\nrobo.preview_both(**blocked)")
    repeat = run("robo.preview_routes([[blocked]])")
    assert repeat["preview_history"][0]["failed"] == 2
    assert "preview_history" not in run("robo.preview_both(**blocked)")
    run("robo.preview_focus('part A', 'hook')\nrobo.preview_both(**blocked)")
    run("robo.preview_focus('part B', 'pinch')\nrobo.preview_both(**blocked)")
    assert {r["target"] for r in robot._ledger.review_previews(plan)} == {"part B"}

    run("robo.preview_focus('part A', 'hook')")
    reviewed = robot._ledger.review_previews(plan)
    assert [(r["target"], r["purpose"]) for r in reviewed] == [("part A", "hook"), ("part A", "pinch")]
    assert robot.preview_history()[0]["purpose"] == "hook"
    assert robot.preview_history("part A", "pinch")[0]["failed"] == 3
    assert not robot._ledger.review_previews({})

    run(f"robo.move_both(**{_CLEAR!r})")
    assert not robot.preview_history()[0]["current_state"]
    plan["milestone_id"] = 3
    run("robo.preview_both(**blocked)")
    assert robot.preview_history()[0]["target"] == plan["milestone_target"]
    assert robot.preview_history()[0]["milestone_id"] == 3


def test_unassigned_review_requires_explicit_focus_and_intent(tmp_path):
    robot = RobodojoOfficialColourRobot(PreviewBackend())
    tools = ArmToolkit(robot, workspace=tmp_path, images="none", feedback="pure")
    code = f"robo.preview_focus('part', 'pinch')\nrobo.preview_both(**{_BLOCKED!r})"
    assert "exception" not in tools.execute_tool("python", {"code": code}).result
    assert robot._ledger.review_previews({}) == []
    assert robot._ledger.review_previews({}, allow_unassigned=True)[0]["target"] == "part"


def test_preview_starts_require_current_observed_poses(monkeypatch):
    backend = PreviewBackend()
    native_execute = backend.execute_tool

    def execute(name, args):
        if name == "view_env_state":
            x = .8 if args["step"] == -1 else .2
            return dict(step=1, state={"state": {"right_ee_pose": [x, 0, .7, 1, 0, 0, 0]}})
        return native_execute(name, args)

    monkeypatch.setattr(backend, "execute_tool", execute)
    robot = RobodojoOfficialColourRobot(backend)
    state = robot.state()
    assert robot._ledger.preview_starts == {"right": state.right.tcp_pos}
    robot.state(step=0)
    assert robot._ledger.preview_starts == {"right": state.right.tcp_pos}
    robot.move_both(**_CLEAR)  # backend advances without measured poses
    assert robot._ledger.preview_starts == {}


def test_backend_errors_caught_in_cell_still_consume_preview_allowance(station, monkeypatch):
    cell, backend = station

    def unavailable(_):
        backend.candidates += 1
        return {"error": "planner unavailable"}

    monkeypatch.setattr(backend, "preview", unavailable)
    result = cell("""for i in range(100):
    try:
        robo.preview_both(**clear)
    except Exception:
        pass
""")
    search = result["preview_search"]
    assert search["reason"] == "candidate_limit"
    assert search["candidates_checked"] == backend.candidates == 32
    assert not search.get("feasible_route") and not search["blockers"]


def test_preview_yield_skips_queued_tools_until_model_reads_feedback(tmp_path):
    backend = PreviewBackend()
    robot = RobodojoOfficialColourRobot(backend)
    toolkit = ArmToolkit(robot, workspace=tmp_path / "work", images=False, feedback="pure")

    def call(id_, name, **args):
        return {"id": id_, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}

    responses = iter([
        [call("search", "python", code=f"for i in range(13):\n    robo.preview_both(**{_BLOCKED!r})"),
         call("stale_move", "python", code=f"robo.move_both(**{_CLEAR!r})"),
         call("stale_finish", "finish", status="success", summary="queued before feedback")],
        [call("fresh_move", "python", code=f"if robo.preview_both(**{_CLEAR!r})['feasible']:\n"
                                          f"    robo.move_both(**{_CLEAR!r})")],
        [call("fresh_finish", "finish", status="success", summary="checked after recovery")],
    ])
    sent_reports = []

    def transport(_url, body, _timeout):
        reports = {m["tool_call_id"]: json.loads(m["content"]) for m in body["messages"]
                   if m["role"] == "tool"}
        sent_reports.append(reports)
        calls = next(responses)
        return 200, {"choices": [{"message": {"content": "", "tool_calls": calls},
                                  "finish_reason": "tool_calls"}]}

    run_openai_agent("scene", [], toolkit, model="offline", base_url="offline", api_key=None,
                     max_turns=5, budget_s=10, out_dir=tmp_path / "run", transport=transport, nudges=0)
    assert len(sent_reports) == 3
    reports = sent_reports[1]
    assert reports["search"]["preview_search"]["reason"] == "repeated_collision"
    for id_ in ("stale_move", "stale_finish"):
        assert reports[id_]["skipped_after"] == "search"
    assert sent_reports[2]["fresh_move"]["motion"]["reached"]
    assert len(backend.moves) == 1 and toolkit.finish["summary"] == "checked after recovery"
