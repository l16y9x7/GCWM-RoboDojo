"""Successful recorded state reads can be coalesced without caching the calls themselves."""
import json

import pytest

from GCWM._backend import Ledger
from GCWM.arms import ArmToolkit
from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .test_preview_search import PreviewBackend


class Frames(PreviewBackend):
    def __init__(self):
        super().__init__()
        self.reads = 0
        self.step = 42
        self.frame = dict(state=dict(right_ee_joint_state=[.8]))
        self.fail = False

    def execute_tool(self, name, args):
        if name != "view_env_state":
            return super().execute_tool(name, args)
        self.reads += 1
        if self.fail:
            raise OSError("no record")
        step = self.step if args["step"] == -1 else args["step"]
        return dict(step=step, state=self.frame, terminated=False, truncated=False, log=dict(result={}))


def recording():
    events = []
    ledger = Ledger(live_hook=lambda phase, r, ctx: events.append(
        dict(r.to_dict(), phase=phase, cell=ctx.get("cell"))))
    robot = RobodojoOfficialColourRobot(Frames(), ledger=ledger)
    robot._lite_mode = ledger.memory.lite_mode = True
    return robot, ledger, events


def test_read_journal_bounded_and_live_totals_agree_with_final_after_interrupt(tmp_path):
    robot, ledger, events = recording()
    ledger.set_context(cell=7, tool="python")
    for _ in range(2067):
        assert robot.state().step == 42
    assert robot._backend.reads == ledger.total_calls == 2067
    assert len(ledger) == len(ledger.memory._committed) == 1
    assert len(events) < 20 and events[0]["phase"] == "start"
    assert events[1]["phase"] == "end" and events[1]["summary"]["step"] == 42
    assert events[-1]["count"] == 2048
    # A failing cell may never get to set_context(). Final persistence still
    # flushes the last partial run to the current Python cell.
    path = tmp_path / "calls.jsonl"
    ledger.write_jsonl(path)
    final = json.loads(path.read_text(encoding="utf8"))
    assert events[-1] == dict(final, phase="end", cell=7)
    assert final["count"] == 2067 and final["index"] == 0
    assert final["started_at"] == events[0]["started_at"] <= final["last_started_at"]
    assert final["first_elapsed_s"] == events[1]["elapsed_s"]
    assert final["elapsed_s"] >= final["first_elapsed_s"] + final["last_elapsed_s"]
    assert ledger.stateful_calls() == ledger.env_steps() == 0


def test_changed_state_failed_probe_and_distinct_frame_do_not_share_a_record():
    robot, ledger, events = recording()
    ledger.set_context(cell=9, tool="python")
    for _ in range(3):
        robot.state()
    robot._backend.frame["state"]["right_ee_joint_state"][0] = .3
    assert robot.state().right.gripper == .3
    robot._backend.step += 1
    assert robot.state().step == 43
    assert robot.state(43).step == 43
    robot.state(43)
    robot._backend.fail = True
    with pytest.raises(OSError):
        robot.state(43)
    robot._backend.fail = False
    robot.state(43)
    ledger.memory.physical_epoch += 1
    robot.state(43)
    ledger.set_context()
    assert [r.count for r in ledger] == [3, 1, 1, 2, 1, 1, 1]
    assert ledger.total_calls == robot._backend.reads == 10
    assert [e["index"] for e in events if e["phase"] == "start"] == list(range(7))
    start, end = [e for e in events if e["index"] == 4]
    assert start["phase"] == "start" and start["error"] is None and start["elapsed_s"] == 0
    assert end["phase"] == "end" and not end["ok"] and "no record" in end["error"]
    assert start["started_at"] == end["started_at"]
    assert all(e["cell"] == 9 for e in events)


def test_journal_keeps_measurement_indices_and_motion_context_after_reads():
    robot, ledger, events = recording()
    ledger.set_context(cell=1, tool="python")
    for _ in range(5):
        robot.state(0)
    observed = ledger.open("approach_gap", {}, stateful=False)
    observed.ok = True
    observed.summary = dict(step=0, status="estimated", gap_m=.008)
    ledger.commit(observed)
    assert observed.index == 1 and ledger.records[observed.index] is observed
    assert ledger.memory.archive()["events"][-1]["call_index"] == observed.index
    for _ in range(3):
        robot.state(0)
    before = len(ledger)
    robot.wait(1)
    robot.state(0)
    robot.state(0)
    assert [r.tool for r in ledger.records[before:]] == ["wait", "view_env_state"]
    assert ledger.stateful_calls() == 1
    ledger.set_context(cell=2, tool="python")
    for _ in range(3):
        robot.state(0)
    ledger.set_context()
    assert [r.count for r in ledger] == [5, 1, 3, 1, 2, 3]
    assert ledger.total_calls == 15
    assert [e["phase"] for e in events if e["tool"] == "wait"] == ["start", "end"]
    assert [(e["cell"], e.get("count", 1)) for e in events if e["index"] == 5][-1] == (2, 3)
    assert [r.index for r in ledger] == list(range(len(ledger)))


def test_journal_does_not_change_lite_python_return_values(tmp_path):
    robot, ledger, events = recording()
    toolkit = ArmToolkit(robot, workspace=tmp_path / "w", images="none", feedback="pure")
    result = toolkit.execute_tool("python", {"code": "print([robo.state().step for _ in range(9)])"}).result
    assert result["stdout"].strip() == str([42] * 9)
    assert "count" not in result and "exception" not in result and "motion" not in result
    assert ledger.total_calls == robot._backend.reads == 9
    assert len(ledger) == 1 and events[-1]["count"] == 9 and events[-1]["cell"] == 1


def test_rich_feedback_reports_only_repeated_read_counts(tmp_path):
    robot, ledger, _ = recording()
    toolkit = ArmToolkit(robot, workspace=tmp_path / "w", images="none", feedback="rich")
    code = "for i in [0,0,0,-1]:\n    s=robo.state(i)"
    result = toolkit.execute_tool("python", {"code": code}).result
    first, last = result["primitive_calls"]
    assert first["count"] == 3 and first["step"] == 0
    assert "count" not in last and last["step"] == 42
    # Rich feedback takes another state read after forming primitive_calls.
    assert ledger.total_calls == robot._backend.reads == 5


@pytest.mark.parametrize("mode", ["full", "unscoped", "host", "unsupported"])
def test_read_coalescing_is_limited_to_serializable_lite_python_snapshots(mode):
    robot, ledger, events = recording()
    ledger.set_context(cell=2, tool="finish" if mode == "host" else "python")
    if mode == "full":
        ledger.memory.lite_mode = False
    elif mode == "unscoped":
        ledger.set_context()
    elif mode == "unsupported":
        robot._backend.frame["extra"] = object()
    robot.state()
    robot.state()
    assert len(ledger) == ledger.total_calls == 2
    assert [event["phase"] for event in events] == ["start", "end"] * 2
    assert not any("count" in e for e in events)
