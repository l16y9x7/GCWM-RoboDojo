"""Synthetic contracts for command-only gripper feedback; no layout rollouts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


PRIMITIVES = (Path(__file__).resolve().parents[1]
              / "robodojo_env/XPolicyLab/policy/SlimRoboHarness/workspace_seed/primitives")


@pytest.fixture
def primitives(monkeypatch):
    name = "_slim_gripper_feedback_primitives"
    package = ModuleType(name)
    package.__path__ = [str(PRIMITIVES)]
    monkeypatch.setitem(sys.modules, name, package)
    modules = {}
    for child in ("results", "api"):
        spec = importlib.util.spec_from_file_location(f"{name}.{child}", PRIMITIVES / f"{child}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        modules[child] = module
    return modules["api"], modules["results"].Result


def make_robo(*, opening=0.0, source="command_target", holding=None):
    grip = SimpleNamespace(opening=opening, holding=holding, width_m=0.04)
    arm = SimpleNamespace(gripper=opening, tcp_pos=(0.1, 0.2, 0.3))
    if source is not None:
        grip.feedback_source = source
        grip.grasp_status = "unknown" if holding is None else "holding" if holding else "empty"
        arm.gripper_feedback_source = source
    state = SimpleNamespace(left=arm, right=arm, arm=lambda _arm: arm, step=3, truncated=False)
    calls = []

    def set_gripper(which, command, **kwargs):
        calls.append((which, command, kwargs))
        return grip

    return SimpleNamespace(CLOSE=1, OPEN=-1, KEEP=0, state=lambda: state,
                           set_gripper=set_gripper, calls=calls)


@pytest.mark.parametrize("source", ["command_target", "unavailable", "unspecified"])
@pytest.mark.parametrize("opening", [0.0, 0.4, 1.0])
def test_close_cannot_infer_a_hold_from_command_only_feedback(primitives, source, opening):
    api, _ = primitives
    # Even a stale legacy holding=True may not override the explicit source.
    robo = make_robo(opening=opening, source=source, holding=True)
    result = api.Skills(robo).close("left")

    assert result.ok is False
    assert result.action_ok is True
    assert result.status == "needs_verification"
    assert result.needs_verification and result.verification_required
    assert result.error is None
    assert result.data["holding"] is None
    assert result.data["width_m"] is None
    assert result.data["grasp_status"] == "unknown"
    assert result.data["feedback_source"] == source
    assert "closed on nothing" not in result.evidence
    assert len(robo.calls) == 1  # No recovery motion/open command is invented.


@pytest.mark.parametrize("source", ["measured", None])
@pytest.mark.parametrize("holding", [None, "unknown", "false", "", 0, 1, 0.2])
def test_non_boolean_holding_evidence_is_not_coerced(primitives, source, holding):
    api, _ = primitives
    result = api.Skills(make_robo(source=source, holding=holding)).close("left")
    assert result.needs_verification
    assert result.ok is False
    assert result.action_ok is True
    assert result.data["holding"] is None
    assert result.data["width_m"] is None
    assert result.error is None


@pytest.mark.parametrize("source", ["measured", None])
@pytest.mark.parametrize("holding", [True, False])
def test_measured_and_legacy_close_keep_existing_outcomes(primitives, source, holding):
    api, _ = primitives
    result = api.Skills(make_robo(source=source, holding=holding)).close("right")
    assert result.ok is holding
    assert result.action_ok is True
    assert result.status == ("passed" if holding else "failed")
    assert result.error == (None if holding else "not_holding")
    assert result.data["holding"] is holding


@pytest.mark.parametrize("source", ["command_target", "unavailable", "unspecified"])
@pytest.mark.parametrize("opening", [0.0, 0.4, 1.0])
def test_readonly_holding_is_unknown_for_all_command_targets(primitives, source, opening):
    api, _ = primitives
    robo = make_robo(source=source, opening=opening)
    result = api.Skills(robo).holding("right")
    assert result.needs_verification
    assert result.ok is False
    assert result.error is None
    assert result.data["holding"] is None
    assert result.data["likely_holding"] is None
    assert result.data["grasp_status"] == "unknown"
    assert not robo.calls


@pytest.mark.parametrize("source", ["measured", None])
@pytest.mark.parametrize("opening,likely", [(0.0, False), (0.2, True)])
def test_measured_holding_preserves_existing_weak_check(primitives, source, opening, likely):
    api, _ = primitives
    result = api.Skills(make_robo(source=source, opening=opening)).holding("left")
    assert result.ok is likely
    assert result.data["likely_holding"] is likely
    assert result.needs_verification is False


@pytest.mark.parametrize("source", ["command_target", "unavailable", "unspecified"])
def test_open_command_does_not_claim_actual_opening(primitives, source):
    api, _ = primitives
    result = api.Skills(make_robo(source=source, opening=1.0)).open("right")
    assert result.action_ok is True
    assert result.needs_verification
    assert result.ok is False
    assert result.error is None
    assert "command completed" in result.evidence
    assert "opened to" not in result.evidence
    assert result.data["feedback_source"] == source


@pytest.mark.parametrize("source", ["measured", None])
def test_measured_open_preserves_existing_success(primitives, source):
    api, _ = primitives
    result = api.Skills(make_robo(source=source, opening=1.0)).open("left")
    assert result.ok
    assert result.action_ok is True
    assert result.status == "passed"
    assert "opened to 1.000" in result.evidence


@pytest.mark.parametrize("operation", ["open", "close"])
def test_command_exception_is_failure_not_unknown(primitives, operation):
    api, _ = primitives
    robo = make_robo()

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic transport failure")

    robo.set_gripper = fail
    result = getattr(api.Skills(robo), operation)("left")
    assert result.action_ok is False
    assert result.status == "failed"
    assert not result.needs_verification
    assert "synthetic transport failure" in result.error


def test_snapshot_labels_gripper_sources(primitives):
    api, _ = primitives
    result = api.Skills(make_robo()).snapshot()
    assert result.ok
    assert result.data["left_grip_feedback_source"] == "command_target"
    assert result.data["right_grip_feedback_source"] == "command_target"


def test_push_phases_do_not_require_measured_holding(primitives, monkeypatch):
    api, Result = primitives
    robo = make_robo(holding=None)
    arm_state = robo.state().arm("left")
    arm_state.pitch, arm_state.yaw, arm_state.roll = 90.0, 0.0, 0.0
    skills = api.Skills(robo)
    moves = []

    def goto(arm, xyz, **kwargs):
        moves.append((arm, xyz, kwargs))
        return Result(True, "goto", "synthetic target reached")

    monkeypatch.setattr(skills, "goto", goto)
    for stage in ("approach", "prepare", "push"):
        result = skills.push_along("left", [0.1, 0.2, 0.3], [0.2, 0.2, 0.3], stage=stage)
        assert result.action_ok and result.needs_verification
        assert not result.ok and result.primitive == "push_along"
    assert len(robo.calls) == 1 and robo.calls[0][1] == robo.CLOSE
    assert len(moves) == 2 and moves[1][2]["keep_hold"] is True


def test_result_remains_positionally_compatible_and_serializable(primitives):
    _, Result = primitives
    result = Result(True, "goto", "reached", "observed", {"x": 1}, None)
    assert result.status == "passed"
    assert result.action_ok is None
    assert result.require() is result
    assert result.to_dict()["status"] == "passed"


def test_require_distinguishes_unknown_from_failure(primitives):
    _, Result = primitives
    unknown = Result(True, "close", "await observation", action_ok=True, status="needs_verification")
    assert unknown.ok is False
    assert unknown.to_dict()["action_ok"] is True
    with pytest.raises(RuntimeError, match="close needs verification: await observation"):
        unknown.require()
    with pytest.raises(RuntimeError, match="close failed: transport"):
        Result(False, "close", "not executed", error="transport").require()
