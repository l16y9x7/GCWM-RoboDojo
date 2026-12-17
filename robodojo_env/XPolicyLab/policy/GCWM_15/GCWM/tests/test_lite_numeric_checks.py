"""Optional endpoint constraints in the actor's own completion call."""

import json

import numpy as np
import pytest

from GCWM.hosts.robodojo_cell import Cell
from GCWM.placement import check_outcome
from GCWM.play import play_episode

from .test_distance_review import gap
from .test_lite_placement import ITEM, _ledger, _measure
from .test_lite_review import _actor, _only_actor
from .test_scene_play import _Loopback


CHECK = dict(measurement_id=0, min_m=.020, max_m=.060)


def outcome(ledger, *checks, item=ITEM, task=""):
    return check_outcome(ledger, item, task, 7, list(checks) or [CHECK])


@pytest.mark.parametrize("value,expected", [
    (.036, "within"), (.076, "outside"), (.012, "outside"),
    (.055, "borderline"), (.064, "borderline"), (.015, "borderline"),
])
def test_optional_bounds_use_whole_host_interval(value, expected):
    ledger = _ledger()
    _measure(ledger, gap_m=value, error_m=.005)
    result = outcome(ledger)
    row, = result["checks"]
    assert row["status"] == expected and row["value_m"] == value and row["error_m"] == .005
    assert row["source"] == "approach_gap" and row["measurement_id"] == 0 and row["step"] == 7
    assert ("spacing_warning" in result) == (expected == "borderline")
    assert result["verdict"] == ("not_met" if expected == "outside" else "approved")


@pytest.mark.parametrize("bad", [
    dict(source="projection"), dict(source="insert"), dict(step=6), dict(goal=1),
    dict(status="unknown"), dict(pixel_error_px=.1), dict(max_reprojection_error_px=7),
    dict(gap_m=None), dict(error_m=0), dict(gap_m=float("nan")),
])
def test_citing_unusable_evidence_does_not_make_it_a_measurement(bad):
    ledger = _ledger()
    _measure(ledger, **bad)
    result = outcome(ledger)
    assert result["verdict"] == "insufficient_evidence"
    assert result["checks"][0]["status"] == "unavailable"
    assert "value_m" not in result["checks"][0]
    # Existing qualitative self-checks retain their old behavior.
    plain = check_outcome(ledger, ITEM, "", 7)
    assert plain["verdict"] == "approved" and plain["evidence_source"] == "self_report"


@pytest.mark.parametrize("spec", [
    {}, dict(CHECK, field="target"), dict(CHECK, gap_m=.035), dict(CHECK, max_m=float("inf")),
    dict(CHECK, measurement_id=True), dict(CHECK, measurement_id=-1),
    dict(CHECK, min_m=.080), dict(CHECK, min_m=True), dict(measurement_id=0),
])
def test_invalid_specs_cannot_be_used_as_real_evidence(spec):
    ledger = _ledger()
    _measure(ledger)
    assert outcome(ledger, spec)["verdict"] == "insufficient_evidence"


def test_cited_pair_survives_compression_but_not_conflicting_evidence_or_motion():
    ledger = _ledger()
    marks = {"head": [[10., 25.], [10., 75.]], "wrist": [[30., 40.], [70., 40.]]}
    _measure(ledger)
    ledger.records[0].kwargs.update(marks_rc=marks)
    for i in range(5):
        _measure(ledger, gap_m=.032 + .001*i)
    assert outcome(ledger)["verdict"] == "approved"
    _measure(ledger, gap_m=.082)
    ledger.records[-1].kwargs.update(marks_rc=marks)
    contradicted = outcome(ledger)
    assert contradicted["verdict"] == "insufficient_evidence" and "disagree" in contradicted["reason"]
    assert "invalidated_reason" not in ledger.records[0].summary
    ledger.open("wait", {}, stateful=True)
    assert "stale" in outcome(ledger)["reason"]


@pytest.mark.parametrize("pixels", [.3, .8, 1.5])
def test_conservative_pixel_bound_covers_direct_recalculation_on_the_same_points(pixels):
    from GCWM import geometry
    from GCWM.hosts import robodojo_sight as sight
    from GCWM.measurements import measure_gap

    views = {}
    for camera, x in (("head", -.1), ("wrist", .1)):
        pose = np.eye(4)
        pose[:3, 3] = x, 0., 1.2
        view = sight.View(sight.intrinsic_matrix(500.), pose)
        rc = geometry.project(view, [[0., 0., .8], [.01, .042, .81]])
        if camera == "head":
            rc[1, 0] += .7
        views[camera] = view, rc.tolist()
    raw = measure_gap(views, [0., 1., 0.], pixels)
    baseline = measure_gap(views, [0., 1., 0.], 2.)
    ledger = _ledger()
    _measure(ledger, **raw)
    source = ledger.records[0]
    source.kwargs.update(requested_pixel_error_px=pixels, marks_rc={k: rc for k, (_, rc) in views.items()})
    result = outcome(ledger, CHECK, dict(measurement_id=0, max_m=.030, field="lateral_offset_m"))
    a, b = result["checks"]
    assert a["error_scale"] == 2 / pixels
    assert a["error_m"] >= baseline["error_m"] - 1e-12
    assert b["error_m"] >= baseline["lateral_error_m"] - 1e-12
    assert source.summary["error_m"] == raw["error_m"] and source.kwargs["requested_pixel_error_px"] == pixels
    source.kwargs["marks_rc"]["head"] = [[50., 50.], [52., 50.]]
    assert outcome(ledger)["verdict"] == "insufficient_evidence"


def test_explicit_loose_bounds_cannot_dismiss_existing_task_limits():
    ledger = _ledger()
    _measure(ledger, gap_m=.075)
    result = outcome(ledger, dict(CHECK, max_m=.1), item=dict(ITEM, target="2–6 cm gap"))
    assert result["verdict"] == "not_met" and result["checks"][0]["status"] == "within"
    assert result["distances"][0]["max_m"] == .06


def test_explicit_pixel_bound_and_inferred_task_limit_use_the_same_host_interval():
    ledger = _ledger()
    _measure(ledger, gap_m=.074, error_m=.004, pixel_error_px=1.)
    ledger.records[0].kwargs.update(requested_pixel_error_px=1.,
                                    marks_rc={"head": [[10., 25.], [10., 75.]], "wrist": [[30., 40.], [70., 40.]]})
    item = dict(ITEM, target="Keep an edge gap of 2–6 cm")
    result = outcome(ledger, dict(CHECK, max_m=np.float64(.1)), item=item)
    assert result["verdict"] == "not_met" and result["checks"][0]["status"] == "within"
    assert result["distances"][0]["error_m"] == result["checks"][0]["error_m"] == .008


def test_transverse_conflict_never_certifies_alignment_or_discredits_consistent_axial_evidence():
    ledger = _ledger()
    for value in (.002, .024):
        _measure(ledger, lateral_offset_m=value, lateral_error_m=.001)
        ledger.records[-1].kwargs.update(marks_rc={"head": [[10., 25.], [10., 75.]]})
    for i in (0, 1):
        result = outcome(ledger, dict(measurement_id=i, field="lateral_offset_m", max_m=.005))
        assert result["verdict"] == "insufficient_evidence" and "disagree" in result["reason"]
    assert outcome(ledger)["verdict"] == "approved"


@pytest.mark.parametrize("axial,lateral,expected", [
    (.001, .002, "approved"), (-.012, .002, "not_met"), (.001, .009, "not_met"),
    (.005, .002, "approved"), (.001, None, "insufficient_evidence"),
])
def test_one_pair_can_check_both_axial_and_lateral_offsets(axial, lateral, expected):
    ledger = _ledger()
    _measure(ledger, gap_m=axial, error_m=.0005, lateral_offset_m=lateral, lateral_error_m=.0008)
    axial_spec = dict(measurement_id=0, max_m=.005)
    result = outcome(ledger, axial_spec, dict(axial_spec, field="lateral_offset_m"))
    assert result["verdict"] == expected
    assert len(result["checks"]) == 2
    if lateral is not None:
        assert result["checks"][1]["error_m"] == .0008


@pytest.mark.parametrize("critical", [True, False])
def test_real_harness_cannot_override_a_miss_by_editing_the_value_or_retrying(tmp_path, monkeypatch, critical):
    from GCWM import measurements
    from GCWM.robodojo_xpl_rgb import RobodojoOfficialColourRobot

    monkeypatch.setattr(RobodojoOfficialColourRobot, "_view", lambda *args: object())
    values = iter([.018, .002])
    monkeypatch.setattr(measurements, "measure_gap",
                        lambda *a, **kw: gap(step=0, gap_m=next(values), error_m=.001))
    turns = [
        ("python", {"code": (
            "import harness\np,v=harness.Plan(),harness.Verify()\n"
            "o=robo.objects(['block','stand'])\n"
            f"p.add_milestone(target='Block level', refs=list(o.values()), critical={critical})\n"
            "p.add_milestone(target='Return hands', refs=list(o.values()))\n"
            "p.set_next(1)\n"
            "def measure(offset):\n"
            " return robo.approach_gap({'cam_head':[[120+offset,130],[160,130]],"
            "'cam_left_wrist':[[200+offset,300],[300,300]]}, [0,0,1], step=0)\n"
            "def check(m):\n"
            " return v.check(1, ok=True, evidence='level', checks=[dict(measurement_id=m['measurement_id'], max_m=.005)])\n"
            "m=measure(0)\nm['gap_m']=0\nprint(check(m))"
        )}),
        ("python", {"code": "print(v.check(1, ok=True, evidence='looks fine'))\nprint(check(measure(20)))"}),
        ("python", {"code": "v.check(2, ok=True, evidence='clear')"}),
        ("finish", {"status": "success", "summary": "Area clear"}),
    ]
    feedback = []
    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40), tmp_path,
        model="actor", base_url="offline", api_key_env="GCWM_TEST_UNUSED",
        budget_s=30, max_turns=len(turns), max_attempts=1, feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=_actor(turns, feedback),
    )
    _only_actor(result["generation"], len(turns))
    rows = [json.loads(l)["milestone"]["verification"] for l in
            (tmp_path / "milestones/checks.jsonl").read_text("utf8").splitlines()]
    assert [r["ok"] for r in rows] == [False, False, True, True], feedback
    assert [r["acceptance"]["checks"][0]["value_m"] for r in rows[:3]] == [.018, .018, .002]
    scene = json.loads((tmp_path / "scene_memory.json").read_text("utf8"))
    assert scene["goals"]["1"]["checks"][0]["value_m"] == .002
    assert result["finish"]["status"] == "success"
