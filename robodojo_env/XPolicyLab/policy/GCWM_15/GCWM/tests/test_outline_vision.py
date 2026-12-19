"""RGB boundary measurements are advisory even when called from the Lite loop."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts.robodojo_cell import Cell
from GCWM.placement import outline_advice
from GCWM.play import play_episode

from .test_lite_review import _actor, _only_actor
from .test_scene_play import _Loopback
from .test_vision_api import BOX, PLANE, _image, _Robot


class Camera(_Robot):
    _lite_mode = True

    def state(self, step=-1):
        return self._latest_state()

    def image(self, camera, *, step):
        if hasattr(self, "frame"):
            return self.frame
        return super().image(camera, step=step)


def project(camera, xy, z):
    return geometry.project(camera._view("cam_head", 0), np.column_stack((xy, np.full(len(xy), z))))


def face(camera, xy, z=0.8):
    return dict(rc=project(camera, xy, z).tolist(), z=z)


REGION = [[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]]
BLOCK = np.asarray(REGION) * 0.5


def test_contour_ids_keep_dense_boundary_private_and_scoped_to_frame():
    camera = Camera()
    batch = camera.contours(BOX, shape="rectangle", overlay=False)
    assert "boundaries" not in batch
    first, second = batch["candidates"]
    ids = first["id"], second["id"]
    first["rc"].clear()
    result = camera.measure(ids, plane=PLANE)
    detail = result["outline"]
    assert detail["advisory"] and detail["status"] == "conditional"
    assert len(detail["closest_xyz_m"]) == 2
    assert 0 < detail["edge_gap_mm"] < result["distance_mm"]
    pair = [dict(id=i, z=0.8) for i in ids]
    chosen, duplicate = camera.measure_candidates(
        [dict(outlines=pair), dict(outlines=[pair[0]] * 2)], step=0
    )
    assert chosen["evidence_id"] is None and chosen["edge_gap_mm"] > 0
    assert duplicate["status"] == "unknown"
    camera.now += 1
    (stale,) = camera.measure_candidates([dict(outlines=pair)], step=1)
    assert stale["status"] == "unknown"
    assert not camera._ledger.memory.boxes


def test_boundary_crosses_despite_interior_center_and_overlay_only_changes_display():
    camera = Camera()
    camera.frame = _image()
    specs = [
        dict(outlines=[face(camera, BLOCK + [d, 0]), dict(xy=REGION, error_mm=1)])
        for d in (0.0, 0.025, 0.04)
    ]
    inside, close, beyond = camera.measure_candidates(specs, step=0, overlay=True)
    assert [r["containment"] for r in (inside, close, beyond)] == [
        "inside",
        "borderline",
        "outside",
    ]
    assert beyond["containment_margin_mm"] == pytest.approx(-15)
    assert beyond["center_margin_mm"] == pytest.approx(10)
    assert beyond["height_sensitivity"]["max_xy_mm_per_mm"][1] == 0.0
    assert beyond["edge_gap_mm"] == 0
    assert beyond["overlay_note"].startswith("Cyan")
    assert len(camera._show_requests) == 3
    assert np.array_equal(camera.frame, _image())
    assert all(r["advisory"] and r["evidence_id"] is None for r in (inside, close, beyond))
    json.dumps(beyond, allow_nan=False)


def test_compare_different_planes_and_propagate_axis_uncertainty():
    camera = Camera()
    a = face(camera, BLOCK, 0.81)
    b = face(camera, BLOCK + [0.09, 0], 0.77)
    query = dict(outlines=[a, b], axis=[3, 0], limits_mm=[20, 60])
    noisy = dict(query, outlines=[dict(a, z_error_mm=25), dict(b, error_mm=20)])
    nominal, blurred = camera.measure_candidates([query, noisy], step=0)
    assert nominal["spacing"] == "within" and blurred["spacing"] == "borderline"
    assert nominal["axis_gap_mm"] == nominal["edge_gap_mm"] == 40
    assert nominal["axis_error_mm"] <= nominal["error_mm"] < blurred["error_mm"]
    assert nominal["axis"] == [1, 0]


@pytest.mark.parametrize("axis", [[0, 1], [-3, 2]])
def test_fixed_marks_predict_each_height_effect_without_changing_the_error(axis):
    camera = Camera()
    pair = [face(camera, BLOCK, 0.81), face(camera, BLOCK + [0.09, 0.05], 0.77)]
    query = dict(outlines=pair, axis=axis)
    known = dict(query, outlines=[dict(row, z_error_mm=0) for row in pair])
    nominal, exact = camera.measure_candidates([query, known], step=0)
    sensitivity = nominal["height_sensitivity"]
    assert exact["height_sensitivity"] == sensitivity
    assert exact["axis_error_mm"] == nominal["axis_error_mm"]
    assert "Omitted" in nominal["assumption"] and "Omitted" not in exact["assumption"]
    for index, change in enumerate((10, -15)):
        raised = pair.copy()
        raised[index] = dict(pair[index], z=pair[index]["z"] + change / 1000)
        (row,) = camera.measure_candidates([dict(query, outlines=raised)], step=0)
        delta = sensitivity["axis_gap_mm_per_mm"][index] * change
        assert row["axis_gap_mm"] == pytest.approx(nominal["axis_gap_mm"] + delta, abs=0.002)
        bound = sensitivity["max_xy_mm_per_mm"][index] * abs(change)
        assert abs(row["edge_gap_mm"] - nominal["edge_gap_mm"]) <= bound + 0.001
        assert row["advisory"] and row["evidence_id"] is None


def test_explicit_height_error_counts_once_and_world_xy_does_not_move():
    camera = Camera()
    fixed = dict(xy=REGION)
    face_a = face(camera, BLOCK)
    queries = [dict(outlines=[fixed, dict(face_a, z_error_mm=h)], axis=[0, 1]) for h in [0, 5, 10]]
    exact, small, larger = camera.measure_candidates(queries, step=0)
    assert small["height_sensitivity"]["axis_gap_mm_per_mm"][0] == 0
    assert small["height_sensitivity"]["max_xy_mm_per_mm"][0] == 0
    assert small["height_sensitivity"] == exact["height_sensitivity"]
    assert small["error_mm"] > exact["error_mm"]
    assert larger["error_mm"] - small["error_mm"] == pytest.approx(
        small["error_mm"] - exact["error_mm"], abs=0.002
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(xy=REGION),
        dict(rc=[[0, 0], [1, 1], [2, 2]], z=0.81),
        dict(rc=[[-1, 10], [1, 5], [2, 6]], z=0.81),
        dict(id="C0", z=0.8),
        dict(roi=BOX),
        dict(roi=BOX, shape="bad", z=0.8),
        dict(roi=BOX, shape="silhouette", z=0.8),
        dict(roi=(145, 158, 265, 303), shape="silhouette", z=0.8),
        dict(roi=(0, 0, 64, 64), shape="circle", z=0.8),
        dict(roi=(0, 0, 64, 64), shape="silhouette", z=0.8),
        dict(xy=REGION, rc=[], z=0.81),
        dict(roi=BOX, shape="rectangle", z=0.8),
        dict(roi=BOX, z_error_mm=-1, z=0.8),
    ],
)
def test_bad_or_ambiguous_outline_does_not_cancel_other_rows(bad):
    camera = Camera()
    invalid, valid = camera.measure_candidates(
        [dict(outlines=[s, dict(xy=REGION)]) for s in [bad, face(camera, BLOCK)]], step=0
    )
    assert invalid["status"] == "unknown" and "reason" in invalid
    assert valid["containment"] == "inside"


def test_silhouette_preserves_thin_protruding_end():
    camera = Camera()
    camera.frame = np.zeros_like(_image())
    camera.frame[205:255, 300:340] = 200
    camera.frame[215:216, 335:368] = 185
    roi = (286, 190, 385, 267)
    (row,) = camera.measure_candidates(
        [
            dict(
                outlines=[
                    dict(roi=roi, shape="silhouette", z=0.8),
                    dict(rc=[[190, 287], [190, 350], [270, 350], [270, 287]], z=0.8),
                ]
            )
        ],
        step=0,
    )
    assert row["containment"] == "outside" and row["containment_margin_mm"] < -20


def circles(with_square=False):
    camera = Camera()
    camera.frame = np.zeros_like(_image())
    mem = camera._ledger.memory
    mem.step = 0
    mem.lite_mode = True
    ids = mem.declare(["one", "two"])
    refs = [ids["one"], ids["two"]]
    specs = []
    for i, x in enumerate((-0.06, 0.06)):
        a = np.linspace(0, 2 * np.pi, 128)
        shape = np.column_stack((np.sin(a), np.cos(a))) * (0.032 if with_square else 0.04) + [
            x,
            0.0,
        ]
        if with_square:
            box = project(camera, np.asarray(REGION) * 0.80 + [x, 0], 0.80)
            cv2.fillPoly(camera.frame, [np.rint(box[:, ::-1]).astype(np.int32)], (220, 220, 220))
        rc = project(camera, shape, 0.8)
        cv2.fillPoly(
            camera.frame,
            [np.rint(rc[:, ::-1]).astype(np.int32)],
            (20, 20, 20) if with_square else (200, 200, 200),
        )
        specs.append(
            dict(
                roi=[
                    *(rc.min(axis=0)[::-1].astype(int) - 6),
                    *(rc.max(axis=0)[::-1].astype(int) + 7),
                ],
                z=0.8,
                shape="circle",
            )
        )
        name = refs[i]
        mem._scene(
            SimpleNamespace(
                kwargs=dict(
                    op="protect",
                    name=name,
                    center=[x, 0, 0.79],
                    size=[0.08, 0.08, 0.02],
                    margin=0.001,
                ),
                summary={},
                index=i,
            )
        )
    return camera, specs, refs


def test_circle_requires_visible_rim_and_proxies_do_not_authorize_spacing():
    camera, specs, refs = circles()
    (ok,) = camera.measure_candidates([dict(outlines=specs)], step=0)
    assert ok["edge_gap_mm"] == pytest.approx(40, abs=5)
    item = dict(id=1, refs=refs, target="Place one beside two with an edge gap of 80–100 mm")
    assert outline_advice(camera, item, "", 0)["spacing"] == "outside"
    x, y, xx, yy = specs[0]["roi"]
    camera.frame[y:yy, x : (x + xx) // 2] = 0
    (missing,) = camera.measure_candidates([dict(outlines=specs)], step=0)
    assert missing["status"] == "unknown"
    assert outline_advice(camera, item, "", 0) is None


@pytest.mark.parametrize(
    "goal",
    [
        "Vertical edge gap 2–5 mm",
        "Center-to-center distance 100–140 mm",
        "Insert a peg into a hole",
        "Lift higher by 5 mm",
        "Center spacing 100–140 mm",
    ],
)
def test_no_horizontal_footprint_suggestion_for_other_metrics(goal):
    camera, _, refs = circles()
    assert outline_advice(camera, dict(id=1, refs=refs, target=goal), "", 0) is None


def test_inner_print_is_not_the_exterior_of_a_square():
    camera, _, refs = circles(with_square=True)
    assert outline_advice(camera, dict(id=1, refs=refs, target="Edge gap 32–48 mm"), "", 0) is None


def test_lite_containment_notice_preserves_actor_decision_and_request_count(tmp_path):
    feedback = []
    turns = [
        (
            "python",
            {
                "code": (
                    "import harness\np=harness.Plan()\n"
                    "o=robo.objects(['piece','tray'])\n"
                    "p.add_milestone(target='Piece inside tray',refs=list(o.values()))\n"
                    "p.set_next(1)\nharness.Verify().check(1,ok=True,evidence='Looks fine')"
                )
            },
        ),
        ("finish", {"status": "success", "summary": "Done"}),
    ]
    result = play_episode(
        Cell(suite="arx_x5", task="local", seed=0, max_episode_steps=40),
        tmp_path,
        model="actor",
        base_url="offline",
        api_key_env="GCWM_TEST_UNUSED",
        budget_s=30,
        max_turns=3,
        max_attempts=1,
        feedback="pure",
        boot_options={"env_only": True, "bridge": _Loopback(), "audit_dir": ""},
        openai_options=_actor(turns, feedback),
    )
    _only_actor(result["generation"], 2)
    assert result["finish"]["status"] == "success"
    (notice,) = feedback[0]["milestone_notices"]
    assert "outlines" in notice["outline_advice"]
    decision = json.loads((tmp_path / "milestones/checks.jsonl").read_text("utf8"))["milestone"][
        "verification"
    ]["acceptance"]
    assert decision["verdict"] == "approved" and decision["evidence_source"] == "self_report"
