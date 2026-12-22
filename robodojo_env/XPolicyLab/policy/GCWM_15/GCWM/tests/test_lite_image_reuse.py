"""Duplicate suppression is a reversible projection of delivered Lite originals."""

import pytest

from GCWM.openai_runtime import _Transcript


def add(log, name="original_step_0003_final_cam_head.png", data=b"pixels", sent=None):
    log.add({"role": "user"}, [(name, data)], caption_views=True,
            on_sent={name: sent} if sent else None)


def images(log):
    return [part for message in log.request_messages()
            for part in message["content"] if part["type"] == "image_url"]


def test_lite_retained_original_is_referenced_and_recovers_after_eviction(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True, history_milestones_only=True)
    sent = []
    add(log, name="original_step_0003_sim_011_cam_head.png", sent=lambda: sent.append(1))
    log.publish()
    prefix = log.request_messages()
    add(log, sent=lambda: sent.append(2))
    assert len(images(log)) == 1 and log.request_messages()[:-1] == prefix
    assert log.request_messages()[-1]["content"][-1]["type"] == "text"
    manifest = log.request_manifest(2, 1)
    assert [len(x["images"]) for x in manifest["messages"]] == [1, 0]
    assert sent == [1]
    log.publish()
    assert sent == [1, 2]
    assert log.enforce_image_limit(1) == 1
    assert len(images(log)) == 1
    assert log.request_messages()[-1]["content"][-1]["type"] == "image_url"
    assert len(log.request_manifest(3, 1)["messages"][-1]["images"]) == 1


@pytest.mark.parametrize("change", ["not_sent", "step", "camera", "bytes", "label", "standard"])
def test_different_or_undelivered_images_are_kept(tmp_path, change):
    log = _Transcript(tmp_path, lite_mode=change != "standard", history_milestones_only=True)
    add(log)
    if change != "not_sent":
        log.publish()
    name = {"step": "original_step_0004_final_cam_head.png",
            "camera": "original_step_0003_final_cam_right_wrist.png",
            "label": "inspection_1.jpg"}.get(change, "original_step_0003_final_cam_head.png")
    add(log, name, b"other" if change == "bytes" else b"pixels")
    assert len(images(log)) == 2
    prefix = log.request_messages()
    log.publish()
    assert log.request_messages() == prefix


def test_previous_rgb_is_reversible_when_current_overview_is_present(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True, history_milestones_only=True)
    add(log, name="original_step_0003_sim_011_cam_left_wrist.png")
    log.publish()
    prefix = log.request_messages()
    original = images(log)[0]
    name = "original_step_0004_final_cam_left_wrist.png"
    sent = []
    log.add({"role": "user"}, [("step_0004_final_overview.jpg", b"overview"), (name, b"pixels")],
            caption_views=True, on_sent={name: lambda: sent.append(name)})
    request = log.request_messages()
    assert not sent and request == log.request_messages()
    assert request[:-1] == prefix and len(images(log)) == 2
    parts = request[-1]["content"]
    assert "LEFT WRIST" in parts[-2]["text"]
    assert "cam_left_wrist at step 3" in parts[-1]["text"]
    assert "step 4 for geometry" in parts[-1]["text"]
    manifest = log.request_manifest(2, 1)["messages"][-1]
    assert len(manifest["images"]) == 1
    assert manifest["image_edits"] == [{"part": 3, "text": parts[-1]["text"]}]
    log.publish()
    assert sent == [name] and log.request_messages() == request
    assert log.enforce_image_limit(2) == 1
    assert len(images(log)) == 2 and images(log)[-1] == original
    manifest = log.request_manifest(3, 1)["messages"][-1]
    assert len(manifest["images"]) == 2 and "image_edits" not in manifest


@pytest.mark.parametrize("change", ["camera", "bytes", "unpublished", "older", "other_overview",
                                    "diagnosed", "standard"])
def test_endpoint_alias_requires_earlier_same_camera_and_current_overview(tmp_path, change):
    log = _Transcript(tmp_path, lite_mode=change != "standard", history_milestones_only=True)
    add(log)
    if change != "unpublished":
        log.publish()
    step = 2 if change == "older" else 4
    camera = "right_wrist" if change == "camera" else "head"
    raw = f"original_step_{step:04d}_final_cam_{camera}.png"
    overview = f"step_{5 if change == 'other_overview' else step:04d}_final_overview.jpg"
    log.add({"role": "user"}, [(overview, b"summary"),
                              (raw, b"pixelS" if change == "bytes" else b"pixels")],
            captions={raw: "review"} if change == "diagnosed" else None, caption_views=True)
    assert len(images(log)) == 3
    before = log.request_messages()
    log.publish()
    assert log.request_messages() == before


def test_duplicate_inspection_preserves_both_labels_and_changed_pixels(tmp_path):
    log = _Transcript(tmp_path, lite_mode=True)
    files = [("inspection_1.jpg", b"a"), ("inspection_2.jpg", b"a"),
             ("inspection_3.jpg", b"b"), ("features_4_cam_head_1.png", b"a")]
    log.add({"role": "user"}, files, caption_views=True)
    assert len(images(log)) == 3
    parts = log.request_messages()[0]["content"]
    assert "inspection_2.jpg" in parts[2]["text"] and "inspection_1.jpg" in parts[3]["text"]
    add(log, "inspection_4.jpg", b"a")
    assert len(images(log)) == 4


@pytest.mark.parametrize("same_step", [False, True])
def test_identical_checkpoint_pixels_keep_separate_milestones(tmp_path, same_step):
    log = _Transcript(tmp_path, lite_mode=True, history_milestones_only=True)
    contexts = [{"checkpoint_id": f"checkpoint_{i}", "source": {"native_step": step},
                 "milestone": {"id": i, "status": "active", "name": f"stage{i}"}}
                for i, step in enumerate([4, 4 if same_step else 5], 1)]
    log.add({"role": "user"}, [(c["checkpoint_id"], b"mark") for c in contexts],
            image_cameras=["overview"] * 2, image_contexts=contexts)
    assert len(images(log)) == (1 if same_step else 2)
    parts = log.request_messages()[0]["content"]
    assert "Milestone 1" in parts[0]["text"] and "Milestone 2" in parts[2]["text"]
    assert set(log._latest_checkpoints()) == {1, 2}


def test_measured_picker_retires_at_existing_cuts_only(tmp_path):
    from types import SimpleNamespace

    log = _Transcript(tmp_path, lite_mode=True, history_milestones_only=True)
    names = [f"features_2_cam_head_{i}.png" for i in range(4)]
    features = SimpleNamespace(measured_overlay={names[0], names[3]}.__contains__)
    toolkit = SimpleNamespace(robo=SimpleNamespace(_features=features))
    log.add({"role": "user"}, [(n, n.encode()) for n in names[:3]], caption_views=True)
    log.publish()
    add(log, names[3])
    log.publish()
    prefix = log.request_messages()
    log.trim_lite_history(45_000, toolkit=toolkit)
    assert log.request_messages() == prefix
    log._trim_stage_images(toolkit)
    assert [p.name for p in log._image_parts] == names[1:]


def test_capacity_cut_prefers_pending_evidence_to_measured_picker(tmp_path):
    from types import SimpleNamespace

    log = _Transcript(tmp_path, lite_mode=True, history_milestones_only=True)
    measured = "features_1_cam_head_2.png"
    features = SimpleNamespace(measured_overlay=lambda name: name == measured)
    for label in ("old", "older", "pending", "features_1_cam_head_1.png", measured, "latest"):
        add(log, label)
        log.publish()
    toolkit = SimpleNamespace(robo=SimpleNamespace(_features=features))
    assert log.enforce_image_limit(5, toolkit=toolkit) == 3
    assert [p.name for p in log._image_parts] == ["pending", "features_1_cam_head_1.png", "latest"]
