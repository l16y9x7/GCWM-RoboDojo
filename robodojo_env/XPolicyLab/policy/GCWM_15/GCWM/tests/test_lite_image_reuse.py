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
