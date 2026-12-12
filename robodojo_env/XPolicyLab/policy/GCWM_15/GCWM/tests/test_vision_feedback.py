"""Host diagnostics and model-visible image measurement errors."""

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pytest

from GCWM import geometry
from GCWM.hosts import robodojo_sight, sam3_local


@pytest.mark.parametrize("without_stdout", [False, True])
def test_sam3_timings_stay_on_host_and_preserve_request_id(monkeypatch, without_stdout):
    host, out, err = io.StringIO(), io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "__stdout__", None if without_stdout else host)
    monkeypatch.setattr(sys, "__stderr__", host)
    requests = []

    def reply(request, timeout):
        requests.append(request.get_header("X-request-id"))
        sam3_local._timing_event("sam3_backend_timing", request_id=requests[-1])
        return io.BytesIO(b'{"found":false}')

    monkeypatch.setattr(sam3_local.urllib.request, "urlopen", reply)
    client = sam3_local.RemoteSam3("http://localhost")
    with redirect_stdout(out), redirect_stderr(err):
        print('{"event":"sam3_client_timing","user":true}')
        result = client.segment(np.zeros((2, 3, 3), dtype=np.uint8), text_prompt="object")
    assert not result.found
    assert out.getvalue() == '{"event":"sam3_client_timing","user":true}\n'
    assert not err.getvalue()
    events = [json.loads(line) for line in host.getvalue().splitlines()]
    assert [event["event"] for event in events] == ["sam3_backend_timing", "sam3_client_timing"]
    assert requests[0] and all(event["request_id"] == requests[0] for event in events)
    assert events[1]["http_status"] == 200


def test_out_of_bounds_reports_the_first_bad_pixel_and_uses_the_view_dimensions():
    view = robodojo_sight.View(np.eye(3), np.eye(4), shape=(12, 20))
    assert geometry.intersect_plane(view, (11.99, 19.99), -1, None, None).shape == (3,)
    for pixel in [(12, 0), (-1, 3), (0, 20), (7, -0.5)]:
        with pytest.raises(ValueError) as exc:
            geometry.intersect_plane(view, pixel, -1, None, None)
        message = str(exc.value)
        assert str(tuple(map(float, pixel))) in message
        assert "0 <= row < 12 and 0 <= col < 20" in message
        assert "original camera image" in message and "overview" not in message


def test_bad_multiview_pixel_names_view_and_point_and_keeps_gap_unknown():
    view = robodojo_sight.head_view()
    observations = [(view, [[10, 20], [15, 30]]), (view, [[10, 20], [252, 640]])]
    with pytest.raises(ValueError) as exc:
        geometry.triangulate(observations)
    message = str(exc.value)
    assert "observations[1] rc[1] = (252.0, 640.0)" in message
    assert "0 <= row < 480 and 0 <= col < 640" in message
    result = geometry.approach_gap(observations, [0, 0, -1], 2)
    assert result == {"status": "unknown", "reason": message}
