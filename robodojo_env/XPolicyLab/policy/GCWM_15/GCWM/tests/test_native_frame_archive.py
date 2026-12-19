"""An immutable frame can be archived during the next control interval, never beyond a tool."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from GCWM.hosts import robodojo_native as native
from GCWM.hosts.xpolicylab_bridge import Bridge, BridgeEnv


def _observation(step):
    return {
        "vision": {name: {"color": np.full((2, 4, 3), (step, 17, 208), np.uint8)}
                   for name in native.CAMERAS},
        "state": {f"{arm}_arm_joint_state": [0.] * 6 for arm in ("left", "right")},
        "additional_info": {"robodojo": {"step": step}},
    }


def _host(tmp_path):
    bridge = Bridge()
    bridge.update_obs(_observation(0))
    return native.NativeToolkit(BridgeEnv(bridge), None, tmp_path), bridge


def test_snapshot_is_independent_ordered_and_visible_only_after_delivery(tmp_path, monkeypatch):
    host, bridge = _host(tmp_path)
    start = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    write = host.state.record_sim_frame

    def delayed(*args, **kwargs):
        start.set()
        assert release.wait(5)
        write(*args, **kwargs)

    def wait(**_):
        obs = _observation(1)
        bridge.update_obs(obs)
        returned.set()
        obs["vision"]["cam_head"]["color"][:] = 0
        bridge.update_obs(_observation(2))
        return {"steps_used": 2}

    monkeypatch.setattr(host.state, "record_sim_frame", delayed)
    monkeypatch.setitem(host._tools, "wait", wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(host.execute_tool, "wait", {})
        try:
            assert start.wait(5) and returned.wait(5)
            assert not result.done()  # one outstanding write, no unbounded frame queue
        finally:
            release.set()
        assert result.result(timeout=5)["step"] == 1
    frames = host.state.candidates(1)
    assert [r["source_step"] for r in frames] == [1, 2]
    for step, row in enumerate(frames, 1):
        assert row["images"] == {n: native._png(v["color"])
                                 for n, v in _observation(step)["vision"].items()}
    assert host.state.sim_frames(1) == []
    host.state.on_delivery(frames[-1:])()
    assert host.state.sim_frames(1) == [frames[-1]]
    assert host._frame_writer is None and host._frame_write is None
    host.close()


@pytest.mark.parametrize("failure", [native.Cancelled, ValueError, RuntimeError])
def test_frame_drained_even_when_motion_is_interrupted(tmp_path, monkeypatch, failure):
    host, bridge = _host(tmp_path)

    def wait(**_):
        bridge.update_obs(_observation(1))
        raise failure("interrupted")

    monkeypatch.setitem(host._tools, "wait", wait)
    if failure is RuntimeError:
        with pytest.raises(RuntimeError, match="interrupted"):
            host.execute_tool("wait", {})
    else:
        host.execute_tool("wait", {})
    assert host._frame_writer is None and host._frame_write is None
    assert (tmp_path / "steps" / "0001" / "sim_001" / "cam_head.png").is_file()
    host.close()


def test_archive_failure_surfaces_on_tool_thread_and_writer_is_released(tmp_path, monkeypatch):
    host, bridge = _host(tmp_path)
    observed = []

    def fail(*args, **kwargs):
        raise OSError("storage error")

    def wait(**_):
        for n in (1, 2):
            bridge.update_obs(_observation(n))
            observed.append(n)
        return {"steps_used": 2}

    monkeypatch.setattr(host.state, "record_sim_frame", fail)
    monkeypatch.setitem(host._tools, "wait", wait)
    with pytest.raises(OSError, match="storage error"):
        host.execute_tool("wait", {})
    assert observed == [1, 2]
    assert host._frame_writer is None and host._frame_write is None
    host.close()
    host.close()
