"""Offline checks for shared HTTP 429 pacing across independent Lite actors."""
from types import SimpleNamespace

import pytest

from GCWM import gateway_pacing as pacing, openai_runtime as runtime
from GCWM._backend import Ledger
from GCWM.arms import ArmToolkit


def test_retry_after_parses_seconds_and_http_date(monkeypatch):
    monkeypatch.setattr(pacing, "time", SimpleNamespace(time=lambda: 1445412470.))
    assert pacing.retry_after_seconds("3.5") == 3.5
    assert pacing.retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT") == 10.
    for invalid in ("", "bad", "-1", "inf", "nan", None, "Tue, 20 Oct 2015 07:28:00 GMT"):
        assert pacing.retry_after_seconds(invalid) == 0.


def test_only_post_failure_success_shortens_local_backoff():
    w = pacing.Window()
    w.complete(10., "one", 9., 429, 0.)
    w.complete(20., "old", 8., 200, 0.)
    assert w.reserve(21., "one", 30., 3, 10., 60.) > 0
    w.complete(21., "new", 12., 503, 0.)
    assert w.reserve(22., "one", 30., 3, 10., 60.) > 0
    w.complete(23., "peer", 11., 200, 0.)
    assert w.reserve(23., "one", 30., 3, 10., 60.) == 0


def test_slow_peer_cannot_override_shared_retry_after():
    w = pacing.Window()
    w.complete(10., "one", 8., 429, 35.)
    w.complete(11., "two", 9., 429, 1.)
    w.complete(19., "peer", 9., 200, 0.)
    assert w.reserve(44., "three", 10., 2) > 0
    assert w.reserve(45., "three", 10., 2) == 0
    assert w.reserve(45.01, "four", 10., 2) > 0


def test_shared_file_isolates_models_and_credentials_and_recovers(tmp_path, monkeypatch):
    now = 20.
    monkeypatch.setattr(pacing, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setenv("GCWM_OVERLOAD_CONCURRENCY", "2")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def instance(model="m", key="private-key"):
        return pacing.GatewayPacer.create("https://gateway.invalid", model, key)

    a, b, c = instance(), instance(), instance()
    assert a.path == b.path == c.path
    assert a.path != instance("other").path and a.path != instance(key="other").path
    assert all(x.reserve(20, 0., 0.) == 0. for x in (a, b, c))  # healthy: no cap
    a.complete(429, 2.)
    b.complete(200, 0.)
    assert b.reserve(20, 0., 0.) > 0
    now += 2.1
    assert b.reserve(20, 0., 0.) == 0.
    assert a.reserve(20, 0., 0.) > 0  # stagger
    now += 1.
    assert a.reserve(20, 0., 0.) > 0  # cap
    c.complete(500, 0.)
    assert a.reserve(20, 0., 0.) == 0.
    now += 15.
    assert c.reserve(20, 0., 0.) == 0.  # healthy again
    assert b"private-key" not in a.path.read_bytes()


def test_expired_lease_or_unavailable_cache_cannot_stall_actor(tmp_path, monkeypatch):
    w = pacing.Window(limited_until=40.)
    assert w.reserve(1., "crashed", 1., 1) == 0
    assert w.reserve(2., "new", 1., 1) > 0
    assert w.reserve(8., "new", 1., 1) == 0
    pacer = pacing.GatewayPacer(tmp_path / "absent" / "cache.db", 2)
    assert pacer.reserve(10., 0., 0.) == 0
    assert pacer.reserve(10., 0., pacing.time.monotonic() + 15.) > 0
    pacer.complete(429, 10.)
    monkeypatch.setenv("GCWM_OVERLOAD_CONCURRENCY", "0")
    assert pacing.GatewayPacer.create("u", "model", None) is None


def _run(path, success=lambda: False, **kwargs):
    robot = SimpleNamespace(_backend=SimpleNamespace(env_steps=lambda: 0), _ledger=Ledger(),
                            _take_show_requests=lambda: [], _reported_success=success)
    toolkit = ArmToolkit(robot, workspace=path, images=False, feedback="pure")
    return runtime.run_openai_agent(
        "scene", [], toolkit, model="test", base_url="https://example.invalid/v1", api_key=None,
        max_turns=1, budget_s=30, out_dir=path, lite_mode=True, nudges=0, retries=0, **kwargs)


def test_lite_cancellation_while_queued_never_sends(tmp_path, monkeypatch):
    sleeps = []
    sent = []
    gate = SimpleNamespace(reserve=lambda *_: .3)
    monkeypatch.setattr(runtime.GatewayPacer, "create", lambda *_: gate)
    monkeypatch.setattr(runtime, "httpx_transport", lambda _: lambda *args: sent.append(args))
    _run(tmp_path, sleep=sleeps.append, should_stop=lambda: bool(sleeps))
    assert len(sleeps) == 1 and not sent


def test_lite_retry_after_resends_identical_body_and_reports_header(tmp_path, monkeypatch):
    httpx = pytest.importorskip("httpx")
    sent, sleeps, released = [], [], []

    def respond(request):
        sent.append(request.content)
        if len(sent) == 1:
            return httpx.Response(429, json={}, headers={"Retry-After": "15"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]})

    gate = SimpleNamespace(reserve=lambda *_: 0., complete=lambda *args: released.append(args))
    monkeypatch.setattr(runtime.GatewayPacer, "create", lambda *_: gate)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "Client", lambda **_: client)
        _run(tmp_path, success=lambda: len(sent) == 2, sleep=sleeps.append)
    assert released == [(429, 15.), (200, 0.)]
    assert len(sleeps) == 1 and 15. <= sleeps[0] <= 15.5
    assert len(sent) == 2 and sent[0] == sent[1]


def test_lite_long_backoff_yields_only_after_third_429(tmp_path, monkeypatch):
    claims, sleeps, sent = [], [], []

    def post(*args):
        sent.append(args)
        if len(sent) <= 3:
            return 429, {}
        return 200, {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}

    gate = SimpleNamespace(reserve=lambda *args: claims.append(args) or 0., complete=lambda *_: None)
    monkeypatch.setattr(runtime.GatewayPacer, "create", lambda *_: gate)
    monkeypatch.setattr(runtime, "httpx_transport", lambda _: post)
    monkeypatch.setattr(runtime.random, "random", lambda: .5)
    _run(tmp_path, success=lambda: len(sent) == 4, sleep=sleeps.append)
    assert sleeps == [5., 10., 10.]
    assert [row[1:] for row in claims[:3]] == [(0., 0.)] * 3
    _, failed_at, retry_at = claims[-1]
    assert retry_at - failed_at == pytest.approx(20.)


def test_lite_queue_cannot_outlive_deadline(tmp_path, monkeypatch):
    sent, sleeps = [], []

    def sleep(seconds):
        sleeps.append(seconds)

    gate = SimpleNamespace(reserve=lambda *_: 120.)
    monkeypatch.setattr(runtime.GatewayPacer, "create", lambda *_: gate)
    monkeypatch.setattr(runtime, "httpx_transport", lambda _: lambda *args: sent.append(args))
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: 100. + sum(sleeps))
    _run(tmp_path, sleep=sleep)
    assert sleeps == [30.] and not sent
