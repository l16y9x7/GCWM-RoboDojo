import asyncio
import json
from collections import OrderedDict
from html.parser import HTMLParser

import httpx
import pytest

from XPolicyLab.utils import prompt_capture
from XPolicyLab.utils.prompt_archive import compact_page, export_page
from XPolicyLab.utils.prompt_html import render_request_html
from XPolicyLab.utils.result_paths import allocate_result_directory


class PromptParts(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.roles = []
        self.parts = []
        self.images = []
        self.paths = []
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "article":
            self.roles.append(attrs["data-role"])
        if "data-part" in attrs:
            self.parts.append((len(self.roles), attrs["data-part"], tag))
            self.paths.append(attrs["data-path"])
        if tag == "img":
            self.images.append(attrs["src"])


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBODOJO_RESULT_DIR", str(tmp_path))
    monkeypatch.setattr(prompt_capture, "_fallback", None)
    monkeypatch.setattr(prompt_capture, "_known_runs", OrderedDict())
    for cls in (httpx.Client, httpx.AsyncClient):
        monkeypatch.setattr(cls, "__init__", cls.__init__)
    try:
        import requests
    except ImportError:
        pass
    else:
        monkeypatch.setattr(requests.Session, "send", requests.Session.send)
    prompt_capture.install_prompt_capture({"policy_name": "new-policy", "port": 8081})
    return tmp_path


def test_outgoing_attempts_preserve_images_tools_and_text_in_place(host):
    images = ["data:image/png;base64,QUFB", "data:image/jpeg;base64,QkJC"]
    content = [{"type": "text", "text": "\n<look>"},
               {"type": "image_url", "image_url": {"url": images[0], "detail": "high"}},
               {"type": "text", "text": "between"}, {"type": "image_url", "image_url": images[1]}]
    messages = [
        {"role": "user", "content": content},
        {"role": "assistant", "tool_calls": [{"id": "call_x", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_x", "content": "done"},
    ]
    body = {"model": "test", "messages": messages, "tools": [{"type": "function"}]}
    sent = []

    def respond(request):
        page = logs / f"call_{len(sent) + 1:06d}.html"
        if request.url.path.endswith("/chat/completions"):
            assert page.is_file()
            sent.append(json.loads(request.content))
        return httpx.Response(429 if len(sent) == 1 else 200)

    with prompt_capture.evaluation_scope("run-a"):
        logs = allocate_result_directory(host, {"simulation_run_id": "run-a"}) / "request_log"
        hooks = []
        with httpx.Client(transport=httpx.MockTransport(respond),
                          event_hooks={"request": [hooks.append]}) as client:
            url = "https://example.invalid/v1/chat/completions"
            headers = {"Authorization": "Bearer example-secret"}
            assert client.post(url, headers=headers, json=body).status_code == 429
            assert client.post(url, headers=headers, json=body).status_code == 200
            content.pop()  # The next round trims the image history.
            prompt_capture._sequence.cache_clear()  # A new worker resumes this directory.
            client.post(url, json=body)
            client.post("https://example.invalid/segment", json=body)
    assert len(hooks) == 4
    pages = sorted(logs.glob("call_*.html"))
    assert [p.name for p in pages] == [f"call_{n:06d}.html" for n in (1, 2, 3)]
    sources = PromptParts(pages[0].read_text(encoding="utf-8")).images
    assert sorted((logs / "assets").iterdir()) == sorted(logs / src for src in sources)
    assert [(logs / src).read_bytes() for src in sources] == [b"AAA", b"BBB"]
    for page in pages[:2]:
        html = page.read_text(encoding="utf-8")
        view = PromptParts(html)
        assert view.roles == ["user", "assistant", "tool"]
        assert view.parts == [(1, "1", "span"), (1, "2", "figure"), (1, "3", "span"),
                              (1, "4", "figure"), (3, "1", "span")]
        assert view.paths == ["messages[0].content[0].text", "messages[0].content[1].image_url.url",
                              "messages[0].content[2].text", "messages[0].content[3].image_url",
                              "messages[2].content"]
        assert view.images == sources
        assert "\n&lt;look&gt;" in html and "call_x" in html and "example-secret" not in html
        assert html.index(sources[0]) < html.index("between") < html.index(sources[1])
    assert PromptParts(pages[2].read_text(encoding="utf-8")).images == sources[:1]
    assert sent[2] == body and sent[0] == sent[1]
    for n, (page, request) in enumerate(zip(pages, sent), 1):
        export = host / "standalone.html"
        export_page(page, export)
        assert export.read_bytes() == render_request_html(request, f"第 {n} 次模型调用").encode()


def test_compact_existing_pages_and_export_without_changing_prompt_text(tmp_path):
    image = {"type": "image_url", "image_url": "data:image/png;base64,QUFB"}
    text = {"type": "text", "text": "img-src data: 'self' file:; <img src=\"assets/example.png\">"}
    original = render_request_html({"messages": [{"role": "user", "content": [text, image]}]}, "trial").encode()
    pages = [tmp_path / f"call_{n:06d}.html" for n in (1, 2)]
    for page in pages:
        page.write_bytes(original)
    export = tmp_path / "standalone.html"
    export_page(pages[0], export)
    assert export.read_bytes() == original
    assert compact_page(pages[0])
    assert not compact_page(pages[0])
    asset, = (tmp_path / "assets").iterdir()
    asset.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        export_page(pages[0], export)
    assert export.read_bytes() == original
    assert compact_page(pages[1])  # The intact inline copy repairs the shared image.
    assert list((tmp_path / "assets").iterdir()) == [asset]
    for page in pages:
        export_page(page, export)
        assert export.read_bytes() == original


def test_composed_text_preserves_adjacency_and_image_position():
    image = "data:image/png;base64,QUFB"
    body = {"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "first "},
        {"type": "input_text", "text": "\r\nsecond", "cache_control": {"type": "ephemeral"}},
        {"type": "input_image", "image_url": image},
        {"type": "input_text", "text": " after image"},
    ]}]}
    html = render_request_html(body, "mixed")
    assert "first </span><span " in html
    assert "&#13;\nsecond</span><figure " in html
    assert "</figure><span " in html
    assert html.index(image) < html.index(" after image") < html.index("cache_control")
    assert PromptParts(html).paths == ["input[0].content[0].text", "input[0].content[1].text",
                                       "input[0].content[2].image_url", "input[0].content[3].text"]
    assert PromptParts(render_request_html({"input": "plain"}, "single")).paths == ["input"]


def test_async_calls_from_concurrent_evaluations_use_their_own_directories(host):
    async def run():
        with prompt_capture.evaluation_scope("mapped"):
            mapped = await asyncio.to_thread(allocate_result_directory, host, {"run_id": "mapped"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda _: httpx.Response(200)
        )) as client:
            async def send(run_id):
                with prompt_capture.evaluation_scope(run_id):
                    response = await client.post("https://example.invalid/v1/responses",
                                                 json={"input": f"prompt-for-{run_id}"})
                    assert response.status_code == 200

            await asyncio.gather(send("mapped"), send("unmapped"))
        return mapped

    mapped = asyncio.run(run())
    fallback = host / "_model_requests" / "new-policy-8081" / "unmapped"
    for directory, run_id in ((mapped, "mapped"), (fallback, "unmapped")):
        html = (directory / "request_log" / "call_000001.html").read_text(encoding="utf-8")
        assert f"prompt-for-{run_id}</span>" in html
    assert len(list(host.rglob("call_*.html"))) == 2


def test_requests_transport_recognizes_provider_messages_only(host):
    requests = pytest.importorskip("requests")

    class Reply(requests.adapters.BaseAdapter):
        def send(self, request, **kwargs):
            response = requests.Response()
            response.status_code, response._content = 200, b"{}"
            return response

        def close(self):
            pass

    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"}}
    body = {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [image]}]}]}
    with requests.Session() as client:
        client.mount("https://", Reply())
        url = "https://example.invalid/v1/messages"
        client.post(url, json=body)
        client.post(url, headers={"anthropic-version": "2023-06-01"}, json=body)
    pages = list(host.rglob("call_*.html"))
    assert len(pages) == 1
    view = PromptParts(pages[0].read_text(encoding="utf-8"))
    assert [(pages[0].parent / src).read_bytes() for src in view.images] == [b"AAA"]
    assert view.paths[-1] == "messages[0].content[0].content[0].source.data"
