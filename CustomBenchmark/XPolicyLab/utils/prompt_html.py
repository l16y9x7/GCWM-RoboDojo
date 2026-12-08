"""Render the outgoing model request as an offline HTML document."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from html import escape

_STYLE = """
:root { color-scheme: light; --ink: #172c32; --muted: #4b666b; --line: #d1deda; --accent: #006559; }
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: #f1f5f3; font: 16px/1.65 Inter, "Segoe UI", "Microsoft YaHei", sans-serif; }
main { max-width: 990px; margin: 0 auto; padding: 32px clamp(12px, 3vw, 40px) 64px; }
.page-head { margin-bottom: 20px; }
h1 { margin: 0; font-size: clamp(22px, 3.5vw, 32px); }
h2 { margin: 0; font-size: 16px; }
p { margin: 4px 0; }
.meta, figcaption, .source { color: var(--muted); font-size: 13px; }
nav, .message-head, figcaption { display: flex; align-items: baseline; gap: 6px 14px; flex-wrap: wrap; }
nav { margin-top: 8px; }
.image-index { margin-top: 10px; }
.image-group { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; font-size: 14px; }
.image-group code { color: var(--muted); }
a { color: var(--accent); text-underline-offset: 3px; }
.transcript, aside { background: white; border: 1px solid var(--line); border-radius: 8px; }
article, aside { padding: 20px clamp(14px, 3vw, 32px); }
article + article { border-top: 1px solid var(--line); }
.message-head { margin-bottom: 12px; }
.message-head h2 { color: var(--accent); }
.prompt-text, pre { white-space: pre-wrap; overflow-wrap: anywhere; tab-size: 4; }
.flow { display: block; min-width: 0; }
.prompt-text { font: 15px/1.65 ui-monospace, Consolas, "Microsoft YaHei", monospace; }
figure { margin: 12px 0; scroll-margin-block-start: 28vh; }
figure img { display: block; max-width: 100%; height: auto; border-radius: 4px; }
figcaption { margin-top: 4px; overflow-wrap: anywhere; }
figure:target img { outline: 2px solid var(--accent); outline-offset: 2px; }
.fields, aside { margin-top: 14px; }
summary { color: var(--muted); cursor: pointer; }
pre { margin: 4px 0; padding: 8px 12px; background: #f4f7f6; font: 14px/1.55 ui-monospace, Consolas, monospace; }
"""


def _pre(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return "<pre><span>" + escape(text, quote=False) + "</span></pre>"


def _details(label: str, value: object, *, expanded: bool = False) -> str:
    state = " open" if expanded else ""
    return f"<details{state}><summary>{escape(label)}</summary>{_pre(value)}</details>"


def _image(part: dict) -> tuple[str, str, dict] | None:
    kind = part.get("type")
    if kind in ("image_url", "input_image"):
        image = part.get("image_url")
        if isinstance(image, dict) and isinstance(image.get("url"), str):
            options = {k: v for k, v in part.items() if k not in ("type", "image_url")}
            if image_fields := {k: v for k, v in image.items() if k != "url"}:
                options["image_url"] = image_fields
            return image["url"], "image_url.url", options
        if isinstance(image, str):
            return image, "image_url", {k: v for k, v in part.items() if k not in ("type", "image_url")}
    if kind == "image" and isinstance(part.get("source"), dict):
        source = part["source"]
        options = {k: v for k, v in part.items() if k not in ("type", "source")}
        if source.get("type") == "base64":
            url = f'data:{source.get("media_type", "")};base64,{source.get("data", "")}'
            return url, "source.data", options
        if isinstance(source.get("url"), str):
            return source["url"], "source.url", options
    return None


def render_request_html(body: dict, title: str, *, image_source: Callable[[str], str] | None = None) -> str:
    """Use the request's message and content order, including the image bytes supplied by the caller."""
    image_links = []
    image_groups = []
    shared_images = False

    def render_parts(parts, base: str, notes: list[str], prefix: str = "") -> str:
        nonlocal shared_images
        indexed = isinstance(parts, list)
        blocks = []
        for index, part in enumerate(parts if indexed else [parts], 1):
            position = f"{prefix}{index}"
            path = f"{base}[{index - 1}]" if indexed else base
            item = part if isinstance(part, dict) else {}
            kind = item.get("type")
            attrs = f'data-part="{position}"'

            if kind == "tool_result" and "content" in item:
                fields = {k: v for k, v in item.items() if k not in ("type", "content")}
                if fields:
                    notes.append(_details(path, fields, expanded=True))
                nested = render_parts(item["content"], f"{path}.content", notes, f"{position}.")
                blocks.append(f'<div {attrs} data-path="{path}">{nested}</div>')
                continue

            img = _image(item)
            if img is not None:
                url, field, options = img
                source = f"{path}.{field}"
                number = len(image_links) + 1
                image_links.append(f'<a href="#image-{number}">图 {number}</a>')
                if re.match(r"^data:image/(?:png|jpeg|jpg|gif|webp|avif);base64,", url, re.I):
                    src = image_source(url) if image_source else url
                    shared_images |= src != url
                    visual = f'<img src="{escape(src, quote=True)}" alt="图 {number}" loading="lazy">'
                else:
                    visual = _pre(url)
                    if url.lower().startswith(("http://", "https://")):
                        visual += f'<a href="{escape(url, quote=True)}" rel="noreferrer">打开请求中的图片地址</a>'
                if options:
                    notes.append(_details(f"图 {number} 的参数 · {path}", options))
                blocks.append(
                    f'<figure id="image-{number}" {attrs} data-path="{source}">{visual}'
                    f'<figcaption>图 {number}<code>{source}</code></figcaption></figure>'
                )
                continue

            if isinstance(part, str) or (kind in ("text", "input_text", "output_text")
                                         and isinstance(item.get("text"), str)):
                if isinstance(part, str):
                    text = part
                else:
                    text = item["text"]
                    fields = {k: v for k, v in item.items() if k not in ("type", "text")}
                    if fields:
                        notes.append(_details(f"文本参数 · {path}", fields))
                    path += ".text"
                # Keep adjacent text parts adjacent, including any whitespace supplied by the API caller.
                literal = escape(text, quote=False).replace("\r", "&#13;")
                blocks.append(
                    f'<span class="prompt-text" {attrs} data-path="{path}" title="{path}">{literal}</span>'
                )
            else:
                blocks.append(f'<div {attrs} data-path="{path}">{_pre(part)}</div>')
        return "".join(blocks)

    def flow(parts, path: str, notes: list[str]) -> str:
        start = len(image_links)
        content = render_parts(parts, path, notes) if parts is not None else ""
        if len(image_links) > start:
            image_groups.append(
                f'<div class="image-group"><code>{path}</code>{"".join(image_links[start:])}</div>'
            )
        return f'<div class="flow">{content}</div>'

    # Top-level instructions are a separate API field, preceding the ordered message transcript.
    instructions = []
    for key in ("system", "instructions"):
        if key in body:
            notes = []
            content = flow(body[key], key, notes)
            instructions.append(f'<aside><h2>{key}</h2>{content}{"".join(notes)}</aside>')

    articles = []
    key = "messages" if "messages" in body else "input"
    messages = body.get(key, [])
    indexed = isinstance(messages, list)
    for m, message in enumerate(messages if indexed else [messages], 1):
        path = f"{key}[{m - 1}]" if indexed else key
        msg = message if isinstance(message, dict) else {}
        role = str(msg.get("role") or msg.get("type") or ("user" if key == "input" else "input"))
        content_key = "output" if msg.get("type") == "function_call_output" else "content"
        content_path = f"{path}.{content_key}"
        parts = msg.get(content_key)
        extra = {k: v for k, v in msg.items() if k not in ("role", content_key)}
        if not isinstance(message, dict) or msg.get("type") in ("input_image", "input_text"):
            parts, content_path, extra = message, path, {}
        notes = []
        content = flow(parts, content_path, notes)
        if "tool_calls" in extra:
            notes.append(_details(f"工具调用 · {path}.tool_calls", extra.pop("tool_calls"), expanded=True))
        if extra:
            notes.append(_details("消息字段 · " + ", ".join(extra), extra, expanded=parts is None))
        fields = f'<div class="fields">{"".join(notes)}</div>' if notes else ""
        articles.append(
            f'<article id="message-{m}" data-role="{escape(role, quote=True)}"><div class="message-head">'
            f'<h2>{escape(role)}</h2><code class="source">{path}</code></div>{content}{fields}</article>'
        )

    params = {k: v for k, v in body.items() if k not in ("messages", "input", "tools", "instructions", "system")}
    settings = _details("工具定义（tools）", body["tools"]) if "tools" in body else ""
    settings += _details("请求参数", params) if params else ""
    nav = []
    index = ""
    if image_links:
        nav.append('<a href="#image-1">看首张图和上文</a>')
        index = (f'<details class="image-index"><summary>查看图片分布（{len(image_groups)} 个输入字段）</summary>'
                 f'{"".join(image_groups)}</details>')
    if articles:
        nav.append(f'<a href="#message-{len(articles)}">跳到末条消息</a>')
    if settings:
        nav.append('<a href="#settings">工具及请求参数</a>')
    image_policy = "data: 'self' file:" if shared_images else "data:"
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            f"img-src {image_policy}; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
            f"<title>{escape(title)}</title><style>{_STYLE}</style></head><body><main>"
            f'<header class="page-head"><h1>{escape(title)}</h1><p class="meta">{escape(str(body.get("model") or ""))}'
            f' · {len(articles)} 条消息 · {len(image_links)} 张图片</p><nav aria-label="图文定位">{"".join(nav)}</nav>{index}</header>'
            f'{"".join(instructions)}<section class="transcript" aria-label="按发送顺序拼装的输入">{"".join(articles)}</section>'
            + (f'<aside id="settings">{settings}</aside>' if settings else "")
            + "</main></body></html>\n")
