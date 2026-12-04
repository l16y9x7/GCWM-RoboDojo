"""Render the outgoing model request as an offline HTML document."""

from __future__ import annotations

import json
import re
from html import escape

_STYLE = """
:root{color-scheme:light;--ink:#162e3c;--muted:#446373;--line:#cddade}
*{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:var(--ink);
font:16px/1.55 Inter,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1050px;margin:auto;padding:30px clamp(14px,4vw,48px) 60px}
header{border-bottom:2px solid #22746c;padding-bottom:18px}h1{font-size:28px;margin:0}
h2{font-size:18px;margin:0}p{margin:4px 0}a{color:#00635e;text-underline-offset:3px}
.meta,figcaption,.label{color:var(--muted);font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:18px;margin-top:10px}
article,aside{background:white;border:1px solid var(--line);border-radius:8px;margin-top:16px;padding:16px}
.parts{display:flex;align-items:start;flex-wrap:wrap;gap:12px}
.part{width:100%;min-width:0}.part.image{flex:1 1 280px;max-width:520px}
figure{margin:0}img{display:block;max-width:100%;height:auto;border-radius:4px}
.label{margin:9px 0 4px;font-weight:600}
pre{margin:0;background:#f6f8f8;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere;
font:14px/1.55 ui-monospace,Consolas,"Microsoft YaHei",monospace;max-height:30rem;overflow:auto}
summary{cursor:pointer;font-weight:600}details+details{margin-top:10px}
details pre{margin-top:6px}article:target,figure:target{outline:2px solid #27867a}
"""


def _pre(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return "<pre><span>" + escape(text, quote=False) + "</span></pre>"


def _details(label: str, value: object, *, expanded: bool = False) -> str:
    state = " open" if expanded else ""
    return f"<details{state}><summary>{escape(label)}</summary>{_pre(value)}</details>"


def _image(part: dict) -> tuple[str, dict] | None:
    kind = part.get("type")
    if kind in ("image_url", "input_image"):
        image = part.get("image_url")
        if isinstance(image, dict) and isinstance(image.get("url"), str):
            options = {k: v for k, v in part.items() if k not in ("type", "image_url")}
            if image_fields := {k: v for k, v in image.items() if k != "url"}:
                options["image_url"] = image_fields
            return image["url"], options
        if isinstance(image, str):
            return image, {k: v for k, v in part.items() if k not in ("type", "image_url")}
    if kind == "image" and isinstance(part.get("source"), dict):
        source = part["source"]
        options = {k: v for k, v in part.items() if k not in ("type", "source")}
        if source.get("type") == "base64":
            return f'data:{source.get("media_type", "")};base64,{source.get("data", "")}', options
        if isinstance(source.get("url"), str):
            return source["url"], options
    return None


def render_request_html(body: dict, title: str) -> str:
    """Use the request's message and content order, including the image bytes supplied by the caller."""
    messages = body.get("messages", body.get("input", []))
    if not isinstance(messages, list):
        messages = [{"role": "user", "content": messages}]
    image_count = 0

    def render_parts(parts, message_number: int, prefix: str = "") -> str:
        nonlocal image_count
        if not isinstance(parts, list):
            parts = [parts]
        blocks = []
        for index, part in enumerate(parts, 1):
            position = f"{prefix}{index}"
            item = part if isinstance(part, dict) else {}
            img = _image(item)
            if img is None:
                label = escape(str(item.get("type") or ("text" if isinstance(part, str) else "content")))
                if item.get("type") == "tool_result" and "content" in item:
                    fields = {k: v for k, v in item.items() if k not in ("type", "content")}
                    content = _details("工具结果字段", fields, expanded=True) if fields else ""
                    content += render_parts(item["content"], message_number, f"{position}.")
                elif item.get("type") in ("text", "input_text", "output_text") and "text" in item:
                    content = _pre(item["text"])
                    fields = {k: v for k, v in item.items() if k not in ("type", "text")}
                    if fields:
                        content += _details("文本参数", fields)
                else:
                    content = _pre(part)
                blocks.append(
                    f'<div class="part" data-part="{position}"><div class="label">片段 {position} · '
                    f'{label}</div>{content}</div>'
                )
                continue
            url, options = img
            image_count += 1
            label = f"图片 {image_count} · 消息 {message_number} / 片段 {position}"
            if re.match(r"^data:image/(?:png|jpeg|jpg|gif|webp|avif);base64,", url, re.I):
                preview = f'<img src="{escape(url, quote=True)}" alt="{label}" loading="lazy">'
            else:
                preview = _pre(url)
                if url.lower().startswith(("http://", "https://")):
                    preview += f'<a href="{escape(url, quote=True)}" rel="noreferrer">打开请求中的图片地址</a>'
            if options:
                preview += _details("图像参数", options)
            blocks.append(f'<figure class="part image" id="image-{image_count}" data-part="{position}">'
                          f'<figcaption class="label">{label}</figcaption>{preview}</figure>')
        return '<div class="parts">' + "".join(blocks) + "</div>"

    articles = []
    for m, message in enumerate(messages, 1):
        msg = message if isinstance(message, dict) else {"content": message}
        role = str(msg.get("role") or msg.get("type") or "input")
        content_key = "output" if msg.get("type") == "function_call_output" else "content"
        parts = msg.get(content_key, [])
        extra = {k: v for k, v in msg.items() if k not in ("role", content_key)}
        if content_key not in msg and msg.get("type") in ("input_image", "input_text"):
            parts, extra = [msg], {}
        fields = _details("消息字段 · " + ", ".join(extra), extra, expanded=True) if extra else ""
        articles.append(
            f'<article id="message-{m}" data-role="{escape(role, quote=True)}"><h2>消息 {m} · '
            f'{escape(role)}</h2>{render_parts(parts, m)}{fields}</article>'
        )

    # Instructions and tools are independent request fields. Keep them outside the message sequence.
    instructions = "".join(f"<aside><h2>{k}</h2>{_pre(body[k])}</aside>"
                           for k in ("system", "instructions") if k in body)
    params = {k: v for k, v in body.items() if k not in ("messages", "input", "tools", "instructions", "system")}
    settings = _details("工具定义（tools）", body["tools"]) if "tools" in body else ""
    settings += _details("请求参数", params) if params else ""
    nav = []
    if image_count:
        nav.append('<a href="#image-1">跳到第一张图</a>')
    if articles:
        nav.append(f'<a href="#message-{len(articles)}">跳到末条消息</a>')
    if settings:
        nav.append('<a href="#settings">工具及请求参数</a>')
    return ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'img-src data:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">'
            f"<title>{escape(title)}</title><style>{_STYLE}</style></head><body><main>"
            f"<header><h1>{escape(title)}</h1><p class=\"meta\">{escape(str(body.get('model') or ''))}"
            f" · {len(articles)} 条消息 · {image_count} 张图片</p><nav>{''.join(nav)}</nav></header>"
            f"{instructions}{''.join(articles)}"
            + (f'<aside id="settings">{settings}</aside>' if settings else "")
            + "</main></body></html>\n")
