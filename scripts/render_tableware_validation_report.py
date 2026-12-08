#!/usr/bin/env python3
"""Render a local, self-contained diagnostic page from a real tableware smoke report.

Usage:
    python scripts/render_tableware_validation_report.py \
        --input outputs/validation_63/report.json --output outputs/validation_63/index.html

Only files inside the input report directory can be used as media. No network,
simulator, third-party Python packages, or example observations are needed.
Images and videos below 20 MiB are embedded; larger videos use relative URLs.
The output must also remain inside the report directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import os
from pathlib import Path, PureWindowsPath
from urllib.parse import quote


EMBED_LIMIT = 20 * 1024 * 1024
CAMERAS = (("cam_head", "头部相机"), ("cam_left_wrist", "左腕相机"),
           ("cam_right_wrist", "右腕相机"))
OBJECTS = (("plate", "盘子"), ("fork", "叉子"), ("spoon", "勺子"), ("cup", "杯子"))
PHASES = (
    ("initial", "01", "初始布局", "真实布局加载并静置；预期尚未完成任务。"),
    ("valid_fixture", "02", "正确摆位", "测试脚本直接设置物体位姿，再由真实物理引擎静置；预期通过。"),
    ("lifted_spoon", "03", "抬起勺子", "测试脚本直接抬高勺子并重置奖励记录；预期拒绝成功。"),
)
CHECKS = {
    "initial_not_complete": "初始布局不应成功",
    "clock_advances": "真实物理时钟推进",
    "initial_all_items_supported": "初始四件物品均有桌面接触",
    "grippers_open": "夹爪已打开",
    "synthetic_valid_complete": "人工正确摆位达到稳定成功",
    "valid_distinct_physics_samples": "正确摆位有至少四个不同物理时刻的采样",
    "lifted_spoon_rejected": "抬起勺子后拒绝成功",
    "lifted_spoon_no_table_contact": "抬起的勺子无桌面接触",
}
PHASE_CHECKS = {
    "initial": tuple(CHECKS)[:4],
    "valid_fixture": tuple(CHECKS)[4:6],
    "lifted_spoon": tuple(CHECKS)[6:],
}


def escape(value):
    return html.escape(str(value), quote=True)


def mapping(value):
    return value if isinstance(value, dict) else {}


def number(value, digits=3, factor=1.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "未记录"
    return f"{value * factor:,.{digits}f}"


def tilt_degrees(up_dot):
    if isinstance(up_dot, bool) or not isinstance(up_dot, (int, float)) or not math.isfinite(up_dot):
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, up_dot))))


def badge(value, yes="通过", no="未通过"):
    if value is True:
        return f'<span class="badge pass">{escape(yes)}</span>'
    if value is False:
        return f'<span class="badge fail">{escape(no)}</span>'
    return '<span class="badge pending">未记录</span>'


def safe_media_file(directory, filename):
    """Reject foreign paths, URLs, traversal and symlink escapes on every OS."""
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("未提供有效媒体文件名")
    normalized = filename.replace("\\", "/")
    if (normalized.startswith("/") or ":" in normalized or PureWindowsPath(filename).drive
            or ".." in normalized.split("/")):
        raise ValueError("媒体路径必须位于报告目录内，不能使用绝对路径、URL 或上级目录")
    candidate = (directory / normalized).resolve(strict=True)
    if not candidate.is_relative_to(directory) or not candidate.is_file():
        raise ValueError("媒体文件不在报告目录内，或不是普通文件")
    return candidate


def media_source(directory, output, filename, kind):
    path = safe_media_file(directory, filename)
    ext = path.suffix.lower()
    image_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                   ".webp": "image/webp", ".gif": "image/gif"}
    video_types = {".mp4": "video/mp4", ".webm": "video/webm", ".ogv": "video/ogg"}
    mime = (image_types if kind == "image" else video_types).get(ext)
    if not mime:
        raise ValueError("不支持此媒体格式；不接受 SVG 或 HTML")
    with path.open("rb") as stream:
        header = stream.read(16)
    signatures = {
        "image/png": header.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": header.startswith(b"\xff\xd8\xff"),
        "image/webp": header.startswith(b"RIFF") and header[8:12] == b"WEBP",
        "image/gif": header.startswith((b"GIF87a", b"GIF89a")),
        "video/mp4": header[4:8] == b"ftyp",
        "video/webm": header.startswith(b"\x1a\x45\xdf\xa3"),
        "video/ogg": header.startswith(b"OggS"),
    }
    if not signatures.get(mime):
        raise ValueError("媒体文件内容与声明格式不符")
    if path.stat().st_size < EMBED_LIMIT:
        return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii"), mime
    if kind == "image":
        raise ValueError("图片超过 20 MiB，未嵌入页面")
    relative = Path(os.path.relpath(path, output.parent)).as_posix()
    return quote(relative, safe="/"), mime


def media_card(phase, camera, title, directory, output):
    images, videos = mapping(phase.get("images")), mapping(phase.get("videos"))
    image_info, video_info = mapping(images.get(camera)), mapping(videos.get(camera))
    issues, image_url, video_url, video_mime = [], None, None, None
    for kind, info in (("image", image_info), ("video", video_info)):
        if not info:
            continue
        try:
            if info.get("sha256"):
                path = safe_media_file(directory, info.get("file"))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != str(info["sha256"]).lower():
                    raise ValueError("媒体 SHA-256 与报告记录不一致")
            url, mime = media_source(directory, output, info.get("file"), kind)
            if kind == "image":
                image_url = url
            else:
                video_url, video_mime = url, mime
        except (OSError, ValueError, RuntimeError) as exc:
            issues.append(f'{"图片" if kind == "image" else "视频"}无法加载：{exc}')
    if camera in mapping(phase.get("capture_errors")):
        issues.append("相机采集异常：" + str(phase["capture_errors"][camera]))
    image_markup = (f'<button type="button" class="zoom-trigger" data-zoom-image aria-label="放大{escape(title)}阶段末帧">'
                    f'<img src="{escape(image_url)}" alt="{escape(title)}阶段末帧" loading="lazy"></button>') if image_url else ""
    if video_url:
        poster = f' poster="{escape(image_url)}"' if image_url else ""
        visual = (f'<video controls playsinline preload="metadata"{poster} aria-label="{escape(title)}物理采样视频">'
                  f'<source src="{escape(video_url)}" type="{escape(video_mime)}">浏览器不支持此视频格式。</video>')
        metadata = (f'物理采样动画 · {number(video_info.get("frames"), 0)} 帧 · '
                    f'{number(video_info.get("fps"), 2)} fps · '
                    f'播放 {number(video_info.get("duration_seconds"), 2)} 秒')
        if image_url:
            visual += (f'<details class="snapshot"><summary>查看阶段末帧</summary>'
                       f'{image_markup}</details>')
    elif image_url:
        visual = image_markup
        metadata = "阶段末帧 · 点击放大 · 本阶段未提供视频"
    else:
        visual = '<div class="media-empty">本阶段尚无可用画面</div>'
        metadata = "未记录媒体，不使用演示画面补全"
    issue_html = "".join(f'<p class="media-issue">{escape(issue)}</p>' for issue in issues)
    return (f'<article class="camera-card"><h3>{escape(title)}<small>{escape(camera)}</small></h3>'
            f'{visual}<p class="caption">{metadata}</p>{issue_html}</article>')


def get_samples(phase):
    samples = phase.get("samples")
    if isinstance(samples, list):
        return [item for item in samples if isinstance(item, dict)]
    sample = phase.get("sample")
    return [sample] if isinstance(sample, dict) else []


def stat(label, value):
    return f'<div class="stat"><span>{escape(label)}</span><strong>{value}</strong></div>'


def sample_table(samples):
    rows = []
    for i, sample in enumerate(samples, 1):
        rows.append(f'<tr><td>{i}</td><td>{number(sample.get("physics_time_seconds"))}</td>'
                    f'<td>{number(sample.get("native_steps"), 0)}</td>'
                    f'<td>{badge(sample.get("complete"), "满足", "不满足")}</td>'
                    f'<td>{badge(sample.get("stable_complete"), "达到", "未达到")}</td>'
                    f'<td>{number(sample.get("stable_samples"), 0)}</td>'
                    f'<td>{number(sample.get("reward"), 0)}</td>'
                    f'<td>{number(sample.get("process_score"), 1)}</td></tr>')
    return ('<div class="table-scroll"><table><thead><tr><th>采样</th><th>物理时间 / s</th>'
            '<th>原生步数</th><th>当前条件</th><th>稳定成功</th><th>稳定样本数</th>'
            '<th>奖励</th><th>过程分</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def object_table(sample):
    metrics, contacts, items = (mapping(sample.get(key)) for key in ("metrics", "contact_points", "items"))
    rows = []
    for name, title in OBJECTS:
        item = mapping(metrics.get(name))
        gap = "不适用" if name == "plate" else number(item.get("edge_gap_m"), 2, 100)
        rows.append(f'<tr><th>{title}<small>{name}</small></th><td>{badge(items.get(name), "满足", "不满足")}</td>'
                    f'<td>{number(contacts.get(name), 0)}</td><td>{gap}</td>'
                    f'<td>{number(item.get("bottom_gap_m"), 2, 1000)}</td>'
                    f'<td>{number(item.get("linear_speed_m_s"), 3)}</td>'
                    f'<td>{number(item.get("angular_speed_rad_s"), 3)}</td>'
                    f'<td>{number(tilt_degrees(item.get("up_dot")), 3)}</td></tr>')
    return ('<div class="table-scroll"><table><thead><tr><th>物品</th><th>单项条件</th><th>桌面接触点</th>'
            '<th>盘边间距 / cm</th><th>底面高度差 / mm</th><th>线速度 / m·s⁻¹</th>'
            '<th>角速度 / rad·s⁻¹</th><th>倾角 / °</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def render_phase(key, ordinal, title, description, report, directory, output, active):
    phases, checks = mapping(report.get("phases")), mapping(report.get("checks"))
    phase = mapping(phases.get(key))
    samples = get_samples(phase)
    last = samples[-1] if samples else {}
    phase_results = [checks.get(name) for name in PHASE_CHECKS[key]]
    status = False if any(v is False for v in phase_results) else True if all(v is True for v in phase_results) else None
    summary = f'<div class="section-heading"><div><p class="eyebrow">阶段 {ordinal}</p><h2>{title}</h2></div>{badge(status)}</div>'
    summary += f'<p class="phase-description">{description}</p>'
    if not phase:
        summary += '<p class="empty-note">报告尚未记录此阶段。可能仍在运行，或已在此前发生异常。</p>'
    elif "synthetic_poses" in phase:
        summary += '<p class="source-note">位姿来源：' + (
            '人工构造测试摆位' if phase["synthetic_poses"] is True else
            '加载保存的任务布局' if phase["synthetic_poses"] is False else '未明确记录') + '</p>'
    capture_clock = mapping(phase.get("capture_clock"))
    if capture_clock:
        summary += (f'<p class="muted">拍摄时物理时钟：{number(capture_clock.get("before_seconds"))} → '
                    f'{number(capture_clock.get("after_seconds"))} s；画面对应阶段末状态，具体采样值见下方。</p>')
    for name, error in mapping(phase.get("capture_errors")).items():
        if name not in dict(CAMERAS):
            summary += f'<p class="error">采集异常 [{escape(name)}]：{escape(error)}</p>'
    spoon_tilt = tilt_degrees(mapping(mapping(last.get("metrics")).get("spoon")).get("up_dot"))
    tilt_note = ""
    if key == "valid_fixture" and spoon_tilt is not None and spoon_tilt > 10.0:
        tilt_note = (f'<p class="error">勺子倾角 {number(spoon_tilt, 3)}° 超过 10° 平放阈值。'
                     '此处由报告中的 up_dot 换算，仅说明这一项不满足条件。</p>')
    cards = "".join(media_card(phase, camera, label, directory, output) for camera, label in CAMERAS)
    stats = (stat("阶段末物理时间", number(last.get("physics_time_seconds")) + " s")
             + stat("物理采样次数", str(len(samples)) if phase else "未记录")
             + stat("稳定样本数", number(last.get("stable_samples"), 0))
             + stat("稳定成功", badge(last.get("stable_complete"), "达到", "未达到"))
             + stat("夹爪打开", badge(last.get("grippers_open"), "是", "否"))
             + stat("奖励 / 过程分", number(last.get("reward"), 0) + " / " + number(last.get("process_score"), 1)))
    reasons = last.get("reasons")
    if isinstance(reasons, list) and reasons:
        reason_html = '<ul class="reasons">' + "".join(f'<li>{escape(reason)}</li>' for reason in reasons) + '</ul>'
    elif "reasons" in last and reasons == []:
        reason_html = '<p class="muted">本次采样未记录不满足原因；稳定成功仍以单独字段为准。</p>'
    else:
        reason_html = '<p class="muted">未记录原因。</p>'
    raw = escape(json.dumps(phase, ensure_ascii=False, indent=2))
    hidden = "" if active else " hidden"
    return (f'<section id="phase-{key}" class="phase-panel" role="tabpanel" aria-labelledby="tab-{key}"{hidden}>'
            f'{summary}<div class="camera-grid">{cards}</div><div class="stats">{stats}</div>'
            '<h3 class="subheading">阶段末物体诊断</h3>' + object_table(last)
            + tilt_note
            + f'<p class="muted">叉勺方向点积：{number(mapping(last.get("metrics")).get("parallel_dot"), 5)}。'
            '倾角由物体局部 +Z 与世界 +Z 的点积换算，平放 / 正立阈值为 ≤10°。'
            '间距为碰撞几何投影包围盒的边缘距离；单项条件满足不等于整个任务成功。</p>'
            '<h3 class="subheading">当前条件不满足的原因</h3>' + reason_html
            + '<details class="diagnostic"><summary>逐次物理采样记录</summary>'
            + (sample_table(samples) if samples else '<p class="muted">暂无采样记录。</p>') + '</details>'
            + f'<details class="diagnostic"><summary>原始阶段数据</summary><pre>{raw}</pre></details></section>')


SCRIPT = """document.querySelectorAll('[data-phase]').forEach(function(button) {
  button.addEventListener('click', function() {
    document.querySelectorAll('video').forEach(function(video) { video.pause(); });
    document.querySelectorAll('[data-phase]').forEach(function(tab) {
      var selected = tab === button;
      tab.setAttribute('aria-selected', selected ? 'true' : 'false');
      document.getElementById('phase-' + tab.dataset.phase).hidden = !selected;
    });
  });
});
var imageDialog = document.getElementById('image-dialog');
var zoomedImage = document.getElementById('zoomed-image');
document.querySelectorAll('[data-zoom-image]').forEach(function(button) {
  button.addEventListener('click', function() {
    var source = button.querySelector('img');
    zoomedImage.src = source.currentSrc || source.src;
    zoomedImage.alt = source.alt;
    document.getElementById('image-dialog-title').textContent = source.alt;
    imageDialog.showModal();
  });
});
document.getElementById('close-image-dialog').addEventListener('click', function() { imageDialog.close(); });
imageDialog.addEventListener('click', function(event) { if (event.target === imageDialog) imageDialog.close(); });
imageDialog.addEventListener('close', function() { zoomedImage.removeAttribute('src'); });"""

CSS = """
:root{color-scheme:light;--ink:#142d3b;--muted:#62727c;--line:#dce4e8;--teal:#126e68;--bg:#f3f6f7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:42px 32px 60px}h1,h2,h3,p{margin:0}h1{font-size:clamp(27px,3vw,38px);line-height:1.25;font-weight:750;letter-spacing:-.8px}h2{font-size:24px}h3{font-size:16px}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:1.6px;color:var(--teal);margin-bottom:7px;text-transform:uppercase}.header{display:flex;justify-content:space-between;gap:24px;align-items:center}.subtitle{margin-top:14px;color:var(--muted)}
.badge{display:inline-flex;align-items:center;border-radius:99px;padding:3px 11px;font-size:12px;font-weight:700;white-space:nowrap}.pass{color:#096455;background:#dbf2e9}.fail{color:#a13931;background:#fce7e3}.pending{color:#6a727a;background:#e9edf0}.overall{font-size:15px;padding:10px 18px}
.scope{margin:27px 0 23px;border:1px solid #c6e1da;border-left:4px solid var(--teal);border-radius:9px;background:#edf7f3;padding:18px 21px}.scope strong{display:block;margin-bottom:7px}.scope p{color:#415f59}.scope .facts{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px}.fact{background:white;border:1px solid #d4e7df;border-radius:5px;padding:3px 9px;font-size:13px}
.meta{display:flex;gap:12px 28px;flex-wrap:wrap;color:var(--muted);font-size:13px;margin:0 0 24px;overflow-wrap:anywhere}.meta b{color:var(--ink);font-weight:600}.checks{background:#fff;border:1px solid var(--line);border-radius:12px;padding:21px 24px;margin-top:20px}.checks>summary{font-size:16px}.checks>summary span{font-size:12px;font-weight:400;color:var(--muted);margin-left:10px}.check-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 32px;margin-top:10px}.check{display:flex;justify-content:space-between;gap:12px;align-items:center;padding:10px 0;border-bottom:1px solid #edf1f3}.check small{display:block;font-size:11px;color:var(--muted);overflow-wrap:anywhere}
.tabs{display:flex;gap:7px;margin-bottom:13px}.tabs button{font:inherit;font-weight:650;border:1px solid var(--line);border-radius:9px;cursor:pointer;background:#fff;color:var(--muted);padding:12px 24px}.tabs button[aria-selected=true]{background:var(--ink);border-color:var(--ink);color:#fff}.tabs button:focus-visible{outline:3px solid #50b7b0;outline-offset:2px}.tabs button span{opacity:.6;margin-right:8px}
.phase-panel{background:#fff;border:1px solid var(--line);border-radius:13px;padding:26px}.phase-panel[hidden]{display:none}.section-heading{display:flex;justify-content:space-between;gap:20px;align-items:center}.phase-description{color:var(--muted);margin:10px 0 8px}.source-note{font-size:13px;color:var(--teal);margin-bottom:17px}.empty-note{padding:15px;background:#fff6df;color:#825e19;border-radius:6px;margin:15px 0}.camera-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin:19px 0}.camera-card{border:1px solid var(--line);border-radius:9px;overflow:hidden;min-width:0;background:#f9fbfc}.camera-card h3{padding:12px 14px;font-size:14px;display:flex;justify-content:space-between;gap:8px}.camera-card h3 small{color:var(--muted);font-weight:400;font-size:11px}.camera-card img,.camera-card video{width:100%;display:block;aspect-ratio:4/3;object-fit:contain;background:#14212a}.media-empty{display:grid;place-items:center;aspect-ratio:4/3;color:#8fa5b3;background:#eaf0f3;font-size:13px}.caption{font-size:12px;color:var(--muted);padding:10px 13px}.media-issue{color:#a13931;font-size:12px;padding:0 13px 10px;overflow-wrap:anywhere}.snapshot summary{padding:8px 13px}.snapshot img{aspect-ratio:auto}
.stats{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));border:1px solid var(--line);border-radius:9px;margin:23px 0}.stat{padding:14px 15px;border-right:1px solid var(--line)}.stat:last-child{border:0}.stat>span{display:block;font-size:12px;color:var(--muted);margin-bottom:6px}.stat strong{font-size:18px;font-weight:650}.subheading{margin:24px 0 12px;font-size:16px}.table-scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;text-align:left}th,td{padding:11px 12px;border-bottom:1px solid var(--line);white-space:nowrap}thead{background:#f3f7f8;color:#536973;font-size:12px}tbody th{font-weight:600}th small{display:block;color:var(--muted);font-weight:400;font-size:11px}.muted{color:var(--muted);font-size:12px;margin:12px 0}.reasons{background:#f7f9fa;border-radius:7px;margin:0;padding:13px 16px 13px 34px;color:#4f616a;font:12px/1.8 ui-monospace,monospace;overflow-wrap:anywhere}
.zoom-trigger{display:block;border:0;padding:0;width:100%;background:transparent;cursor:zoom-in}.zoom-trigger:focus-visible{outline:3px solid #50b7b0;outline-offset:-3px}#image-dialog{padding:0;border:1px solid #506170;border-radius:12px;background:#14212a;color:#fff;max-width:94vw;max-height:94vh}#image-dialog::backdrop{background:rgba(9,19,28,.8)}.dialog-content{padding:14px}.dialog-toolbar{display:flex;align-items:center;justify-content:space-between;gap:30px;margin-bottom:12px;font-size:14px}.dialog-toolbar button{border:1px solid #566b7a;border-radius:6px;padding:7px 12px;background:#283d4b;color:white;cursor:pointer;font:inherit}#zoomed-image{display:block;max-width:calc(94vw - 30px);max-height:calc(94vh - 85px);width:auto;height:auto;object-fit:contain}
details.diagnostic{border-top:1px solid var(--line);margin-top:20px;padding-top:14px}summary{cursor:pointer;font-size:13px;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:480px;overflow:auto;background:#f3f6f7;padding:16px;border-radius:8px;font:12px/1.6 ui-monospace,monospace}.error{background:#fff0ec;border:1px solid #f1c7bb;border-radius:8px;padding:18px 20px;margin:18px 0;color:#8a3524;overflow-wrap:anywhere}.footer{margin-top:22px;color:var(--muted);font-size:12px}.footer p{margin:6px 0}.footer code{font-size:11px;overflow-wrap:anywhere}
@media(max-width:1000px){.stats{grid-template-columns:repeat(3,minmax(0,1fr))}.stat:nth-child(3){border-right:0}.stat:nth-child(-n+3){border-bottom:1px solid var(--line)}.camera-card h3{display:block}.camera-card h3 small{display:block}}
@media(max-width:700px){main{padding:24px 14px}.header{align-items:flex-start;flex-direction:column;gap:13px}.check-grid,.camera-grid{grid-template-columns:1fr}.phase-panel{padding:18px 14px}.checks{padding:17px}.tabs{gap:5px}.tabs button{padding:10px 12px;font-size:13px;flex:1}.tabs button span{display:block;margin:0;font-size:10px}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat{border-bottom:1px solid var(--line)}.stat:nth-child(3){border-right:1px solid var(--line)}.stat:nth-child(2n){border-right:0}.stat:nth-child(5){border-bottom:0}.stat strong{font-size:16px}}
@media print{main{max-width:none;padding:0}.tabs,video{display:none}.phase-panel[hidden]{display:block}.phase-panel{break-before:page}.camera-grid{grid-template-columns:repeat(3,1fr)}.checks,.scope{break-inside:avoid}}
"""


def render_report(report, directory, output, *, input_name="report.json", input_sha256=None):
    phases, checks = mapping(report.get("phases")), mapping(report.get("checks"))
    complete = all(name in checks for name in CHECKS) and all(mapping(phases.get(key)) for key, *_ in PHASES)
    if report.get("passed") is False or report.get("error"):
        overall_class, overall_text = "fail", "验证未通过"
    elif report.get("passed") is True and complete and all(value is True for value in checks.values()):
        overall_class, overall_text = "pass", "环境验证通过"
    elif report.get("passed") is True:
        overall_class, overall_text = "pending", "报告不完整或状态不一致"
    else:
        overall_class, overall_text = "pending", "验证尚未完成"
    policy = "未运行 SlimAgent" if report.get("policy_executed") is False else (
        "报告声明运行过策略" if report.get("policy_executed") is True else "策略运行状态未记录")
    llm = "无大模型请求" if report.get("llm_requests") == 0 and not isinstance(report.get("llm_requests"), bool) else (
        f'大模型请求：{number(report.get("llm_requests"), 0)}')
    fixture = "包含人工构造摆位" if report.get("synthetic_fixture") is True else "人工摆位标记未确认"
    simulation = "真实仿真 smoke" if report.get("kind") == "tableware_environment_smoke" else "报告类型未确认"
    facts = "".join(f'<span class="fact">{escape(text)}</span>' for text in (simulation, fixture, policy, llm))
    check_rows = []
    for key in dict.fromkeys((*CHECKS, *checks)):
        check_rows.append(f'<div class="check"><div>{escape(CHECKS.get(key, key))}<small>{escape(key)}</small></div>'
                          f'{badge(checks.get(key))}</div>')
    check_count = len(check_rows)
    passed_count = sum(value is True for value in checks.values())
    tabs = "".join(f'<button id="tab-{key}" type="button" role="tab" data-phase="{key}" '
                   f'aria-controls="phase-{key}" aria-selected="{str(i == 0).lower()}"><span>{ordinal}</span>{title}</button>'
                   for i, (key, ordinal, title, _) in enumerate(PHASES))
    panels = "".join(render_phase(key, ordinal, title, description, report, directory, output, i == 0)
                     for i, (key, ordinal, title, description) in enumerate(PHASES))
    errors = ""
    for key, label in (("error", "运行异常"), ("cleanup_error", "清理阶段异常")):
        if report.get(key):
            errors += f'<div class="error"><strong>{label}</strong><p>{escape(report[key])}</p></div>'
    if report.get("traceback"):
        errors += f'<details class="diagnostic"><summary>错误堆栈</summary><pre>{escape(report["traceback"])}</pre></details>'
    script_hash = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
    csp = ("default-src 'none'; img-src 'self' data:; media-src 'self' data:; style-src 'unsafe-inline'; "
           f"script-src 'sha256-{script_hash}'; base-uri 'none'; form-action 'none'; connect-src 'none'")
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{escape(csp)}">
<title>餐具关系摆放 · 仿真诊断报告</title><style>{CSS}</style></head><body><main>
<header class="header"><div><p class="eyebrow">RoboDojo · Task 09 · Environment Validation</p><h1>按语言关系布置餐具</h1>
<p class="subtitle">真实仿真诊断报告 · arrange_tableware_relations</p></div>
<span class="badge overall {overall_class}">{overall_text}</span></header>
<aside class="scope"><div class="facts">{facts}</div><strong>这份报告验证资产、接触与任务判定，不代表策略完成了任务。</strong>
<p>正确摆位和抬勺反例由测试脚本直接设置物体位姿，再推进物理仿真。画面只展示本报告的实际采集内容，不补充演示数据。</p></aside>
<div class="meta"><span>运行耗时 <b>{number(report.get("wall_seconds"), 2)} s</b></span>
<span>物理步长 <b>{number(report.get("physics_dt"), 4)} s</b></span><span>设备 <b>{escape(report.get("device", "未记录"))}</b></span>
<span>输入 <b>{escape(input_name)}</b></span></div>{errors}
<nav class="tabs" role="tablist" aria-label="切换验证阶段">{tabs}</nav>{panels}
<details class="checks"><summary>验证检查项<span>{passed_count} / {check_count} 项通过 · 点击展开</span></summary><div class="check-grid">{"".join(check_rows)}</div></details>
<footer class="footer"><p>阅读方式：初始布局与抬勺阶段“不满足当前条件”是预期结果，请以对应检查项是否通过为准。过程分可能累计，最终成功以 stable_complete 和奖励为准。</p>
<p>视频若提供，表示该阶段按所标 fps 编码的逐帧物理采样；播放时长不等于仿真物理时长。静态末帧不能证明完整机器人动作或策略能力。</p>
<p>稳定判定要求不同物理时刻的采样。重复读取或墙钟等待不能代替物理推进；这是采样稳定性验证，不是连续接触证明。</p>
<p>布局：<code>{escape(report.get("layout", "未记录"))}</code><br>布局 SHA-256：<code>{escape(report.get("layout_sha256", "未记录"))}</code><br>
报告 SHA-256：<code>{escape(input_sha256 or "未记录")}</code></p></footer>
<noscript><p class="empty-note">浏览器未启用 JavaScript：只能查看首个阶段。完整数据仍保存在 report.json。</p></noscript>
</main><dialog id="image-dialog" aria-labelledby="image-dialog-title"><div class="dialog-content"><div class="dialog-toolbar"><strong id="image-dialog-title">阶段画面</strong><button id="close-image-dialog" type="button">关闭 · Esc</button></div><img id="zoomed-image" alt=""></div></dialog><script>{SCRIPT}</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="smoke 生成的 report.json")
    parser.add_argument("--output", type=Path, required=True, help="报告目录内的 HTML 输出路径")
    args = parser.parse_args(argv)
    source = args.input.resolve(strict=True)
    directory = source.parent
    output = args.output.resolve()
    if not output.is_relative_to(directory) or output == source or output.suffix.lower() not in (".html", ".htm"):
        parser.error("--output 必须为输入报告目录内的 .html/.htm 文件，且不能覆盖输入报告")
    raw = source.read_bytes()
    report = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(report, dict):
        parser.error("输入报告必须为 JSON object")
    if report.get("kind") != "tableware_environment_smoke":
        parser.error("输入不是 tableware_environment_smoke 报告")
    rendered = render_report(report, directory, output, input_name=source.name,
                             input_sha256=hashlib.sha256(raw).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(json.dumps({"output": str(output), "bytes": output.stat().st_size,
                      "report_passed": report.get("passed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
