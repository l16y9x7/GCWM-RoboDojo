"""Episode-local summaries from pinned official RoboDojo demonstrations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .hosts import robodojo_kinematics as kin

REVISION = "118aedd788d902d9a4e4de5f3053ebb98ce1aead"
FPS = 25
PREVIEW_FILTER = "format=rgb24,scale=64:48:flags=area,format=gray"
DEMO_MAX_IMAGES = 12
PAUSE_SPEED_M_S = 0.01
PAUSE_FRAMES = 5
GRIP_CLOSED = 0.35
GRIP_OPEN = 0.65
WIDTH_OFFSET_M = 0.002
WIDTH_PER_OPENING_M = 0.109
# Thirds of the public default 1.4 m x 1.1 m table, centered at (0, -0.05).
# RoboDojo env_cfg/scene/default.yml and layout_manager.py::select_table.
LATERAL_BOUNDARIES_M = (-1.4 / 6, 1.4 / 6)
DEPTH_BOUNDARIES_M = (-0.05 - 1.1 / 6, -0.05 + 1.1 / 6)
CAMERAS = {"head": "observation.images.cam_high",
           "left": "observation.images.cam_left_wrist", "right": "observation.images.cam_right_wrist"}
NO_DEMO_TEXT = "No demonstration is available for this episode."


class DemoDataError(RuntimeError):
    """The public input is missing or does not match the fixed revision."""


@dataclass(frozen=True, repr=False)
class DemoSet:
    directory: Path
    episodes: tuple[int, ...]


def demos_for_task(directory, task_name):
    if not directory or not task_name:
        return None
    root = Path(directory).expanduser().resolve()
    try:
        index = json.loads((root / "task_index.json").read_bytes())
        identity = index.get(task_name.removesuffix("_random"))
        if identity is None or task_name == "dlc" or task_name.removesuffix("_random") == "dlc":
            return None
        if type(identity) is not int or not 0 <= identity < 35:
            raise ValueError("Invalid index")
        return DemoSet(root, tuple(range(identity * 100, identity * 100 + 100)))
    except (OSError, ValueError, TypeError):
        raise DemoDataError("Official demonstration data cannot be loaded.") from None


@dataclass(frozen=True)
class VideoClip:
    path: Path
    begin: float
    end: float

    @property
    def length(self):
        return round((self.end - self.begin) * FPS)


class Dataset:
    def __init__(self, path):
        import pyarrow.parquet as pq

        self.path = path
        manifest = json.loads((path / "source-manifest.json").read_bytes())
        info = json.loads((path / "meta" / "info.json").read_bytes())
        if manifest.get("revision") != REVISION or info.get("fps") != FPS:
            raise DemoDataError("Official demonstration revision or frame rate does not match.")
        self.episodes = {}
        for file in sorted((path / "meta" / "episodes").glob("*/*.parquet")):
            table = pq.ParquetFile(file)
            cols = [key for key in table.schema_arrow.names if not key.startswith("stats/") and key != "tasks"]
            self.episodes.update((row["episode_index"], row) for row in table.read(columns=cols).to_pylist())
        if len(self.episodes) != 3500:
            raise DemoDataError("Official demonstration episode index is incomplete.")

    @lru_cache(maxsize=3)
    def data(self, chunk, file):
        import pyarrow.parquet as pq

        source = self.path / "data" / f"chunk-{chunk:03}" / f"file-{file:03}.parquet"
        return pq.ParquetFile(source).read(columns=["index", "episode_index", "frame_index",
                                                    "task_index", "observation.state", "action"])

    def states(self, episode):
        row = self.episodes[episode]
        table = self.data(row["data/chunk_index"], row["data/file_index"])
        offset = row["dataset_from_index"] - table["index"][0].as_py()
        if offset < 0:
            raise DemoDataError("Invalid official demonstration state offset.")
        piece = table.slice(offset, row["length"])
        frames = np.asarray(piece["frame_index"])
        if (len(piece) != row["length"] or not np.array_equal(frames, np.arange(row["length"]))
                or not np.all(np.asarray(piece["episode_index"]) == episode)
                or not np.all(np.asarray(piece["task_index"]) == episode // 100)):
            raise DemoDataError("Official demonstration frames do not match the episode index.")
        states = np.asarray(piece["observation.state"].to_pylist(), dtype=float)
        actions = np.asarray(piece["action"].to_pylist(), dtype=float)
        if states.shape != (len(piece), 16) or actions.shape != states.shape or not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise DemoDataError("Invalid official demonstration state or action shape.")
        return states

    def clip(self, episode, camera):
        row = self.episodes[episode]
        prefix = "videos/" + CAMERAS[camera] + "/"
        chunk, index = row[prefix + "chunk_index"], row[prefix + "file_index"]
        path = self.path / "videos" / CAMERAS[camera] / f"chunk-{chunk:03}" / f"file-{index:03}.mp4"
        clip = VideoClip(path, row[prefix + "from_timestamp"], row[prefix + "to_timestamp"])
        if clip.length < 1:
            raise DemoDataError("Invalid official demonstration clip window.")
        return clip

    def frame(self, episode, camera, step, *, preview=False):
        clip = self.clip(episode, camera)
        # One-frame short clips use their own last frame, never the next clip's first frame.
        step = min(max(step, 0), clip.length - 1)
        seek = clip.begin + step / FPS
        args = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                "-ss", f"{seek:.6f}", "-i", str(clip.path), "-t", f"{clip.end-seek:.6f}",
                "-vf", PREVIEW_FILTER if preview else "format=rgb24",
                "-filter_threads", "1", "-frames:v", "1", "-threads", "1",
                "-f", "rawvideo" if preview else "image2pipe"]
        if not preview:
            args.extend(["-c:v", "png"])
        try:
            frame = subprocess.run([*args, "-"], check=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            raise DemoDataError("An official demonstration frame could not be decoded.") from None
        if not frame or (preview and len(frame) != 64 * 48):
            raise DemoDataError("An official demonstration clip returned an invalid frame.")
        return frame


@lru_cache(maxsize=2)
def dataset(path):
    return Dataset(path)


def gray_preview(image):
    if isinstance(image, (str, Path)):
        image = Path(image).read_bytes()
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
               "-i", "pipe:0", "-vf", PREVIEW_FILTER, "-filter_threads", "1",
               "-frames:v", "1", "-threads", "1", "-f", "rawvideo", "-"]
    try:
        pixels = subprocess.run(command, input=image, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        raise DemoDataError("The opening image could not be decoded.") from None
    if len(pixels) != 64 * 48:
        raise DemoDataError("Invalid opening image dimensions.")
    return np.frombuffer(pixels, dtype=np.uint8).astype(np.float32)


@dataclass(frozen=True)
class Event:
    step: int
    arm: str
    kind: str
    before: float
    after: float


@dataclass
class Hand:
    tcp: np.ndarray
    rotations: np.ndarray
    openings: np.ndarray
    speed: np.ndarray


def trajectory(states):
    hands = {}
    for arm, start in (("left", 0), ("right", 8)):
        columns = states[:, start:start+8]
        rotations = np.asarray([kin.rot_from_quat(row[3:7]) for row in columns])
        poses = np.repeat(np.eye(4)[None,...], len(columns), axis=0)
        poses[:, :3, :3] = rotations
        poses[:, :3, 3] = columns[:, :3]
        tcp = np.asarray([kin.tcp(pose) for pose in poses])
        speed = np.r_[0, np.linalg.norm(np.diff(tcp, axis=0), axis=1) * FPS]
        hands[arm] = Hand(tcp, rotations, np.clip(columns[:, 7], 0, 1), speed)
    return hands


def segment(hands):
    events = []
    for arm, hand in hands.items():
        opening = hand.openings
        closed = opening[0] <= GRIP_CLOSED
        for step, value in enumerate(opening[1:], 1):
            if not closed and value <= GRIP_CLOSED:
                closed, kind = True, "close"
            elif closed and value >= GRIP_OPEN:
                closed, kind = False, "open"
            else:
                continue
            start = step
            if kind == "close":
                while start > 0 and opening[start] < GRIP_OPEN:
                    start -= 1
            else:
                while start > 0 and opening[start] > GRIP_CLOSED:
                    start -= 1
            events.append(Event(step, arm, kind, float(opening[start]), float(value)))
        pause = 0
        for step, speed in enumerate(hand.speed):
            pause = pause + 1 if speed < PAUSE_SPEED_M_S else 0
            if pause == PAUSE_FRAMES:
                idx = step - PAUSE_FRAMES + 1
                events.append(Event(idx, arm, "pause", float(opening[idx]), float(opening[idx])))
    return sorted(events, key=lambda e: (e.step, e.arm, e.kind))


def coarse(position):
    x, y = position[:2]
    where = ("left", "center", "right")[int(np.searchsorted(LATERAL_BOUNDARIES_M, x))]
    depth = ("near", "middle", "far")[int(np.searchsorted(DEPTH_BOUNDARIES_M, y))]
    return f"{where}/{depth}"


def _width(opening):
    return 100 * (WIDTH_OFFSET_M + WIDTH_PER_OPENING_M * opening)


def _heights(event, hand, events):
    if event.kind != "close":
        return "—"
    own = [e for e in events if e.arm == event.arm]
    previous = [e.step for e in own if e.kind == "pause" and e.step < event.step]
    next_events = [e.step for e in own if e.kind in ("open", "pause") and e.step > event.step]
    end = next_events[0] if next_events else len(hand.tcp)-1
    height = hand.tcp[event.step, 2]
    hover = f"{100 * (hand.tcp[previous[-1], 2] - height):.1f}" if previous else "—"
    lift = 100 * (hand.tcp[event.step:end+1, 2].max() - height)
    return f"{hover} / {lift:.1f}"


def describe(hands, events):
    size = len(hands["left"].tcp)
    used = [name for name, hand in hands.items() if (hand.speed >= PAUSE_SPEED_M_S).any()]
    total = f"{size - 1} steps ({size} observed frames). Moving arms: {', '.join(used) or 'none'}."
    lines = [
        "| stage | steps | arm | change | opening before → after (~width cm) | pitch/yaw/roll | Δxyz cm | rotation while closed | hover / lift cm | region |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    edges = sorted({0, size-1, *(e.step for e in events)})
    for stage, end in enumerate(edges):
        first = edges[max(0, stage-1)]
        moving = {side: hand.speed[first:end+1] >= PAUSE_SPEED_M_S for side,hand in hands.items()}
        overlap = (moving["left"] & moving["right"]).any()
        at_end = [event for event in events if event.step == end]
        for side, hand in hands.items():
            observations = [event for event in at_end if event.arm == side]
            if not observations and not moving[side].any():
                continue
            start, final = hand.tcp[first], hand.tcp[end]
            distance = ", ".join(f"{100 * m:+.1f}" for m in final-start)
            angles = "/".join(f"{angle:.0f}°" for angle in kin.angles(hand.rotations[end]))
            turns = "—"
            grip = hand.openings[first:end+1]
            if (grip <= GRIP_CLOSED).all():
                turns = f"{kin.rotation_error(hand.rotations[first], hand.rotations[end]):.1f}°"
            for activity in observations or [Event(end, side, "motion", float(grip[0]), float(grip[-1]))]:
                switch = f"{activity.before:.2f} → {activity.after:.2f} ({_width(activity.before):.1f} → {_width(activity.after):.1f})"
                arm = f"{side} (overlap)" if overlap else side
                lines.append(f"| {stage} | {first}–{end} | {arm} | {activity.kind} | {switch} | {angles} | "
                             f"{distance} | {turns} | {_heights(activity, hand, events)} | {coarse(final)} |")
    return total, "\n".join(lines)


def keyframe_keys(events, last):
    candidates = [(0, "head", "opening")]
    candidates.extend((event.step, camera, event.kind) for event in events for camera in ("head", event.arm))
    candidates.append((last, "head", "closing"))
    pairs = {}
    for step, camera, kind in candidates:
        pairs[(step,camera)] = kind
    pairs[(0,"head")] = "opening"
    pairs[(last,"head")] = "closing"
    endpoint = {(0,"head"),(last,"head")}
    middle = [key for key in pairs if key not in endpoint]
    if len(middle) > DEMO_MAX_IMAGES - len(endpoint):
        indexes = np.linspace(0,len(middle)-1,DEMO_MAX_IMAGES-len(endpoint),dtype=int)
        middle = [middle[i] for i in indexes]
    keys = sorted(endpoint | set(middle), key=lambda k: (k[0], k[1]!="head", k[1]))
    return [(step, camera, pairs[(step,camera)]) for step,camera in keys]


@dataclass
class DemoBrief:
    text: str
    images: list
    audit: dict
    events: list


def prepare(demos, opening, step_budget, *, exclude=()):
    started = time.perf_counter()
    source = dataset(demos.directory)
    reference = gray_preview(opening).ravel()
    ids = [episode for episode in demos.episodes if episode not in exclude]

    def distance(episode):
        gray = np.frombuffer(source.frame(episode,"head",0,preview=True),dtype=np.uint8).astype(np.float32)
        return float(np.linalg.norm(gray-reference)), episode

    with ThreadPoolExecutor(max_workers=4) as executor:
        chosen = sorted(executor.map(distance, ids))[:2]
    if len(chosen) != 2:
        raise DemoDataError("Fewer than two official demonstrations are available.")
    sections = ["## Demonstration (official data, recorded in ANOTHER layout of this scene)",
                f"Your step budget in this episode: {step_budget}.",
                "Use the stages to understand the method. Derive every target from the current images.",
                "Displacements and heights are relative. Rotation while closed is an estimate."]
    events_for_audit = []
    images = []
    for label, (score, identity) in zip(("A", "B"), chosen):
        states = source.states(identity)
        hands = trajectory(states)
        events = segment(hands)
        total, table = describe(hands, events)
        image_note = "images captioned DEMONSTRATION A" if label == "A" else "no images"
        sections.extend([f"Demonstration {label} ({image_note}): {total}", table])
        for event in events:
            hand=hands[event.arm]
            events_for_audit.append((event.arm,hand.tcp[event.step],hand.rotations[event.step]))
        if label == "A":
            for index,(step,cam,kind) in enumerate(keyframe_keys(events,len(states)-1),1):
                name=f"demoA_s{index:02d}_step{step:04d}_{cam}.png"
                caption=f"DEMONSTRATION A · step {step}, {cam} camera, {kind}"
                images.append((name,caption,source.frame(identity,cam,step)))
    text="\n\n".join(sections)
    audit=dict(revision=REVISION, selected=[dict(episode=identity,distance=score) for score,identity in chosen],
               images=len(images),sha256=hashlib.sha256(text.encode()).hexdigest(),
               duration_s=time.perf_counter()-started)
    return DemoBrief(text, images, audit, events_for_audit)


def write_audit(episode_dir, brief):
    directory=episode_dir/"demo"
    directory.mkdir()
    (directory/"demonstration.md").write_text(brief.text,encoding="utf-8")
    for name, _, data in brief.images:
        (directory/name).write_bytes(data)
    (directory/"demo.json").write_text(json.dumps(brief.audit,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def proximity(brief, targets):
    """Count model move targets near a same-arm demonstration event, for the receipt only."""
    matches=0
    compared=0
    for target in targets:
        arm,xyz=target.get("arm"),target.get("xyz")
        if arm not in ("left","right") or not isinstance(xyz,(tuple,list)) or len(xyz)!=3:
            continue
        if any(target.get(key) is None for key in ("pitch","yaw","roll")):
            continue
        rot=kin.orientation(target["pitch"],target["yaw"],target["roll"])
        compared+=1
        matches+=any(owner==arm and np.linalg.norm(np.asarray(xyz)-point)<=.01
                     and kin.rotation_error(rot,rotation)<=5
                     for owner,point,rotation in brief.events)
    return dict(compared=compared,matches=matches)
