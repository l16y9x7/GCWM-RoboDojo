"""Per-episode selection of images in the model's conversation history."""

from __future__ import annotations

import io
from dataclasses import dataclass

from .review import CAMERAS


@dataclass(frozen=True)
class ImageSettings:
    low_water: int = 24
    duplicate_threshold: float = 1.0  # mean absolute RGB difference on a 0–255 scale
    thumbnail_side: int = 32
    half_life: float = 6.0
    wrist_after: int | None = None

    def __post_init__(self):
        if self.low_water < 1 or self.thumbnail_side < 1 or not self.half_life > 0:
            raise ValueError("Invalid image manager water level, thumbnail size or half-life")
        if not 0 <= self.duplicate_threshold <= 255 or (
            self.wrist_after is not None and self.wrist_after < 0
        ):
            raise ValueError("Invalid image manager duplicate threshold or wrist age")


@dataclass(frozen=True)
class ImageAction:
    description: str
    arms: frozenset[str]
    failed_arms: frozenset[str] = frozenset()
    failed: bool = False


@dataclass(frozen=True)
class ImageInfo:
    camera: str | None
    kind: str
    cell: int
    action: int
    description: str
    error_packet: bool = False


@dataclass(frozen=True)
class HistoryImage:
    identifier: int
    info: ImageInfo

    def placeholder(self) -> str:
        camera = self.info.camera or "image"
        where = f"第 {self.info.cell} 段后" if self.info.cell else "开场"
        return f"[已移除 {camera} · {where} · {self.info.description} · img_{self.identifier:04d}]"


def camera_name(label: str) -> str | None:
    return next((camera for camera in CAMERAS if camera in label), None)


def thumbnail(png: bytes, side: int) -> bytes | None:
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(png)) as image:
            return image.convert("RGB").resize((side, side), Image.Resampling.BOX).tobytes()
    except (OSError, ValueError, UnidentifiedImageError):
        return None  # An undecodable image cannot be certified as a duplicate.


class ImageManager:
    WEIGHTS = {"endpoint": 4, "display": 3, "review": 2}
    ERROR_ACTION_LIMIT = 4

    def __init__(self, high_water: int, settings: ImageSettings):
        if not 1 <= settings.low_water < high_water:
            raise ValueError("Image manager requires 1 <= low_water < max_context_images")
        self.settings = settings
        self.high_water = high_water
        self.cell = 0
        self.action = 0
        self.images: dict[int, HistoryImage] = {}
        self.opening: int | None = None
        self.latest: dict[str, tuple[int, bytes | None]] = {}
        self.error_action: int | None = None
        self.error_arms = frozenset()
        self.placeholders = 0
        self._admitted = self._deduplicated = self._evicted = 0

    def advance_cell(self, cell: int) -> None:
        self.cell = max(self.cell, cell)

    def advance(self, action: ImageAction, *, has_error_packet: bool) -> int:
        self.action += 1
        if self.error_action is not None:
            if not action.failed and self.error_arms:
                self.error_arms -= action.arms
                if not self.error_arms:
                    self.error_action = None
            if self.error_action is not None and self.action - self.error_action >= self.ERROR_ACTION_LIMIT:
                self.error_action = None
                self.error_arms = frozenset()
        if has_error_packet:
            self.error_action = self.action
            self.error_arms = action.failed_arms or action.arms
        return self.action

    def admit(self, identifier: int, info: ImageInfo, pixels: bytes | None = None) -> str | None:
        """Store the image, or return a text reference to its retained endpoint."""
        self.advance_cell(info.cell)
        if info.kind == "endpoint" and info.camera:
            previous = self.latest.get(info.camera)
            if not info.error_packet and pixels is not None and previous and previous[1] is not None:
                distance = sum(abs(a - b) for a, b in zip(pixels, previous[1])) / len(pixels)
                if distance < self.settings.duplicate_threshold:
                    self._deduplicated += 1
                    self.placeholders += 1
                    return f"[{info.camera} 与 #{previous[0]} 相同]"
            self.latest[info.camera] = (identifier, pixels)
        if info.kind == "opening" and info.camera == "cam_head" and self.opening is None:
            self.opening = identifier
        self.images[identifier] = HistoryImage(identifier, info)
        self._admitted += 1
        return None

    def protected(self) -> dict[str, list[int]]:
        error = [key for key, image in self.images.items()
                 if image.info.error_packet and image.info.action == self.error_action]
        return {"opening": [] if self.opening is None else [self.opening],
                "latest": [entry[0] for entry in self.latest.values()], "error_review": error}

    def compact(self) -> list[HistoryImage]:
        if len(self.images) <= self.high_water:
            return []
        protected = {key for group in self.protected().values() for key in group}
        candidates = sorted((im for key, im in self.images.items() if key not in protected),
                            key=self._priority)
        removed = candidates[:len(self.images) - self.settings.low_water]
        for image in removed:
            del self.images[image.identifier]
        self.placeholders += len(removed)
        self._evicted += len(removed)
        return removed

    def _priority(self, image: HistoryImage) -> tuple[float, int]:
        info = image.info
        age = self.cell - info.cell
        weight = self.WEIGHTS.get(info.kind, 1)
        wrist_after = self.settings.wrist_after
        if wrist_after is not None and info.camera and info.camera.endswith("_wrist") and age > wrist_after:
            weight *= 0.5
        return weight * 0.5 ** (age / self.settings.half_life), image.identifier

    def request_stats(self) -> dict:
        stats = dict(sent=len(self.images), admitted=self._admitted, deduplicated=self._deduplicated,
                     evicted=self._evicted, compacted=self._evicted > 0, placeholders=self.placeholders,
                     protected=self.protected())
        self._admitted = self._deduplicated = self._evicted = 0
        return stats
