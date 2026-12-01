from __future__ import annotations

import mimetypes
import math
import uuid

from dataclasses import dataclass, field
from enum import Enum
import heapq
from pathlib import Path
from typing import Any

from .asset_list import MediaType, SequentialAssetList
from .media_formats import (
    MEDIA_FORMATS,
)
from .prompt_text import remove_atomic_token
from .source_locations import normalize_source_locations
from ..local_references.models import normalize_local_reference
from ...utils.render import (
    FRAME_RANGE_DEFAULT_RESOLUTION,
    FRAME_RANGE_MODE_FRAMES,
    FRAME_RANGE_MODE_TIME,
    RenderType,
    display_frame_range_for_asset,
    normalize_frame_range_mode,
    normalize_frame_range_resolution,
)


MEDIA_REF_LABELS: dict[MediaType, tuple[str, ...]] = {
    MediaType.IMAGE: ("图片", "Img"),
    MediaType.AUDIO: ("音频", "Aud"),
    MediaType.VIDEO: ("视频", "Vid"),
}

# Keep the legacy media helpers limited to formats that the generation
# transport can upload directly.  Scene/library entry points use
# ``MEDIA_FORMATS`` with ``include_conversion=True`` to expose the wider set.
IMAGE_SUFFIXES = MEDIA_FORMATS.extensions(
    MediaType.IMAGE, capability="generation_reference", include_conversion=False,
)
VIDEO_SUFFIXES = MEDIA_FORMATS.extensions(
    MediaType.VIDEO, capability="generation_reference", include_conversion=False,
)
AUDIO_SUFFIXES = MEDIA_FORMATS.extensions(
    MediaType.AUDIO, capability="generation_reference", include_conversion=False,
)


class MediaSource(str, Enum):
    FILE = "file"
    CAMERA = "camera"
    FRAME = "frame"
    VIDEO_FRAME_RANGE = "video_frame_range"

    @property
    def is_render_source(self) -> bool:
        return self in (MediaSource.CAMERA, MediaSource.FRAME, MediaSource.VIDEO_FRAME_RANGE)

    @property
    def display_name(self) -> str:
        names = {
            MediaSource.FILE: "File",
            MediaSource.CAMERA: "Camera",
            MediaSource.FRAME: "Frame",
            MediaSource.VIDEO_FRAME_RANGE: "Video Frame Range",
        }
        return names.get(self, "File")


def infer_media_type(path: str) -> MediaType:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return MediaType.IMAGE
    if suffix in VIDEO_SUFFIXES:
        return MediaType.VIDEO
    if suffix in AUDIO_SUFFIXES:
        return MediaType.AUDIO

    mime_type = mimetypes.guess_type(path)[0] or ""
    if mime_type.startswith("video/"):
        return MediaType.VIDEO
    if mime_type.startswith("audio/"):
        return MediaType.AUDIO
    return MediaType.IMAGE


@dataclass
class MediaAsset:
    path: str
    media_type: MediaType = MediaType.IMAGE
    seq: int = 0
    type_seq: int = 0
    name: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    source_type: MediaSource = MediaSource.FILE
    render_type: RenderType = RenderType.CAMERA_RENDER
    frame: int = 0
    frame_start: int = 0
    frame_end: int = 0
    frame_range_mode: str = FRAME_RANGE_MODE_FRAMES
    duration_seconds: float = 0.0
    camera_name: str = ""
    resolution: str = FRAME_RANGE_DEFAULT_RESOLUTION
    preview_path: str = ""
    video_time: float = -1.0
    video_frame: int = -1
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)

    def __post_init__(self):
        try:
            timestamp = float(self.video_time)
            self.video_time = timestamp if math.isfinite(timestamp) and timestamp >= 0 else -1.0
        except (TypeError, ValueError, OverflowError):
            self.video_time = -1.0
        try:
            self.video_frame = max(-1, int(self.video_frame))
        except (TypeError, ValueError, OverflowError):
            self.video_frame = -1
        try:
            self.media_type = MediaType(self.media_type)
        except ValueError:
            self.media_type = infer_media_type(self.path)
        try:
            self.source_type = MediaSource(self.source_type)
        except ValueError:
            self.source_type = MediaSource.FILE
        if self.source_type == MediaSource.VIDEO_FRAME_RANGE:
            self.media_type = MediaType.VIDEO
            self.frame_range_mode = normalize_frame_range_mode(self.frame_range_mode)
            try:
                duration_seconds = float(self.duration_seconds)
            except (TypeError, ValueError):
                duration_seconds = 0.0
            if (
                math.isfinite(duration_seconds)
                and self.frame_range_mode == FRAME_RANGE_MODE_TIME
                and duration_seconds > 0.0
            ):
                duration_seconds = float(max(1, int(round(duration_seconds))))
            self.duration_seconds = (
                duration_seconds
                if math.isfinite(duration_seconds) and duration_seconds >= 0.0
                else 0.0
            )
            self.camera_name = str(self.camera_name or "")
            self.resolution = normalize_frame_range_resolution(self.resolution)
        try:
            self.render_type = RenderType(self.render_type)
        except ValueError:
            self.render_type = RenderType.NO
        if not self.name:
            if self.source_type.is_render_source:
                self.name = self.source_type.display_name
            else:
                self.name = Path(self.path).stem

    def __str__(self) -> str:
        return self.path

    def __fspath__(self) -> str:
        return self.path

    def __eq__(self, other: object) -> bool:
        if isinstance(other, MediaAsset):
            return self.path == other.path and self.media_type == other.media_type
        if isinstance(other, str):
            return self.path == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.path, self.media_type))

    def normalized_frame_range(self) -> tuple[int, int]:
        return display_frame_range_for_asset(self, use_active_scene=False)

    def to_dict(self) -> dict[str, Any]:
        frame_start = self.frame_start
        frame_end = self.frame_end
        if self.source_type == MediaSource.VIDEO_FRAME_RANGE:
            frame_start, frame_end = self.normalized_frame_range()
        return {
            "path": self.path,
            "source_locations": normalize_source_locations(self.source_locations),
            "local_reference": normalize_local_reference(self.local_reference),
            "media_type": self.media_type.value,
            "seq": self.seq,
            "type_seq": self.type_seq,
            "name": self.name,
            "id": self.id,
            "source_type": self.source_type.value,
            "render_type": self.render_type,
            "frame": self.frame,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "frame_range_mode": self.frame_range_mode,
            "duration_seconds": self.duration_seconds,
            "camera_name": self.camera_name,
            "resolution": self.resolution,
            "preview_path": self.preview_path,
            "video_time": self.video_time,
            "video_frame": self.video_frame,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MediaAsset:
        raw_duration = data.get("duration_seconds", 0.0)
        try:
            duration_seconds = float(raw_duration or 0.0)
        except (TypeError, ValueError):
            duration_seconds = 0.0
        return cls(
            path=str(data.get("path", "")),
            source_locations=normalize_source_locations(data.get("source_locations")),
            local_reference=normalize_local_reference(data.get("local_reference")),
            media_type=data.get("media_type") or infer_media_type(str(data.get("path", ""))),
            seq=int(data.get("seq", 0)),
            type_seq=int(data.get("type_seq", 0)),
            name=str(data.get("name", "")),
            id=str(data.get("id", uuid.uuid4().hex[:8])),
            source_type=data.get("source_type", MediaSource.FILE),
            render_type=data.get("render_type", RenderType.NO),
            frame=int(data.get("frame", 0)),
            frame_start=int(data.get("frame_start", 0)),
            frame_end=int(data.get("frame_end", 0)),
            frame_range_mode=str(data.get("frame_range_mode", FRAME_RANGE_MODE_FRAMES)),
            duration_seconds=duration_seconds,
            camera_name=str(data.get("camera_name", "")),
            resolution=str(data.get("resolution", FRAME_RANGE_DEFAULT_RESOLUTION)),
            preview_path=str(data.get("preview_path", "")),
            video_time=data.get("video_time", -1.0),
            video_frame=data.get("video_frame", -1),
        )


class MediaAssetList(SequentialAssetList[MediaAsset]):
    def __init__(self):
        super().__init__()
        self._next_type_seq: dict[MediaType, int] = {}
        self._recycled_type_seqs: dict[MediaType, list[int]] = {}

    def snapshot_state(self):
        return {
            **super().snapshot_state(), "next_type_seq": dict(self._next_type_seq),
            "recycled_type_seqs": {kind: list(values) for kind, values in self._recycled_type_seqs.items()},
            "type_seqs": [asset.type_seq for asset in self._items],
        }

    def restore_state(self, state):
        super().restore_state(state)
        self._next_type_seq = dict(state["next_type_seq"])
        self._recycled_type_seqs = {kind: list(values) for kind, values in state["recycled_type_seqs"].items()}
        for asset, type_seq in zip(self._items, state.get("type_seqs", ())):
            asset.type_seq = type_seq

    def swap_content(self, first: int, second: int) -> None:
        """Exchange two slots' content, keeping each slot's numbers.

        Same-type slots also keep their id and type ordinal, so prompt tags stay
        on the slot. A different-type swap changes the slot's tag kind, so
        each asset keeps its own id and type ordinal (its tag follows it).
        """
        first_asset, second_asset = self._items[first], self._items[second]
        self._items[first], self._items[second] = second_asset, first_asset
        first_asset.seq, second_asset.seq = second_asset.seq, first_asset.seq
        if first_asset.media_type == second_asset.media_type:
            first_asset.id, second_asset.id = second_asset.id, first_asset.id
            first_asset.type_seq, second_asset.type_seq = second_asset.type_seq, first_asset.type_seq

    def renumber_by_position(self) -> dict[tuple[str, int], tuple[str, int]]:
        """Assign ``seq`` and per-type ``type_seq`` from display order.

        Prompt tokens for media lists use ``type_seq``, so the returned map is
        keyed by ``(media_type, type_seq)``.
        """
        changes: dict[tuple[str, int], tuple[str, int]] = {}
        counters: dict[MediaType, int] = {}
        for index, asset in enumerate(self._items, start=1):
            asset.seq = index
            type_seq = counters.get(asset.media_type, 0) + 1
            counters[asset.media_type] = type_seq
            if asset.type_seq != type_seq:
                kind = asset.media_type.value
                changes[(kind, asset.type_seq)] = (kind, type_seq)
                asset.type_seq = type_seq
        self._next_seq = len(self._items) + 1
        self._recycled_seqs.clear()
        self._next_type_seq = {media_type: count + 1 for media_type, count in counters.items()}
        self._recycled_type_seqs = {}
        return changes

    def _alloc_type_seq(self, media_type: MediaType) -> int:
        recycled = self._recycled_type_seqs.setdefault(media_type, [])
        if recycled:
            return heapq.heappop(recycled)
        next_seq = self._next_type_seq.get(media_type, 1)
        self._next_type_seq[media_type] = next_seq + 1
        return next_seq

    def _recycle_type_seq(self, asset: MediaAsset):
        if asset.type_seq <= 0:
            return
        heapq.heappush(self._recycled_type_seqs.setdefault(asset.media_type, []), asset.type_seq)

    def _append_media_asset(self, asset: MediaAsset) -> MediaAsset:
        self._append_asset(asset)
        if asset.type_seq <= 0:
            asset.type_seq = self._alloc_type_seq(asset.media_type)
        else:
            self._next_type_seq[asset.media_type] = max(self._next_type_seq.get(asset.media_type, 1), asset.type_seq + 1)
        return asset

    def add(self, path: str, name: str = "", media_type: MediaType | str | None = None) -> MediaAsset:
        resolved_type = MediaType(media_type) if media_type is not None else infer_media_type(path)
        asset = MediaAsset(path=path, seq=self._alloc_seq(), type_seq=self._alloc_type_seq(resolved_type), name=name, media_type=resolved_type)
        self._items.append(asset)
        return asset

    def add_render_source(
        self,
        source: MediaSource,
        *,
        media_type: MediaType | str = MediaType.IMAGE,
        frame_start: int = 0,
        frame_end: int = 0,
        frame_range_mode: str = FRAME_RANGE_MODE_FRAMES,
        duration_seconds: float = 0.0,
        camera_name: str = "",
        resolution: str = FRAME_RANGE_DEFAULT_RESOLUTION,
    ) -> MediaAsset:
        media_type = MediaType(media_type)
        source = MediaSource(source)
        if source == MediaSource.VIDEO_FRAME_RANGE:
            media_type = MediaType.VIDEO
        asset = MediaAsset(
            path="",
            seq=self._alloc_seq(),
            type_seq=self._alloc_type_seq(media_type),
            name=source.display_name,
            media_type=media_type,
            source_type=source,
            render_type=RenderType.FAST_RENDER,
            frame_start=frame_start,
            frame_end=frame_end,
            frame_range_mode=frame_range_mode,
            duration_seconds=duration_seconds,
            camera_name=camera_name,
            resolution=resolution,
        )
        self._items.append(asset)
        return asset

    def replace(
        self,
        index: int,
        path: str,
        name: str = "",
        media_type: MediaType | str | None = None,
    ) -> MediaAsset:
        old = self._items[index]
        resolved_type = MediaType(media_type) if media_type is not None else infer_media_type(path)
        if resolved_type == old.media_type:
            type_seq = old.type_seq
        else:
            self._recycle_type_seq(old)
            type_seq = self._alloc_type_seq(resolved_type)
        asset = MediaAsset(path=path, seq=old.seq, type_seq=type_seq, name=name, media_type=resolved_type)
        self._items[index] = asset
        return asset

    @classmethod
    def from_dict_list(cls, data: list[dict[str, Any]]) -> MediaAssetList:
        asset_list = cls()
        for item in data:
            asset_list._items.append(MediaAsset.from_dict(item))
        asset_list._restore_next_seq()
        asset_list._restore_type_seqs()
        return asset_list

    def _restore_type_seqs(self):
        for asset in self.sorted_by_seq():
            if asset.type_seq <= 0:
                asset.type_seq = self._alloc_type_seq(asset.media_type)
            else:
                self._next_type_seq[asset.media_type] = max(self._next_type_seq.get(asset.media_type, 1), asset.type_seq + 1)

    def by_type_seq(self, media_type: MediaType | str, type_seq: int) -> MediaAsset | None:
        media_type = MediaType(media_type)
        for asset in self._items:
            if asset.media_type == media_type and asset.type_seq == type_seq:
                return asset
        return None

    def remove(self, index: int) -> MediaAsset:
        asset = super().remove(index)
        self._recycle_type_seq(asset)
        return asset

    def pop(self, index: int = -1) -> MediaAsset:
        if index < 0:
            index += len(self._items)
        return self.remove(index)

    def append(self, item: object):
        if isinstance(item, str):
            self.add(item)
        elif isinstance(item, MediaAsset):
            self._append_media_asset(item)
        else:
            raise TypeError(f"Expected str or MediaAsset, got {type(item)}")


def build_media_ref(asset: MediaAsset) -> str:
    label = MEDIA_REF_LABELS.get(asset.media_type, ("媒体",))[0]
    return f"[{label}{asset.type_seq}]"


def remove_media_ref(prompt: str, media_type: MediaType, type_seq: int) -> str:
    for label in MEDIA_REF_LABELS.get(MediaType(media_type), ()):
        token = f"[#{label}{type_seq}#]"
        prompt = remove_atomic_token(prompt, token)
    return prompt
