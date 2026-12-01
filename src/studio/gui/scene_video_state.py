"""Per-board playback intent and exact presentation-frame selection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math


POSITION_PROP = "bas_video_position"
PAUSED_PROP = "bas_video_manual_paused"
MUTED_PROP = "bas_video_muted"
SOURCE_PROP = "bas_video_position_source"
MAX_CACHED_BOARDS = 8
SEEK_INTERVAL = 0.08
# Keep one recent decoder warm for ordinary back-and-forth hover changes.
DECODER_IDLE_GRACE = 10.0
HOVER_PREVIEW_DELAY = 0.2
FRAME_CACHE_BYTES = 128 * 1024 * 1024


def finite_position(value, duration=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return min(max(0.0, number), duration) if duration > 0 else max(0.0, number)


@dataclass
class FrameSelection:
    """Find adjacent/containing frames by actual PTS, never average FPS."""
    target: float
    direction: int = 0
    previous: object | None = None
    future: object | None = None
    done: bool = False

    def feed(self, frame):
        pts = float(frame.pts)
        if self.direction == 0 and abs(pts - self.target) < 1e-8:
            self.done = True
            return frame
        if self.direction > 0:
            if pts > self.target + 1e-8:
                self.done = True
                return frame
            self.previous = frame
            return None
        boundary = pts >= self.target - 1e-8 if self.direction < 0 else pts > self.target + 1e-8
        if boundary:
            self.done = True
            self.future = frame
            return self.previous or frame
        self.previous = frame
        return None

    def finish(self):
        self.done = True
        return self.previous


@dataclass
class BoardVideoState:
    key: int
    name: str
    path: str
    source: str
    position: float = 0.0
    duration: float = 0.0
    fps: float = 24.0
    manual_paused: bool = True
    manual_playing: bool = False
    selected: bool = False
    hover_preview: bool = False
    hover_since: float | None = None
    hover_reentry_required: bool = False
    muted: bool = False
    ended: bool = False
    hovered: bool = False
    frame: object | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=6))
    replay: deque = field(default_factory=deque)
    pending: tuple[float, int] | None = None
    last_request: tuple[float, int] | None = None
    selecting: FrameSelection | None = None
    preview_origin: tuple[float, bool] | None = None
    last_seek_at: float = -1e30
    last_used: float = 0.0
    idle_since: float = 0.0
    persist_requested: bool = False
    opening: object | None = None
    opening_generation: int = 0
    generation: int = 0
    error: str = ""
    was_playing: bool = False

    @property
    def loading(self):
        return self.opening is not None or self.pending is not None or self.selecting is not None

    @property
    def playing(self):
        return (self.wants_playback and self.preview_origin is None and not self.loading
                and not self.error and self.frame is not None)

    @property
    def wants_playback(self):
        return self.manual_playing or (self.hover_preview and not self.selected)

    def request(self, position, direction=0):
        request = (finite_position(position, self.duration), int(direction))
        if not direction and self.last_request == request:
            return False
        if self.pending == request or (self.selecting is not None and (self.selecting.target, self.selecting.direction) == request):
            return False
        if not direction and not self.loading and self.frame is not None and abs(self.position - request[0]) < 1e-8:
            return False
        self.pending = request
        self.last_request = request
        self.selecting = None
        self.generation += 1
        return True

    def preview(self, position):
        if self.preview_origin is None:
            self.preview_origin = self.saved_values()[:2]
        self.request(position)

    def restore_preview(self):
        if self.preview_origin is None:
            return False
        position, self.manual_paused = self.preview_origin
        self.preview_origin = None
        self.persist_requested = True
        self.request(position)
        return True

    def commit(self, position):
        self.preview_origin = None
        self.manual_paused = True
        self.manual_playing = self.hover_preview = False
        self.ended = False
        self.persist_requested = True
        return self.request(position)

    def saved_values(self):
        # A save while hovering a timeline never commits its temporary preview.
        position, paused = self.preview_origin or (self.position, self.manual_paused)
        if self.persist_requested and self.preview_origin is None:
            # A confirmed seek survives save_pre while the worker is finding its
            # containing frame. Directional steps have no resolved PTS yet.
            if self.pending is not None and self.pending[1] == 0:
                position = self.pending[0]
            elif self.pending is None and self.selecting is not None and self.selecting.direction == 0:
                position = self.selecting.target
        return finite_position(position, self.duration), bool(paused), self.source

    def neighbor(self, direction):
        """Only adjacent decoded indices from this seek generation are eligible."""
        if self.frame is None:
            return None
        values = list(self.history)
        for index, frame in enumerate(values):
            if abs(float(frame.pts) - self.position) > 1e-8:
                continue
            target = index + direction
            if not 0 <= target < len(values):
                return None
            candidate = values[target]
            if candidate.frame_index == frame.frame_index + direction and (candidate.pts - frame.pts) * direction > 0:
                return candidate
        return None
