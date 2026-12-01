"""Logical-pixel scrolling and selection visibility for preview filmstrips."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class FilmstripState:
    offset: float = 0.0
    selected: str = ""
    width: float = 0.0
    count: int = 0
    selected_index: int = -1
    pan_button: int = -1
    pan_index: int = -1
    pan_gap: bool = False
    pan_origin: float = 0.0
    pan_offset: float = 0.0
    last_motion: float = -1.0

    pitch = 62.0
    cell_width = 56.0
    height = 56.0

    @property
    def maximum(self) -> float:
        return max(0.0, self.count * self.pitch - (self.pitch - self.cell_width) - self.width)

    def move(self, offset: float, now: float) -> None:
        self.offset = min(self.maximum, max(0.0, offset))
        self.last_motion = now

    def layout(self, count: int, width: float, selected: str, index: int) -> None:
        changed = selected != self.selected or index != self.selected_index or count != self.count or width != self.width
        first_open = not self.selected
        self.width, self.count = max(1.0, width), max(0, count)
        self.offset = min(self.maximum, max(0.0, self.offset))
        if changed and index >= 0:
            left, right = index * self.pitch, index * self.pitch + self.cell_width
            if first_open:
                self.offset = left - (self.width - self.cell_width) / 2
            elif left < self.offset:
                self.offset = left - 12.0
            elif right > self.offset + self.width:
                self.offset = right - self.width + 12.0
            self.offset = min(self.maximum, max(0.0, self.offset))
        self.selected = selected
        self.selected_index = index

    def visible(self, overscan: int = 0) -> range:
        first = max(0, math.floor(self.offset / self.pitch) - overscan)
        last = min(self.count, math.ceil((self.offset + self.width) / self.pitch) + overscan)
        return range(first, last)

    def begin_pan(self, button: int, index: int, gap: bool, x: float, now: float) -> None:
        self.pan_button, self.pan_index, self.pan_gap = button, index, gap
        self.pan_origin, self.pan_offset = x, self.offset
        self.last_motion = now

    def pan(self, x: float, now: float) -> None:
        if abs(x - self.pan_origin) >= 4.0:
            self.move(self.pan_offset + self.pan_origin - x, now)

    def release(self) -> None:
        self.pan_button, self.pan_index = -1, -1
