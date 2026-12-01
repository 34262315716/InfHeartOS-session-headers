"""Content-space marquee selection; the browser owns the selected asset keys."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AssetMarquee:
    origin: tuple[float, float]
    before: tuple[str, ...]
    additive: bool = False
    toggle: bool = False
    dragged: bool = False

    def bounds(self, point: tuple[float, float]) -> tuple[float, float, float, float]:
        return (min(self.origin[0], point[0]), min(self.origin[1], point[1]),
                max(self.origin[0], point[0]), max(self.origin[1], point[1]))

    def select(self, point: tuple[float, float], cards: list[tuple[str, tuple[float, float, float, float]]],
               *, threshold: float = 4.0) -> list[str]:
        self.dragged |= sum((point[i] - self.origin[i]) ** 2 for i in (0, 1)) >= threshold ** 2
        if not self.dragged:
            return list(self.before)
        left, top, right, bottom = self.bounds(point)
        hits = [key for key, (x, y, w, h) in cards if x < right and x + w > left and y < bottom and y + h > top]
        if self.toggle:
            hit_set, previous = set(hits), set(self.before)
            return [key for key in self.before if key not in hit_set] + [key for key in hits if key not in previous]
        if self.additive:
            return list(dict.fromkeys((*self.before, *hits)))
        return hits

    def finish(self, selection: list[str], *, cancel: bool = False) -> list[str]:
        if cancel:
            return list(self.before)
        if not self.dragged and not self.additive and not self.toggle:
            return []
        return selection
