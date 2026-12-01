"""Pointer arbitration for a preview canvas; import remains owned by asset_drag."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class PreviewLift:
    origin: tuple[float, float] | None = None
    started: float = 0.0
    lifted: bool = False

    def reset(self) -> None:
        self.origin = None
        self.lifted = False

    def update(self, *, now: float, point: tuple[float, float], pressed: bool,
               down: bool, eligible: bool, cancel: bool, unit: float) -> bool:
        if cancel or not down:
            self.reset()
            return False
        if pressed:
            self.origin = point if eligible else None
            self.started, self.lifted = now, False
        if self.origin is None or self.lifted:
            return False
        if math.dist(point, self.origin) > 6 * unit:
            self.reset()  # Early motion belongs to orbit/pan for the entire press.
            return False
        if now - self.started >= .4:
            self.lifted = True
            return True
        return False

    def progress(self, now: float) -> float:
        return min(1, max(0, (now - self.started) / .4)) if self.origin is not None else 0
