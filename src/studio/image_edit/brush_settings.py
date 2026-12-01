"""One brush shared by the paint, eraser, layer-mask and region-mask tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .stroke_rasterizer import DEFAULT_BRUSH_HARDNESS


MIN_BRUSH_RADIUS_PIXELS = 1.0
MAX_BRUSH_RADIUS_PIXELS = 1000.0
DEFAULT_BRUSH_RADIUS_PIXELS = 16.0


Symmetry = Literal["off", "vertical", "horizontal", "both"]
SYMMETRY_MODES: tuple[Symmetry, ...] = ("off", "vertical", "horizontal", "both")


def clamp_brush_radius(radius_pixels: float) -> float:
    return min(MAX_BRUSH_RADIUS_PIXELS, max(MIN_BRUSH_RADIUS_PIXELS, radius_pixels))


@dataclass
class BrushSettings:
    """Photoshop keeps one brush tip across its painting tools; so do we.

    The radius is in image pixels; region masks convert it to their
    normalized radius against the shorter image edge.
    """

    radius_pixels: float = DEFAULT_BRUSH_RADIUS_PIXELS
    # Photoshop's Opacity: the most one stroke may cover.
    strength: float = 1.0
    hardness: float = DEFAULT_BRUSH_HARDNESS
    # Share of the remaining opacity each dab adds, so overlapping dabs build up.
    flow: float = 1.0
    airbrush: bool = False
    pressure_opacity: bool = False
    pressure_size: bool = False
    symmetry: Symmetry = "off"
    smoothing: float = 0.0
    smoothing_pulled_string: bool = False
    smoothing_catch_up: bool = True
    smoothing_catch_up_on_end: bool = False
    smoothing_adjust_for_zoom: bool = True

    def reset(self) -> None:
        self.radius_pixels = DEFAULT_BRUSH_RADIUS_PIXELS
        self.strength = 1.0
        self.hardness = DEFAULT_BRUSH_HARDNESS
        self.flow = 1.0
        self.airbrush = False
        self.pressure_opacity = False
        self.pressure_size = False
        self.symmetry = "off"
        self.smoothing = 0.0
        self.smoothing_pulled_string = False
        self.smoothing_catch_up = True
        self.smoothing_catch_up_on_end = False
        self.smoothing_adjust_for_zoom = True

    def dynamics(self, *, symmetry: bool = True) -> BrushDynamics:
        return BrushDynamics(flow=self.flow, pressure_size=self.pressure_size,
                             pressure_opacity=self.pressure_opacity,
                             symmetry=self.symmetry if symmetry else "off")

    def normalized_radius(self, image_size: tuple[int, int]) -> float:
        return self.radius_pixels / float(min(image_size) or 1)

    def set_normalized_radius(self, radius: float, image_size: tuple[int, int]) -> None:
        self.radius_pixels = clamp_brush_radius(radius * float(min(image_size) or 1))


@dataclass(frozen=True)
class BrushDynamics:
    """How one gesture lays its dabs: flow, pen pressure and mirror axes."""

    flow: float = 1.0
    pressure_size: bool = False
    pressure_opacity: bool = False
    symmetry: Symmetry = "off"
