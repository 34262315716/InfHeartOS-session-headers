"""Serializable preview controls. Camera motion never changes asset transforms."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass
class ModelViewState:
    quality: str = "medium"
    mode: str = "material"
    wire: bool = False
    grid: bool = False
    axes: bool = False
    surface: str = "original"
    orthographic: bool = False
    environment: str = "interior.exr"
    strength: float = 1.0
    exposure: float = 0.0
    temperature: float = 6500.0
    environment_angle: float = 0.0
    background: str = "gradient"
    orbit: bool = False
    environment_spin: bool = False
    orbit_speed: float = 20.0
    environment_speed: float = 60.0
    yaw: float = .55
    pitch: float = .3
    distance: float = 3.2
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    roughness: float = .35
    metallic: float = .7
    wire_strength: float = .45
    wire_width: float = 1.0
    material_override: bool = False
    # Point clouds only (``splat_points.POINT_SIZES``); models ignore it.
    point_size: str = "medium"
    # Seamless texture previews only (``material_preview.SHAPES`` / ``MAPS``); models ignore them.
    material_shape: str = "sphere"
    material_map: str = "combined"

    def zoom(self, wheel: float) -> None:
        # Normalized bounding-sphere units; finer steps near the surface.
        step = .94 if self.distance < 1.5 else .88
        self.distance = min(30, max(.15, self.distance * math.pow(step, wheel)))

    def rotate(self, dx: float, dy: float) -> None:
        """Screen-down drag raises the camera; explicit orbit remains untouched."""
        self.yaw -= dx * .008
        self.pitch = min(1.5, max(-1.5, self.pitch + dy * .008))

    def reset_view(self) -> None:
        self.yaw, self.pitch, self.distance = .55, .3, 3.2
        self.target = (0, 0, 0)

    def encode(self) -> dict:
        return asdict(self)

    def apply_quality(self, quality: str, *, explicit: bool = False) -> None:
        if quality not in {"low", "medium", "high", "ultra"}:
            raise ValueError("Unknown preview quality")
        if explicit and quality == "ultra" and self.quality != quality:
            self.grid = self.environment_spin = True
        self.quality = quality

    @classmethod
    def decode(cls, data: dict) -> ModelViewState:
        state = cls()
        if isinstance(data.get("quality"), str) and data["quality"] in {"low", "medium", "high", "ultra"}:
            state.apply_quality(data["quality"])
        elif any(key in data for key in ("shadows", "orbit", "environment_spin", "surface")):
            # Existing per-asset views preserve their historical full renderer.
            state.apply_quality("ultra")
        # Presets initialize a new view. Later quality changes retain motion.
        state.orbit = state.quality in {"high", "ultra"}
        state.environment_spin = state.quality == "ultra"
        state.grid = state.quality == "ultra"
        for name in ("wire", "grid", "axes", "orthographic", "orbit", "environment_spin", "material_override"):
            setattr(state, name, data.get(name) is True if name in data else state.__dict__[name])
        # Old smooth=False meant restore the imported surface, never force flat.
        if "surface" not in data and data.get("smooth") is True:
            state.surface = "smooth"
        for name, allowed in (("surface", {"original", "smooth", "flat"}),
                              # "height" colours point clouds by height (``splat_points``).
                              ("mode", {"material", "white", "normal", "depth", "height", "graphite", "gold", "silver",
                                        "teal"}),
                              ("point_size", {"small", "medium", "large"}),
                              ("material_shape", {"sphere", "cube", "cylinder", "plane"}),
                              ("material_map", {"combined", "base_color", "normal", "occlusion", "roughness",
                                                "height"}),
                              ("background", {"dark", "gradient", "transparent"}),
                              ("environment", {"forest.exr", "studio.exr", "interior.exr", "courtyard.exr"})):
            if isinstance(data.get(name), str) and data[name] in allowed:
                setattr(state, name, data[name])
        for name, lo, hi in (("strength", 0, 5), ("exposure", -5, 5), ("temperature", 2000, 12000), ("environment_angle", -math.tau, math.tau),
                             ("orbit_speed", -90, 90), ("environment_speed", -180, 180),
                             ("yaw", -1e8, 1e8), ("pitch", -1.55, 1.55), ("distance", .15, 30),
                             ("roughness", 0, 1), ("metallic", 0, 1), ("wire_strength", 0, 1), ("wire_width", .5, 3)):
            value = data.get(name)
            if type(value) in (int, float) and math.isfinite(value):
                setattr(state, name, min(hi, max(lo, value)))
        target = data.get("target")
        if isinstance(target, (list, tuple)) and len(target) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in target):
            state.target = tuple(target)
        return state

    def advance(self, seconds: float, *, active: bool) -> None:
        if not active:
            return
        dt = max(0, min(seconds, .1))
        if self.orbit:
            self.yaw = (self.yaw + math.radians(self.orbit_speed) * dt) % math.tau
        if self.environment_spin and self.quality in {"high", "ultra"}:
            self.environment_angle = (self.environment_angle + math.radians(self.environment_speed) * dt + math.pi) % math.tau - math.pi
