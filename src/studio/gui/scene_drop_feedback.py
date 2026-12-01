"""Read-only, world-anchored feedback while a released asset is prepared."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Callable

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from .display_scale import ui_unit
from .asset_preparation import AssetPreparation
from .components.scene_drop_indicator import (
    Rectangle, SceneDropIndicatorSpec, SceneDropIndicatorState, draw_scene_drop_indicator,
)
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def project_scene_drop_location(
    app: AIStudio, location: tuple[float, float, float],
) -> tuple[float, float] | None:
    """Project without applying UI density to the world anchor."""
    context = app.context
    if context.region_data is None:
        return None
    point = location_3d_to_region_2d(context.region, context.region_data, Vector(location))
    if point is None:
        return None
    scale = max(float(app.screen_scale), 1e-6)
    return point.x / scale, app.screen_height - point.y / scale


def scene_drop_indicator_obstacles(app: AIStudio) -> tuple[Rectangle, ...]:
    """Keep captions clear of the live object rail and drag destinations."""
    rects = tuple(app.action_cards.rects)
    if app.asset_drop_zones is not None:
        rects += tuple(app.asset_drop_zones.preview_avoid_rects)
    # The scene rail publishes its bounds only after its first native draw.
    handle = app.__dict__.get("_scene_asset_handle_rect")
    if handle is not None:
        lo, hi = handle
        rects += ((lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]),)
    return rects


@dataclass
class SceneDropFeedback:
    location: tuple[float, float, float]
    started: float = field(default_factory=monotonic)
    done: bool = False
    preparation: AssetPreparation | None = None
    visible: Callable[[], bool] = lambda: True
    alive: Callable[[], bool] = lambda: True
    count: int | None = None

    @property
    def active(self) -> bool:
        return (not self.done and self.alive()
                and (self.preparation is None or self.preparation.status in {"preparing", "completed"}))

    def draw(self, app: AIStudio) -> None:
        if not self.active or monotonic() - self.started < .2 or not self.visible():
            return
        point = project_scene_drop_location(app, self.location)
        if point is None:
            return
        scale = max(float(app.screen_scale), 1e-6)
        unit = ui_unit(scale)
        draw_scene_drop_indicator(imgui.get_background_draw_list(), point, (0.0, 0.0),
            (app.screen_width, app.screen_height),
            SceneDropIndicatorSpec(_T("Preparing source assets"), SceneDropIndicatorState.PREPARING, self.count),
            unit=unit, avoid=scene_drop_indicator_obstacles(app))
