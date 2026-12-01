"""Floating model-preview chrome shared by the viewer and native gallery.

The owner retains ModelViewState and persistence. Native child hit targets and
popups own input; swatches only mutate temporary preview settings.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from dataclasses import dataclass
import math

from slimgui import imgui

from ...i18n import _T
from .app.themes.asset_browser import asset_browser_colors
from .app.themes.scheme import Color
from .asset_browser_chrome import draw_browser_button, draw_browser_slider, draw_browser_icon_button
from .app.style_scopes import push_text_input
from .material_symbols import material_icon
from .paint import draw_centered_icon, draw_ellipsized_text
from .tooltip import request_item_tooltip
from .widgets import CustomWidgets
from .texture import TexturePool

from .model_view_layout import dock_height, dock_width, tool_rail_heights
from .model_view_state import ModelViewState

Rect = tuple[float, float, float, float]


@dataclass
class PreviewChromeState:
    tab: str = "lighting"

SWATCHES = (("white", "Clay", (.84, .84, .84)), ("normal", "Normals", (.45, .5, .95)),
            ("depth", "Depth", (.65, .65, .65)), ("graphite", "Graphite", (.17, .22, .25)),
            ("gold", "Gold", (.83, .66, .3)), ("silver", "Silver", (.65, .73, .78)),
            ("teal", "Teal", (.12, .8, .79)))
# A point cloud's dock: the modes that mean something for points, in two groups (no normals, no wireframe).
POINT_SWATCHES = ((("mode:white", "Clay", SWATCHES[0][2]), ("mode:depth", "Depth", SWATCHES[2][2]),
                   ("mode:height", "Height", None)),
                  tuple(("mode:" + key, label, color) for key, label, color in SWATCHES[3:]))
POINT_SIZES = (("small", "Small"), ("medium", "Medium"), ("large", "Large"))
_HEIGHT_RAMP = ((.15, .3, .85), (.1, .8, .85), (.95, .85, .2), (.95, .35, .2))


@lru_cache(maxsize=8)
def _backdrop_colors(edge: tuple, center: tuple) -> tuple:
    n = 20
    return tuple(imgui.get_color_u32(tuple(edge[c] + (center[c] - edge[c]) *
        max(0, 1 - math.sqrt(((x / n - .48) / .7) ** 2 + ((y / n - .48) / .75) ** 2)) ** 1.3
        for c in range(3)) + (1,)) for y in range(n + 1) for x in range(n + 1))


def draw_preview_backdrop(lo: tuple[float, float], size: tuple[float, float], background: str) -> None:
    """Radial theme backdrop; cached samples, 400 native gradient quads."""
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    if background != "gradient":
        draw.add_rect_filled(lo, (lo[0] + size[0], lo[1] + size[1]), imgui.get_color_u32(colors["preview_edge"]))
        if background == "transparent":
            cell = 16.0
            for y in range(math.ceil(size[1] / cell)):
                for x in range(math.ceil(size[0] / cell)):
                    if (x + y) % 2:
                        draw.add_rect_filled((lo[0] + x * cell, lo[1] + y * cell),
                            (lo[0] + min(size[0], (x + 1) * cell), lo[1] + min(size[1], (y + 1) * cell)),
                            imgui.get_color_u32(colors["preview_dock"]))
        return
    samples = _backdrop_colors(tuple(colors["preview_edge"]), tuple(colors["preview_center"]))
    for y in range(20):
        for x in range(20):
            i = y * 21 + x
            draw.add_rect_filled_multi_color((lo[0] + x * size[0] / 20, lo[1] + y * size[1] / 20),
                (lo[0] + (x + 1) * size[0] / 20, lo[1] + (y + 1) * size[1] / 20),
                samples[i], samples[i + 1], samples[i + 22], samples[i + 21])


def _record(rects: dict[str, Rect] | None, key: str) -> None:
    if rects is not None:
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        rects["model:" + key] = (*lo, hi[0] - lo[0], hi[1] - lo[1])


def draw_model_cover_menu(ident: str, position: tuple[float, float], *, unit: float,
                         enabled: bool = True, rects: dict[str, Rect] | None = None) -> str:
    """Shared preview overflow; the owner handles rendering and persistence."""
    action = ""
    imgui.set_cursor_screen_pos(position)
    imgui.begin_child(ident + ":anchor", (32*unit,32*unit), window_flags=imgui.WindowFlags.NO_SCROLLBAR)
    try:
        if draw_browser_icon_button(ident, material_icon("more"), "Cover options", unit=unit):
            imgui.open_popup(ident + ":popup")
        _record(rects, "cover_menu")
        if imgui.begin_popup(ident + ":popup"):
            try:
                imgui.begin_disabled(not enabled)
                for key, label in (("set_cover", "Set current view as cover"), ("restore_cover", "Restore automatic cover")):
                    if draw_browser_button(ident+":"+key, _T(label), 230*unit, unit=unit):
                        action = key
                        imgui.close_current_popup()
                    _record(rects,key)
                imgui.end_disabled()
            finally:
                imgui.end_popup()
    finally:
        imgui.end_child()
    return action


def _swatch(key: str, label: str, color: tuple[float, float, float] | None, *,
             unit: float, active: bool, rects: dict[str, Rect] | None, icon: str = "",
             texture: int = 0, enabled: bool = True, colors: dict[str, Color]) -> bool:
    imgui.begin_disabled(not enabled)
    clicked = CustomWidgets.invisible_button("##" + key, (34 * unit, 34 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    _record(rects, key)
    draw = imgui.get_window_draw_list()
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    if active or imgui.is_item_hovered():
        draw.add_circle_filled(center, 16 * unit, imgui.get_color_u32(colors["preview_active"] if active else colors["hover"]))
    if key == "wire":
        tint = imgui.get_color_u32(colors["text"])
        draw.add_circle(center, 11 * unit, tint, thickness=unit)
        for stretch in (.35, .75):
            points = [(center[0] + math.sin(i * math.tau / 24) * 11 * unit * stretch,
                       center[1] + math.cos(i * math.tau / 24) * 11 * unit) for i in range(25)]
            for a, b in zip(points, points[1:]):
                draw.add_line(a, b, tint, unit)
        for offset in (-5, 0, 5):
            span = math.sqrt(121 - offset * offset) * unit
            draw.add_line((center[0] - span, center[1] + offset * unit),
                          (center[0] + span, center[1] + offset * unit), tint, unit)
    elif color is not None:
        # Small concentric highlights give a spherical material sample.
        draw.add_circle_filled(center, 11 * unit, imgui.get_color_u32(tuple(c * .33 for c in color) + (1,)))
        for i in range(10, 0, -1):
            amount = (11 - i) / 11
            tint = tuple(min(1, c * (.55 + amount * .65) + amount * .2) for c in color)
            draw.add_circle_filled((center[0] - (11 - i) * .2 * unit, center[1] - (11 - i) * .3 * unit),
                                  i * unit, imgui.get_color_u32((*tint, 1)))
        if key == "mode:normal":
            draw.add_circle_filled((center[0] - 4 * unit, center[1] - 3 * unit), 5 * unit,
                                  imgui.get_color_u32((.35, .85, .65, 1)))
    elif key == "mode:height":
        # A disc banded from blue at the bottom to red at the top, as point clouds colour by height.
        for row in range(-10, 11):
            share = (10 - row) / 20
            band = min(2, int(share * 3))
            low, high = _HEIGHT_RAMP[band], _HEIGHT_RAMP[band + 1]
            amount = share * 3 - band
            tint = tuple(low[c] + (high[c] - low[c]) * amount for c in range(3))
            span = math.sqrt(max(0.0, 121 - row * row)) * unit
            draw.add_line((center[0] - span, center[1] + row * unit), (center[0] + span, center[1] + row * unit),
                          imgui.get_color_u32((*tint, 1)), 1.6 * unit)
    elif texture:
        draw.add_image(texture, (lo[0] + 6 * unit, lo[1] + 6 * unit), (hi[0] - 6 * unit, hi[1] - 6 * unit))
    else:
        draw_centered_icon(draw, lo, hi, material_icon(icon), (19 * unit, 19 * unit), colors["text"])
    if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
        request_item_tooltip(_T(label))
    imgui.end_disabled()
    return clicked


@dataclass(frozen=True)
class PreviewOption:
    key: str
    label: str
    texture: str = ""


def draw_preview_options(ident: str, options: tuple[PreviewOption, ...], value: str,
                         width: float, *, unit: float, rects: dict[str, Rect] | None) -> str:
    """Three equal native hit targets with a visual sample and a short caption."""
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    start = imgui.get_cursor_screen_pos()
    cell = (width - (len(options) - 1) * 6 * unit) / len(options)
    height = 91 * unit
    for index, option in enumerate(options):
        x, y = start[0] + index * (cell + 6 * unit), start[1]
        imgui.set_cursor_screen_pos((x, y))
        if CustomWidgets.invisible_button("##" + ident + option.key, (cell, height), flags=imgui.ButtonFlags.ENABLE_NAV):
            value = option.key
        _record(rects, ident + option.key)
        active, hovered = value == option.key, imgui.is_item_hovered()
        draw.add_rect_filled((x, y), (x + cell, y + height),
            imgui.get_color_u32(tuple(colors["preview_active"][i] * .22 + colors["bg"][i] * .78 for i in range(3)) + (1,) if active else colors["hover"] if hovered else colors["bg"]), 9 * unit)
        if active:
            draw.add_rect((x, y), (x + cell, y + height), imgui.get_color_u32(colors["preview_active"]), 9 * unit, thickness=2 * unit)
        sample_lo, sample_size = (x + 4 * unit, y + 4 * unit), (cell - 8 * unit, 58 * unit)
        draw.push_clip_rect(sample_lo, (sample_lo[0] + sample_size[0], sample_lo[1] + sample_size[1]), True)
        if option.texture:
            texture = TexturePool.get_tex_id(option.texture)
            side = min(sample_size)
            sx = x + (cell - side) / 2
            draw.add_image(texture, (sx, y + 4 * unit), (sx + side, y + 4 * unit + side))
        else:
            draw_preview_backdrop(sample_lo, sample_size, option.key)
        draw.pop_clip_rect()
        draw_ellipsized_text(draw, (x + 2 * unit, y + 62 * unit), (x + cell - 2 * unit, y + height),
            _T(option.label), colors["on_action"] if active else colors["text"], align=(.5, .5))
    # Submit a real layout item after the absolute-positioned row. Moving the
    # cursor alone past a popup's content extent violates ImGui's layout rules.
    imgui.set_cursor_screen_pos((start[0], start[1] + height))
    imgui.dummy((width, 10 * unit))
    return value


def _segmented_row(title: str, prefix: str, options: tuple[tuple[str, str], ...], value: str, width: float, *,
                   unit: float, rects: dict[str, Rect] | None) -> str:
    """A labelled row of equal buttons above the dock; returns the chosen key."""
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    start = imgui.get_cursor_screen_pos()
    label_width = 48 * unit
    draw_ellipsized_text(draw, start, (start[0] + label_width, start[1] + 32 * unit),
                        _T(title), colors["muted"], align=(0, .5))
    padding = 4 * unit
    cell = (width - label_width - 2 * padding) / len(options)
    draw.add_rect_filled((start[0] + label_width, start[1]), (start[0] + width, start[1] + 32 * unit),
                         imgui.get_color_u32(colors["preview_dock"]), 10 * unit)
    for index, (key, label) in enumerate(options):
        imgui.set_cursor_screen_pos((start[0] + label_width + padding + index * cell, start[1] + padding))
        if draw_browser_button("##" + prefix + key, _T(label), cell, unit=unit, height=24, radius=6,
                active=value == key, tone="preview_active" if value == key else "", quiet=True):
            value = key
        _record(rects, prefix + key)
    return value


def _surface_controls(state: ModelViewState, width: float, *, unit: float,
                      rects: dict[str, Rect] | None) -> None:
    state.surface = _segmented_row("Surface", "surface:", (("original", "Original surface"), ("smooth", "Smooth surface"),
                                                            ("flat", "Flat surface")), state.surface, width, unit=unit, rects=rects)


def _point_size_controls(state: ModelViewState, width: float, *, unit: float,
                         rects: dict[str, Rect] | None) -> None:
    state.point_size = _segmented_row("Point size", "point_size:", POINT_SIZES, state.point_size, width, unit=unit,
                                      rects=rects)


# Own msgids: "Normal" and "Plane" already translate as other meanings elsewhere.
_MATERIAL_SHAPES = (("sphere", "Sphere"), ("cube", "Cube"), ("cylinder", "Cylinder"), ("plane", "Flat plane"))
_MATERIAL_MAPS = (("combined", "Full material"), ("base_color", "Base color map"), ("normal", "Normal map"),
                  ("occlusion", "AO map"), ("roughness", "Roughness map"), ("height", "Height map"))


def _material_controls(state: ModelViewState, width: float, *, unit: float,
                       rects: dict[str, Rect] | None) -> None:
    """A seamless texture's preview shape above the map it shows."""
    start = imgui.get_cursor_screen_pos()
    state.material_shape = _segmented_row("Preview shape", "material_shape:", _MATERIAL_SHAPES, state.material_shape, width,
                                          unit=unit, rects=rects)
    imgui.set_cursor_screen_pos((start[0], start[1] + 38 * unit))
    state.material_map = _segmented_row("Texture map", "material_map:", _MATERIAL_MAPS, state.material_map, width,
                                        unit=unit, rects=rects)


def points_dock_size(width: float, unit: float) -> tuple[float, float]:
    """A point cloud's dock: one row of its seven swatches when it fits, else its two groups stacked."""
    full = (12 + 7 * 34 + 12) * unit
    if width - 78 * unit >= full:
        return full, 46 * unit
    return (12 + 4 * 34) * unit, 80 * unit


def _draw_points_dock(state: ModelViewState, lo: tuple[float, float], size: tuple[float, float], *, unit: float,
                      rects: dict[str, Rect] | None, colors: dict[str, Color]) -> None:
    rows = (POINT_SWATCHES,) if size[1] <= 46 * unit else tuple((group,) for group in POINT_SWATCHES)
    line = imgui.get_color_u32(colors["line"])
    for row_index, row in enumerate(rows):
        row_width = sum(len(group) for group in row) * 34 * unit + (len(row) - 1) * 12 * unit
        x, y = lo[0] + (size[0] - row_width) / 2, lo[1] + (6 + row_index * 34) * unit
        for group_index, group in enumerate(row):
            if group_index:
                imgui.get_window_draw_list().add_line((x + 6 * unit, y + 7 * unit), (x + 6 * unit, y + 27 * unit), line, unit)
                x += 12 * unit
            for key, label, color in group:
                imgui.set_cursor_screen_pos((x, y))
                mode = key.removeprefix("mode:")
                if _swatch(key, label, color, unit=unit, active=state.mode == mode, rects=rects, colors=colors):
                    state.mode = mode
                x += 34 * unit


def draw_preview_toggle(ident: str, label: str, value: bool, width: float, *, unit: float) -> bool:
    """One 32-unit native row; caller owns state and persistence."""
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    if CustomWidgets.invisible_button(ident, (width, 32 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
        value = not value
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw_ellipsized_text(draw, lo, (hi[0] - 42 * unit, hi[1]), _T(label), colors["text"], align=(0, .5))
    x, y = hi[0] - 32 * unit, lo[1] + 8 * unit
    draw.add_rect_filled((x, y), (x + 32 * unit, y + 16 * unit),
        imgui.get_color_u32(colors["preview_active"] if value else colors["track"]), 8 * unit)
    draw.add_circle_filled((x + (24 if value else 8) * unit, y + 8 * unit), 6 * unit,
        imgui.get_color_u32(colors["on_action"]))
    return value


def _parameters(state: ModelViewState, tab: str, width: float, unit: float,
                rects: dict[str, Rect] | None) -> None:
    colors = asset_browser_colors()
    def button(key: str, label: str, active: bool = False) -> bool:
        hit = draw_browser_button("##" + key, _T(label), width, unit=unit, active=active,
                                 tone="preview_active" if active else "", quiet=False, height=30)
        _record(rects, key)
        return hit

    def scalar(key: str, label: str, low: float, high: float, *, degrees: bool = False) -> None:
        current = state.__dict__[key]
        value = math.degrees(current) if degrees else current
        x, y = imgui.get_cursor_screen_pos()
        draw = imgui.get_window_draw_list()
        draw_ellipsized_text(draw, (x, y), (x + width - 62 * unit, y + 22 * unit),
                            _T(label), colors["text"], align=(0, .5))
        value_label = f"{value:.0f}°" if degrees else f"{value:.0f} K" if key == "temperature" else f"{value:.2f}"
        draw_ellipsized_text(draw, (x + width - 62 * unit, y), (x + width, y + 22 * unit),
                            value_label, colors["muted"], align=(1, .5))
        imgui.set_cursor_screen_pos((x, y + 22 * unit))
        gradient = (colors["preview_temperature_warm"],colors["preview_temperature_cool"]) if key == "temperature" else None
        result = draw_browser_slider("##" + key, value, low, high, width, unit=unit, tone="preview_active", height=22,gradient=gradient)
        if result.changed:
            setattr(state, key, math.radians(result.value) if degrees else result.value)
        _record(rects, key)

    if tab == "lighting":
        state.environment = draw_preview_options("environment:", (
            PreviewOption("studio.exr", "Studio", "common/preview/studio"),
            PreviewOption("interior.exr", "Soft light", "common/preview/interior"),
            PreviewOption("courtyard.exr", "Warm light", "common/preview/courtyard")),
            state.environment, width, unit=unit, rects=rects)
        imgui.begin_disabled(state.mode in {"normal", "depth"})
        scalar("strength", "Environment strength", 0, 5)
        scalar("exposure", "Exposure", -5, 5)
        scalar("temperature", "Light temperature", 2000, 12000)
        imgui.end_disabled()
        state.environment_spin = draw_preview_toggle("##EnvironmentSpin", "Rotate environment", state.environment_spin, width, unit=unit)
        _record(rects, "environment_spin")
        scalar("environment_angle", "Environment angle", -180, 180, degrees=True)
        if state.environment_spin:
            x, y = imgui.get_cursor_screen_pos()
            imgui.text(_T("Environment speed"))
            imgui.set_cursor_screen_pos((x + max(0, width - 90 * unit), y - 3 * unit))
            scope = push_text_input()
            imgui.set_next_item_width(90 * unit)
            try:
                changed, speed = imgui.input_float("##EnvironmentSpeedNumber", state.environment_speed, format="%.0f °/s")
                if changed and math.isfinite(speed):
                    state.environment_speed = min(180, max(-180, speed))
                _record(rects, "environment_speed_value")
            finally:
                scope.pop()
            imgui.set_cursor_screen_pos((x, y + 28 * unit))
            result = draw_browser_slider("##environment_speed", state.environment_speed, -180, 180, width,
                unit=unit, tone="preview_active", height=22)
            if result.changed:
                state.environment_speed = round(result.value)
            _record(rects, "environment_speed")
            if button("environment_speed_reset", "Reset to 60°/s"):
                state.environment_speed = 60
    elif tab == "background":
        state.background = draw_preview_options("background:", (
            PreviewOption("gradient", "Gradient"), PreviewOption("dark", "Dark"),
            PreviewOption("transparent", "Transparent")), state.background, width, unit=unit, rects=rects)
    elif tab == "display":
        for key, label in (("grid", "Adaptive grid"), ("axes", "Axes"), ("orthographic", "Orthographic")):
            setattr(state, key, draw_preview_toggle("##" + key, label, state.__dict__[key], width, unit=unit))
            _record(rects, key)
        for key, label, yaw, pitch in (("front", "Front", 0, 0), ("side", "Side", math.pi / 2, 0), ("top", "Top view", 0, 1.5)):
            if button("view:" + key, label):
                state.yaw, state.pitch = yaw, pitch
        scalar("orbit_speed", "Orbit speed", -90, 90)
    elif tab == "shading":
        state.wire = draw_preview_toggle("##Wireframe", "Wireframe", state.wire, width, unit=unit)
        _record(rects, "wire_toggle")
        if state.wire:
            scalar("wire_width", "Wireframe width (px)", .5, 3)
            scalar("wire_strength", "Wireframe opacity", 0, 1)
        lit = state.quality in {"high", "ultra"}
        if state.mode == "material":
            imgui.begin_disabled(not lit)
            state.material_override = draw_preview_toggle("##MaterialOverride", "Preview material override",
                state.material_override, width, unit=unit)
            _record(rects, "material_override")
            imgui.end_disabled()
        editable = state.mode in {"white", "graphite", "gold", "silver", "teal"} or state.mode == "material"
        if editable:
            imgui.begin_disabled(not lit or state.mode == "material" and not state.material_override)
            scalar("roughness", "Roughness", 0, 1)
            if state.mode != "white":
                scalar("metallic", "Metallic", 0, 1)
            imgui.end_disabled()
            if button("material_reset", "Restore material"):
                state.material_override = False
                state.roughness, state.metallic = .35, .7
                state.mode = "material"
    else:
        for label in ("Drag to orbit", "Middle / right drag to pan", "Scroll to zoom", "Double-click to reset", "Esc to close"):
            imgui.text_disabled(_T(label))


def _draw_shading_dock(state: ModelViewState, dock_lo: tuple[float, float], dock_size: tuple[float, float],
        wrapped: bool, open_parameters: Callable[[str], None], *, unit: float, texture: int,
        points: tuple[int, int] | None, rects: dict[str, Rect] | None, colors: dict[str, Color],
        flags: imgui.WindowFlags) -> None:
    """The original-material button and the shading dock beside it."""
    imgui.set_cursor_screen_pos((dock_lo[0] - 54 * unit, dock_lo[1] + dock_size[1] - 46 * unit))
    imgui.begin_child("##OriginalMaterial", (46 * unit, 46 * unit), window_flags=flags,
                      child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
    try:
        if _swatch("mode:material", "Original material" if points is None else "Original colours", None,
                   unit=unit, active=state.mode == "material", icon="model" if points is None else "splat",
                   texture=texture, rects=rects, colors=colors):
            state.mode = "material"
    finally:
        imgui.end_child()
    imgui.set_cursor_screen_pos(dock_lo)
    imgui.begin_child("##ShadingDock", dock_size, window_flags=flags,
                      child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
    try:
        if points is not None:
            _draw_points_dock(state, dock_lo, dock_size, unit=unit, rects=rects, colors=colors)
        entries = [] if points is not None else [("wire", "Wireframe", None, "")]
        if entries:
            entries += [("mode:" + key, label, color, "") for key, label, color in SWATCHES[:3]]
            entries += [("shading", "Shading", None, "settings")]
            entries += [("mode:" + key, label, color, "") for key, label, color in SWATCHES[3:]]
        offset = 6 * unit
        for index, (key, label, color, icon) in enumerate(entries):
            if index in (1, 5):
                if not wrapped or index == 1:
                    sx = dock_lo[0] + offset + 6 * unit
                    sy = dock_lo[1] + 13 * unit
                    imgui.get_window_draw_list().add_line((sx, sy), (sx, sy + 20 * unit),
                        imgui.get_color_u32(colors["line"]), unit)
                offset += 12 * unit
            if wrapped and index == 5:
                offset = (dock_size[0] - 136 * unit) / 2
                sx = dock_lo[0] + offset - 6 * unit
                sy = dock_lo[1] + 47 * unit
                imgui.get_window_draw_list().add_line((sx, sy), (sx, sy + 20 * unit), imgui.get_color_u32(colors["line"]), unit)
            row_y = 40 * unit if wrapped and index >= 5 else 6 * unit
            imgui.set_cursor_screen_pos((dock_lo[0] + offset, dock_lo[1] + row_y))
            active = state.wire if key == "wire" else state.mode == key.removeprefix("mode:")
            if _swatch(key, label, color, unit=unit, active=active, icon=icon,
                       rects=rects, colors=colors):
                if key == "wire":
                    state.wire = not state.wire
                elif key == "shading":
                    open_parameters("shading")
                else:
                    state.mode = key.removeprefix("mode:")
            offset += 34 * unit
    finally:
        imgui.end_child()

def draw_model_preview_overlay(ident: str, state: ModelViewState, lo: tuple[float, float],
        size: tuple[float, float], *, chrome: PreviewChromeState, unit: float, triangles: int | None = None,
        vertices: int | None = None, texture: int = 0, rects: dict[str, Rect] | None = None,
        points: tuple[int, int] | None = None, material: bool = False) -> None:
    """34-unit targets, 46-unit dock, 40-unit rail; narrow dock wraps to two rows.

    Counts of ``None`` (the model is not loaded yet) read "—". ``points`` (the
    file's points and those drawn) makes it a point cloud's chrome: the dock
    holds the modes points have (``POINT_SWATCHES``), the surface row picks the
    point size, lighting is off and the counts are points. ``material`` (a
    seamless texture on preview shapes) swaps the surface row for its shape and
    map rows.

    Mutates only caller-owned preview state. Keeps native popups inside the
    viewport; first Escape dismisses the popup, caller handles the next Escape.
    """
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    saved = imgui.get_cursor_screen_pos()
    imgui.push_id(ident)
    dock_size = ((dock_width(size[0], unit), dock_height(size[0], unit)) if points is None
                 else points_dock_size(size[0], unit))
    wrapped = dock_size[1] > 46 * unit
    dock_lo = (lo[0] + (size[0] - dock_size[0] - 54 * unit) / 2 + 54 * unit,
               lo[1] + size[1] - dock_size[1] - 12 * unit)
    popup = "##ModelParameters"

    requested_tab = ""

    def open_parameters(tab: str) -> None:
        nonlocal requested_tab
        requested_tab = tab

    # Child windows prevent orbit/zoom input from leaking through the chrome.
    flags = imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (6 * unit, 6 * unit))
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 24 * unit)
    imgui.push_style_color(imgui.Col.CHILD_BG, colors["preview_dock"])
    try:
        # A texture preview always shows its own material: shading modes and matcaps do not apply.
        if material:
            state.mode, state.wire = "material", False
        else:
            _draw_shading_dock(state, dock_lo, dock_size, wrapped, open_parameters, unit=unit, texture=texture,
                               points=points, rects=rects, colors=colors, flags=flags)
        surface_width = min((480 if material else 254) * unit, size[0] - 24 * unit)
        surface_height = (72 if material else 34) * unit
        # Without the dock the shape and map rows sit at the bottom edge.
        surface_bottom = lo[1] + size[1] - 12 * unit if material else dock_lo[1] - 8 * unit
        surface_lo = (lo[0] + (size[0] - surface_width) / 2, surface_bottom - surface_height)
        imgui.set_cursor_screen_pos(surface_lo)
        imgui.push_style_color(imgui.Col.CHILD_BG, (0, 0, 0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.begin_child("##SurfaceControls", (surface_width, surface_height), window_flags=flags)
        try:
            if material:
                _material_controls(state, surface_width, unit=unit, rects=rects)
            elif points is None:
                _surface_controls(state, surface_width, unit=unit, rects=rects)
            else:
                _point_size_controls(state, surface_width, unit=unit, rects=rects)
        finally:
            imgui.end_child()
            imgui.pop_style_var()
            imgui.pop_style_color()
        rail_height, rail_visible = tool_rail_heights(size, unit)
        rail_lo = (lo[0] + size[0] - 52 * unit, lo[1] + 64 * unit)
        rail_step = (rail_height - 40 * unit) / 5
        imgui.set_cursor_screen_pos(rail_lo)
        imgui.push_style_color(imgui.Col.CHILD_BG, (0, 0, 0, 0))
        imgui.begin_child("##ToolRail", (40 * unit, rail_visible),
                          window_flags=imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
                          child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
        try:
            rail_draw = imgui.get_window_draw_list()
            fill = imgui.get_color_u32(colors["preview_dock"])
            rail_draw.add_rect_filled(rail_lo, (rail_lo[0] + 40 * unit, rail_lo[1] + rail_height), fill, 9 * unit)
            # Point clouds keep their own colours, so their lighting stays off.
            lighting = "Lighting" if points is None else "Point clouds are not lit"
            lit = points is None and state.quality in {"high", "ultra"}
            for index, (key, label, icon) in enumerate((("lighting", lighting, "mail_idea"),
                    ("background", "Background", "image_edit_gradient"), ("display", "Display", "cards"),
                    ("orbit", "Camera orbit", "image_edit_rotate_right"), ("help", "Help", "book_2"), ("reset", "Reset", "restart"))):
                imgui.set_cursor_screen_pos((rail_lo[0] + 3 * unit, rail_lo[1] + 3 * unit + index * rail_step))
                if _swatch("tool:" + key if key not in {"orbit", "reset"} else key, label, None,
                           unit=unit, active=state.orbit if key == "orbit" else False, icon=icon, rects=rects, colors=colors, enabled=lit or key != "lighting"):
                    if key == "orbit":
                        state.orbit = not state.orbit
                    elif key == "reset":
                        state.reset_view()
                    else:
                        open_parameters(key)
        finally:
            imgui.end_child()
            imgui.pop_style_color()
    finally:
        imgui.pop_style_color()
        imgui.pop_style_var(2)
    # Open at the parent ID after child windows have relinquished ownership.
    if requested_tab:
        chrome.tab = requested_tab
        imgui.set_next_window_pos((max(lo[0] + 6 * unit, rail_lo[0] - 288 * unit),
                                   lo[1] + 12 * unit))
        imgui.open_popup(popup)
    popup_height = max(90 * unit, size[1] - 24 * unit)
    imgui.set_next_window_size_constraints((0, 0), (max(120 * unit, size[0] - 12 * unit), popup_height))
    imgui.push_style_color(imgui.Col.POPUP_BG, colors["preview_dock"])
    imgui.push_style_color(imgui.Col.BORDER, colors["line"])
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, 14 * unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 14 * unit))
    if imgui.begin_popup(popup):
        try:
            width = min(248 * unit, max(100 * unit, size[0] - 42 * unit))
            title_pos = imgui.get_cursor_screen_pos()
            titles = {"lighting": "Lighting", "background": "Background", "display": "Display", "shading": "Shading", "help": "Help"}
            draw_ellipsized_text(imgui.get_window_draw_list(), title_pos,
                (title_pos[0] + width - 32 * unit, title_pos[1] + 28 * unit), _T(titles[chrome.tab]), colors["text"], align=(0, .5))
            imgui.set_cursor_screen_pos((title_pos[0] + width - 28 * unit, title_pos[1]))
            if draw_browser_icon_button("##ParametersClose", material_icon("close"), "Close", unit=unit):
                imgui.close_current_popup()
            imgui.set_cursor_screen_pos((title_pos[0], title_pos[1] + 38 * unit))
            _parameters(state, chrome.tab, width, unit, rects)
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
        finally:
            imgui.end_popup()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)
    # Read-only actual topology and camera-oriented axes.
    if size[0] > 220 * unit:
        axes_width = 54 * unit if size[0] >= 520 * unit else 0
        text_width = min(160 * unit, max(104 * unit, size[0] * .32))
        text_lo = (lo[0] + size[0] - text_width - axes_width - 12 * unit, lo[1] + 12 * unit)
        counts = (("Triangles", triangles), ("Vertices", vertices)) if points is None else (("Point count", points[0]),
                                                                                           ("Shown", points[1]))
        for index, (label, value) in enumerate(counts):
            y = text_lo[1] + index * 21 * unit
            draw_ellipsized_text(draw, (text_lo[0], y), (text_lo[0] + text_width - 58 * unit, y + 21 * unit),
                _T(label), colors["muted"], align=(0, .5))
            draw_ellipsized_text(draw, (text_lo[0] + text_width - 58 * unit, y), (text_lo[0] + text_width, y + 21 * unit),
                "—" if value is None else f"{value:,}", colors["preview_value"], align=(1, .5))
    if size[0] >= 520 * unit:
        center = (lo[0] + size[0] - 32 * unit, lo[1] + 37 * unit)
        sy, cy, sp, cp = math.sin(state.yaw), math.cos(state.yaw), math.sin(state.pitch), math.cos(state.pitch)
        for x, y, label, color in ((cy, -sy * sp, "X", (.95, .3, .4, 1)),
                                  (sy, cy * sp, "Y", (.6, .82, .25, 1)), (0, cp, "Z", (.3, .6, .95, 1))):
            end = (center[0] + x * 20 * unit, center[1] - y * 20 * unit)
            tint = imgui.get_color_u32(color)
            draw.add_line(center, end, tint, 2 * unit)
            draw.add_circle_filled(end, 7 * unit, tint)
            draw_ellipsized_text(draw, (end[0] - 6 * unit, end[1] - 7 * unit),
                                (end[0] + 6 * unit, end[1] + 7 * unit), label, colors["preview_edge"], align=(.5, .5))
    imgui.pop_id()
    imgui.set_cursor_screen_pos(saved)
