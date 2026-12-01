"""Compact color picker and palette, shared by the library and theme gallery."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

from slimgui import imgui

from ...i18n import _T
from ..core.media_colors import normalize_hex
from .app.themes import get_theme
from .app.themes.asset_browser import asset_browser_colors
from .asset_browser_chrome import draw_browser_slider
from .asset_filter_controls import draw_filter_field, draw_tag_select
from .tooltip import request_item_tooltip
from .widgets import CustomWidgets


@dataclass(frozen=True)
class ColorPickerState:
    hex: str = "#526581"
    hue: float = .6
    tolerance: float = 18
    mode: str = "contains"


@dataclass(frozen=True)
class ColorPickerResult:
    state: ColorPickerState
    dragging: bool
    rects: dict[str, tuple[float, float, float, float]]


def _item_rect() -> tuple[float, float, float, float]:
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    return lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]


def color_tuple(value: str) -> tuple[float, float, float, float]:
    return (*(int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)), 1.0)


def draw_palette(ident: str, palette: tuple[dict, ...], width: float, *, unit: float, selected: str = "",
                 rects: dict[str, tuple[float, float, float, float]] | None = None) -> str:
    clicked = ""
    count = len(palette)
    size = min(23 * unit, max(12 * unit, (width - max(0, count - 1) * 6 * unit) / max(1, count)))
    draw = imgui.get_window_draw_list()
    colors = asset_browser_colors()
    border = imgui.get_color_u32(colors["line"])
    for index, item in enumerate(palette):
        value = normalize_hex(str(item.get("hex", "")))
        if not value:
            continue
        if index:
            imgui.same_line(spacing=6 * unit)
        if CustomWidgets.invisible_button(ident + str(index), (size, 27 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
            clicked = value
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        if rects is not None:
            rects["palette:" + value] = (lo[0],lo[1],hi[0]-lo[0],hi[1]-lo[1])
        center = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        draw.add_circle_filled(center, size / 2, imgui.get_color_u32(color_tuple(value)))
        draw.add_circle(center, size / 2, border)
        active = bool(selected) and value == normalize_hex(selected)
        if active or imgui.is_item_hovered() or imgui.is_item_focused():
            draw.add_circle(center, size / 2 + 2 * unit,
                imgui.get_color_u32(colors["accent"] if active else colors["text"]), thickness=1.5 * unit)
        if active:
            badge = (center[0] + size * .35, center[1] + size * .35)
            draw.add_circle_filled(badge, 4.5 * unit, imgui.get_color_u32(colors["accent"]))
            ink = imgui.get_color_u32(colors["on_primary"] if get_theme().name == "neon" else colors["bg"])
            draw.add_line((badge[0]-2*unit,badge[1]), (badge[0]-.5*unit,badge[1]+1.5*unit), ink, 1.3*unit)
            draw.add_line((badge[0]-.5*unit,badge[1]+1.5*unit), (badge[0]+2*unit,badge[1]-2*unit), ink, 1.3*unit)
        if imgui.is_item_hovered():
            request_item_tooltip(f"{value} · {item.get('weight', 0):.0%}\n" + _T("Clear color filter" if active else "Find this color"))
    if not count:
        imgui.text_disabled(_T("No color preview"))
    return clicked


def draw_color_picker(ident: str, state: ColorPickerState, width: float, *, unit: float) -> ColorPickerResult:
    value = normalize_hex(state.hex)
    hue = state.hue
    saturation, brightness = .5, .5
    if value:
        hue, saturation, brightness = colorsys.rgb_to_hsv(*color_tuple(value)[:3])
        if saturation == 0:
            hue = state.hue
    lo = imgui.get_cursor_screen_pos()
    height = 126 * unit
    CustomWidgets.invisible_button(ident + ":sv", (width, height))
    rects = {"sv": _item_rect()}
    dragging = imgui.is_item_active() and imgui.is_mouse_down(imgui.MouseButton.LEFT)
    draw = imgui.get_window_draw_list()
    hi = (lo[0] + width, lo[1] + height)
    tone = imgui.get_color_u32((*colorsys.hsv_to_rgb(hue, 1, 1), 1))
    white, black, clear = (imgui.get_color_u32(color) for color in ((1, 1, 1, 1), (0, 0, 0, 1), (0, 0, 0, 0)))
    draw.add_rect_filled_multi_color(lo, hi, white, tone, tone, white)
    draw.add_rect_filled_multi_color(lo, hi, clear, clear, black, black)
    changed = False
    if dragging:
        mouse = imgui.get_io().mouse_pos
        saturation = min(1, max(0, (mouse[0] - lo[0]) / width))
        brightness = 1 - min(1, max(0, (mouse[1] - lo[1]) / height))
        changed = True
    draw.add_circle((lo[0] + saturation * width, lo[1] + (1 - brightness) * height), 4 * unit, white, thickness=1.5 * unit)
    CustomWidgets.invisible_button(ident + ":hue", (width, 27 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    rects["hue"] = _item_rect()
    hue_dragging = imgui.is_item_active() and imgui.is_mouse_down(imgui.MouseButton.LEFT)
    dragging = dragging or hue_dragging
    hue_lo = imgui.get_item_rect_min()
    previous = hue
    if hue_dragging:
        hue = min(1, max(0, (imgui.get_io().mouse_pos[0] - hue_lo[0]) / width))
    if imgui.is_item_focused():
        if imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
            hue = max(0, hue - .01)
        if imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
            hue = min(1, hue + .01)
    for segment in range(6):
        x0, x1 = hue_lo[0] + width * segment / 6, hue_lo[0] + width * (segment + 1) / 6
        c0 = imgui.get_color_u32((*colorsys.hsv_to_rgb(segment / 6, 1, 1), 1))
        c1 = imgui.get_color_u32((*colorsys.hsv_to_rgb((segment + 1) / 6, 1, 1), 1))
        draw.add_rect_filled_multi_color((x0, hue_lo[1] + 9 * unit), (x1, hue_lo[1] + 18 * unit), c0, c1, c1, c0)
    draw.add_circle_filled((hue_lo[0] + hue * width, hue_lo[1] + 13.5 * unit), 5 * unit, white)
    if hue != previous:
        saturation, brightness, changed = max(.15, saturation), max(.15, brightness), True
    if changed:
        value = "#" + "".join(f"{round(v * 255):02X}" for v in colorsys.hsv_to_rgb(hue, saturation, brightness))
    else:
        value = state.hex
    common = tuple(dict(hex=color, weight=0) for color in ("#F2F0E8", "#8E929C", "#25252B", "#BFA174", "#CE8257", "#D85B6B", "#9A6ECC", "#526581"))
    picked = draw_palette(ident + ":common", common, width, unit=unit, selected=value)
    rects["swatch"] = _item_rect()
    if picked:
        value = picked
    _, value = draw_filter_field(ident + ":hex", value, "HEX color", width, unit=unit)
    rects["hex"] = _item_rect()
    if not normalize_hex(value):
        imgui.text_colored(asset_browser_colors()["danger"], _T("Enter a valid HEX color"))
    imgui.text_disabled(_T("Similarity range"))
    tolerance = draw_browser_slider(ident + ":tolerance", state.tolerance, 10, 70, width, unit=unit, tooltip="Similarity range").value
    rects["tolerance"] = _item_rect()
    dragging = dragging or (imgui.is_item_active() and imgui.is_mouse_down(imgui.MouseButton.LEFT))
    mode = draw_tag_select(ident + ":mode", "Match", state.mode,
                          (("contains", "Contains this color"), ("dominant", "Main color")), width, unit=unit)
    rects["mode"] = _item_rect()
    return ColorPickerResult(ColorPickerState(value, hue, tolerance, mode), dragging, rects)
