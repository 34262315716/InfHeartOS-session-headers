"""Shared preview performance row, animated quality rail and nonmodal notices.

Preview notices share one card, placed by ``model_view_layout.place_notice``
clear of the preview chrome: "preview is slow" advice, and the wait while a
model's background preparation runs, whose "Load now" imports it in the
session instead. Where no waiting card fits, "Load now" stays as a compact
card; advice that does not fit waits for a larger canvas.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import time
from slimgui import imgui

from ...i18n import _T
from .app.themes.asset_browser import asset_browser_colors
from .app.themes.update_presentation import update_presentation_colors
from .asset_browser_chrome import draw_browser_button, draw_browser_icon_button
from .components.update_presentation import draw_progress_bar
from .effects_policy import reduced_motion
from .material_symbols import material_icon
from .model_view_controls import draw_preview_toggle
from .model_view_layout import notice_origin, place_notice, quality_rail_rect
from .paint import draw_ellipsized_text, draw_centered_icon
from .preview_performance import QUALITY_LEVELS, QUALITY_LABELS, PreviewFrameStats, fps_band
from .tooltip import request_item_tooltip
from .widgets import CustomWidgets

Color = tuple[float, float, float, float]
Rect = tuple[float, float, float, float]
NOTICE_PADDING = 16.0
COMPACT_PADDING = 4.0
_CHILD_FLAGS = imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE


@dataclass
class QualityRailState:
    pending: int = -1
    changed_at: float = 0.0
    mute: bool = False
    displayed: float = -1.0
    last_frame: float = 0.0


def preparing_layout(content: float, unit: float, line: float, detail_width: float = 0.0) -> tuple[bool, float]:
    """Whether the waiting card stacks, and its content height.

    One row holds the icon, title and "Load now"; then the progress bar and a
    detail line, which takes a second line when ``detail_width`` (its measured
    width) does not fit. Below 240 units of content width the button takes its
    own row under the progress bar and the detail line is left out.
    """
    if content < 240 * unit:
        return True, (28 + 9 + 8 + 10 + 28) * unit
    lines = 2 if detail_width > content + .5 else 1
    return False, (28 + 9 + 8 + 8) * unit + line * lines


def _wrap_two(text: str, width: float) -> tuple[str, ...]:
    """``text`` in one line, or two when it does not fit ``width`` (current font)."""
    if imgui.calc_text_size(text)[0] <= width + .5:
        return (text,)
    lo, hi = 1, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(text[:mid])[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    space = text.rfind(" ", 0, lo + 1)
    cut = space if space > lo // 2 else lo
    return text[:cut].rstrip(), text[cut:].lstrip()


def _on_canvas(lo: tuple[float, float], rect: Rect) -> Rect:
    return lo[0] + rect[0], lo[1] + rect[1], rect[2], rect[3]


@contextmanager
def _notice_card(ident: str, rect: Rect, unit: float, fill: Color,
                 padding: float = NOTICE_PADDING) -> Iterator[tuple[float, float]]:
    """The shared preview notice card at a screen rect; yields the content origin."""
    pad = padding * unit
    imgui.set_cursor_screen_pos(rect[:2])
    imgui.push_style_color(imgui.Col.CHILD_BG, fill)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 10 * unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
    imgui.begin_child(ident, rect[2:], window_flags=_CHILD_FLAGS, child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
    try:
        yield tuple(imgui.get_cursor_screen_pos())
    finally:
        imgui.end_child()
        imgui.pop_style_var(2)
        imgui.pop_style_color()


def _draw_preparing(lo: tuple[float, float], size: tuple[float, float], *, unit: float,
                    rects: dict[str, Rect], colors: dict[str, Color]) -> bool:
    """The wait for a model's background preparation; True when "Load now" was clicked."""
    pad = NOTICE_PADDING * unit
    line = imgui.get_text_line_height()
    label, detail = _T("Load now"), _T("Appears when ready · Load now pauses Blender briefly")
    detail_width = imgui.calc_text_size(detail)[0]
    placed = place_notice(size, unit, lambda width: preparing_layout(width - 2 * pad, unit, line, detail_width)[1] + 2 * pad)
    if placed is None:
        return _draw_compact_preparing(lo, size, label, detail, unit=unit, rects=rects, colors=colors)
    card = _on_canvas(lo, placed)
    content = card[2] - 2 * pad
    stacked = preparing_layout(content, unit, line)[0]
    button = content if stacked else imgui.calc_text_size(label)[0] + 28 * unit
    with _notice_card("##PreparingPreview", card, unit, colors["preview_dock"]) as (x, y):
        rects["model:preparing"] = (*imgui.get_window_pos(), *card[2:])
        draw = imgui.get_window_draw_list()
        draw_centered_icon(draw, (x, y + 5 * unit), (x + 18 * unit, y + 23 * unit), material_icon("prepare_model"),
                           (18 * unit, 18 * unit), colors["muted"])
        title_right = x + content - (0 if stacked else button + 10 * unit)
        draw_ellipsized_text(draw, (x + 28 * unit, y), (title_right, y + 28 * unit), _T("Preparing 3D preview"),
                             colors["text"], align=(0, .5))
        bar = y + 37 * unit
        draw_progress_bar(draw, (x, bar), (x + content, bar + 8 * unit), None, update_presentation_colors(), unit,
                          None if reduced_motion() else time.monotonic())
        if stacked:
            imgui.set_cursor_screen_pos((x, bar + 18 * unit))
        else:
            # The note wraps to a second line rather than losing its end.
            for index, text in enumerate(_wrap_two(detail, content)):
                top = bar + 16 * unit + line * index
                draw_ellipsized_text(draw, (x, top), (x + content, top + line), text, colors["muted"], align=(0, .5))
            imgui.set_cursor_screen_pos((x + content - button, y))
        clicked = draw_browser_button("##LoadModelNow", label, button, unit=unit, height=28, radius=6)
        rects["model:load_now"] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())
    return clicked


def _draw_compact_preparing(lo: tuple[float, float], size: tuple[float, float], label: str, detail: str, *,
                            unit: float, rects: dict[str, Rect], colors: dict[str, Color]) -> bool:
    """Where no waiting card fits: "Load now" alone with its detail on hover; the row reads "Preparing"."""
    pad = COMPACT_PADDING * unit
    button = imgui.calc_text_size(label)[0] + 47 * unit
    width, height = button + 2 * pad, 28 * unit + 2 * pad
    origin = notice_origin(size, width, height, unit)
    if origin is None:
        return False
    card = _on_canvas(lo, (*origin, width, height))
    with _notice_card("##PreparingCompact", card, unit, colors["preview_dock"], COMPACT_PADDING):
        rects["model:preparing"] = (*imgui.get_window_pos(), *card[2:])
        clicked = draw_browser_button("##LoadModelNow", label, button, unit=unit, height=28, radius=6,
                                      icon=material_icon("prepare_model"))
        rects["model:load_now"] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())
        if imgui.is_item_hovered():
            request_item_tooltip(detail)
    return clicked


def _draw_slow_notice(lo: tuple[float, float], size: tuple[float, float], quality: str, stats: PreviewFrameStats,
                      chrome: QualityRailState, *, unit: float, rects: dict[str, Rect],
                      colors: dict[str, Color]) -> str:
    """Advice to lower the quality; returns the quality chosen.

    The buttons stack when their labels need it. Where the card does not fit,
    it leaves out "Do not suggest again this session"; then it waits.
    """
    pad = NOTICE_PADDING * unit
    target = "low" if quality == "medium" else "medium"
    message = _T("Preview is slow; switch to Low" if target == "low" else "Preview is slow; switch to Medium")
    keep, switch = _T("Keep current"), _T("Switch to Low" if target == "low" else "Switch to Medium")
    label_width = max(imgui.calc_text_size(keep)[0], imgui.calc_text_size(switch)[0]) + 20 * unit

    def layout(width: float) -> tuple[float, bool]:
        content = width - 2 * pad
        text = max(20 * unit, imgui.calc_text_size(message, wrap_width=content - 28 * unit)[1])
        return text, label_width > (content - 8 * unit) / 2

    def height_for(width: float, full: bool) -> float:
        text, stacked = layout(width)
        return text + ((84 if stacked else 44) + (42 if full else 0)) * unit + 2 * pad

    placed = place_notice(size, unit, lambda width: height_for(width, True))
    full = placed is not None
    if placed is None:
        placed = place_notice(size, unit, lambda width: height_for(width, False))
    if placed is None:
        return ""
    card = _on_canvas(lo, placed)
    content = card[2] - 2 * pad
    text_height, stacked = layout(card[2])
    result = ""
    with _notice_card("##SlowPreview", card, unit, colors["preview_dock"]) as start:
        rects["model:notice"] = (*imgui.get_window_pos(), *card[2:])
        rects["model:notice_content"] = (*start, content, text_height)
        draw_centered_icon(imgui.get_window_draw_list(), start, (start[0] + 20 * unit, start[1] + 20 * unit),
                           material_icon("warning"), (18 * unit, 18 * unit), colors["fps_yellow"])
        imgui.set_cursor_screen_pos((start[0] + 28 * unit, start[1]))
        imgui.push_text_wrap_pos(imgui.get_cursor_pos()[0] + content - 28 * unit)
        imgui.text(message)
        imgui.pop_text_wrap_pos()
        top = start[1] + text_height + 12 * unit
        width = content if stacked else (content - 8 * unit) / 2
        # Side by side the recommendation is on the right; stacked, it leads.
        for index, key in enumerate(("recommend", "keep_quality") if stacked else ("keep_quality", "recommend")):
            imgui.set_cursor_screen_pos((start[0], top + index * 40 * unit) if stacked
                                        else (start[0] + index * (width + 8 * unit), top))
            if key == "keep_quality":
                if draw_browser_button("##KeepQuality", keep, width, unit=unit, height=32, radius=6):
                    stats.dismiss()
            elif draw_browser_button("##RecommendQuality", switch, width, unit=unit, height=32, radius=6,
                                     tone="reference_action"):
                result = target
                stats.dismiss()
            rects["model:" + key] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())
        if full:
            imgui.set_cursor_screen_pos((start[0], top + (82 if stacked else 42) * unit))
            chrome.mute = draw_preview_toggle("##MutePreviewAdvice", "Do not suggest again this session",
                                              chrome.mute, content, unit=unit)
            if chrome.mute:
                stats.dismiss(mute=True)
    return result



def draw_quality_overlay(ident: str, quality: str, stats: PreviewFrameStats,
                         chrome: QualityRailState, lo: tuple[float, float], size: tuple[float, float], *,
                         unit: float, rects: dict[str, Rect], loading: bool = False, preparing: bool = False,
                         proxy_status: str = "", dynamic_resolution: bool = True, motion: bool = True) -> str:
    """Returns "", a quality, "dynamic_resolution", "proxy" or "load_now".

    ``preparing``: the model waits for its background preparation; the row
    reads "Preparing" and the waiting card offers "Load now". ``motion`` False
    leaves out the moving-render toggle (a point cloud renders whole frames).
    """
    colors = asset_browser_colors()
    saved = imgui.get_cursor_screen_pos()
    current, result = QUALITY_LEVELS.index(quality), ""
    x, y = lo[0] + 12 * unit, lo[1] + 12 * unit
    imgui.push_id(ident)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 8 * unit)
    imgui.push_style_color(imgui.Col.CHILD_BG, colors["preview_dock"])
    imgui.set_cursor_screen_pos((x, y))
    imgui.begin_child("##PerformanceRow", ((148 if proxy_status else 108) * unit, 36 * unit), window_flags=_CHILD_FLAGS)
    try:
        if motion:
            imgui.set_cursor_screen_pos((x + 2 * unit, y + 2 * unit))
            if draw_browser_icon_button("##DynamicResolutionToggle", material_icon("smooth_preview"),
                    "Lower render samples while moving to keep the preview smooth", unit=unit, size=(32, 32),
                    active=dynamic_resolution, tone="reference_action" if dynamic_resolution else ""):
                result = "dynamic_resolution"
            rects["model:dynamic_resolution"] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())
        label = (_T("Static cover") if quality == "low" else _T("Preparing") if preparing else _T("Loading") if loading
                 else _T("Idle") if not stats.active else f"{int(stats.fps)} FPS" if stats.fps else _T("Measuring"))
        tint = (colors["muted"] if quality == "low" or preparing or loading or not stats.active or not stats.fps
                else colors["fps_" + fps_band(stats.fps)])
        left = (38 if motion else 4) * unit
        draw_ellipsized_text(imgui.get_window_draw_list(), (x + left, y), (x + 104 * unit, y + 36 * unit), label, tint, align=(.5, .5))
        rects["model:fps"] = (x + left, y, 104 * unit - left, 36 * unit)
        if proxy_status:
            imgui.get_window_draw_list().add_line((x + 109 * unit, y + 10 * unit), (x + 109 * unit, y + 26 * unit), imgui.get_color_u32(colors["line"]), unit)
            imgui.set_cursor_screen_pos((x + 114 * unit, y + 2 * unit))
            if draw_browser_icon_button("##Proxy", material_icon("close" if proxy_status == "Cancel proxy generation" else "model"),
                    proxy_status, unit=unit, size=(32, 32), icon_size=22):
                result = "proxy"
            rects["model:proxy"] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())
    finally:
        imgui.end_child()
    y += 48 * unit
    height = quality_rail_rect(size, unit)[3]
    imgui.set_cursor_screen_pos((x, y))
    imgui.begin_child("##QualityRail", (44 * unit, height), window_flags=_CHILD_FLAGS)
    hover = active = False
    try:
        CustomWidgets.invisible_button("##QualityValue", (44 * unit, height), flags=imgui.ButtonFlags.ENABLE_NAV)
        rects["model:quality"] = (x, y, 44 * unit, height)
        hover, active = imgui.is_item_hovered(), imgui.is_item_active()
        top, bottom = y + 20 * unit, y + height - 20 * unit
        now = time.monotonic()
        if active and imgui.is_mouse_down(imgui.MouseButton.LEFT):
            selected = max(0, min(3, round((bottom - imgui.get_mouse_pos()[1]) / (bottom - top) * 3)))
            if selected != chrome.pending:
                chrome.pending, chrome.changed_at = selected, now
        if imgui.is_item_focused():
            for key, delta in ((imgui.Key.KEY_UP_ARROW, 1), (imgui.Key.KEY_DOWN_ARROW, -1)):
                if imgui.is_key_pressed(key):
                    chrome.pending = max(0, min(3, current + delta))
                    chrome.changed_at = 0
        if chrome.pending >= 0 and (not imgui.is_mouse_down(imgui.MouseButton.LEFT) or now - chrome.changed_at >= .15):
            result = QUALITY_LEVELS[chrome.pending] if chrome.pending != current else result
            if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
                chrome.pending = -1
        index = chrome.pending if chrome.pending >= 0 else current
        if chrome.displayed < 0 or reduced_motion():
            chrome.displayed = float(index)
        else:
            chrome.displayed += (index - chrome.displayed) * min(1, (now - chrome.last_frame) * 18)
        chrome.last_frame = now
        tint = colors["quality_" + QUALITY_LEVELS[index]]
        draw = imgui.get_window_draw_list()
        center = x + 18 * unit
        knob = bottom - chrome.displayed / 3 * (bottom - top)
        draw.add_rect_filled((center - 2 * unit, top), (center + 2 * unit, bottom), imgui.get_color_u32(colors["track"]), 2 * unit)
        draw.add_rect_filled((center - 2 * unit, min(knob, bottom - 5 * unit)), (center + 2 * unit, bottom), imgui.get_color_u32(tint), 2 * unit)
        if hover or active or abs(chrome.displayed - index) > .01:
            draw.add_rect_filled((center - 11 * unit, knob - 12 * unit), (center + 11 * unit, knob + 12 * unit), imgui.get_color_u32((*tint[:3], .13)), 7 * unit)
        draw.add_rect_filled((center - 8 * unit, knob - 9 * unit), (center + 8 * unit, knob + 9 * unit), imgui.get_color_u32(tint), 5 * unit)
        draw.add_line((center - 3 * unit, knob), (center + 3 * unit, knob), imgui.get_color_u32(colors["preview_dock"]), unit)
        for n in range(4):
            py = bottom - n / 3 * (bottom - top)
            draw.add_line((x + 33 * unit, py), (x + 38 * unit, py), imgui.get_color_u32(tint if n == index else colors["muted"]), unit)
            rects["model:quality:" + QUALITY_LEVELS[n]] = (x, py - 12 * unit, 44 * unit, 24 * unit)
    finally:
        imgui.end_child()
        imgui.pop_style_color()
        imgui.pop_style_var(2)
    if hover or active:
        # Above the notice cards, which may cover the labels' column.
        labels_draw = imgui.get_foreground_draw_list()
        for n, label in enumerate(QUALITY_LABELS):
            py = bottom - n / 3 * (bottom - top)
            text = label if label == "Ultra" else _T(label, "AssetPreview")
            width = imgui.calc_text_size(text)[0] + 20 * unit
            a, b = (x + 50 * unit, py - 14 * unit), (x + 50 * unit + width, py + 14 * unit)
            labels_draw.add_rect_filled(a, b, imgui.get_color_u32(colors["preview_dock"]), 5 * unit)
            draw_ellipsized_text(labels_draw, a, b, text, tint if n == index else colors["text"], align=(.5, .5))
    if preparing and quality != "low":
        if _draw_preparing(lo, size, unit=unit, rects=rects, colors=colors):
            result = "load_now"
    elif stats.notice and not stats.session_muted and quality != "low":
        result = _draw_slow_notice(lo, size, quality, stats, chrome, unit=unit, rects=rects, colors=colors) or result
    imgui.pop_id()
    imgui.set_cursor_screen_pos(saved)
    return result
