"""Compact shared transport. The caller owns playback and applies typed events."""
from __future__ import annotations

from dataclasses import dataclass
import math

from slimgui import imgui

from ...i18n import _T
from .app.themes import get_theme, state
from .paint import BoxStyle, WidgetState, paint_box, stroke_layers
from .tooltip import request_item_tooltip
from ..component.tool_bar import resolve_tool_bar_theme
from .asset_browser_chrome import draw_browser_button, draw_browser_slider


@dataclass(frozen=True)
class TransportState:
    playing: bool = False
    position: float = 0.0
    duration: float = 0.0
    volume: float = 1.0
    rate: float = 1.0
    loop: bool = False
    video: bool = True
    loading: bool = False
    error: str = ""
    # A mode such as Efficient silences playback; the mute button then only explains it.
    silenced: bool = False


@dataclass(frozen=True)
class TransportEvent:
    kind: str
    value: float = 0.0


def timecode(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, second = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{second:02d}" if hours else f"{minutes}:{second:02d}"


_theme_source = None
_theme_unit = 0.0
_visual_cache: dict = {}


def transport_visuals(unit: float) -> dict:
    global _theme_source, _theme_unit, _visual_cache
    theme = get_theme()
    if theme is _theme_source and unit == _theme_unit:
        return _visual_cache
    chrome = resolve_tool_bar_theme(theme)
    palette = theme.palette
    # Match the minimap's proportions at the effective UI scale. Board
    # zoom changes the anchor, never the controls' readable size.
    metric = unit * 28 / max(1.0, float(theme.spacing.control_height))
    button = theme.controls.buttons.default
    strokes = tuple((color, width * metric) for color, width in stroke_layers(button.stroke))
    _visual_cache = {
        "chrome": BoxStyle(theme.radius.window * metric, chrome.content_bg,
                           ((chrome.border_outer, chrome.border_thickness * 2 * metric),)),
        "button": BoxStyle(theme.radius.control * 0.6 * metric,
                           state(palette.surface, palette.accent_hovered, palette.accent_active), strokes),
        "playing": BoxStyle(theme.radius.control * 0.6 * metric,
                            state(palette.accent, palette.accent_hovered, palette.accent_active), strokes),
        "seek": BoxStyle(theme.radius.control * 0.6 * metric, palette.surface, strokes),
        "text": palette.text, "muted": palette.text_muted, "disabled": palette.text_disabled,
        "track": palette.divider, "progress": palette.text_muted, "thumb": palette.text,
    }
    _theme_source, _theme_unit = theme, unit
    return _visual_cache


def draw_transport_glyph(dl, lo: tuple, hi: tuple, key: str, pause: bool, status: str, color: int, unit: float) -> None:
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    if key == "mute":
        dl.add_rect_filled((cx - 7 * unit, cy - 3 * unit), (cx - 3 * unit, cy + 3 * unit), color)
        dl.add_triangle_filled((cx - 3 * unit, cy - 3 * unit), (cx + 2 * unit, cy - 7 * unit),
                               (cx + 2 * unit, cy + 7 * unit), color)
        if pause:
            dl.add_line((cx + 5 * unit, cy - 4 * unit), (cx + 10 * unit, cy + 4 * unit), color, 1.5 * unit)
            dl.add_line((cx + 10 * unit, cy - 4 * unit), (cx + 5 * unit, cy + 4 * unit), color, 1.5 * unit)
        else:
            dl.add_line((cx + 6 * unit, cy - 5 * unit), (cx + 8 * unit, cy), color, 1.5 * unit)
            dl.add_line((cx + 8 * unit, cy), (cx + 6 * unit, cy + 5 * unit), color, 1.5 * unit)
    elif key == "play" and status in {"loading", "error"}:
        if status == "loading":
            dl.add_circle((cx, cy), 7 * unit, color, 20, unit)
            angle = imgui.get_time() * 5.0
            dl.add_circle_filled((cx + math.cos(angle) * 7 * unit, cy + math.sin(angle) * 7 * unit), 2 * unit, color)
        else:
            dl.add_line((cx, cy - 7 * unit), (cx, cy + 2 * unit), color, 2 * unit)
            dl.add_circle_filled((cx, cy + 6 * unit), 1.5 * unit, color)
    elif key == "play" and pause:
        for dx in (-5, 2):
            dl.add_rect_filled((cx + dx * unit, cy - 6 * unit),
                               (cx + (dx + 3) * unit, cy + 6 * unit), color)
    else:
        direction = -1 if key in {"rewind", "previous"} else 1
        offset = 2 if direction < 0 else -2
        dl.add_triangle_filled((cx + (offset + direction * 5) * unit, cy),
                               (cx + (offset - direction * 4) * unit, cy - 6 * unit),
                               (cx + (offset - direction * 4) * unit, cy + 6 * unit), color)
        if key != "play":
            x = cx + direction * 7 * unit
            dl.add_line((x, cy - 6 * unit), (x, cy + 6 * unit), color, 2 * unit)
        if key == "rewind":
            dl.add_line((cx - 3 * unit, cy - 6 * unit), (cx - 3 * unit, cy + 6 * unit), color, 2 * unit)


def draw_transport_button(ident: str, key: str, tooltip: str, *, unit: float,
                          pause: bool = False, status: str = "", enabled: bool = True) -> bool:
    imgui.begin_disabled(not enabled)
    clicked = imgui.invisible_button(ident, (28 * unit, 30 * unit))
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    visuals = transport_visuals(unit)
    paint_box(imgui.get_window_draw_list(), lo, hi, visuals["playing" if key == "play" and pause else "button"],
              WidgetState(hovered=imgui.is_item_hovered(), active=imgui.is_item_active()))
    draw_transport_glyph(imgui.get_window_draw_list(), lo, hi, key, pause, status,
                         imgui.get_color_u32(visuals["text" if enabled else "disabled"]), unit)
    # A disabled button still says why, such as the mute Efficient mode holds.
    if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
        request_item_tooltip(_T(tooltip))
    imgui.end_disabled()
    return clicked


def draw_media_transport(ident: str, state: TransportState, width: float, *, unit: float = 1.0,
                         rects: dict[str, tuple[float, float, float, float]] | None = None,
                         capture_ready: bool = True) -> tuple[TransportEvent, ...]:
    events: list[TransportEvent] = []
    start = imgui.get_cursor_screen_pos()
    visuals = transport_visuals(unit)
    compact = width < 430 * unit
    height = (84 if compact else 44) * unit
    paint_box(imgui.get_window_draw_list(), start, (start[0] + width, start[1] + height), visuals["chrome"])
    imgui.push_id(ident)
    def record(key: str) -> None:
        if rects is not None:
            lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            rects["player:" + key] = (*lo, hi[0] - lo[0], hi[1] - lo[1])
    try:
        for index, (key, label, event, value) in enumerate((("rewind", "Go to beginning", "seek", 0),
                ("previous", "Previous frame", "step", -1), ("play", "Pause video" if state.playing else "Play video", "toggle", 0),
                ("next", "Next frame", "step", 1),
                ("mute", "Efficient mode mutes all playback" if state.silenced
                 else "Unmute video" if state.volume == 0 else "Mute video", "volume", 1 if state.volume == 0 else 0))):
            imgui.set_cursor_screen_pos((start[0] + (7 + 32 * index) * unit, start[1] + 7 * unit))
            if draw_transport_button("##" + key, key, label, unit=unit,
                    pause=state.playing if key == "play" else (state.volume == 0 or state.silenced) if key == "mute" else False,
                    status=("error" if state.error else "loading" if state.loading else "") if key == "play" else "",
                    enabled=not (key in {"previous", "next"} and (not state.video or state.loading))
                    and not (key == "mute" and state.silenced)):
                events.append(TransportEvent(event, value))
            record({"play": "toggle", "previous": "previous_frame", "next": "next_frame"}.get(key, key))
        total_label = timecode(state.duration)
        time_width = imgui.calc_text_size(total_label + " / " + total_label)[0]
        seek_x = start[0] + (7 if compact else 171) * unit
        seek_y = start[1] + (47 if compact else 7) * unit
        seek_width = max(20 * unit, width - (14 if compact else 178) * unit - time_width - 35 * unit)
        imgui.set_cursor_screen_pos((seek_x, seek_y))
        result = draw_browser_slider("##Seek", min(state.position, state.duration), 0, max(.001, state.duration), seek_width, unit=unit, height=30)
        record("seek")
        if result.changed:
            events.append(TransportEvent("seek", result.value))
        imgui.set_cursor_screen_pos((seek_x + seek_width + 7 * unit, seek_y + 6 * unit))
        imgui.text_disabled(f"{timecode(state.position)} / {total_label}")
        imgui.set_cursor_screen_pos((start[0] + width - 28 * unit, start[1] + 7 * unit))
        if draw_browser_button("##More", "…", 24 * unit, unit=unit):
            imgui.open_popup("##TransportMore")
        record("more")
        if imgui.begin_popup("##TransportMore"):
            try:
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    imgui.close_current_popup()
                if draw_browser_button("##Loop", _T("Loop"), 150 * unit, unit=unit, active=state.loop):
                    events.append(TransportEvent("loop", float(not state.loop)))
                record("loop")
                for rate in (.5, .75, 1, 1.25, 1.5, 2):
                    if draw_browser_button("##Rate" + str(rate), f"{rate:g}×", 150 * unit, unit=unit, active=rate == state.rate):
                        events.append(TransportEvent("rate", rate))
                    record("rate:" + str(rate))
                for key, label in (("capture", "Save frame"), ("reference", "Frame as reference")):
                    if state.video:
                        imgui.begin_disabled(not capture_ready)
                        if draw_browser_button("##" + key, _T(label), 150 * unit, unit=unit):
                            events.append(TransportEvent(key))
                            imgui.close_current_popup()
                        record(key)
                        imgui.end_disabled()
            finally:
                imgui.end_popup()
    finally:
        imgui.pop_id()
    imgui.set_cursor_screen_pos((start[0], start[1] + height + 4 * unit))
    return tuple(events)
