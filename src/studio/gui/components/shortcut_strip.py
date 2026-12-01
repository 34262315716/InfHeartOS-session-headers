"""Data-only shortcut strip: the keys a viewport tool accepts, drawn above the scene's bottom edge.

Placement, board moves and scatter publish their keys; the Studio draws them
with this renderer, and the gallery calls it with demo items. It creates no
input item, wraps into centred rows when the scene is narrow and keeps every
label at the 16 px reading size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from ..material_symbols import material_icon
from ..paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import draw_framed_surface, scene_label, scene_label_width, surface_visuals

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]

_TEXT_SIZE = 16.0
_KEY_HEIGHT = 28.0
_KEY_PAD = 7.0
_KEY_MIN = 26.0
_JOIN_GAP = 4.0
_LABEL_GAP = 6.0
_ITEM_GAP = 16.0
_ROW_GAP = 6.0
_PAD_X = 16.0
_PAD_Y = 9.0
_ICON = 18.0
_ICON_GAP = 4.0


@dataclass(frozen=True)
class ShortcutItem:
    """Localized key caps and their action; an active item reads in the accent color.

    ``icon`` (a ``material_icon`` action) leads the label and ``tone`` "warning" colors both,
    for a note such as a locked object's name.
    """
    keys: tuple[str, ...]
    label: str
    active: bool = False
    joiner: str = "+"
    icon: str = ""
    tone: str = ""


def _key_width(key: str, unit: float) -> float:
    return max(_KEY_MIN * unit, scene_label_width(key, unit=unit, size=_TEXT_SIZE) + _KEY_PAD * 2 * unit)


def _item_width(item: ShortcutItem, unit: float) -> float:
    width = sum(_key_width(key, unit) for key in item.keys)
    if len(item.keys) > 1:
        joiner = scene_label_width(item.joiner, unit=unit, size=_TEXT_SIZE)
        width += (len(item.keys) - 1) * (joiner + _JOIN_GAP * 2 * unit)
    if item.icon:
        width += (_ICON + _ICON_GAP) * unit
    return width + _LABEL_GAP * unit + scene_label_width(item.label, unit=unit, size=_TEXT_SIZE)


def _rows(items: tuple[ShortcutItem, ...], inner_width: float, unit: float) -> list[list[tuple[ShortcutItem, float]]]:
    rows: list[list[tuple[ShortcutItem, float]]] = []
    used = 0.0
    for item in items:
        width = _item_width(item, unit)
        gap = _ITEM_GAP * unit if rows and rows[-1] else 0.0
        if not rows or (rows[-1] and used + gap + width > inner_width):
            rows.append([])
            used, gap = 0.0, 0.0
        rows[-1].append((item, width))
        used += gap + width
    return rows


def _row_width(row: list[tuple[ShortcutItem, float]], unit: float) -> float:
    return sum(width for _item, width in row) + max(0, len(row) - 1) * _ITEM_GAP * unit


def shortcut_strip_size(items: tuple[ShortcutItem, ...], *, max_width: float, unit: float = 1.0) -> tuple[float, float]:
    """The strip's size, measured with the font it is drawn with."""
    if not items:
        return 0.0, 0.0
    rows = _rows(items, max(1.0, max_width - _PAD_X * 2 * unit), unit)
    width = max(_row_width(row, unit) for row in rows) + _PAD_X * 2 * unit
    height = len(rows) * _KEY_HEIGHT * unit + (len(rows) - 1) * _ROW_GAP * unit + _PAD_Y * 2 * unit
    return min(width, max_width), height


def draw_shortcut_strip(dl: imgui.DrawList, items: tuple[ShortcutItem, ...], center_x: float, bottom: float, *,
                        max_width: float, unit: float = 1.0, theme: Theme | None = None) -> Rect | None:
    """Draw centred on ``center_x`` with its lower edge at ``bottom``; return the strip bounds."""
    if not items or max_width <= _PAD_X * 2 * unit:
        return None
    width, height = shortcut_strip_size(items, max_width=max_width, unit=unit)
    lo = (center_x - width * .5, bottom - height)
    hi = (lo[0] + width, bottom)
    visuals = surface_visuals(theme)
    draw_framed_surface(dl, lo, hi, unit=unit, theme=theme, rounding=12 * unit)
    key_fill = imgui.get_color_u32(visuals["raised"])
    key_edge = imgui.get_color_u32(visuals["border"])
    rows = _rows(items, max(1.0, width - _PAD_X * 2 * unit), unit)
    y = lo[1] + _PAD_Y * unit
    for row in rows:
        x = center_x - _row_width(row, unit) * .5
        for item, _width in row:
            label_color = (visuals["warning"] if item.tone == "warning"
                           else visuals["accent"] if item.active else visuals["text"])
            if item.icon:
                draw_centered_icon(dl, (x, y), (x + _ICON * unit, y + _KEY_HEIGHT * unit), material_icon(item.icon),
                                   (_ICON * unit, _ICON * unit), label_color)
                x += (_ICON + _ICON_GAP) * unit
            for index, key in enumerate(item.keys):
                if index:
                    joiner = scene_label_width(item.joiner, unit=unit, size=_TEXT_SIZE)
                    scene_label(dl, (x + _JOIN_GAP * unit, y), (x + _JOIN_GAP * unit + joiner + 1, y + _KEY_HEIGHT * unit),
                                item.joiner, unit=unit, size=_TEXT_SIZE, color=visuals["muted"])
                    x += joiner + _JOIN_GAP * 2 * unit
                key_width = _key_width(key, unit)
                key_lo, key_hi = (x, y + 1 * unit), (x + key_width, y + (_KEY_HEIGHT - 1) * unit)
                draw_smooth_rect_filled(dl, key_lo, key_hi, key_fill, 6 * unit, target="controls")
                draw_smooth_rect(dl, key_lo, key_hi, key_edge, 6 * unit, max(1.0, unit), target="controls")
                scene_label(dl, key_lo, key_hi, key, unit=unit, size=_TEXT_SIZE, color=label_color, align=(.5, .5))
                x += key_width
            x += _LABEL_GAP * unit
            label_end = x + scene_label_width(item.label, unit=unit, size=_TEXT_SIZE) + 1
            scene_label(dl, (x, y), (label_end, y + _KEY_HEIGHT * unit), item.label,
                        unit=unit, size=_TEXT_SIZE, color=label_color)
            x = label_end - 1 + _ITEM_GAP * unit
        y += (_KEY_HEIGHT + _ROW_GAP) * unit
    return lo, hi
