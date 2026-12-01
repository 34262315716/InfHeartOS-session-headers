"""Compact, measured native choices for individual settings rows."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from ...i18n import _T
from .app.renderer import imgui
from .app.themes import get_theme, theme_manager
from .app.themes.scheme import Color
from .paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from .tooltip import request_item_tooltip
from .widgets import CustomWidgets

if TYPE_CHECKING:
    from .app.themes import Theme


Choices = tuple[tuple[str, str, str], ...]
Point = tuple[float, float]
_PREVIEWS = frozenset({
    "swatches", "density", "corners", "effects", "reason_style",
    "presence", "cards", "narration",
})
_ALIASES = {"radius": "corners", "motion": "effects"}


@dataclass(frozen=True)
class _ChoiceCell:
    value: str
    label: str
    description: str
    x: float
    y: float
    width: float
    height: float
    text_width: float
    text_height: float
    font_size: float


@dataclass(frozen=True)
class _ChoiceLayout:
    cells: tuple[_ChoiceCell, ...]
    width: float
    height: float
    padding: float
    preview_height: float
    preview_gap: float
    preview: str
    unit: float


@dataclass(frozen=True)
class _ChoiceVisuals:
    background: Color
    hovered: Color
    selected: Color
    selected_label: Color
    border: Color
    text: Color
    muted: Color
    accent: Color
    radius: float
    theme_radius: float
    theme_corners: tuple[float, bool, bool]
    swatches: dict[str, tuple[Color, ...]]


_visual_cache: tuple[Theme, _ChoiceVisuals] | None = None
_layout_cache: OrderedDict[tuple, tuple[imgui.Font, _ChoiceLayout]] = OrderedDict()


def _positive(value: float, fallback: float = 1.0) -> float:
    value = float(value)
    return max(1.0, value) if isfinite(value) else fallback


def _visuals() -> _ChoiceVisuals:
    global _visual_cache
    theme = get_theme()
    if _visual_cache is not None and _visual_cache[0] is theme:
        return _visual_cache[1]
    palette, segments = theme.palette, theme.skins.segment
    swatches = {}
    for name, _label, _description in theme_manager.theme_items:
        sample = theme_manager.get_base_theme(name)
        # Surfaces, then the main-action and the selection colors.
        swatches[name] = (sample.palette.bg_base, sample.palette.surface_raised,
                          sample.controls.buttons.primary.fill.normal,
                          sample.controls.buttons.selected.fill.normal)
    base_radius = theme_manager.get_base_theme(theme.name).radius
    visuals = _ChoiceVisuals(
        palette.surface, palette.surface_hovered, segments.selected.fill.normal,
        segments.selected.label.normal, palette.border, palette.text,
        palette.text_muted, palette.accent, min(8.0, float(theme.radius.control_inner)),
        float(base_radius.control_inner), (float(base_radius.smoothing), True, base_radius.corner_style == "SQUARE"),
        swatches,
    )
    _visual_cache = (theme, visuals)
    return visuals


def _layout(choices: Choices, width: float, preview: str, unit: float) -> _ChoiceLayout:
    width = _positive(width)
    unit = float(unit)
    unit = max(0.1, unit) if isfinite(unit) else 1.0
    preview = _ALIASES.get(preview, preview)
    preview = preview if preview in _PREVIEWS else "segments"
    font, font_size = imgui.get_font(), float(imgui.get_font_size())
    labels = tuple((value, _T(label), _T(description)) for value, label, description in choices)
    key = (id(font), font_size, width, unit, preview, labels)
    cached = _layout_cache.get(key)
    if cached is not None and cached[0] is font:
        _layout_cache.move_to_end(key)
        return cached[1]
    padding = min(7.0 * unit, width * 0.12)
    gap = 4.0 * unit
    preview_height = (32.0 if preview == "corners" else 26.0) * unit if preview != "segments" else 0.0
    preview_gap = 5.0 * unit if preview_height else 0.0
    if not labels:
        return _ChoiceLayout((), width, 0.0, padding, preview_height, preview_gap, preview, unit)
    natural_width = max(float(imgui.calc_text_size(label)[0]) for _value, label, _description in labels)
    minimum = max((86.0 if preview_height else 60.0) * unit, min(132.0 * unit, natural_width + 2.0 * padding))
    columns = max(1, min(len(labels), int((width + gap) / (minimum + gap))))
    cell_width = max(1.0, (width - gap * (columns - 1)) / columns)
    text_width = max(0.1, cell_width - 2.0 * padding)
    # ImGui wraps long words, but a single glyph cannot wrap. Only genuinely
    # sub-glyph widths use a smaller font so even pathological input stays in bounds.
    max_glyph_width = max(
        (float(imgui.calc_text_size(char)[0]) for _value, label, _description in labels for char in label),
        default=font_size,
    )
    shrink = min(1.0, text_width / max(0.1, max_glyph_width))
    label_font_size = font_size * shrink
    if shrink < 1.0:
        imgui.push_font(font, float(imgui.get_style().font_size_base) * shrink)
        label_font_size = float(imgui.get_font_size())
    try:
        sizes = tuple(imgui.calc_text_size(label, False, text_width) for _value, label, _description in labels)
    finally:
        if shrink < 1.0:
            imgui.pop_font()
    cells = []
    y = 0.0
    for first in range(0, len(labels), columns):
        row = labels[first:first + columns]
        row_height = max(
            (32.0 if not preview_height else 0.0) * unit,
            preview_height + preview_gap + max(max(label_font_size, float(sizes[first + index][1])) for index in range(len(row))) + 2.0 * padding,
        )
        for column, (value, label, description) in enumerate(row):
            text_size = sizes[first + column]
            cells.append(_ChoiceCell(value, label, description, column * (cell_width + gap), y,
                                     cell_width, row_height, min(text_width, float(text_size[0])),
                                     max(label_font_size, float(text_size[1])), label_font_size))
        y += row_height + gap
    result = _ChoiceLayout(tuple(cells), width, y - gap, padding, preview_height, preview_gap, preview, unit)
    _layout_cache[key] = (font, result)
    if len(_layout_cache) > 128:
        _layout_cache.popitem(last=False)
    return result


def settings_choice_height(
    choices: tuple[tuple[str, str, str], ...],
    width: float,
    *,
    preview: str = "segments",
    unit: float = 1.0,
) -> float:
    """Measure with the same font scope, width and options used when drawing."""
    return _layout(choices, width, preview, unit).height


def _preview_lines(dl: imgui.DrawList, lo: Point, hi: Point, count: int, color: int, unit: float) -> None:
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    line_gap = min(8.0 * unit, height / max(1, count))
    top = lo[1] + (height - line_gap * (count - 1)) * 0.5
    for index in range(count):
        line_width = width * (0.82 if index % 2 == 0 else 0.58)
        left = lo[0] + (width - line_width) * 0.5
        dl.add_line((left, top + index * line_gap), (left + line_width, top + index * line_gap), color, max(1.0, 1.5 * unit))


def _draw_preview(
    dl: imgui.DrawList, lo: Point, hi: Point, value: str,
    layout: _ChoiceLayout, visuals: _ChoiceVisuals, ink: Color,
) -> None:
    width, height, unit = hi[0] - lo[0], hi[1] - lo[1], layout.unit
    if min(width, height) <= 0.0:
        return
    color, faint = imgui.get_color_u32(ink), imgui.get_color_u32((*ink[:3], ink[3] * 0.30))
    kind = layout.preview
    if kind == "swatches":
        colors = visuals.swatches.get(value)
        if colors is None:
            return
        side = min(height * 0.72, width / 4.7)
        gap = side * 0.18
        x, y = lo[0] + (width - side * 4.0 - gap * 3.0) * 0.5, lo[1] + (height - side) * 0.5
        for swatch in colors:
            dl.add_rect_filled((x, y), (x + side, y + side), imgui.get_color_u32(swatch), min(3.0 * unit, side * 0.2))
            dl.add_rect((x, y), (x + side, y + side), faint, min(3.0 * unit, side * 0.2), thickness=max(0.5, unit))
            x += side + gap
    elif kind == "density":
        _preview_lines(dl, lo, hi, {"COMPACT": 5, "STANDARD": 3, "COMFORTABLE": 2}.get(value, 3), color, unit)
    elif kind == "corners":
        sample_width, sample_height = min(width * 0.72, 58.0 * unit), min(height, 32.0 * unit)
        x, y = lo[0] + (width - sample_width) * 0.5, lo[1] + (height - sample_height) * 0.5
        radius = min(sample_height * 0.5, 16.0 * unit)
        spec = {"SQUARE": (0.0, True, True), "ROUND": (0.0, True, False), "SOFT": (65.0, True, False)}.get(value, visuals.theme_corners)
        if value == "THEME":
            radius = min(radius, visuals.theme_radius * unit)
        edge = min(1.5 * unit, sample_height * 0.1)
        draw_smooth_rect_filled(dl, (x, y), (x + sample_width, y + sample_height), color, radius, target="surfaces", _spec=spec)
        draw_smooth_rect_filled(dl, (x + edge, y + edge), (x + sample_width - edge, y + sample_height - edge),
                                imgui.get_color_u32(visuals.background), max(0.0, radius - edge), target="surfaces", _spec=spec)
    elif kind == "effects":
        level = {"LOW": 1, "BALANCED": 2, "HIGH": 3, "ULTRA": 4}.get(value, 1)
        gap = min(4.0 * unit, width * 0.06)
        side = min(12.0 * unit, (width - gap * 3.0) / 4.0)
        x = lo[0] + (width - 4.0 * side - gap * 3.0) * 0.5
        for index in range(4):
            bar_height = height * (0.30 + index * 0.17)
            dl.add_rect_filled((x, hi[1] - bar_height), (x + side, hi[1]), color if index < level else faint, min(2.0 * unit, side * 0.25))
            x += side + gap
    elif kind == "reason_style":
        if value == "ENERGY":
            # Continuous energy bars make the difference from the discrete
            # LED treatment visible even at the compact gallery width.
            gap = min(4.0 * unit, width * 0.06)
            side = min(15.0 * unit, (width - gap * 3.0) / 4.0)
            x = lo[0] + (width - 4.0 * side - gap * 3.0) * 0.5
            for index in range(4):
                bar_height = height * (0.34 + index * 0.16)
                dl.add_rect_filled(
                    (x, hi[1] - bar_height), (x + side, hi[1]),
                    color, min(2.0 * unit, side * 0.25),
                )
                x += side + gap
        else:
            side = min(13.0 * unit, height * 0.64, width * 0.14)
            gap = min(7.0 * unit, width * 0.06)
            total = side * 5.0 + gap * 4.0
            x = lo[0] + max(0.0, (width - total) * 0.5)
            y = lo[1] + (height - side) * 0.5
            for index in range(5):
                led = color if index in {0, 1, 3} else faint
                dl.add_rect_filled(
                    (x, y), (x + side, y + side), led,
                    min(3.0 * unit, side * 0.25),
                )
                x += side + gap
    elif kind == "presence":
        icon = {"QUIET": "navigation/customer_service", "STANDARD": "user_status/activity", "EXPRESSIVE": "navigation/roles"}.get(value)
        if icon is None:
            return
        side = min(28.0 * unit, height, width * 0.45)
        icon_left = lo[0] + width * 0.10
        draw_centered_icon(dl, (icon_left, lo[1]), (icon_left + side, hi[1]), icon, (side, side), (1.0, 1.0, 1.0, 1.0))
        count = {"QUIET": 0, "STANDARD": 1, "EXPRESSIVE": 2}[value]
        if count:
            _preview_lines(dl, (icon_left + side + 4.0 * unit, lo[1]), hi, count, color, unit)
    elif kind == "cards":
        if value == "LIST":
            _preview_lines(dl, lo, hi, 3, color, unit)
        elif value == "CARDS":
            gap = min(5.0 * unit, width * 0.06)
            side = min(20.0 * unit, (width - gap * 2.0) / 3.0)
            x, y = lo[0] + (width - side * 3.0 - gap * 2.0) * 0.5, lo[1] + height * 0.1
            for index in range(3):
                dl.add_rect((x, y), (x + side, hi[1] - height * 0.1), color, min(3.0 * unit, side * 0.15), thickness=max(1.0, unit))
                dl.add_line((x + side * 0.2, hi[1] - height * 0.3), (x + side * 0.8, hi[1] - height * 0.3), color, max(1.0, unit))
                x += side + gap
    elif kind == "narration":
        if value == "OFF":
            center = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5)
            radius = min(height * 0.33, width * 0.2)
            dl.add_circle(center, radius, faint, 24, max(1.0, unit))
            dl.add_line((center[0] - radius * 0.7, center[1] + radius * 0.7),
                        (center[0] + radius * 0.7, center[1] - radius * 0.7), color, max(1.0, unit))
        elif value == "STATUS":
            _preview_lines(dl, lo, hi, 1, color, unit)
        elif value in {"DIALOG", "IMMERSIVE"}:
            x, y = lo[0] + width * 0.10, lo[1] + height * 0.15
            box_hi = (hi[0] - width * 0.10, hi[1] - height * 0.10)
            dl.add_rect((x, y), box_hi, color, min(3.0 * unit, height * 0.15), thickness=max(1.0, unit))
            _preview_lines(dl, (x + width * 0.06, y), (box_hi[0] - width * 0.06, box_hi[1]), 2, faint, unit)
            if value == "IMMERSIVE":
                dl.add_line((x, y), (box_hi[0], y), color, max(2.0, 3.0 * unit))


def draw_settings_choices(
    control_id: str,
    current: str,
    choices: tuple[tuple[str, str, str], ...],
    width: float,
    *,
    preview: str = "segments",
    unit: float = 1.0,
) -> tuple[bool, str]:
    """Draw native choices; external disabled scopes and persistence stay owned by the row."""
    layout = _layout(choices, width, preview, unit)
    if not layout.cells:
        imgui.dummy((layout.width, 0.0))
        return False, current
    visuals, font = _visuals(), imgui.get_font()
    dl, origin = imgui.get_window_draw_list(), imgui.get_cursor_screen_pos()
    changed, selected_value = False, current
    imgui.push_id(control_id)
    imgui.begin_group()
    try:
        for index, cell in enumerate(layout.cells):
            lo = (origin[0] + cell.x, origin[1] + cell.y)
            hi = (lo[0] + cell.width, lo[1] + cell.height)
            imgui.set_cursor_screen_pos(lo)
            clicked = CustomWidgets.invisible_button(f"##choice_{index}", (cell.width, cell.height),
                                                     sound_key="dropdown", flags=imgui.ButtonFlags.ENABLE_NAV)
            hovered, focused = imgui.is_item_hovered(), imgui.is_item_focused()
            selected = current == cell.value
            ink = visuals.selected_label if selected else visuals.text
            fill = visuals.selected if selected else visuals.hovered if hovered else visuals.background
            radius = min(visuals.radius * layout.unit, cell.width * 0.5, cell.height * 0.5)
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
            draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals.accent if focused else visuals.border), radius,
                             max(1.0, layout.unit) if not focused else 2.0 * layout.unit, target="controls")
            if selected:
                inset = min(2.0 * layout.unit, cell.width * 0.1, cell.height * 0.1)
                draw_smooth_rect(dl, (lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset),
                                 imgui.get_color_u32((*ink[:3], ink[3] * 0.30)), max(0.0, radius - inset),
                                 max(0.5, layout.unit), target="controls")
            label_top = lo[1] + (cell.height - cell.text_height) * 0.5
            if layout.preview_height:
                preview_lo = (lo[0] + layout.padding, lo[1] + layout.padding)
                preview_hi = (hi[0] - layout.padding, preview_lo[1] + layout.preview_height)
                _draw_preview(dl, preview_lo, preview_hi, cell.value, layout, visuals, ink)
                label_top = preview_hi[1] + layout.preview_gap
            dl.add_text(font, cell.font_size, (lo[0] + (cell.width - cell.text_width) * 0.5, label_top),
                        imgui.get_color_u32(ink), cell.label, max(0.1, cell.width - 2.0 * layout.padding))
            if hovered and cell.description:
                request_item_tooltip(f"{cell.label}\n{cell.description}")
            if clicked and cell.value != current:
                changed, selected_value = True, cell.value
    finally:
        imgui.end_group()
        imgui.pop_id()
    return changed, selected_value


def draw_compact_swatch_chips(
    control_id: str,
    current: str,
    choices: tuple[tuple[str, str, str], ...],
    width: float,
    height: float,
    *,
    unit: float = 1.0,
) -> tuple[bool, str]:
    """Draw themes as a compact single-row chip strip: tiny swatches over a short label.

    A lighter alternative to the full-size swatch cards for the common page.
    Reuses the per-theme palette samples and selection visuals; persistence and
    disabled scopes stay owned by the caller.
    """
    width, height = _positive(width), _positive(height)
    unit = max(0.1, float(unit)) if isfinite(unit) else 1.0
    choices = tuple(choices)
    if not choices:
        imgui.dummy((width, 0.0))
        return False, current
    visuals, font = _visuals(), imgui.get_font()
    font_size = float(imgui.get_font_size())
    dl, origin = imgui.get_window_draw_list(), imgui.get_cursor_screen_pos()
    count = len(choices)
    gap = 4.0 * unit
    chip_width = max(1.0, (width - gap * (count - 1)) / count)
    pad = min(5.0 * unit, chip_width * 0.14)
    changed, selected_value = False, current
    imgui.push_id(control_id)
    imgui.begin_group()
    try:
        for index, (value, label, description) in enumerate(choices):
            lo = (origin[0] + index * (chip_width + gap), origin[1])
            hi = (lo[0] + chip_width, lo[1] + height)
            imgui.set_cursor_screen_pos(lo)
            clicked = CustomWidgets.invisible_button(
                f"##chip_{index}", (chip_width, height),
                sound_key="dropdown", flags=imgui.ButtonFlags.ENABLE_NAV)
            hovered, focused = imgui.is_item_hovered(), imgui.is_item_focused()
            selected = current == value
            ink = visuals.selected_label if selected else visuals.text
            fill = visuals.selected if selected else visuals.hovered if hovered else visuals.background
            radius = min(visuals.radius * unit, chip_width * 0.5, height * 0.5)
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
            draw_smooth_rect(
                dl, lo, hi,
                imgui.get_color_u32(visuals.accent if (selected or focused) else visuals.border),
                radius, 2.0 * unit if (selected or focused) else max(1.0, unit), target="controls")
            label_text = _T(label)
            text_size = imgui.calc_text_size(label_text)
            colors = visuals.swatches.get(value, ())
            if colors:
                swatch_gap = 2.0 * unit
                side = max(3.0, min(
                    9.0 * unit,
                    (chip_width - 2.0 * pad - swatch_gap * (len(colors) - 1)) / len(colors),
                    height - text_size[1] - 3.0 * pad,
                ))
                total = side * len(colors) + swatch_gap * (len(colors) - 1)
                sx = lo[0] + (chip_width - total) * 0.5
                sy = lo[1] + pad
                swatch_radius = min(2.5 * unit, side * 0.25)
                faint = imgui.get_color_u32((*ink[:3], ink[3] * 0.25))
                for swatch in colors:
                    dl.add_rect_filled((sx, sy), (sx + side, sy + side), imgui.get_color_u32(swatch), swatch_radius)
                    dl.add_rect((sx, sy), (sx + side, sy + side), faint, swatch_radius, thickness=max(0.5, unit))
                    sx += side + swatch_gap
                label_top = sy + side + pad * 0.5
            else:
                label_top = lo[1] + (height - text_size[1]) * 0.5
            text_width = min(float(text_size[0]), chip_width - 2.0 * pad)
            dl.add_text(font, font_size, (lo[0] + (chip_width - text_width) * 0.5, label_top),
                        imgui.get_color_u32(ink), label_text, max(0.1, chip_width - 2.0 * pad))
            if hovered and description:
                request_item_tooltip(f"{label_text}\n{_T(description)}")
            if clicked and value != current:
                changed, selected_value = True, value
    finally:
        imgui.end_group()
        imgui.pop_id()
    return changed, selected_value
