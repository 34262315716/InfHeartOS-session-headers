"""Shared draw-only renderers for the Studio update window and its gallery specimen.

Every renderer takes ``t``: seconds since the state appeared, or ``None`` under
reduced motion, which paints the settled final frame without loops.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import cos, pi, sin, tau
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.update_presentation import UpdatePresentationColors
from ..material_symbols import material_icon
from ..paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from ....update_changelog import ChangelogEntry

if TYPE_CHECKING:
    from ..app.renderer import FontManager
    from ..app.themes.scheme import Color

Point = tuple[float, float]


@dataclass(frozen=True)
class UpdateFonts:
    heavy: imgui.Font
    bold: imgui.Font
    medium: imgui.Font
    mono: imgui.Font
    scale: float

    @classmethod
    def from_manager(cls, manager: FontManager) -> UpdateFonts:
        fallback = imgui.get_font()
        return cls(manager.heavy_font or fallback, manager.bold_font or fallback,
                   manager.medium_font or fallback, manager.mono_font or fallback, manager.font_scale)


@dataclass(frozen=True)
class UpdateChip:
    text: str
    ok: bool = False


@dataclass(frozen=True)
class RevealSpec:
    eyebrow: str
    version: str
    pill: tuple[tuple[str, bool], ...]
    chips: tuple[UpdateChip, ...] = ()


@dataclass(frozen=True)
class ChangelogView:
    label: str
    date: str
    badges: tuple[str, ...]
    entries: tuple[ChangelogEntry, ...]


class StepState(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"


class NoteTone(Enum):
    NORMAL = "normal"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class UpdateStep:
    label: str
    icon: str
    state: StepState


@dataclass(frozen=True)
class ProgressSpec:
    headline: str
    title: str
    subtitle: str
    steps: tuple[UpdateStep, ...]
    fraction: float | None
    bar_label: str
    bar_value: str
    note: str = ""
    note_tone: NoteTone = NoteTone.NORMAL
    logs: tuple[tuple[str, bool], ...] = ()


@dataclass(frozen=True)
class ResultSpec:
    success: bool
    title: str
    message: str
    details: tuple[tuple[str, bool], ...] = ()


REVEAL_END = 2.0
_MEASURE_FONTS: list[imgui.Font] = []
_MEASURE_SCALE = (0.0, 0.0)
_MEASURES: dict[tuple[int, float, str, float], Point] = {}


def _measure(font: imgui.Font, px: float, text: str, wrap: float = -1.0) -> Point:
    """Cache frame-stable metrics; native scale changes invalidate every entry."""
    global _MEASURE_SCALE
    style = imgui.get_style()
    scale = (style.font_scale_main, style.font_scale_dpi)
    if scale != _MEASURE_SCALE:
        _MEASURE_SCALE = scale
        _MEASURES.clear()
    key = (id(font), px, text, wrap)
    size = _MEASURES.get(key)
    if size is None:
        if not any(known is font for known in _MEASURE_FONTS):
            _MEASURE_FONTS.append(font)  # strong reference keeps id() keys unique
        imgui.push_font(font, px)
        try:
            width, height = imgui.calc_text_size(text, wrap_width=wrap)
        finally:
            imgui.pop_font()
        size = (width, height)
        if len(_MEASURES) >= 1024:
            _MEASURES.clear()
        _MEASURES[key] = size
    return size


def _u32(color: Color, alpha: float = 1.0) -> int:
    return imgui.get_color_u32((color[0], color[1], color[2], color[3] * max(0.0, min(1.0, alpha))))


def _mix(a: Color, b: Color, k: float) -> Color:
    return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k,
            a[2] + (b[2] - a[2]) * k, a[3] + (b[3] - a[3]) * k)


def _progress(t: float | None, start: float, duration: float) -> float:
    if t is None:
        return 1.0
    return max(0.0, min(1.0, (t - start) / duration))


def _ease_out(x: float) -> float:
    return 1 - (1 - x) ** 3


def _ease_back(x: float) -> float:
    c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def _appear(t: float | None, start: float, unit: float) -> tuple[float, float]:
    k = _ease_out(_progress(t, start, .45))
    return k, (1 - k) * 8 * unit


def _text(dl: imgui.DrawList, font: imgui.Font, px: float, pos: Point, color: Color, text: str,
          alpha: float = 1.0, wrap: float = 0.0) -> None:
    if text and alpha > 0.0:
        imgui.push_font(font, px)
        try:
            dl.add_text(font, imgui.get_font_size(), pos, _u32(color, alpha), text, wrap_width=wrap)
        finally:
            imgui.pop_font()


def draw_celebration_glow(dl: imgui.DrawList, center: Point, max_radius: float, color: Color, sparkle: Color,
                          unit: float, t: float | None, alpha: float = 1.0) -> None:
    """Check-in glow: expanding rings, a breathing core, a spinning arc and orbiting sparkles."""
    if alpha <= 0.0:
        return
    t = .6 if t is None else t
    for i in range(4):
        phase = (t * .45 + i * .25) % 1.0
        dl.add_circle(center, phase * max_radius, _u32(color, (1 - phase) * .35 * alpha), 64, 2 * unit)
    pulse = .55 + .45 * sin(t * 2.2)
    scale = .9 + .1 * sin(t * 2.8)
    dl.add_circle_filled(center, max_radius * .40 * scale, _u32(color, .14 * pulse * alpha), 64)
    spin = t * 2.8
    dl.path_clear()
    dl.path_arc_to(center, max_radius * .46 * scale, spin, spin + pi * 1.45, 48)
    dl.path_stroke(_u32(sparkle, (.22 + .18 * pulse) * alpha), imgui.DrawFlags.NONE, 2.4 * unit)
    for i in range(6):
        angle = t * 2.2 + i * tau / 6
        dist = max_radius * (.44 + .12 * sin(t * 3 + i))
        twinkle = .4 + .6 * (.5 + .5 * sin(t * 4 + i * 1.1))
        dot = (center[0] + cos(angle) * dist, center[1] + sin(angle) * dist)
        dl.add_circle_filled(dot, (2 + twinkle) * unit, _u32(sparkle, twinkle * .7 * alpha), 12)


def _chip(dl: imgui.DrawList, fonts: UpdateFonts, pos: Point, chip: UpdateChip, colors: UpdatePresentationColors,
          unit: float, alpha: float) -> float:
    px = 12 * unit * fonts.scale
    tw, th = _measure(fonts.medium, px, chip.text)
    w, h = tw + 22 * unit, 26 * unit
    fill = colors.tag_fill if chip.ok else colors.raised
    draw_smooth_rect_filled(dl, pos, (pos[0] + w, pos[1] + h), _u32(fill, alpha), h * .5, target="controls")
    _text(dl, fonts.medium, px, (pos[0] + 11 * unit, pos[1] + (h - th) * .5),
          colors.accent if chip.ok else colors.muted, chip.text, alpha)
    return w


def chips_width(chips: tuple[UpdateChip, ...], fonts: UpdateFonts, unit: float, gap: float) -> float:
    px = 12 * unit * fonts.scale
    widths = [_measure(fonts.medium, px, chip.text)[0] + 22 * unit for chip in chips]
    return sum(widths) + gap * max(0, len(widths) - 1)


# --- reveal -----------------------------------------------------------------

def reveal_height(unit: float) -> float:
    return 284 * unit


def draw_reveal(dl: imgui.DrawList, pmin: Point, width: float, spec: RevealSpec, fonts: UpdateFonts,
                colors: UpdatePresentationColors, unit: float, t: float | None, burst: float | None = None) -> None:
    """Hero: eyebrow, rolling version digits, halos, confetti, from-to pill and chips.

    ``burst`` is the time on the celebration clock (rings and confetti); it defaults to ``t``.
    """
    x, y = pmin
    height = reveal_height(unit)
    pmax = (x + width, y + height)
    radius = 16 * unit
    draw_smooth_rect_filled(dl, pmin, pmax, _u32(colors.raised), radius, target="surfaces")
    # Inset by the corner radius so effects never paint outside the rounded surface.
    dl.push_clip_rect((x + radius, y + radius * .5), (pmax[0] - radius, pmax[1] - radius * .5), True)
    try:
        cx = x + width * .5

        alpha, dy = _appear(t, .25, unit)
        px = 12 * unit * fonts.scale
        spacing = .3 * 12 * unit
        chars = [(c, _measure(fonts.bold, px, c)[0]) for c in spec.eyebrow]
        total = sum(w for _, w in chars) + spacing * max(0, len(chars) - 1)
        cursor = cx - total * .5
        for c, w in chars:
            _text(dl, fonts.bold, px, (cursor, y + 30 * unit + dy), colors.muted, c, alpha)
            cursor += w + spacing

        stage_top = y + 54 * unit
        center = (cx, stage_top + 64 * unit)
        _draw_version_backdrop(dl, center, colors, unit, t, _ease_out(_progress(t, .3, .8)))
        celebrate = t if burst is None else burst
        if celebrate is not None:
            for start in (.45, .65):
                k = _progress(celebrate, start, 1.3)
                if 0.0 < k < 1.0:
                    dl.add_circle(center, 60 * unit * (.4 + 1.3 * _ease_out(k)),
                                  _u32(colors.accent, .9 * (1 - k)), 64, 3 * unit)
            _draw_confetti(dl, center, colors, unit, celebrate)
        _draw_version(dl, center, spec.version, fonts, colors, unit, t,
                      (x, stage_top), (x + width, stage_top + 128 * unit))

        alpha, dy = _appear(t, 1.05, unit)
        _draw_pill(dl, (cx, stage_top + 136 * unit + dy), spec.pill, fonts, colors, unit, alpha)

        alpha, dy = _appear(t, 1.15, unit)
        gap = 8 * unit
        cursor = cx - chips_width(spec.chips, fonts, unit, gap) * .5
        for chip in spec.chips:
            cursor += _chip(dl, fonts, (cursor, stage_top + 178 * unit + dy), chip, colors, unit, alpha) + gap
    finally:
        dl.pop_clip_rect()


_STARS = ((-.92, -.55, 1.6), (-.7, .62, 1.2), (-.48, -.86, 1.0), (.52, -.8, 1.3),
          (.78, .5, 1.1), (.95, -.3, 1.6), (-.2, .92, .9), (.3, .88, 1.0))


def _ellipse_point(center: Point, rx: float, ry: float, tilt: float, angle: float) -> Point:
    ex, ey = cos(angle) * rx, sin(angle) * ry
    return center[0] + ex * cos(tilt) - ey * sin(tilt), center[1] + ex * sin(tilt) + ey * cos(tilt)


def _draw_version_backdrop(dl: imgui.DrawList, center: Point, colors: UpdatePresentationColors, unit: float,
                           t: float | None, alpha: float) -> None:
    """Accent aurora behind the version: soft glow, tilted orbits with comets and twinkling stars."""
    if alpha <= 0.0:
        return
    t = 1.2 if t is None else t
    breathe = .85 + .15 * sin(t * 1.6)
    # Stacked translucent discs approximate a radial falloff.
    steps = 12
    for i in range(steps):
        k = 1 - i / steps
        dl.add_circle_filled(center, 150 * unit * k * breathe, _u32(colors.accent, .022 * alpha), 64)
    dl.add_circle_filled(center, 46 * unit * breathe, _u32(colors.accent_hi, .05 * alpha), 48)

    segments = 72
    for rx, ry, tilt, speed, head_alpha in ((170, 46, -.2, .55, .9), (140, 34, .26, -.4, .6)):
        rx, ry = rx * unit, ry * unit
        points = [_ellipse_point(center, rx, ry, tilt, i * tau / segments) for i in range(segments)]
        dl.add_polyline(points, _u32(colors.accent, .14 * alpha), imgui.DrawFlags.CLOSED, unit)
        head = t * speed * tau
        direction = 1.0 if speed > 0 else -1.0
        tail = 18
        prev = _ellipse_point(center, rx, ry, tilt, head)
        for j in range(1, tail + 1):
            point = _ellipse_point(center, rx, ry, tilt, head - direction * j * .045)
            fade = 1 - j / tail
            dl.add_line(prev, point, _u32(colors.accent_hi, head_alpha * .7 * fade * alpha), (.6 + 1.8 * fade) * unit)
            prev = point
        tip = _ellipse_point(center, rx, ry, tilt, head)
        dl.add_circle_filled(tip, 7 * unit, _u32(colors.accent_hi, .12 * head_alpha * alpha), 16)
        dl.add_circle_filled(tip, 2.6 * unit, _u32(colors.accent_hi, head_alpha * alpha), 12)

    for i, (sx, sy, size) in enumerate(_STARS):
        twinkle = .5 + .5 * sin(t * 2.3 + i * 1.7)
        pos = (center[0] + sx * 200 * unit, center[1] + sy * 70 * unit)
        arm = (2 + 3 * twinkle) * size * unit
        color = _u32(colors.accent_hi, (.15 + .55 * twinkle) * alpha)
        dl.add_line((pos[0] - arm, pos[1]), (pos[0] + arm, pos[1]), color, unit)
        dl.add_line((pos[0], pos[1] - arm), (pos[0], pos[1] + arm), color, unit)
        dl.add_circle_filled(pos, 1.3 * size * unit, color, 8)


def _draw_confetti(dl: imgui.DrawList, center: Point, colors: UpdatePresentationColors, unit: float,
                   t: float) -> None:
    count = 18
    for i in range(count):
        k = _progress(t, .45 + (i % 5) * .04, 1.4)
        if not 0.0 < k < 1.0:
            continue
        angle = i * tau / count + (i % 3) * .21 - pi * .5
        reach = (120 + (i * 37) % 80) * unit * _ease_out(k)
        px = center[0] + cos(angle) * reach * 1.4
        py = center[1] + sin(angle) * reach * .8 + 40 * unit * k * k
        size = (4.5 - (i % 3)) * unit
        rot = i * .7 + k * 5
        c, s = cos(rot) * size, sin(rot) * size
        corners = ((px - c + s, py - s - c), (px + c + s, py + s - c),
                   (px + c - s, py + s + c), (px - c - s, py - s + c))
        dl.add_quad_filled(*corners, _u32(colors.confetti[i % len(colors.confetti)], 1 - k * k))


def _draw_version(dl: imgui.DrawList, center: Point, version: str, fonts: UpdateFonts,
                  colors: UpdatePresentationColors, unit: float, t: float | None,
                  clip_min: Point, clip_max: Point) -> None:
    digits = version.lstrip("vV")
    big, small = 76 * unit * fonts.scale, 34 * unit * fonts.scale
    v_w, _ = _measure(fonts.heavy, small, "v")
    widths = [_measure(fonts.heavy, big, c)[0] for c in digits]
    height = _measure(fonts.heavy, big, digits or "0")[1]
    gap = 4 * unit
    left = center[0] - (v_w + gap + sum(widths)) * .5
    top = center[1] - height * .5
    alpha = _progress(t, .3, .4)
    _text(dl, fonts.heavy, small, (left, top + 10 * unit), colors.accent, "v", alpha)
    cursor = left + v_w + gap
    span = max(1.0, sum(widths))
    dl.push_clip_rect(clip_min, clip_max, True)
    try:
        for i, (c, w) in enumerate(zip(digits, widths)):
            k = _ease_back(_progress(t, .35 + i * .09, .9)) if t is not None else 1.0
            shade = _mix(colors.text, colors.accent_hi, (cursor - left + w * .5) / span)
            _text(dl, fonts.heavy, big, (cursor, top - (1 - k) * .8 * height), shade, c, min(1.0, max(0.0, k)))
            cursor += w
    finally:
        dl.pop_clip_rect()


def _draw_pill(dl: imgui.DrawList, top_center: Point, segments: tuple[tuple[str, bool], ...],
               fonts: UpdateFonts, colors: UpdatePresentationColors, unit: float, alpha: float) -> None:
    px = 13 * unit * fonts.scale
    sizes = [_measure(fonts.bold if strong else fonts.medium, px, text) for text, strong in segments]
    width = sum(w for w, _ in sizes) + 32 * unit
    height = 30 * unit
    lo = (top_center[0] - width * .5, top_center[1])
    draw_smooth_rect_filled(dl, lo, (lo[0] + width, lo[1] + height), _u32(colors.pill, alpha), height * .5,
                            target="controls")
    cursor = lo[0] + 16 * unit
    for (text, strong), (w, h) in zip(segments, sizes):
        _text(dl, fonts.bold if strong else fonts.medium, px, (cursor, lo[1] + (height - h) * .5),
              colors.text if strong else colors.muted, text, alpha)
        cursor += w


# --- changelog --------------------------------------------------------------

@dataclass(frozen=True)
class _LogRow:
    kind: str
    y: float
    text: str = ""
    tag: str = ""
    extra: str = ""
    badges: tuple[str, ...] = ()
    indent: float = 0.0


@dataclass(frozen=True)
class ChangelogLayout:
    views: tuple[ChangelogView, ...]
    width: float
    fonts: UpdateFonts
    unit: float
    rows: tuple[_LogRow, ...]
    height: float


_LAYOUTS: list[ChangelogLayout] = []
_LAYOUT_SLOTS = 4


def layout_changelog(views: tuple[ChangelogView, ...], width: float, fonts: UpdateFonts,
                     unit: float) -> ChangelogLayout:
    """Wrap once per (views identity, width, fonts, unit); a few slots let surfaces share it."""
    for cached in _LAYOUTS:
        if cached.views is views and cached.width == width and cached.fonts == fonts and cached.unit == unit:
            return cached
    body, tag_px = 13 * unit * fonts.scale, 11 * unit * fonts.scale
    rows: list[_LogRow] = []
    y = 0.0
    for index, view in enumerate(views):
        if index:
            y += 10 * unit
            rows.append(_LogRow("rule", y))
            y += 1 * unit
        y += 12 * unit
        rows.append(_LogRow("head", y, view.label, extra=view.date, badges=view.badges))
        y += 26 * unit
        for entry in view.entries:
            indent = 16 * unit
            if entry.tag:
                indent += _measure(fonts.bold, tag_px, entry.tag)[0] + 20 * unit
            wrap = max(1.0, width - indent)
            rows.append(_LogRow("entry", y, entry.text, tag=entry.tag, indent=indent))
            y += max(19 * unit, _measure(fonts.medium, body, entry.text, wrap)[1]) + 6 * unit
    layout = ChangelogLayout(views, width, fonts, unit, tuple(rows), y)
    _LAYOUTS.insert(0, layout)
    del _LAYOUTS[_LAYOUT_SLOTS:]
    return layout


def draw_changelog(dl: imgui.DrawList, origin: Point, layout: ChangelogLayout,
                   colors: UpdatePresentationColors, alpha: float = 1.0) -> None:
    fonts, unit, width = layout.fonts, layout.unit, layout.width
    x, y0 = origin
    body, small, tag_px = 13 * unit * fonts.scale, 12 * unit * fonts.scale, 11 * unit * fonts.scale
    head_px = 14 * unit * fonts.scale
    for row in layout.rows:
        y = y0 + row.y
        if row.kind == "rule":
            dl.add_line((x, y), (x + width, y), _u32(colors.edge, alpha), unit)
        elif row.kind == "head":
            w, h = _measure(fonts.bold, head_px, row.text)
            _text(dl, fonts.bold, head_px, (x, y + (20 * unit - h) * .5), colors.text, row.text, alpha)
            cursor = x + w + 10 * unit
            dw, dh = _measure(fonts.medium, small, row.extra)
            _text(dl, fonts.medium, small, (cursor, y + (20 * unit - dh) * .5), colors.muted, row.extra, alpha)
            cursor += dw + 10 * unit
            for badge in row.badges:
                bw, bh = _measure(fonts.bold, tag_px, badge)
                draw_smooth_rect_filled(dl, (cursor, y), (cursor + bw + 16 * unit, y + 20 * unit),
                                        _u32(colors.tag_fill, alpha), 10 * unit, target="controls")
                _text(dl, fonts.bold, tag_px, (cursor + 8 * unit, y + (20 * unit - bh) * .5),
                      colors.tag_text, badge, alpha)
                cursor += bw + 22 * unit
        else:
            line_h = _measure(fonts.medium, body, "Ag")[1]
            dl.add_circle_filled((x + 5 * unit, y + line_h * .5), 2.5 * unit, _u32(colors.accent, alpha), 12)
            if row.tag:
                tw, th = _measure(fonts.bold, tag_px, row.tag)
                top = y + (line_h - 19 * unit) * .5
                lo = (x + 16 * unit, top)
                draw_smooth_rect_filled(dl, lo, (lo[0] + tw + 14 * unit, top + 19 * unit),
                                        _u32(colors.tag_fill, alpha), 6 * unit, target="controls")
                _text(dl, fonts.bold, tag_px, (lo[0] + 7 * unit, top + (19 * unit - th) * .5),
                      colors.tag_text, row.tag, alpha)
            _text(dl, fonts.medium, body, (x + row.indent, y), colors.text, row.text, alpha,
                  wrap=max(1.0, width - row.indent))


def draw_bottom_fade(dl: imgui.DrawList, pmin: Point, pmax: Point, color: Color) -> None:
    clear = _u32(color, 0.0)
    solid = _u32(color)
    dl.add_rect_filled_multi_color(pmin, pmax, clear, clear, solid, solid)


# --- progress ---------------------------------------------------------------

def _note_height(text: str, width: float, fonts: UpdateFonts, unit: float) -> float:
    if not text:
        return 0.0
    return _measure(fonts.medium, 12 * unit * fonts.scale, text, width - 28 * unit)[1] + 20 * unit


_LOG_ROWS = 5


def _log_line(fonts: UpdateFonts, unit: float) -> float:
    return _measure(fonts.mono, 12 * unit * fonts.scale, "Ag")[1] + 6 * unit


def progress_height(spec: ProgressSpec, width: float, fonts: UpdateFonts, unit: float) -> float:
    note = _note_height(spec.note, width, fonts, unit)
    logs = _log_line(fonts, unit) * _LOG_ROWS + 20 * unit
    return 64 * unit + 14 * unit + 52 * unit + 12 * unit + 35 * unit + 14 * unit + logs + (note + 12 * unit if note else 0.0)


def draw_progress(dl: imgui.DrawList, pmin: Point, width: float, spec: ProgressSpec, fonts: UpdateFonts,
                  colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    """Compact status block (headline, steps, bar) above a live log of the job's operations."""
    x, y = pmin
    hero_h = 64 * unit
    hero_max = (x + width, y + hero_h)
    draw_smooth_rect_filled(dl, pmin, hero_max, _u32(colors.raised), 14 * unit, target="surfaces")
    big = 30 * unit * fonts.scale
    bw, bh = _measure(fonts.heavy, big, spec.headline)
    _text(dl, fonts.heavy, big, (x + 18 * unit, y + (hero_h - bh) * .5), colors.accent, spec.headline)
    tx = x + 18 * unit + bw + (16 * unit if bw else 0.0)
    title_px, sub_px = 15 * unit * fonts.scale, 12 * unit * fonts.scale
    th = _measure(fonts.bold, title_px, spec.title)[1]
    sh = _measure(fonts.medium, sub_px, spec.subtitle)[1]
    top = y + (hero_h - th - sh - 3 * unit) * .5
    dl.push_clip_rect(pmin, (hero_max[0] - 14 * unit, hero_max[1]), True)
    _text(dl, fonts.bold, title_px, (tx, top), colors.text, spec.title)
    _text(dl, fonts.medium, sub_px, (tx, top + th + 3 * unit), colors.muted, spec.subtitle)
    dl.pop_clip_rect()

    y += hero_h + 14 * unit
    _draw_steps(dl, (x, y), width, spec.steps, fonts, colors, unit, t)
    y += 52 * unit + 12 * unit

    label_px, value_px = 12 * unit * fonts.scale, 13 * unit * fonts.scale
    lh = _measure(fonts.medium, label_px, spec.bar_label)[1]
    vw, vh = _measure(fonts.bold, value_px, spec.bar_value)
    _text(dl, fonts.medium, label_px, (x, y + 17 * unit - lh), colors.muted, spec.bar_label)
    _text(dl, fonts.bold, value_px, (x + width - vw, y + 17 * unit - vh), colors.text, spec.bar_value)
    y += 25 * unit
    draw_progress_bar(dl, (x, y), (x + width, y + 10 * unit), spec.fraction, colors, unit, t)
    y += 10 * unit + 14 * unit

    line = _log_line(fonts, unit)
    lo, hi = (x, y), (x + width, y + line * _LOG_ROWS + 20 * unit)
    draw_smooth_rect_filled(dl, lo, hi, _u32(colors.raised), 10 * unit, target="surfaces")
    draw_smooth_rect(dl, lo, hi, _u32(colors.edge), 10 * unit, unit, target="surfaces")
    _draw_log(dl, (lo[0] + 14 * unit, lo[1] + 10 * unit), (hi[0] - 14 * unit, hi[1] - 10 * unit),
              spec.logs, fonts, colors, unit, t)
    y = hi[1] + 12 * unit

    if spec.note:
        note_h = _note_height(spec.note, width, fonts, unit)
        tone = spec.note_tone
        fill = (_mix(colors.raised, colors.warning, .12) if tone is NoteTone.WARNING
                else _mix(colors.raised, colors.danger, .12) if tone is NoteTone.ERROR else colors.surface)
        edge = (_mix(colors.raised, colors.warning, .45) if tone is NoteTone.WARNING
                else _mix(colors.raised, colors.danger, .45) if tone is NoteTone.ERROR else colors.edge)
        lo, hi = (x, y), (x + width, y + note_h)
        draw_smooth_rect_filled(dl, lo, hi, _u32(fill), 10 * unit, target="surfaces")
        draw_smooth_rect(dl, lo, hi, _u32(edge), 10 * unit, unit, target="surfaces")
        _text(dl, fonts.medium, label_px, (x + 14 * unit, y + 10 * unit),
              colors.danger if tone is NoteTone.ERROR else colors.muted, spec.note, wrap=width - 28 * unit)


def _draw_log(dl: imgui.DrawList, pmin: Point, pmax: Point, logs: tuple[tuple[str, bool], ...], fonts: UpdateFonts,
              colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    """Newest lines last; the final line is the running operation unless it failed."""
    px = 12 * unit * fonts.scale
    line = _log_line(fonts, unit)
    shown = logs[-_LOG_ROWS:]
    text_h = _measure(fonts.mono, px, "Ag")[1]
    dl.push_clip_rect(pmin, pmax, True)
    try:
        for i, (text, error) in enumerate(shown):
            y = pmin[1] + i * line
            mid = y + text_h * .5
            last = i == len(shown) - 1
            if error:
                d = 3.5 * unit
                tone = colors.danger
                dl.add_line((pmin[0] + 4 * unit - d, mid - d), (pmin[0] + 4 * unit + d, mid + d), _u32(tone), 1.6 * unit)
                dl.add_line((pmin[0] + 4 * unit + d, mid - d), (pmin[0] + 4 * unit - d, mid + d), _u32(tone), 1.6 * unit)
            elif last:
                tone = colors.accent
                breath = 1.0 if t is None else .45 + .55 * (.5 + .5 * sin(t * tau / 1.2))
                dl.add_circle_filled((pmin[0] + 4 * unit, mid), 3.5 * unit, _u32(tone, breath), 16)
            else:
                tone = colors.muted
                dl.add_polyline(((pmin[0], mid), (pmin[0] + 3 * unit, mid + 3 * unit), (pmin[0] + 8 * unit, mid - 3 * unit)),
                                _u32(colors.success), imgui.DrawFlags.NONE, thickness=1.6 * unit)
            _text(dl, fonts.mono, px, (pmin[0] + 18 * unit, y), colors.text if last or error else tone, text)
    finally:
        dl.pop_clip_rect()


def _draw_steps(dl: imgui.DrawList, pmin: Point, width: float, steps: tuple[UpdateStep, ...], fonts: UpdateFonts,
                colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    if not steps:
        return
    column = width / len(steps)
    radius = 14 * unit
    cy = pmin[1] + radius
    centers = [pmin[0] + column * (i + .5) for i in range(len(steps))]
    for i in range(1, len(steps)):
        lit = steps[i].state in (StepState.DONE, StepState.ACTIVE)
        dl.add_rect_filled((centers[i - 1] + radius, cy - 1.5 * unit), (centers[i] - radius, cy + 1.5 * unit),
                           _u32(colors.accent if lit else colors.track))
    label_px = 12 * unit * fonts.scale
    for step, cx in zip(steps, centers):
        center = (cx, cy)
        tint = colors.muted
        if step.state is StepState.DONE:
            dl.add_circle_filled(center, radius, _u32(colors.accent), 48)
            tint = colors.on_accent
        elif step.state is StepState.ACTIVE:
            dl.add_circle_filled(center, radius, _u32(colors.surface), 48)
            dl.add_circle(center, radius - 1.5 * unit, _u32(colors.accent), 48, 2.5 * unit)
            breath = .5 if t is None else .5 * (.5 + .5 * sin(t * tau / 1.4))
            dl.add_circle(center, radius + 4 * unit, _u32(colors.accent, breath), 48, 1.5 * unit)
            tint = colors.accent
        elif step.state is StepState.FAILED:
            dl.add_circle_filled(center, radius, _u32(colors.surface), 48)
            dl.add_circle(center, radius - 1.5 * unit, _u32(colors.danger), 48, 3 * unit)
            tint = colors.danger
        else:
            dl.add_circle_filled(center, radius, _u32(colors.raised), 48)
            dl.add_circle(center, radius - 1.5 * unit, _u32(colors.edge), 48, 3 * unit)
        draw_centered_icon(dl, (cx - radius, cy - radius), (cx + radius, cy + radius),
                           material_icon(step.icon), (15 * unit, 15 * unit), tint)
        lw, lh = _measure(fonts.medium, label_px, step.label)
        lit = step.state is not StepState.PENDING
        _text(dl, fonts.medium, label_px, (cx - min(lw, column) * .5, cy + radius + 6 * unit),
              colors.text if lit else colors.muted, step.label)


def draw_progress_bar(dl: imgui.DrawList, pmin: Point, pmax: Point, fraction: float | None,
                      colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    """Determinate fill with a travelling sheen; ``None`` slides an indeterminate segment."""
    height = pmax[1] - pmin[1]
    width = pmax[0] - pmin[0]
    radius = height * .5
    draw_smooth_rect_filled(dl, pmin, pmax, _u32(colors.track), radius, target="controls")
    if fraction is None:
        phase = 0.35 if t is None else (t / 1.6) % 1.0
        lo = pmin[0] + (width * 1.3) * phase - width * .3
        span = (max(pmin[0], lo), min(pmax[0], lo + width * .3))
    else:
        span = (pmin[0], pmin[0] + width * max(0.0, min(1.0, fraction)))
    if span[1] - span[0] > 1.0:
        left, right = _u32(colors.accent), _u32(colors.accent_hi)
        dl.add_rect_filled_multi_color_rounded((span[0], pmin[1]), (span[1], pmax[1]), left, right, right, left,
                                               min(radius, (span[1] - span[0]) * .5))
        if t is not None and fraction is not None:
            sheen = span[0] + (span[1] - span[0] + 60 * unit) * ((t / 1.6) % 1.0) - 60 * unit
            clear, white = _u32((1.0, 1.0, 1.0, 0.0)), _u32((1.0, 1.0, 1.0, .28))
            dl.push_clip_rect((span[0], pmin[1]), (span[1], pmax[1]), True)
            dl.add_rect_filled_multi_color((sheen, pmin[1]), (sheen + 30 * unit, pmax[1]), clear, white, white, clear)
            dl.add_rect_filled_multi_color((sheen + 30 * unit, pmin[1]), (sheen + 60 * unit, pmax[1]),
                                           white, clear, clear, white)
            dl.pop_clip_rect()
    draw_smooth_rect(dl, pmin, pmax, _u32(colors.edge), radius, unit, target="controls")


# --- result -----------------------------------------------------------------

def _details_height(spec: ResultSpec, fonts: UpdateFonts, unit: float) -> float:
    if not spec.details:
        return 0.0
    line = _measure(fonts.mono, 12 * unit * fonts.scale, "Ag")[1] + 3 * unit
    return line * len(spec.details) + 20 * unit


def result_height(spec: ResultSpec, width: float, fonts: UpdateFonts, unit: float) -> float:
    title = _measure(fonts.heavy, 24 * unit * fonts.scale, spec.title)[1]
    message = _measure(fonts.medium, 13 * unit * fonts.scale, spec.message, width - 52 * unit)[1] if spec.message else 0.0
    details = _details_height(spec, fonts, unit)
    return 34 * unit + 84 * unit + 18 * unit + title + 8 * unit + message + (16 * unit + details if details else 0.0) + 26 * unit


def draw_result(dl: imgui.DrawList, pmin: Point, width: float, spec: ResultSpec, fonts: UpdateFonts,
                colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    x, y = pmin
    cx = x + width * .5
    center = (cx, y + 34 * unit + 42 * unit)
    if spec.success:
        draw_celebration_glow(dl, center, 96 * unit, colors.celebration, colors.celebration_hi, unit, t)
    else:
        draw_celebration_glow(dl, center, 96 * unit, colors.danger, colors.danger, unit, t, .6)
    pop = _ease_back(_progress(t, .2, .6)) if t is not None else 1.0
    if pop > 0.0:
        draw_result_badge(dl, center, 42 * unit * pop, spec.success, colors, unit, _progress(t, .6, .45))
    y += 34 * unit + 84 * unit + 18 * unit
    title_px = 24 * unit * fonts.scale
    tw, th = _measure(fonts.heavy, title_px, spec.title)
    _text(dl, fonts.heavy, title_px, (cx - tw * .5, y), colors.text, spec.title)
    y += th + 8 * unit
    if spec.message:
        body = 13 * unit * fonts.scale
        wrap = width - 52 * unit
        mw, mh = _measure(fonts.medium, body, spec.message, wrap)
        _text(dl, fonts.medium, body, (cx - mw * .5, y), colors.muted, spec.message, wrap=wrap)
        y += mh
    if spec.details:
        y += 16 * unit
        mono = 12 * unit * fonts.scale
        line = _measure(fonts.mono, mono, "Ag")[1] + 3 * unit
        lo, hi = (x + 26 * unit, y), (x + width - 26 * unit, y + _details_height(spec, fonts, unit))
        draw_smooth_rect_filled(dl, lo, hi, _u32(colors.raised), 10 * unit, target="surfaces")
        draw_smooth_rect(dl, lo, hi, _u32(colors.edge), 10 * unit, unit, target="surfaces")
        dl.push_clip_rect(lo, hi, True)
        for i, (text, error) in enumerate(spec.details):
            _text(dl, fonts.mono, mono, (lo[0] + 14 * unit, lo[1] + 10 * unit + i * line),
                  colors.danger if error else colors.muted, text)
        dl.pop_clip_rect()


def draw_result_badge(dl: imgui.DrawList, center: Point, radius: float, success: bool,
                      colors: UpdatePresentationColors, unit: float, stroke: float) -> None:
    """Filled badge whose check (or cross) is drawn progressively by ``stroke`` 0..1."""
    cx, cy = center
    dl.add_circle_filled(center, radius, _u32(colors.accent if success else colors.danger), 64)
    if stroke <= 0.0:
        return
    s = radius / 42
    color = _u32(colors.on_accent)
    width = 3.4 * unit * max(s, .3)
    if success:
        points = ((cx - 16 * s, cy + 1 * s), (cx - 5 * s, cy + 12 * s), (cx + 17 * s, cy - 11 * s))
        first = (points[1][0] - points[0][0], points[1][1] - points[0][1])
        second = (points[2][0] - points[1][0], points[2][1] - points[1][1])
        a, b = (first[0] ** 2 + first[1] ** 2) ** .5, (second[0] ** 2 + second[1] ** 2) ** .5
        reach = stroke * (a + b)
        if reach <= a:
            k = reach / a
            path = (points[0], (points[0][0] + first[0] * k, points[0][1] + first[1] * k))
        else:
            k = (reach - a) / b
            path = (points[0], points[1], (points[1][0] + second[0] * k, points[1][1] + second[1] * k))
        dl.add_polyline(path, color, imgui.DrawFlags.NONE, thickness=width)
    else:
        d = 12 * s
        first = min(1.0, stroke * 2)
        dl.add_line((cx - d, cy - d), (cx - d + 2 * d * first, cy - d + 2 * d * first), color, width)
        if stroke > .5:
            k = (stroke - .5) * 2
            dl.add_line((cx + d, cy - d), (cx + d - 2 * d * k, cy - d + 2 * d * k), color, width)


# --- settings version card --------------------------------------------------

@dataclass(frozen=True)
class VersionCardSpec:
    title: str
    status: str
    ok: bool
    facts: tuple[tuple[str, str], ...]


def version_card_height(unit: float) -> float:
    return 104 * unit


def _draw_upgrade_glyph(dl: imgui.DrawList, center: Point, size: float, color: int) -> None:
    k = size / 24
    cx, cy = center
    head = ((cx, cy - 10 * k), (cx + 8 * k, cy - 1 * k), (cx - 8 * k, cy - 1 * k))
    dl.add_triangle_filled(head[0], head[1], head[2], color)
    dl.add_rect_filled((cx - 3 * k, cy - 2 * k), (cx + 3 * k, cy + 5 * k), color)
    dl.add_rect_filled((cx - 8 * k, cy + 8 * k), (cx + 8 * k, cy + 11 * k), color, 1.5 * k)


def draw_version_logo(dl: imgui.DrawList, pmin: Point, size: float, colors: UpdatePresentationColors,
                      unit: float) -> None:
    """Rounded gradient tile with an upgrade glyph; every layer stays inside the tile's corners."""
    pmax = (pmin[0] + size, pmin[1] + size)
    radius = 18 * size / 64
    top, bottom = _u32(colors.accent_hi), _u32(colors.accent)
    dl.add_rect_filled_multi_color_rounded(pmin, pmax, top, top, bottom, bottom, radius)
    edge = 2 * unit
    half = edge * .5
    draw_smooth_rect(dl, (pmin[0] + half, pmin[1] + half), (pmax[0] - half, pmax[1] - half),
                     _u32((0.0, 0.0, 0.0, 1.0)), max(0.0, radius - half), edge, target="controls")
    _draw_upgrade_glyph(dl, (pmin[0] + size * .5, pmin[1] + size * .5), size * 34 / 64,
                        _u32((0.0, 0.0, 0.0, 1.0)))


def draw_version_card(dl: imgui.DrawList, pmin: Point, width: float, reserved_right: float, spec: VersionCardSpec,
                      fonts: UpdateFonts, colors: UpdatePresentationColors, unit: float, rounding: float) -> None:
    """Paint the About-page header card; the caller places its buttons inside ``reserved_right``."""
    height = version_card_height(unit)
    pmax = (pmin[0] + width, pmin[1] + height)
    draw_smooth_rect_filled(dl, pmin, pmax, _u32(colors.surface), rounding, target="surfaces")
    glow, clear = _u32(colors.accent, .14), _u32(colors.accent, 0.0)
    split = pmin[0] + width * .55
    dl.add_rect_filled_multi_color_rounded(pmin, (split, pmax[1]), glow, clear, clear, glow, rounding,
                                           imgui.DrawFlags.ROUND_CORNERS_LEFT)
    edge = 2 * unit
    draw_smooth_rect(dl, (pmin[0] + unit, pmin[1] + unit), (pmax[0] - unit, pmax[1] - unit), _u32(colors.edge),
                     max(0.0, rounding - unit), edge, target="surfaces")
    logo = 64 * unit
    x = pmin[0] + 22 * unit
    draw_version_logo(dl, (x, pmin[1] + (height - logo) * .5), logo, colors, unit)
    x += logo + 20 * unit
    limit = pmax[0] - reserved_right - 20 * unit
    title_px, pill_px, line_px = 18 * unit * fonts.scale, 12 * unit * fonts.scale, 12 * unit * fonts.scale
    tw, th = _measure(fonts.bold, title_px, spec.title)
    line_h = _measure(fonts.medium, line_px, "Ag")[1]
    top = pmin[1] + (height - (max(th, 24 * unit) + 4 * unit + line_h)) * .5
    row_h = max(th, 24 * unit)
    _text(dl, fonts.bold, title_px, (x, top + (row_h - th) * .5), colors.text, spec.title)
    if spec.status:
        sw, sh = _measure(fonts.bold, pill_px, spec.status)
        lo = (x + tw + 10 * unit, top + (row_h - 24 * unit) * .5)
        hi = (lo[0] + sw + 37 * unit, lo[1] + 24 * unit)
        if hi[0] <= limit:
            fill, ink = (colors.ok_fill, colors.ok_text) if spec.ok else (colors.status_fill, colors.status_text)
            draw_smooth_rect_filled(dl, lo, hi, _u32(fill), 12 * unit, target="controls")
            dl.add_circle_filled((lo[0] + 13.5 * unit, lo[1] + 12 * unit), 3.5 * unit, _u32(ink), 12)
            _text(dl, fonts.bold, pill_px, (lo[0] + 24 * unit, lo[1] + (24 * unit - sh) * .5), ink, spec.status)
    y = top + row_h + 4 * unit
    dl.push_clip_rect((x, y), (max(x, limit), y + line_h), True)
    for label, value in spec.facts:
        lw = _measure(fonts.medium, line_px, label)[0]
        _text(dl, fonts.medium, line_px, (x, y), colors.muted, label)
        x += lw + 6 * unit
        _text(dl, fonts.medium, line_px, (x, y), colors.text, value)
        x += _measure(fonts.medium, line_px, value)[0] + 14 * unit
    dl.pop_clip_rect()


# --- header ring, dot, primary pulse ----------------------------------------

def draw_update_ring(dl: imgui.DrawList, center: Point, radius: float, fraction: float | None,
                     colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    thickness = 2.5 * unit
    dl.add_circle(center, radius, _u32(colors.track), 32, thickness)
    if fraction is None:
        start = -pi * .5 + (0.0 if t is None else (t / 1.2 % 1.0) * tau)
        end = start + tau * .28
    else:
        start = -pi * .5
        end = start + tau * max(0.0, min(1.0, fraction))
    if end - start > .01:
        dl.path_clear()
        dl.path_arc_to(center, radius, start, end, 32)
        dl.path_stroke(_u32(colors.accent), imgui.DrawFlags.NONE, thickness)


def draw_update_dot(dl: imgui.DrawList, center: Point, radius: float, colors: UpdatePresentationColors,
                    ring: Color) -> None:
    dl.add_circle_filled(center, radius + 1.5 * radius / 4, _u32(ring), 16)
    dl.add_circle_filled(center, radius, _u32(colors.warning), 16)


def draw_primary_pulse(dl: imgui.DrawList, pmin: Point, pmax: Point, rounding: float,
                       colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    """Two attention rings around the primary action, starting once the reveal settles."""
    if t is None:
        return
    for start in (2.2, 4.6):
        k = _progress(t, start, 2.4)
        if 0.0 < k < 1.0:
            grow = 8 * unit * _ease_out(k)
            draw_smooth_rect(dl, (pmin[0] - grow, pmin[1] - grow), (pmax[0] + grow, pmax[1] + grow),
                             _u32(colors.accent, .55 * (1 - k)), rounding + grow, 2 * unit, target="controls")


def appear(t: float | None, start: float, unit: float) -> tuple[float, float]:
    """Return (alpha, y-offset) for an element entering at ``start`` seconds."""
    return _appear(t, start, unit)
