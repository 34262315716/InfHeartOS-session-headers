"""Aurora, the wallet companion, on screen: her figure on its plate, what floats around her and her dialogue card.

``component/wallet_companion`` decides where she stands, what she says and
when; these functions draw one frame. The card keeps the live commentary's
look (black, white heavy text, a nameplate), shows the ``**`` figures of a
line in yellow and never starts a line with closing punctuation or her
catchphrase. Geometry is in design pixels times the caller's ``unit``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, cos, hypot, pi, sin

from slimgui import imgui

from ..paint import WidgetState, draw_smooth_rect, draw_smooth_rect_filled, paint_box
from ..role_text import RoleFonts, draw_role_text, push_role
from ..scene_surfaces import draw_framed_surface, surface_visuals
from ..typography import (CARD_TITLE, DIALOGUE_LABEL, DIALOGUE_LINE, LABEL, NOTE, SECTION_TITLE, STRONG_NOTE,
                          TextRole, font_px)
from .balance_gauge import GaugeSpec, draw_balance_gauge, gauge_width

Point = tuple[float, float]
Rect = tuple[Point, Point]
Color = tuple[float, float, float, float]
Span = tuple[str, bool]  # text, highlighted
Measure = Callable[[str], float]

# Her bust's height at 100% size; the sprites are 353 x 400.
FULL_HEIGHT = 190.0
SPRITE_ASPECT = 353.0 / 400.0
# Her bottom fade is drawn in horizontal bands at most this many screen pixels tall.
_FADE_BAND = 2.0
_FADE_BANDS = 48
_PLATE_HEIGHT = 36.0
# The plate covers the end of the fade and spans the bust, so its cut never shows beside it.
_PLATE_OVERLAP = 14.0
_PLATE_SPAN = .94
_PLATE_PAD = 14.0
# Her menu: sliders on top, then the actions.
MENU_WIDTH = 288.0
_MENU_PAD = 8.0
_MENU_HEAD = 40.0
_MENU_SLIDER = 40.0
_MENU_ROW = 40.0
_MENU_DIVIDER = 9.0
_MENU_LABEL_W = 96.0
_MENU_VALUE_W = 52.0
_KNOB = 7.0
SLIDER_STEP = 5
# The dialogue card.
CARD_WIDTH = 380.0
CARD_MARGIN = 22.0  # around the card in its window: the nameplate and the tail stand out of it
GAP = 18.0  # between the card and what it points at
_PAD_X = 20.0
_PAD_TOP = 30.0
_PAD_BOTTOM = 12.0
_LINE_HEIGHT = 1.5
_MIN_LINES = 2
MAX_LINES = 4
_TEXT_RIGHT = 22.0
_FOOT_HEIGHT = 38.0
_FOOT_GAP = 8.0
_NAME_HEIGHT = 32.0
_NAME_PAD = 14.0
_HEAD = 30.0
_CLOSE = 30.0
_TAIL_HALF = 10.0
_TAIL_DEPTH = 12.0
_BUTTON_PAD = 16.0
# The live commentary's card colours; figures in Tripo yellow and her name on indigo.
_BLACK = (0.0, 0.0, 0.0, 1.0)
_WHITE = (1.0, 1.0, 1.0, 1.0)
_MUTED = (169 / 255, 169 / 255, 179 / 255, 1.0)
_YELLOW = (255 / 255, 212 / 255, 59 / 255, 1.0)
_NAME_FILL = (91 / 255, 75 / 255, 240 / 255, 1.0)
_EDGE = (1.0, 1.0, 1.0, .12)
_BUTTON = (.16, .16, .17, 1.0)
_BUTTON_HOVER = (.25, .25, .27, 1.0)
_GHOST_HOVER = (1.0, 1.0, 1.0, .12)
_PLATE_FILL = (31 / 255, 31 / 255, 35 / 255, .96)
_PLATE_EDGE = (58 / 255, 58 / 255, 66 / 255, 1.0)
_PLATE_RING = (24 / 255, 24 / 255, 27 / 255, 1.0)
_ALERT = (245 / 255, 165 / 255, 36 / 255, 1.0)
_DREAM = (201 / 255, 194 / 255, 1.0, 1.0)
_SWEAT = (150 / 255, 205 / 255, 1.0, .95)
_SHADOW = (0.0, 0.0, 0.0, .36)
_DIM = (.72, .72, .8, 1.0)
_COLD = (.86, .88, .95, 1.0)

# Never at the start of a line: closing marks; never at its end: opening marks.
_NO_START = frozenset("，。、！？；：）」』】〉》…～%,.!?;:)]}~ゃゅょっぁぃぅぇぉャュョッァィゥェォー")
_NO_END = frozenset("（「『【〈《([{")
_CJK = ((0x3000, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF))
# Typewriter: seconds per character, and the pause after a comma or a full stop.
CHARACTER_SECONDS = .034
_COMMA_PAUSE = .12
_STOP_PAUSE = .24
_COMMAS = frozenset("，、,;；:：")
_STOPS = frozenset("。！？…～.!?~")


# ---------------------------------------------------------------- text

def spans(text: str) -> tuple[Span, ...]:
    """``text`` split at its ``**`` markers: every second part is highlighted."""
    return tuple((part, index % 2 == 1) for index, part in enumerate(text.split("**")) if part)


def plain(text: str) -> str:
    return text.replace("**", "")


def _cjk(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _CJK)


def _breaks(chars: Sequence[Span], glue: Sequence[str]) -> list[bool]:
    """``result[i]``: whether a line may end before character ``i``."""
    text = "".join(char for char, _highlight in chars)
    count = len(text)
    allowed = [False] * (count + 1)
    allowed[count] = True
    for index in range(1, count):
        before, after = text[index - 1], text[index]
        if after == " " or before == " " or _cjk(before) or _cjk(after):
            allowed[index] = True
        if after in _NO_START or before in _NO_END or (chars[index - 1][1] and chars[index][1]):
            allowed[index] = False
    # The catchphrase stays with the word before it, across the gap before it too.
    for word in glue:
        start = text.rfind(word) if word else -1
        if start > 0 and all(char in _NO_START for char in text[start + len(word):]):
            for index in range(start, start + len(word)):
                allowed[index] = False
            if text[start - 1] == " ":
                allowed[start - 1] = False
    return allowed


def _merge(chars: Sequence[Span]) -> tuple[Span, ...]:
    merged: list[Span] = []
    for char, highlight in chars:
        if merged and merged[-1][1] == highlight:
            merged[-1] = (merged[-1][0] + char, highlight)
        else:
            merged.append((char, highlight))
    return tuple(merged)


def wrap_dialogue(text: str, width: float, measure: Measure, *, limit: int = MAX_LINES,
                  glue: Sequence[str] = ()) -> tuple[tuple[Span, ...], ...]:
    """Lines of highlighted spans no wider than ``width``; a cut last line ends with "…".

    Han and kana break between characters, Latin and Hangul at spaces, a
    highlighted figure and the catchphrase are kept whole, and no line starts
    with a closing mark.
    """
    chars = [(char, highlight) for part, highlight in spans(" ".join(text.split())) for char in part]
    if not chars or width <= 0:
        return ()
    widths: dict[str, float] = {}
    for char, _highlight in chars:
        if char not in widths:
            widths[char] = measure(char)
    allowed = _breaks(chars, glue)
    count = len(chars)
    lines: list[list[Span]] = []
    start = 0
    while start < count and len(lines) < limit:
        while start < count and chars[start][0] == " ":
            start += 1
        if start >= count:
            break
        x, end, best = 0.0, start, -1
        while end < count and x + widths[chars[end][0]] <= width:
            x += widths[chars[end][0]]
            end += 1
            if allowed[end]:
                best = end
        if end >= count:
            best = count
        elif best <= start:
            best = max(start + 1, end)
        line = chars[start:best]
        while line and line[-1][0] == " ":
            line.pop()
        lines.append(line)
        start = best
    if any(char != " " for char, _highlight in chars[start:]) and lines:
        last = lines[-1]
        ellipsis = measure("…")
        while last and sum(widths[char] for char, _highlight in last) + ellipsis > width:
            last.pop()
        last.append(("…", False))
    return tuple(_merge(line) for line in lines)


def line_text(lines: Sequence[Sequence[Span]]) -> str:
    return "".join(text for line in lines for text, _highlight in line)


def reveal_count(text: str, elapsed: float) -> int:
    """How many characters of ``text`` (without markers) the typewriter shows ``elapsed`` seconds in."""
    if elapsed <= 0:
        return 0
    clock = 0.0
    for index, char in enumerate(text):
        if char != " ":
            clock += CHARACTER_SECONDS
        if clock > elapsed:
            return index
        if char in _STOPS:
            clock += _STOP_PAUSE
        elif char in _COMMAS:
            clock += _COMMA_PAUSE
    return len(text)


def _visible(lines: Sequence[Sequence[Span]], shown: int) -> list[list[Span]]:
    """The lines cut after ``shown`` characters (-1 shows them all)."""
    if shown < 0:
        return [list(line) for line in lines]
    left, result = shown, []
    for line in lines:
        cut: list[Span] = []
        for text, highlight in line:
            if left <= 0:
                break
            cut.append((text[:left], highlight))
            left -= len(text)
        result.append(cut)
    return result


def _width(text: str, fonts: RoleFonts, role: TextRole, unit: float) -> float:
    push_role(fonts, role, unit)
    try:
        return float(imgui.calc_text_size(text)[0]) if text else 0.0
    finally:
        imgui.pop_font()


def _text(dl: imgui.DrawList, pos: Point, text: str, color, fonts: RoleFonts, role: TextRole, unit: float) -> float:
    """Draw ``text`` with its top-left at ``pos``; returns its right edge."""
    push_role(fonts, role, unit)
    try:
        dl.add_text(pos, imgui.get_color_u32(color), text)
        return pos[0] + float(imgui.calc_text_size(text)[0])
    finally:
        imgui.pop_font()


def _text_centered(dl: imgui.DrawList, center: Point, text: str, color, fonts: RoleFonts, role: TextRole,
                   unit: float) -> None:
    push_role(fonts, role, unit)
    try:
        width, height = imgui.calc_text_size(text)
        dl.add_text((center[0] - width * .5, center[1] - height * .5), imgui.get_color_u32(color), text)
    finally:
        imgui.pop_font()


# ---------------------------------------------------------------- figure

@dataclass(frozen=True)
class FigureSpec:
    texture: int  # 0 while her sprite loads
    gauge: GaugeSpec
    tone: str = "ok"
    dim: bool = False  # dozing: signed out
    cold: bool = False  # the credits or the budget are gone
    breathe: float = 0.0  # 0..1 through one breath
    tilt: float = 0.0  # radians, while she is dragged
    hop: float = 0.0  # design pixels up
    squash: float = 0.0  # 0..1 while pressed
    brightness: float = 1.0  # her sprite only; the plate and its figures keep their colours
    fade: float = 0.0  # share of her bust's height eased out at the bottom, above the plate


@dataclass(frozen=True)
class FigureLayout:
    sprite: Rect
    plate: Rect
    window: Rect


def figure_layout(origin: Point, scale: float, gauge_w: float, unit: float) -> FigureLayout:
    """Her sprite at ``scale`` of her full size, the plate under it and the window holding both."""
    height = FULL_HEIGHT * scale * unit
    width = height * SPRITE_ASPECT
    plate_w = max(width * _PLATE_SPAN, gauge_w + 2 * _PLATE_PAD * unit)
    total = max(width, plate_w)
    sprite_lo = (origin[0] + (total - width) * .5, origin[1])
    sprite = (sprite_lo, (sprite_lo[0] + width, origin[1] + height))
    top = sprite[1][1] - _PLATE_OVERLAP * unit
    plate_lo = (origin[0] + (total - plate_w) * .5, top)
    plate = (plate_lo, (plate_lo[0] + plate_w, top + _PLATE_HEIGHT * unit))
    return FigureLayout(sprite, plate, (origin, (origin[0] + total, plate[1][1] + 6 * unit)))


def plate_gauge_width(gauge: GaugeSpec, fonts: RoleFonts, unit: float) -> float:
    return gauge_width(gauge, fonts.heavy, font_px(STRONG_NOTE, unit), unit)


def fade_bands(fade: float, height: float) -> tuple[tuple[float, float, float], ...]:
    """Her sprite cut into horizontal bands from the top: (start, end, alpha), as fractions of its height.

    Above ``1 - fade`` she is opaque; below, bands at most ``_FADE_BAND`` pixels tall of a ``height`` pixel sprite
    ease her out to nothing.
    """
    fade = min(1.0, max(0.0, fade))
    if fade <= 0.0 or height <= 0.0:
        return ((0.0, 1.0, 1.0),)
    start = 1.0 - fade
    count = max(4, min(_FADE_BANDS, ceil(fade * height / _FADE_BAND)))
    bands = [(0.0, start, 1.0)] if start > 0.0 else []
    for index in range(count):
        middle = (index + .5) / count
        bands.append((start + fade * index / count, start + fade * (index + 1) / count,
                      1.0 - middle * middle * (3.0 - 2.0 * middle)))
    return tuple(bands)


def _along(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def draw_sprite(dl: imgui.DrawList, texture: int, corners: tuple[Point, Point, Point, Point], color: Color,
                fade: float = 0.0) -> None:
    """A sprite on the quad ``corners`` (top left, top right, bottom right, bottom left), ``fade`` of it eased out at
    the bottom."""
    top_left, top_right, bottom_right, bottom_left = corners
    height = hypot(bottom_left[0] - top_left[0], bottom_left[1] - top_left[1])
    for start, end, alpha in fade_bands(fade, height):
        dl.add_image_quad(texture, _along(top_left, bottom_left, start), _along(top_right, bottom_right, start),
                          _along(top_right, bottom_right, end), _along(top_left, bottom_left, end),
                          (0.0, start), (1.0, start), (1.0, end), (0.0, end),
                          imgui.get_color_u32((color[0], color[1], color[2], color[3] * alpha)))


def draw_figure(dl: imgui.DrawList, layout: FigureLayout, spec: FigureSpec, *, unit: float,
                fonts: RoleFonts) -> None:
    """Her shadow, her sprite (breathing, squashed, tilted) and the plate with the balance gauge."""
    (sx0, sy0), (sx1, sy1) = layout.sprite
    plate_lo, plate_hi = layout.plate
    dl.add_ellipse_filled(((plate_lo[0] + plate_hi[0]) * .5, plate_hi[1]), ((plate_hi[0] - plate_lo[0]) * .46,
                          5 * unit), imgui.get_color_u32(_SHADOW))
    if spec.texture:
        breathe = spec.breathe
        scale_x = 1.0 - .004 * breathe + .05 * spec.squash
        scale_y = 1.0 + .014 * breathe - .07 * spec.squash
        base = ((sx0 + sx1) * .5, sy1 - spec.hop * unit)
        half, top = (sx1 - sx0) * .5 * scale_x, (sy1 - sy0) * scale_y
        c, s = cos(spec.tilt), sin(spec.tilt)

        def at(x: float, y: float) -> Point:
            return base[0] + x * c - y * s, base[1] + x * s + y * c

        base_tint = _DIM if spec.dim else _COLD if spec.cold else _WHITE
        tint = (base_tint[0] * spec.brightness, base_tint[1] * spec.brightness, base_tint[2] * spec.brightness, 1.0)
        draw_sprite(dl, spec.texture, (at(-half, -top), at(half, -top), at(half, 0.0), at(-half, 0.0)), tint,
                    spec.fade)
    radius = (plate_hi[1] - plate_lo[1]) * .5
    ring = 2 * unit
    draw_smooth_rect_filled(dl, (plate_lo[0] - ring, plate_lo[1] - ring), (plate_hi[0] + ring, plate_hi[1] + ring),
                            imgui.get_color_u32(_PLATE_RING), radius + ring, target="surfaces")
    draw_smooth_rect_filled(dl, plate_lo, plate_hi, imgui.get_color_u32(_PLATE_FILL), radius, target="surfaces")
    edge = {"low": (*_ALERT[:3], .6), "critical": (1.0, 77 / 255, 79 / 255, .7)}.get(spec.tone, _PLATE_EDGE)
    draw_smooth_rect(dl, plate_lo, plate_hi, imgui.get_color_u32(edge), radius, max(1.0, unit), target="surfaces")
    gauge_w = plate_gauge_width(spec.gauge, fonts, unit)
    draw_balance_gauge(dl, (plate_lo[0] + plate_hi[0] - gauge_w) * .5, (plate_lo[1] + plate_hi[1]) * .5, spec.gauge,
                       font=fonts.heavy, size=font_px(STRONG_NOTE, unit), scale=unit)


def _wave(now: float, period: float, delay: float = 0.0) -> float:
    """0..1..0 over ``period`` seconds."""
    return .5 - .5 * cos(2 * pi * ((now - delay) / period))


def _star(dl: imgui.DrawList, center: Point, radius: float, color) -> None:
    inner = radius * .32
    points = []
    for index in range(8):
        angle = index * pi / 4 - pi / 2
        length = radius if index % 2 == 0 else inner
        points.append((center[0] + cos(angle) * length, center[1] + sin(angle) * length))
    dl.add_concave_poly_filled(points, imgui.get_color_u32(color))


def _note(dl: imgui.DrawList, origin: Point, size: float, color) -> None:
    """A quaver: its head at ``origin``."""
    col = imgui.get_color_u32(color)
    dl.add_ellipse_filled(origin, (size * .32, size * .24), col, -.45)
    stem_x = origin[0] + size * .28
    dl.add_line((stem_x, origin[1] - size * .05), (stem_x, origin[1] - size), col, max(1.0, size * .12))
    dl.add_bezier_quadratic((stem_x, origin[1] - size), (stem_x + size * .5, origin[1] - size * .7),
                            (stem_x + size * .38, origin[1] - size * .35), col, max(1.0, size * .12))


def draw_emote(dl: imgui.DrawList, kind: str, sprite: Rect, *, unit: float, fonts: RoleFonts, now: float,
               age: float, still: bool) -> None:
    """What floats at her head: "alert" (an unheard reminder), "sweat", "zzz", "spark", "note" or "dots".

    ``age`` is the seconds since the emote began (the note plays once); with
    ``still`` (reduced motion) nothing moves.
    """
    (x0, y0), (x1, y1) = sprite
    width, height = x1 - x0, y1 - y0
    t = 0.0 if still else now
    if kind == "alert":
        center = (x0 + width * .82, y0 - 2 * unit - 4 * unit * _wave(t, 1.1))
        dl.add_circle_filled(center, 17 * unit, imgui.get_color_u32(_PLATE_RING))
        dl.add_circle_filled(center, 15 * unit, imgui.get_color_u32(_ALERT))
        _text_centered(dl, (center[0], center[1] - .5 * unit), "!", (18 / 255, 18 / 255, 20 / 255, 1.0), fonts,
                       SECTION_TITLE, unit)
    elif kind == "sweat":
        phase = 0.0 if still else (t % 1.9) / 1.9
        alpha = min(1.0, phase / .2) * (1.0 if phase < .8 else max(0.0, (1.0 - phase) / .2))
        if still:
            alpha = 1.0
        center = (x0 + width * .88, y0 + height * .3 + 10 * unit * phase)
        color = imgui.get_color_u32((*_SWEAT[:3], _SWEAT[3] * alpha))
        dl.add_circle_filled(center, 5 * unit, color)
        dl.add_triangle_filled((center[0] - 4.6 * unit, center[1] - 2 * unit), (center[0], center[1] - 11 * unit),
                               (center[0] + 4.6 * unit, center[1] - 2 * unit), color)
    elif kind == "zzz":
        x, y = x0 + width * .74, y0 + 6 * unit
        for index, (role, dx, dy) in enumerate(((NOTE, 0.0, 0.0), (SECTION_TITLE, 12.0, -14.0),
                                               (CARD_TITLE, 28.0, -32.0))):
            alpha = 1.0 if still else .35 + .65 * _wave(t, 2.4, index * .4)
            _text(dl, (x + dx * unit, y + dy * unit), "z" if index < 2 else "Z", (*_DREAM[:3], alpha), fonts,
                  role, unit)
    elif kind == "spark":
        for index, (fx, fy, size) in enumerate(((.1, .08, 11.0), (.92, .02, 9.0), (.86, .5, 8.0))):
            grow = 1.0 if still else .6 + .5 * _wave(t, 1.2, index * .3)
            _star(dl, (x0 + width * fx, y0 + height * fy), size * grow * unit, (*_YELLOW[:3], .95))
    elif kind == "note":
        if still:
            return
        progress = min(1.0, age / 2.2)
        if progress >= 1.0:
            return
        alpha = min(1.0, progress / .2) * (1.0 - progress)
        _note(dl, (x0 + width * .14 - 10 * unit * progress, y0 + 6 * unit - 24 * unit * progress), 20 * unit,
              (*_YELLOW[:3], alpha))
    elif kind == "dots":
        lo = (x0 + width * .72, y0 - 22 * unit)
        hi = (lo[0] + 40 * unit, lo[1] + 22 * unit)
        draw_smooth_rect_filled(dl, (lo[0] - 2 * unit, lo[1] - 2 * unit), (hi[0] + 2 * unit, hi[1] + 2 * unit),
                                imgui.get_color_u32(_PLATE_RING), 13 * unit, target="controls")
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((244 / 255, 244 / 255, 246 / 255, 1.0)),
                                11 * unit, target="controls")
        for index in range(3):
            alpha = 1.0 if still else .25 + .75 * _wave(t, 1.0, index * .15)
            dl.add_circle_filled((lo[0] + (10 + 10 * index) * unit, (lo[1] + hi[1]) * .5), 2.6 * unit,
                                 imgui.get_color_u32((24 / 255, 24 / 255, 27 / 255, alpha)))


def draw_coins(dl: imgui.DrawList, sprite: Rect, plate: Rect, age: float, *, unit: float) -> bool:
    """Credits arriving: six coins drop into her plate one after another; returns whether any is still falling."""
    (x0, y0), (x1, _y1) = sprite
    middle = (x0 + x1) * .5
    falling = False
    for index in range(6):
        progress = (age - index * .11) / .7
        if progress < 0 or progress >= 1.0:
            falling = falling or progress < 0
            continue
        falling = True
        drop = progress * progress
        x = middle + (index % 3 - 1) * 9 * unit + (index * 7 % 5) * unit
        y = y0 - 34 * unit + (plate[0][1] - y0 + 30 * unit) * drop
        alpha = 1.0 if progress < .8 else (1.0 - progress) / .2
        dl.add_circle_filled((x, y), 7 * unit, imgui.get_color_u32((201 / 255, 133 / 255, 0.0, alpha)))
        dl.add_circle_filled((x - 1.2 * unit, y - 1.2 * unit), 5.2 * unit, imgui.get_color_u32((*_YELLOW[:3], alpha)))
        dl.add_circle_filled((x - 2.4 * unit, y - 2.4 * unit), 1.8 * unit,
                             imgui.get_color_u32((1.0, 246 / 255, 194 / 255, alpha)))
    return falling


def draw_float(dl: imgui.DrawList, text: str, color, base: Point, age: float, *, unit: float,
               fonts: RoleFonts) -> None:
    """A spent or arrived amount rising from ``base`` and fading over 1.5 seconds."""
    progress = min(1.0, max(0.0, age / 1.5))
    alpha = min(1.0, progress / .12) * (1.0 - max(0.0, progress - .3) / .7)
    width = _width(text, fonts, DIALOGUE_LINE, unit)
    pos = (base[0] - width * .5, base[1] - 40 * unit * progress)
    shade = (0.0, 0.0, 0.0, .85 * alpha)
    for dx, dy in ((-1.5, 0.0), (1.5, 0.0), (0.0, -1.5), (0.0, 1.5)):
        _text(dl, (pos[0] + dx * unit, pos[1] + dy * unit), text, shade, fonts, DIALOGUE_LINE, unit)
    _text(dl, pos, text, (*color[:3], alpha), fonts, DIALOGUE_LINE, unit)


def draw_drop_zone(dl: imgui.DrawList, rect: Rect, *, unit: float, hot: bool) -> None:
    """Where she tucks into the account bar while dragged: a dashed frame, lit when she would land."""
    color = surface_visuals()["accent"]
    lo, hi = (rect[0][0] - 6 * unit, rect[0][1] - 6 * unit), (rect[1][0] + 6 * unit, rect[1][1] + 6 * unit)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*color[:3], .16 if hot else .06)), 14 * unit,
                            target="surfaces")
    stroke = imgui.get_color_u32((*color[:3], .95 if hot else .5))
    corners = (lo, (hi[0], lo[1]), hi, (lo[0], hi[1]))
    dash, gap = 8 * unit, 6 * unit
    for start, end in zip(corners, (*corners[1:], corners[0])):
        length = abs(end[0] - start[0]) + abs(end[1] - start[1])
        dx, dy = (end[0] - start[0]) / max(length, 1.0), (end[1] - start[1]) / max(length, 1.0)
        offset = 0.0
        while offset < length:
            stop = min(length, offset + dash)
            dl.add_line((start[0] + dx * offset, start[1] + dy * offset), (start[0] + dx * stop, start[1] + dy * stop),
                        stroke, 2 * unit)
            offset += dash + gap


def round_button(ident: str, center: Point, radius: float, *, unit: float) -> tuple[bool, bool]:
    """Her ⋯ button: a small dark circle; returns clicked and hovered."""
    imgui.set_cursor_screen_pos((center[0] - radius, center[1] - radius))
    clicked = imgui.invisible_button(ident, (2 * radius, 2 * radius))
    hovered = imgui.is_item_hovered()
    dl = imgui.get_window_draw_list()
    dl.add_circle_filled(center, radius, imgui.get_color_u32((52 / 255, 52 / 255, 59 / 255, 1.0) if hovered
                                                             else (31 / 255, 31 / 255, 35 / 255, .94)))
    dl.add_circle(center, radius, imgui.get_color_u32((74 / 255, 74 / 255, 82 / 255, 1.0)), 0, max(1.0, unit))
    for dx in (-5.0, 0.0, 5.0):
        dl.add_circle_filled((center[0] + dx * unit, center[1]), 1.6 * unit, imgui.get_color_u32(_WHITE))
    return clicked, hovered


# ---------------------------------------------------------------- her menu

@dataclass(frozen=True)
class MenuSlider:
    """A percentage dragged in her menu, on ``SLIDER_STEP`` steps."""
    key: str
    label: str
    value: int
    minimum: int
    maximum: int


@dataclass(frozen=True)
class MenuRow:
    key: str
    label: str
    divider: bool = False  # a line above this row


@dataclass(frozen=True)
class CompanionMenuSpec:
    name: str
    head: int  # her face beside the name; 0 while it loads
    sliders: tuple[MenuSlider, ...]
    rows: tuple[MenuRow, ...]


@dataclass(frozen=True)
class CompanionMenuAction:
    changed: tuple[str, int] | None = None  # a slider's new value this frame
    released: str = ""  # a slider let go this frame: its value can be kept
    chosen: str = ""


def companion_menu_height(spec: CompanionMenuSpec, unit: float) -> float:
    rows = sum((_MENU_ROW + (_MENU_DIVIDER if row.divider else 0.0)) for row in spec.rows)
    return (2 * _MENU_PAD + _MENU_HEAD + len(spec.sliders) * _MENU_SLIDER + _MENU_DIVIDER + rows) * unit


def slider_value(slider: MenuSlider, fraction: float) -> int:
    """The value at ``fraction`` of the track, on the slider's step."""
    raw = slider.minimum + (slider.maximum - slider.minimum) * min(1.0, max(0.0, fraction))
    return int(min(slider.maximum, max(slider.minimum, round(raw / SLIDER_STEP) * SLIDER_STEP)))


def menu_slider_track(row: Rect, unit: float) -> tuple[float, float]:
    """The left and right end of a slider's track in its row: the label before it, the value after."""
    return row[0][0] + (_MENU_PAD + _MENU_LABEL_W) * unit, row[1][0] - (_MENU_PAD + _MENU_VALUE_W) * unit


def _menu_slider(ident: str, slider: MenuSlider, lo: Point, hi: Point, unit: float, fonts: RoleFonts,
                 rects: dict[str, Rect], prefix: str) -> tuple[int | None, bool]:
    """One slider row; returns its new value (or None) and whether the drag ended."""
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    imgui.set_cursor_screen_pos(lo)
    imgui.invisible_button(ident, (hi[0] - lo[0], hi[1] - lo[1]))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    rects[f"{prefix}:slider:{slider.key}"] = (lo, hi)
    track_left, track_right = menu_slider_track((lo, hi), unit)
    middle = (lo[1] + hi[1]) * .5
    value: int | None = None
    if active:
        fraction = (imgui.get_mouse_pos()[0] - track_left) / max(1.0, track_right - track_left)
        picked = slider_value(slider, fraction)
        if picked != slider.value:
            value = picked
    released = imgui.is_item_deactivated()
    shown = slider.value if value is None else value
    if hovered or active:
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["hovered"]), 8 * unit, target="controls")
    draw_role_text(dl, (lo[0] + _MENU_PAD * unit, lo[1]), (track_left - 6 * unit, hi[1]), slider.label,
                   visuals["text"], fonts, LABEL, unit)
    fraction = (shown - slider.minimum) / max(1, slider.maximum - slider.minimum)
    knob_x = track_left + (track_right - track_left) * fraction
    dl.add_rect_filled((track_left, middle - 2 * unit), (track_right, middle + 2 * unit),
                       imgui.get_color_u32((*visuals["border"][:3], 1.0)), 2 * unit)
    dl.add_rect_filled((track_left, middle - 2 * unit), (knob_x, middle + 2 * unit),
                       imgui.get_color_u32(visuals["accent"]), 2 * unit)
    dl.add_circle_filled((knob_x, middle + .5 * unit), (_KNOB + 1) * unit, imgui.get_color_u32((0.0, 0.0, 0.0, .45)))
    dl.add_circle_filled((knob_x, middle), _KNOB * unit, imgui.get_color_u32(_WHITE))
    draw_role_text(dl, (track_right + 6 * unit, lo[1]), (hi[0] - _MENU_PAD * unit, hi[1]), f"{shown}%",
                   visuals["muted"], fonts, LABEL, unit, align=(1.0, .5))
    return value, released


def _menu_row(ident: str, label: str, lo: Point, hi: Point, unit: float, fonts: RoleFonts) -> bool:
    """One action row: its label on the left, lit under the pointer."""
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(ident, (hi[0] - lo[0], hi[1] - lo[1]))
    if imgui.is_item_hovered() or imgui.is_item_active():
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["hovered"]), 8 * unit, target="controls")
    draw_role_text(dl, (lo[0] + 10 * unit, lo[1]), (hi[0] - 10 * unit, hi[1]), label, visuals["text"], fonts,
                   LABEL, unit)
    return clicked


def draw_companion_menu(popup: str, spec: CompanionMenuSpec, position: Point, *, unit: float, fonts: RoleFonts,
                        rects: dict[str, Rect], prefix: str = "menu", dismiss: bool = False) -> CompanionMenuAction:
    """Her menu as a native popup with its top-left at ``position`` (kept on screen).

    It is always opaque, whatever her own look; ``dismiss`` (Escape, routed by
    the owner) or a chosen row closes it.
    """
    if not imgui.is_popup_open(popup):
        return CompanionMenuAction()
    width, height = MENU_WIDTH * unit, companion_menu_height(spec, unit)
    display = imgui.get_io().display_size
    x = min(max(0.0, position[0]), max(0.0, display[0] - width))
    y = min(max(0.0, position[1]), max(0.0, display[1] - height))
    imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
    imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.ALPHA, 1.0)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
    changed: tuple[str, int] | None = None
    released = chosen = ""
    try:
        if not imgui.begin_popup(popup, imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR):
            return CompanionMenuAction()
        try:
            visuals = surface_visuals()
            dl = imgui.get_window_draw_list()
            draw_framed_surface(dl, (x, y), (x + width, y + height), unit=unit, rounding=12 * unit)
            pad = _MENU_PAD * unit
            left, right = x + pad, x + width - pad
            top = y + pad
            middle = top + _MENU_HEAD * unit * .5
            text_left = left + 8 * unit
            if spec.head:
                radius = 11 * unit
                center = (left + 8 * unit + radius, middle)
                dl.add_circle_filled(center, radius + 1.5 * unit, imgui.get_color_u32(_WHITE))
                dl.add_image_rounded(spec.head, (center[0] - radius, middle - radius),
                                     (center[0] + radius, middle + radius), (0.0, 0.0), (1.0, 1.0),
                                     imgui.get_color_u32(_WHITE), radius)
                text_left = center[0] + radius + 8 * unit
            draw_role_text(dl, (text_left, top), (right, top + _MENU_HEAD * unit), spec.name, visuals["text"], fonts,
                           DIALOGUE_LABEL, unit)
            top += _MENU_HEAD * unit
            for slider in spec.sliders:
                value, ended = _menu_slider(f"{popup}:slider:{slider.key}", slider, (left, top),
                                            (right, top + _MENU_SLIDER * unit), unit, fonts, rects, prefix)
                if value is not None:
                    changed = (slider.key, value)
                if ended:
                    released = slider.key
                top += _MENU_SLIDER * unit
            line = imgui.get_color_u32(visuals["border"])
            dl.add_line((left + 4 * unit, top + _MENU_DIVIDER * unit * .5), (right - 4 * unit, top + _MENU_DIVIDER * unit * .5),
                        line, max(1.0, unit))
            top += _MENU_DIVIDER * unit
            for row in spec.rows:
                if row.divider:
                    dl.add_line((left + 4 * unit, top + _MENU_DIVIDER * unit * .5),
                                (right - 4 * unit, top + _MENU_DIVIDER * unit * .5), line, max(1.0, unit))
                    top += _MENU_DIVIDER * unit
                row_lo, row_hi = (left, top), (right, top + _MENU_ROW * unit)
                if _menu_row(f"{popup}:{row.key}", row.label, row_lo, row_hi, unit, fonts):
                    chosen = row.key
                rects[f"{prefix}:{row.key}"] = (row_lo, row_hi)
                top += _MENU_ROW * unit
            if chosen or dismiss or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
        finally:
            imgui.end_popup()
    finally:
        imgui.pop_style_var(3)
    return CompanionMenuAction(changed=changed, released=released, chosen=chosen)


# ---------------------------------------------------------------- dialogue card

@dataclass(frozen=True)
class DialogueButton:
    key: str
    label: str
    kind: str = "secondary"  # "primary", "accent", "secondary" or "ghost"


@dataclass(frozen=True)
class DialogueSpec:
    name: str
    text: str  # one line of hers, ``**`` around the figures
    page: int  # zero-based
    pages: int
    buttons: tuple[DialogueButton, ...] = ()
    head: int = 0  # her head beside the name when the card hangs under the account bar
    glue: tuple[str, ...] = ()  # her catchphrases, kept with the word before them


@dataclass(frozen=True)
class DialogueLayout:
    width: float
    height: float
    lines: tuple[tuple[Span, ...], ...]
    characters: int


@dataclass(frozen=True)
class DialoguePlace:
    card: Rect
    side: str  # where the card is: "above", "below", "left" or "right" of its target
    tail: float  # the tail's offset along the edge facing the target


@dataclass(frozen=True)
class DialogueAction:
    button: str = ""
    advance: bool = False
    close: bool = False
    hovered: bool = False


def _button_width(button: DialogueButton, fonts: RoleFonts, unit: float) -> float:
    return _width(button.label, fonts, DIALOGUE_LABEL, unit) + 2 * _BUTTON_PAD * unit


def dialogue_layout(spec: DialogueSpec, *, fonts: RoleFonts, unit: float, width: float = 0.0) -> DialogueLayout:
    """The card's size for ``spec`` and its wrapped lines; ``width`` 0 uses the standard card width."""
    width = width or CARD_WIDTH * unit
    text_w = width - 2 * _PAD_X * unit - _TEXT_RIGHT * unit
    push_role(fonts, DIALOGUE_LINE, unit)
    try:
        lines = wrap_dialogue(spec.text, text_w, lambda value: float(imgui.calc_text_size(value)[0]),
                              glue=spec.glue)
    finally:
        imgui.pop_font()
    line_h = font_px(DIALOGUE_LINE, unit) * _LINE_HEIGHT
    height = (_PAD_TOP * unit + max(_MIN_LINES, len(lines)) * line_h + _FOOT_GAP * unit + _FOOT_HEIGHT * unit
              + _PAD_BOTTOM * unit)
    return DialogueLayout(width, height, lines, len(line_text(lines)))


def place_dialogue(size: Point, target: Rect, area: tuple[float, float, float, float], unit: float, *,
                   hud: bool = False) -> DialoguePlace:
    """Where the card goes: under the account bar's battery (``hud``), else above her, below her or beside her."""
    width, height = size
    x_min, y_min, x_max, y_max = area
    gap = GAP * unit

    def clamp(value: float, low: float, high: float) -> float:
        return max(low, min(value, max(low, high)))

    (tx0, ty0), (tx1, ty1) = target
    if hud:
        point = tx0 + 22 * unit
        left = clamp(point - 60 * unit, x_min, x_max - width)
        top = ty1 + gap
        return DialoguePlace(((left, top), (left + width, top + height)), "below",
                             clamp(point - left, 26 * unit, width - 26 * unit))
    center = (tx0 + tx1) * .5
    left = clamp(tx0, x_min, x_max - width)
    tail = clamp(center - left, 26 * unit, width - 26 * unit)
    if ty0 - gap - height >= y_min:
        top = ty0 - gap - height
        return DialoguePlace(((left, top), (left + width, top + height)), "above", tail)
    if ty1 + gap + height <= y_max:
        top = ty1 + gap
        return DialoguePlace(((left, top), (left + width, top + height)), "below", tail)
    top = clamp(ty0 + 10 * unit, y_min, y_max - height)
    point = ty0 + (ty1 - ty0) * .3
    tail = clamp(point - top, 26 * unit, height - 26 * unit)
    if tx1 + gap + width <= x_max or tx0 - gap - width < x_min:
        left = tx1 + gap
        return DialoguePlace(((left, top), (left + width, top + height)), "right", tail)
    left = tx0 - gap - width
    return DialoguePlace(((left, top), (left + width, top + height)), "left", tail)


def dialogue_window(place: DialoguePlace, unit: float) -> Rect:
    """The card's window: the card with room around it for the nameplate and the tail."""
    margin = CARD_MARGIN * unit
    (x0, y0), (x1, y1) = place.card
    return (x0 - margin, y0 - margin), (x1 + margin, y1 + margin)


def _tail(dl: imgui.DrawList, place: DialoguePlace, unit: float) -> None:
    (x0, y0), (x1, y1) = place.card
    half, depth = _TAIL_HALF * unit, _TAIL_DEPTH * unit
    edge, fill = imgui.get_color_u32(_EDGE), imgui.get_color_u32(_BLACK)
    if place.side in ("above", "below"):
        x = x0 + place.tail
        y, tip = (y1, y1 + depth) if place.side == "above" else (y0, y0 - depth)
        points = ((x - half, y), (x, tip), (x + half, y))
    else:
        y = y0 + place.tail
        x, tip = (x0, x0 - depth) if place.side == "right" else (x1, x1 + depth)
        points = ((x, y - half), (tip, y), (x, y + half))
    dl.add_triangle_filled(*points, fill)
    dl.add_line(points[0], points[1], edge, max(1.0, unit))
    dl.add_line(points[1], points[2], edge, max(1.0, unit))


def _dialogue_button(ident: str, button: DialogueButton, lo: Point, hi: Point, fonts: RoleFonts,
                     unit: float) -> tuple[bool, bool]:
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(ident, (hi[0] - lo[0], hi[1] - lo[1]))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    dl = imgui.get_window_draw_list()
    radius = 8 * unit
    if button.kind in ("primary", "accent"):
        # The main answer is the theme's primary button; the exchange answer is its indigo selection.
        visuals = surface_visuals()
        primary = button.kind == "primary"
        paint_box(dl, lo, hi, visuals["primary_box" if primary else "selected_box"],
                  WidgetState(hovered=hovered, active=active))
        colors = visuals["primary_label" if primary else "selected_label"]
        color = colors.pressed if active else colors.hovered if hovered else colors.normal
    elif button.kind == "ghost":
        if hovered:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_GHOST_HOVER), radius, target="controls")
        color = _WHITE if hovered else _MUTED
    else:
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_BUTTON_HOVER if hovered else _BUTTON), radius,
                                target="controls")
        color = _WHITE
    _text_centered(dl, ((lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5), button.label, color, fonts, DIALOGUE_LABEL,
                   unit)
    return clicked, hovered


def draw_dialogue(ident: str, spec: DialogueSpec, layout: DialogueLayout, place: DialoguePlace, *, unit: float,
                  fonts: RoleFonts, shown: int = -1, now: float = 0.0, still: bool = False,
                  rects: dict[str, Rect] | None = None) -> DialogueAction:
    """Draw the card in the current window; ``shown`` characters of the line are revealed (-1 for all).

    ``rects`` receives the card, its close button and each answer (``answer:<key>``).
    """
    rects = {} if rects is None else rects
    rects["card"] = place.card
    dl = imgui.get_window_draw_list()
    (x0, y0), (x1, y1) = place.card
    edge = imgui.get_color_u32(_EDGE)
    draw_smooth_rect_filled(dl, (x0, y0), (x1, y1), imgui.get_color_u32(_BLACK), 10 * unit, target="surfaces")
    draw_smooth_rect(dl, (x0, y0), (x1, y1), edge, 10 * unit, max(1.0, unit), target="surfaces")
    _tail(dl, place, unit)

    # Her name on an indigo pill across the top edge, clear of a tail on that edge.
    name_w = _width(spec.name, fonts, DIALOGUE_LABEL, unit) + 2 * _NAME_PAD * unit + (
        (_HEAD - 6) * unit if spec.head else 0.0)
    name_x = x0 + 14 * unit
    if place.side == "below" and place.tail < 14 * unit + name_w + 18 * unit:
        name_x = x0 + place.tail + 22 * unit
    name_lo = (name_x, y0 - _NAME_HEIGHT * unit * .5)
    name_hi = (name_x + name_w, name_lo[1] + _NAME_HEIGHT * unit)
    draw_smooth_rect_filled(dl, (name_lo[0] - 2 * unit, name_lo[1] - 2 * unit),
                            (name_hi[0] + 2 * unit, name_hi[1] + 2 * unit), imgui.get_color_u32(_BLACK),
                            _NAME_HEIGHT * .5 * unit + 2 * unit, target="controls")
    draw_smooth_rect_filled(dl, name_lo, name_hi, imgui.get_color_u32(_NAME_FILL), _NAME_HEIGHT * .5 * unit,
                            target="controls")
    text_x = name_lo[0] + _NAME_PAD * unit
    if spec.head:
        head_lo = (name_lo[0] - 6 * unit, name_lo[1] + (_NAME_HEIGHT - _HEAD) * .5 * unit)
        head_hi = (head_lo[0] + _HEAD * unit, head_lo[1] + _HEAD * unit)
        center = ((head_lo[0] + head_hi[0]) * .5, (head_lo[1] + head_hi[1]) * .5)
        dl.add_circle_filled(center, _HEAD * .5 * unit + 1.5 * unit, imgui.get_color_u32(_WHITE))
        dl.add_image_rounded(spec.head, head_lo, head_hi, (0.0, 0.0), (1.0, 1.0), imgui.get_color_u32(_WHITE),
                             _HEAD * .5 * unit)
        text_x = head_hi[0] + 6 * unit
    push_role(fonts, DIALOGUE_LABEL, unit)
    try:
        name_h = float(imgui.calc_text_size(spec.name)[1])
        dl.add_text((text_x, (name_lo[1] + name_hi[1] - name_h) * .5), imgui.get_color_u32(_WHITE), spec.name)
    finally:
        imgui.pop_font()

    # Buttons first: the card body behind them advances only where no button is.
    chosen = ""
    close_lo = (x1 - (_CLOSE + 6) * unit, y0 + 6 * unit)
    close_hi = (close_lo[0] + _CLOSE * unit, close_lo[1] + _CLOSE * unit)
    imgui.set_cursor_screen_pos(close_lo)
    close = imgui.invisible_button(f"{ident}:close", (_CLOSE * unit, _CLOSE * unit))
    rects["close"] = (close_lo, close_hi)
    close_hovered = imgui.is_item_hovered()
    hovered = close_hovered
    if close_hovered:
        draw_smooth_rect_filled(dl, close_lo, close_hi, imgui.get_color_u32(_GHOST_HOVER), 6 * unit, target="controls")
    cx, cy, size = (close_lo[0] + close_hi[0]) * .5, (close_lo[1] + close_hi[1]) * .5, 5 * unit
    cross = imgui.get_color_u32(_WHITE if close_hovered else _MUTED)
    dl.add_line((cx - size, cy - size), (cx + size, cy + size), cross, 1.6 * unit)
    dl.add_line((cx - size, cy + size), (cx + size, cy - size), cross, 1.6 * unit)

    foot_top = y1 - (_PAD_BOTTOM + _FOOT_HEIGHT) * unit
    x = x0 + _PAD_X * unit
    revealed = shown < 0 or shown >= layout.characters
    for button in spec.buttons if revealed else ():
        width = _button_width(button, fonts, unit)
        lo, hi = (x, foot_top), (x + width, foot_top + _FOOT_HEIGHT * unit)
        rects["answer:" + button.key] = (lo, hi)
        clicked, over = _dialogue_button(f"{ident}:{button.key}", button, lo, hi, fonts, unit)
        if clicked:
            chosen = button.key
        hovered = hovered or over
        x = hi[0] + 8 * unit

    # The line, revealed as she speaks; figures in yellow.
    line_h = font_px(DIALOGUE_LINE, unit) * _LINE_HEIGHT
    y = y0 + _PAD_TOP * unit
    for line in _visible(layout.lines, shown):
        left = x0 + _PAD_X * unit
        for text, highlight in line:
            if text:
                left = _text(dl, (left, y + (line_h - font_px(DIALOGUE_LINE, unit)) * .5), text,
                             _YELLOW if highlight else _WHITE, fonts, DIALOGUE_LINE, unit)
        y += line_h

    # Which page of how many, and ▼ while more follows.
    if spec.pages > 1:
        label = f"{spec.page + 1}/{spec.pages}"
        more = revealed and spec.page + 1 < spec.pages
        arrow = 12 * unit if more else 0.0
        label_w = _width(label, fonts, NOTE, unit)
        right = x1 - _PAD_X * unit
        middle = foot_top + _FOOT_HEIGHT * unit * .5
        _text_centered(dl, (right - arrow - label_w * .5, middle), label, _MUTED, fonts, NOTE, unit)
        if more:
            bob = 0.0 if still else 2 * unit * _wave(now, .8)
            tip_x = right - 5 * unit
            dl.add_triangle_filled((tip_x - 5 * unit, middle - 3 * unit + bob), (tip_x + 5 * unit, middle - 3 * unit + bob),
                                   (tip_x, middle + 4 * unit + bob), imgui.get_color_u32(_WHITE))

    imgui.set_cursor_screen_pos((x0, y0))
    advance = imgui.invisible_button(f"{ident}:body", (x1 - x0, y1 - y0))
    hovered = hovered or imgui.is_item_hovered()
    return DialogueAction(button=chosen, advance=advance, close=close, hovered=hovered)


__all__ = ["CARD_MARGIN", "CARD_WIDTH", "CHARACTER_SECONDS", "CompanionMenuAction", "CompanionMenuSpec",
           "DialogueAction", "DialogueButton", "DialogueLayout", "DialoguePlace", "DialogueSpec", "FULL_HEIGHT",
           "FigureLayout", "FigureSpec", "GAP", "MAX_LINES", "MENU_WIDTH", "MenuRow", "MenuSlider", "SLIDER_STEP",
           "SPRITE_ASPECT", "companion_menu_height", "dialogue_layout", "dialogue_window", "draw_coins",
           "draw_companion_menu", "draw_dialogue", "draw_drop_zone", "draw_emote", "draw_figure", "draw_float",
           "draw_sprite", "fade_bands", "figure_layout", "line_text", "menu_slider_track", "place_dialogue", "plain",
           "plate_gauge_width", "reveal_count", "round_button", "slider_value", "spans", "wrap_dialogue"]
