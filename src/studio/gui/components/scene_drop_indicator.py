"""Data-only placement feedback shared by asset dragging, preparation and gallery."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ..paint import draw_smooth_rect_filled
from ..scene_surfaces import draw_framed_surface, scene_label, surface_visuals

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rectangle = tuple[float, float, float, float]


class SceneDropIndicatorState(Enum):
    CREATE = "create"
    REPLACE = "replace"
    BLOCKED = "blocked"
    PREPARING = "preparing"


@dataclass(frozen=True)
class SceneDropIndicatorSpec:
    """``badge`` names the placement state beside the label; its tone is accent, neutral or warning."""
    label: str
    state: SceneDropIndicatorState = SceneDropIndicatorState.CREATE
    count: int | None = None
    detail: str = ""
    badge: str = ""
    badge_tone: str = "accent"


_FONT: imgui.Font | None = None
_FONT_SCALE = (0.0, 0.0)
_WIDTHS: dict[tuple[str, float], float] = {}


def _text_width(text: str, size: float) -> float:
    """Cache stable caption metrics; observe the live font and native scaling."""
    global _FONT, _FONT_SCALE
    font, style = imgui.get_font(), imgui.get_style()
    scale = (style.font_scale_main, style.font_scale_dpi)
    if font is not _FONT or scale != _FONT_SCALE:
        _FONT, _FONT_SCALE = font, scale
        _WIDTHS.clear()
    key = text, size
    width = _WIDTHS.get(key)
    if width is None:
        imgui.push_font(font, size)
        try:
            width = imgui.calc_text_size(text)[0]
        finally:
            imgui.pop_font()
        if len(_WIDTHS) >= 256:
            _WIDTHS.clear()
        _WIDTHS[key] = width
    return width


def _badge_colors(colors: dict, tone: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(text, fill) for a placement badge."""
    if tone == "warning":
        return colors["warning"], (*colors["warning"][:3], .16)
    if tone == "neutral":
        return colors["text"], colors["raised"]
    return colors["accent"], colors["accent_soft"]


def draw_scene_drop_indicator(
    dl: imgui.DrawList, position: Point, viewport_min: Point, viewport_max: Point,
    spec: SceneDropIndicatorSpec, *, unit: float = 1.0, theme: Theme | None = None,
    avoid: tuple[Rectangle, ...] = (), marker: bool = True,
) -> tuple[Point, Point] | None:
    """Draw at the exact projected point; fit only the caption inside the viewport.

    The marker spans 28 design pixels and never creates an input item; tools
    that draw their own scene marker pass ``marker=False`` and the pointer as
    ``position``. Labels are localized by the owner. Return the caption bounds
    for native inspection.
    """
    x, y = position
    if not (viewport_min[0] <= x < viewport_max[0] and viewport_min[1] <= y < viewport_max[1]):
        return None
    colors = surface_visuals(theme)
    color = (colors["danger"] if spec.state is SceneDropIndicatorState.BLOCKED
             else colors["warning"] if spec.state is SceneDropIndicatorState.REPLACE else colors["accent"])
    tint = imgui.get_color_u32(color)
    if marker:
        # The dark backing keeps the small ring legible over bright scene pixels.
        dl.add_circle((x, y), 9 * unit, imgui.get_color_u32(colors["outer"]), thickness=4 * unit)
        dl.add_circle((x, y), 9 * unit, tint, thickness=2 * unit)
        if spec.state is SceneDropIndicatorState.BLOCKED:
            dl.add_line((x - 6 * unit, y + 6 * unit), (x + 6 * unit, y - 6 * unit), tint, 2 * unit)
        else:
            dl.add_line((x - 14 * unit, y), (x + 14 * unit, y), tint, unit)
            dl.add_line((x, y - 14 * unit), (x, y + 14 * unit), tint, unit)
    label = spec.label
    if spec.count is not None and spec.count > 1:
        label += f" · {spec.count}"
    margin, gap = 8 * unit, 20 * unit
    available = viewport_max[0] - viewport_min[0] - margin * 2
    badge_width = _text_width(spec.badge, 16 * unit) + 16 * unit if spec.badge else 0.0
    width = min(420 * unit, available, max(64 * unit,
        _text_width(label, 18 * unit) + 24 * unit + (badge_width + 8 * unit if badge_width else 0.0),
        _text_width(spec.detail, 16 * unit) + 24 * unit if spec.detail else 0.0))
    height = (60 if spec.detail else 36) * unit
    if width <= 0 or height > viewport_max[1] - viewport_min[1] - margin * 2:
        return None
    # Prefer the pointer's side, then flip at the viewport edges. Never move
    # the world marker to make the caption fit or cover its center with text.
    left = x + gap
    if left + width > viewport_max[0] - margin:
        left = x - gap - width
    top = y + gap
    if top + height > viewport_max[1] - margin:
        top = y - gap - height
    left = min(max(viewport_min[0] + margin, left), viewport_max[0] - margin - width)
    top = min(max(viewport_min[1] + margin, top), viewport_max[1] - margin - height)
    candidates = [(left, top), (x - gap - width, top), (left, y - gap - height),
                  (x - gap - width, y - gap - height), (x + gap, y - height / 2),
                  (x - gap - width, y - height / 2), (x - width / 2, y + gap),
                  (x - width / 2, y - gap - height)]
    clearance = 4 * unit
    for ox, oy, ow, oh in avoid:
        candidates.extend(((ox - width - clearance, top), (ox + ow + clearance, top),
                           (left, oy - height - clearance), (left, oy + oh + clearance)))

    def free(candidate: Point) -> bool:
        cx, cy = candidate
        if not (viewport_min[0] + margin <= cx <= viewport_max[0] - margin - width
                and viewport_min[1] + margin <= cy <= viewport_max[1] - margin - height):
            return False
        if cx - clearance <= x <= cx + width + clearance and cy - clearance <= y <= cy + height + clearance:
            return False
        if max(cx - x, x - cx - width, cy - y, y - cy - height, 0) > 96 * unit:
            return False
        return not any(cx < ox + ow + clearance and cx + width > ox - clearance
                       and cy < oy + oh + clearance and cy + height > oy - clearance
                       for ox, oy, ow, oh in avoid)

    available_positions = [candidate for candidate in candidates if free(candidate)]
    if not available_positions:
        return None
    left, top = min(available_positions, key=lambda candidate:
                    (candidate[0] - left) ** 2 + (candidate[1] - top) ** 2)
    lo, hi = (left, top), (left + width, top + height)
    draw_framed_surface(dl, lo, hi, unit=unit, theme=theme)
    label_end = hi[0] - 12 * unit - (badge_width + 8 * unit if badge_width else 0.0)
    scene_label(dl, (left + 12 * unit, top), (label_end, top + 36 * unit),
                label, color=color, unit=unit, size=18)
    if badge_width:
        text_width = min(_text_width(label, 18 * unit), label_end - left - 12 * unit)
        badge_lo = (left + 12 * unit + text_width + 8 * unit, top + 6 * unit)
        badge_hi = (badge_lo[0] + badge_width, top + 30 * unit)
        badge_text, badge_fill = _badge_colors(colors, spec.badge_tone)
        draw_smooth_rect_filled(dl, badge_lo, badge_hi, imgui.get_color_u32(badge_fill),
                                12 * unit, target="controls")
        scene_label(dl, badge_lo, badge_hi, spec.badge, color=badge_text, unit=unit, size=16, align=(.5, .5))
    if spec.detail:
        scene_label(dl, (left + 12 * unit, top + 32 * unit), (hi[0] - 12 * unit, hi[1] - 4 * unit),
                    spec.detail, color=colors["muted"], unit=unit, size=16)
    return lo, hi


@dataclass(frozen=True)
class SceneLandingSpec:
    """Where a drop will land, projected to ImGui coordinates (``utils/drop_landing.py`` builds the world geometry).

    ``ring`` outlines the contact ring on the surface (dashed while the asset's
    size is unknown), ``box`` holds the size box's edges and ``quad`` a
    picture's bottom-left, bottom-right, top-right and top-left corners, shown
    see-through with ``texture`` when one is given. ``stem`` runs along a
    followed surface's normal and ``link`` joins the resting point to the
    pointer's hit on a board. ``front`` is a triangle (tip first) just outside
    the ring pointing where the asset faces, shown while the wheel can turn it.
    Tones: accent (new asset), warning (Alt replaces
    the object whose box is given), danger (blocked), neutral (a locked object
    under the pointer, its box dashed).
    """
    ring: tuple[Point, ...] = ()
    ring_dashed: bool = False
    box: tuple[tuple[Point, Point], ...] = ()
    box_dashed: bool = False
    quad: tuple[Point, ...] = ()
    texture: int = 0
    stem: tuple[Point, Point] | None = None
    link: tuple[Point, Point] | None = None
    front: tuple[Point, ...] = ()
    tone: str = "accent"


_DASH = 5.0
_RING_FILL_ALPHA = .18
_BOX_ALPHA = .8
_PICTURE_ALPHA = .62


def _dashes(points: tuple[Point, ...], closed: bool, length: float) -> list[tuple[Point, Point]]:
    """Screen-space dashes of ``length`` along a polyline, gaps as long as dashes."""
    segments = list(zip(points, points[1:] + (points[:1] if closed else ())))
    result: list[tuple[Point, Point]] = []
    drawing, left = True, length
    for (ax, ay), (bx, by) in segments:
        dx, dy = bx - ax, by - ay
        span = (dx * dx + dy * dy) ** .5
        start = 0.0
        while span - start > 1e-6:
            step = min(left, span - start)
            if drawing:
                result.append(((ax + dx * start / span, ay + dy * start / span),
                               (ax + dx * (start + step) / span, ay + dy * (start + step) / span)))
            start += step
            left -= step
            if left <= 1e-6:
                drawing, left = not drawing, length
    return result


def draw_scene_landing(dl: imgui.DrawList, spec: SceneLandingSpec, *, unit: float = 1.0,
                       theme: Theme | None = None) -> None:
    """Draw a drop's landing preview; it owns no input item and never draws text."""
    colors = surface_visuals(theme)
    color = (colors["danger"] if spec.tone == "danger" else colors["warning"] if spec.tone == "warning"
             else colors["text"] if spec.tone == "neutral" else colors["accent"])
    line = imgui.get_color_u32((*color[:3], 1.0))
    backing = imgui.get_color_u32((*colors["outer"][:3], .55))
    if spec.quad and spec.texture:
        bottom_left, bottom_right, top_right, top_left = spec.quad
        dl.add_image_quad(spec.texture, top_left, top_right, bottom_right, bottom_left,
                          col=imgui.get_color_u32((1.0, 1.0, 1.0, _PICTURE_ALPHA)))
    box = (tuple(dash for start, end in spec.box for dash in _dashes((start, end), False, _DASH * 1.4 * unit))
           if spec.box_dashed else spec.box)
    for start, end in box:
        dl.add_line(start, end, backing, 3.0 * unit)
    box_color = imgui.get_color_u32((*color[:3], _BOX_ALPHA))
    for start, end in box:
        dl.add_line(start, end, box_color, 1.5 * unit)
    if spec.quad:
        dl.add_polyline(spec.quad, backing, imgui.DrawFlags.CLOSED, 4.0 * unit)
        dl.add_polyline(spec.quad, line, imgui.DrawFlags.CLOSED, 2.0 * unit)
    if len(spec.ring) >= 3:
        dl.add_convex_poly_filled(spec.ring, imgui.get_color_u32((*color[:3], _RING_FILL_ALPHA)))
        if spec.ring_dashed:
            for start, end in _dashes(spec.ring, True, _DASH * 1.4 * unit):
                dl.add_line(start, end, backing, 4.0 * unit)
                dl.add_line(start, end, line, 2.0 * unit)
        else:
            dl.add_polyline(spec.ring, backing, imgui.DrawFlags.CLOSED, 4.0 * unit)
            dl.add_polyline(spec.ring, line, imgui.DrawFlags.CLOSED, 2.0 * unit)
    guide = imgui.get_color_u32((*color[:3], .9))
    for segment in (spec.stem, spec.link):
        if segment is None:
            continue
        for start, end in _dashes(segment, False, _DASH * unit):
            dl.add_line(start, end, guide, 1.5 * unit)
    if spec.link is not None:
        dl.add_circle(spec.link[1], 4.0 * unit, guide, 16, 1.5 * unit)
    if len(spec.front) == 3:
        dl.add_triangle(*spec.front, backing, 3.0 * unit)
        dl.add_triangle_filled(*spec.front, line)
