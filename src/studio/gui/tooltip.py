from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from weakref import ReferenceType, ref

from slimgui import imgui

from .app.themes import get_theme
from .overlay_manager import (
    HoverPriority,
    current_frame_overlay_manager,
    current_overlay_manager,
)


_AUTO_TOOLTIP_SCREEN_MARGIN = 32.0
BLENDER_TOOLTIP_DELAY_MS = 500.0
HOVER_GAP = 10.0
_HOVER_SIDES = {"BELOW", "ABOVE", "RIGHT", "LEFT"}
_HOVER_ALIGNMENTS = {"CENTER", "LEFT", "RIGHT"}


@contextmanager
def tooltip_window() -> Iterator[None]:
    """Own the only direct begin/end path for custom Studio tooltips."""
    imgui.begin_tooltip()
    try:
        yield
    finally:
        imgui.end_tooltip()


@dataclass(frozen=True)
class HoverRect:
    """Screen-space rectangle used as the stable source of a hover overlay."""

    min: tuple[float, float]
    max: tuple[float, float]

    @property
    def width(self) -> float:
        return max(0.0, self.max[0] - self.min[0])

    @property
    def height(self) -> float:
        return max(0.0, self.max[1] - self.min[1])


def hover_rect(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
) -> HoverRect:
    """Normalize two screen points into a hover anchor rectangle."""
    return HoverRect(
        (min(float(pmin[0]), float(pmax[0])), min(float(pmin[1]), float(pmax[1]))),
        (max(float(pmin[0]), float(pmax[0])), max(float(pmin[1]), float(pmax[1]))),
    )


def _rect_value(rect: Any) -> HoverRect:
    if isinstance(rect, HoverRect):
        return rect
    if hasattr(rect, "min") and hasattr(rect, "max"):
        return hover_rect(rect.min, rect.max)
    return hover_rect(rect[0], rect[1])


def place_hover_overlay(
    anchor: HoverRect | tuple[tuple[float, float], tuple[float, float]],
    overlay_size: tuple[float, float],
    safe_rect: Any,
    *,
    preferred: str = "BELOW",
    align: str = "CENTER",
    gap: float = HOVER_GAP,
) -> tuple[tuple[float, float], str]:
    """Place an overlay beside an anchor without covering the anchor when possible.

    The preferred side is attempted first.  Its opposite side is attempted next,
    followed by the remaining axis.  Only when no side can contain the overlay do
    we clamp the best candidate to the safe rect, which is unavoidable on tiny
    viewports.  ``safe_rect`` is intentionally duck-typed to avoid importing the
    viewport module into this low-level helper.
    """
    source = _rect_value(anchor)
    ow = max(1.0, float(overlay_size[0]))
    oh = max(1.0, float(overlay_size[1]))
    safe_min = (float(safe_rect.x_min), float(safe_rect.y_min))
    safe_max = (
        max(safe_min[0], float(safe_rect.x_max)),
        max(safe_min[1], float(safe_rect.y_max)),
    )
    gap = max(0.0, float(gap))

    side = str(preferred or "BELOW").upper()
    if side not in _HOVER_SIDES:
        side = "BELOW"
    alignment = str(align or "CENTER").upper()
    if alignment not in _HOVER_ALIGNMENTS:
        alignment = "CENTER"

    def aligned_x() -> float:
        if alignment == "LEFT":
            return source.min[0]
        if alignment == "RIGHT":
            return source.max[0] - ow
        return (source.min[0] + source.max[0] - ow) * 0.5

    def aligned_y() -> float:
        return (source.min[1] + source.max[1] - oh) * 0.5

    def clamp_axis(value: float, size: float, lower: float, upper: float) -> float:
        return min(max(value, lower), max(lower, upper - size))

    candidates: list[tuple[str, tuple[float, float], float]] = []
    opposite = {"BELOW": "ABOVE", "ABOVE": "BELOW", "RIGHT": "LEFT", "LEFT": "RIGHT"}
    ordered = [side, opposite.get(side, "BELOW")]
    if side in {"BELOW", "ABOVE"}:
        ordered.extend(("RIGHT", "LEFT"))
    else:
        ordered.extend(("BELOW", "ABOVE"))

    for candidate in ordered:
        if candidate == "BELOW":
            pos = (
                clamp_axis(aligned_x(), ow, safe_min[0], safe_max[0]),
                source.max[1] + gap,
            )
            available = safe_max[1] - pos[1]
            main_axis_fits = pos[1] >= safe_min[1] and pos[1] + oh <= safe_max[1]
        elif candidate == "ABOVE":
            pos = (
                clamp_axis(aligned_x(), ow, safe_min[0], safe_max[0]),
                source.min[1] - gap - oh,
            )
            available = pos[1] + oh - safe_min[1]
            main_axis_fits = pos[1] >= safe_min[1] and pos[1] + oh <= safe_max[1]
        elif candidate == "RIGHT":
            pos = (
                source.max[0] + gap,
                clamp_axis(aligned_y(), oh, safe_min[1], safe_max[1]),
            )
            available = safe_max[0] - pos[0]
            main_axis_fits = pos[0] >= safe_min[0] and pos[0] + ow <= safe_max[0]
        else:  # LEFT
            pos = (
                source.min[0] - gap - ow,
                clamp_axis(aligned_y(), oh, safe_min[1], safe_max[1]),
            )
            available = pos[0] + ow - safe_min[0]
            main_axis_fits = pos[0] >= safe_min[0] and pos[0] + ow <= safe_max[0]

        candidates.append((candidate, pos, available))
        if main_axis_fits:
            return pos, candidate

    # No side has enough room. Prefer the candidate with the largest available
    # span, then clamp only as a last resort for very small windows.
    candidate, pos, _available = max(candidates, key=lambda item: item[2])
    max_x = max(safe_min[0], safe_max[0] - ow)
    max_y = max(safe_min[1], safe_max[1] - oh)
    return (
        min(max(pos[0], safe_min[0]), max_x),
        min(max(pos[1], safe_min[1]), max_y),
    ), candidate


_HoverDelayEntry = tuple[float, float, int | None, float]
_FallbackHoverDelayEntry = tuple[
    ReferenceType[Any],
    dict[str, _HoverDelayEntry],
]


_FALLBACK_HOVER_DELAY_STATE: dict[int, _FallbackHoverDelayEntry] = {}


def _fallback_hover_delay_state(
    owner: Any,
    *,
    create: bool,
) -> dict[str, _HoverDelayEntry] | None:
    """Return weakly owned delay state keyed strictly by object identity."""
    owner_id = id(owner)
    entry = _FALLBACK_HOVER_DELAY_STATE.get(owner_id)
    if entry is not None:
        owner_ref, state = entry
        if owner_ref() is owner:
            return state
        _FALLBACK_HOVER_DELAY_STATE.pop(owner_id, None)
    if not create:
        return None

    def discard(dead_ref: ReferenceType[Any], *, key: int = owner_id) -> None:
        current = _FALLBACK_HOVER_DELAY_STATE.get(key)
        if current is not None and current[0] is dead_ref:
            _FALLBACK_HOVER_DELAY_STATE.pop(key, None)

    try:
        owner_ref = ref(owner, discard)
    except TypeError:
        return None
    state: dict[str, _HoverDelayEntry] = {}
    _FALLBACK_HOVER_DELAY_STATE[owner_id] = (owner_ref, state)
    return state


def _hover_delay_state(owner: Any) -> dict[str, _HoverDelayEntry] | None:
    """Return bounded per-owner hover timestamps."""
    try:
        state = getattr(owner, "_bas_hover_delay_state", None)
        if state is None:
            state = {}
            setattr(owner, "_bas_hover_delay_state", state)
        return state
    except Exception:
        return _fallback_hover_delay_state(owner, create=True)


def hover_delay_elapsed(
    owner: Any,
    key: str,
    hovered: bool,
    delay_ms: float = 0.0,
) -> bool:
    """Return whether a hover has lasted long enough for an overlay to render.

    ``delay_ms=0`` is the compatibility/default path.  Positive delays use the
    ImGui frame clock, matching Blender's UI timer cadence without creating a
    Python timer per widget.  A key identifies the semantic hover target.
    """
    state_key = str(key)
    state = _hover_delay_state(owner)
    if not hovered:
        if state is not None:
            state.pop(state_key, None)
        return False
    delay = max(0.0, float(delay_ms))
    if delay <= 0.0:
        # A later positive delay must start from the next hover sample rather
        # than inheriting a timer from a previous configuration.
        if state is not None:
            state.pop(state_key, None)
        return True
    if state is None:
        # An owner that supports neither attributes nor weak references cannot
        # safely retain a positive delay.  Keep it hidden instead of silently
        # turning a configured delay into immediate display.
        return False
    now = float(imgui.get_time())
    frame_counter = getattr(imgui, "get_frame_count", None)
    frame = int(frame_counter()) if callable(frame_counter) else None

    # Entries that were not sampled in the immediately preceding frame cannot
    # still represent a continuous hover.  Prune them independently so one
    # visible tooltip never restarts another tooltip's timer.
    if frame is not None:
        stale_keys = [
            entry_key
            for entry_key, entry in state.items()
            if entry_key != state_key
            and entry[2] is not None
            and frame > entry[2] + 1
        ]
        for stale_key in stale_keys:
            state.pop(stale_key, None)

    previous = state.get(state_key)
    if previous is None or previous[3] != delay:
        state[state_key] = (now, now, frame, delay)
        return False

    start_time, last_time, last_frame, _previous_delay = previous
    continuous = True
    if frame is not None and last_frame is not None:
        continuous = frame == last_frame or frame == last_frame + 1
    if now < start_time or now < last_time:
        continuous = False
    if not continuous:
        state[state_key] = (now, now, frame, delay)
        return False

    state[state_key] = (start_time, now, frame, delay)
    return now - start_time >= delay / 1000.0


def prepare_hover_window(
    owner: Any,
    *,
    anchor: HoverRect | tuple[tuple[float, float], tuple[float, float]] | None,
    overlay_size: tuple[float, float],
    safe_rect: Any | None,
    hover_key: str,
    hovered: bool = True,
    hover_delay_ms: float = 0.0,
    preferred: str = "BELOW",
    align: str = "CENTER",
    gap: float = HOVER_GAP,
) -> bool:
    """Apply shared hover delay/positioning before ``begin_tooltip``."""
    if not hover_delay_elapsed(owner, hover_key, hovered, hover_delay_ms):
        return False
    if anchor is not None and safe_rect is not None:
        pos, _ = place_hover_overlay(anchor, overlay_size, safe_rect, preferred=preferred, align=align, gap=gap)
        imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
    return True


def clear_hover_delay(owner: Any, key: str) -> None:
    """Forget one semantic hover timer when its caller can observe a leave."""
    try:
        state = getattr(owner, "_bas_hover_delay_state", None)
    except Exception:
        state = None
    if state is None:
        state = _fallback_hover_delay_state(owner, create=False)
    if state is not None:
        state.pop(str(key), None)


def _measure_tooltip_text_width(app, title: str, body_lines: tuple[str, ...]) -> float:
    app.font_manager.push_h1_font(24)
    try:
        text_width = imgui.calc_text_size(title)[0]
    finally:
        app.font_manager.pop_font()

    if body_lines:
        app.font_manager.push_h5_font(24)
        try:
            text_width = max(
                text_width,
                *(imgui.calc_text_size(line)[0] for line in body_lines),
            )
        finally:
            app.font_manager.pop_font()
    return text_width


def _ellipsize_tooltip_title(text: str, max_width: float) -> str:
    """Fit one title line without importing the heavier shared paint module."""
    value = str(text)
    width = max(0.0, float(max_width))
    if not value or width <= 0.0:
        return ""
    if imgui.calc_text_size(value)[0] <= width:
        return value

    ellipsis = "..."
    if imgui.calc_text_size(ellipsis)[0] > width:
        return ""
    lo, hi = 0, len(value)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(value[:mid] + ellipsis)[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    return value[:lo].rstrip() + ellipsis


def _safe_rect_size(safe_rect: Any | None) -> tuple[float, float] | None:
    if safe_rect is None:
        return None
    return (
        max(1.0, float(safe_rect.x_max) - float(safe_rect.x_min)),
        max(1.0, float(safe_rect.y_max) - float(safe_rect.y_min)),
    )


def _auto_tooltip_width(
    app,
    title: str,
    body_lines: tuple[str, ...],
    padding_x: float,
    safe_rect: Any | None = None,
) -> float:
    natural_width = _measure_tooltip_text_width(app, title, body_lines) + padding_x * 2.0
    max_width = natural_width
    screen_width = float(getattr(app, "screen_width", 0.0) or 0.0)
    if screen_width > 0.0:
        max_width = min(
            max_width,
            max(1.0, screen_width - _AUTO_TOOLTIP_SCREEN_MARGIN),
        )
    safe_size = _safe_rect_size(safe_rect)
    if safe_size is not None:
        max_width = min(max_width, safe_size[0])
    return max(1.0, min(natural_width, max_width))


def _measure_tooltip_height(
    app,
    title: str,
    body_lines: tuple[str, ...],
    width: float,
    padding: tuple[float, float],
) -> float:
    """Measure the same title and wrapped body that ``draw_text_tooltip`` draws."""
    content_width = max(1.0, float(width) - float(padding[0]) * 2.0)
    app.font_manager.push_h1_font(24)
    try:
        title_height = max(1.0, float(imgui.calc_text_size(title)[1]))
    finally:
        app.font_manager.pop_font()

    body_height = 0.0
    if body_lines:
        app.font_manager.push_h5_font(24)
        try:
            body_height = sum(
                max(
                    1.0,
                    float(imgui.calc_text_size(line, False, content_width)[1]),
                )
                for line in body_lines
            )
        finally:
            app.font_manager.pop_font()

    item_count = 1 + len(body_lines)
    get_style = getattr(imgui, "get_style", None)
    style = get_style() if callable(get_style) else None
    item_spacing = getattr(style, "item_spacing", (0.0, 0.0))
    spacing_y = max(0.0, float(item_spacing[1])) * max(0, item_count - 1)
    return title_height + body_height + spacing_y + float(padding[1]) * 2.0


def _draw_text_tooltip_now(
    app,
    title: str,
    tips: Iterable[str] = (),
    *,
    width: float | None = None,
    auto_width: bool = True,
    anchor: HoverRect | tuple[tuple[float, float], tuple[float, float]] | None = None,
    safe_rect: Any | None = None,
    preferred: str = "BELOW",
    align: str = "CENTER",
    gap: float = HOVER_GAP,
    estimated_height: float | None = None,
    hover_key: str | None = None,
    hover_delay_ms: float = 0.0,
    hovered: bool = True,
) -> bool:
    """Draw the shared themed tooltip used for text-only hover help."""
    title_text = str(title or "")
    tip_values = (tips,) if isinstance(tips, str) else tips
    body_lines = tuple(str(tip) for tip in tip_values if tip)
    if not title_text:
        if not body_lines:
            return False
        title_text, body_lines = body_lines[0], body_lines[1:]

    theme = get_theme()
    if anchor is not None and safe_rect is None:
        screen_width = float(getattr(app, "screen_width", 0.0) or 0.0)
        screen_height = float(getattr(app, "screen_height", 0.0) or 0.0)
        screen_scale = float(getattr(app, "screen_scale", 1.0) or 1.0)
        if screen_width > 0.0 and screen_height > 0.0:
            from .window_bounds import get_viewport_safe_rect

            safe_rect = get_viewport_safe_rect(
                screen_width,
                screen_height,
                screen_scale,
                area_origin=False,
            )
    if width is None and auto_width:
        width = _auto_tooltip_width(
            app,
            title_text,
            body_lines,
            float(theme.spacing.window_padding[0]),
            safe_rect,
        )
    needs_hover_geometry = hover_key is not None or (
        anchor is not None and safe_rect is not None
    )
    if needs_hover_geometry:
        overlay_width = width or _auto_tooltip_width(
            app,
            title_text,
            body_lines,
            float(theme.spacing.window_padding[0]),
            safe_rect,
        )
        safe_size = _safe_rect_size(safe_rect)
        if safe_size is not None:
            overlay_width = min(float(overlay_width), safe_size[0])
        overlay_height = _measure_tooltip_height(
            app,
            title_text,
            body_lines,
            overlay_width,
            theme.spacing.window_padding,
        )
        if estimated_height is not None:
            overlay_height = max(overlay_height, float(estimated_height))
    if hover_key is not None:
        if not prepare_hover_window(
            app,
            anchor=anchor,
            overlay_size=(overlay_width, overlay_height),
            safe_rect=safe_rect,
            hover_key=hover_key,
            hovered=hovered,
            hover_delay_ms=hover_delay_ms,
            preferred=preferred,
            align=align,
            gap=gap,
        ):
            return False
    elif anchor is not None and safe_rect is not None:
        pos, _ = place_hover_overlay(
            anchor,
            (overlay_width, overlay_height),
            safe_rect,
            preferred=preferred,
            align=align,
            gap=gap,
        )
        imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
    window_width = overlay_width if needs_hover_geometry else width
    if window_width is not None:
        imgui.set_next_window_size((window_width, 0.0))

    imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.window)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.window_padding)
    imgui.begin_tooltip()

    app.font_manager.push_h1_font(24)
    if window_width is None:
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.accent)
        imgui.text(title_text)
        imgui.pop_style_color()
    else:
        # Use the same fixed-height row as placement so long user text cannot
        # resize the Tooltip after its position is chosen.
        content_width = max(
            1.0,
            float(window_width) - float(theme.spacing.window_padding[0]) * 2.0,
        )
        title_height = max(1.0, float(imgui.calc_text_size(title_text)[1]))
        title_min = imgui.get_cursor_screen_pos()
        title_max = (
            title_min[0] + content_width,
            title_min[1] + title_height,
        )
        imgui.dummy((content_width, title_height))
        rendered_title = _ellipsize_tooltip_title(title_text, content_width)
        if rendered_title:
            text_size = imgui.calc_text_size(rendered_title)
            imgui.push_clip_rect(title_min, title_max, True)
            imgui.get_window_draw_list().add_text(
                (title_min[0], title_min[1] + (title_height - text_size[1]) * 0.5),
                imgui.get_color_u32(theme.palette.accent),
                rendered_title,
            )
            imgui.pop_clip_rect()
    app.font_manager.pop_font()

    if body_lines:
        app.font_manager.push_h5_font(24)
        for line in body_lines:
            imgui.text_wrapped(line)
        app.font_manager.pop_font()

    imgui.end_tooltip()
    imgui.pop_style_var(2)
    return True


def draw_text_tooltip(
    app,
    title: str,
    tips: Iterable[str] = (),
    *,
    width: float | None = None,
    auto_width: bool = True,
    anchor: HoverRect | tuple[tuple[float, float], tuple[float, float]] | None = None,
    safe_rect: Any | None = None,
    preferred: str = "BELOW",
    align: str = "CENTER",
    gap: float = HOVER_GAP,
    estimated_height: float | None = None,
    hover_key: str | None = None,
    hover_delay_ms: float = 0.0,
    hovered: bool = True,
    priority: HoverPriority = HoverPriority.CONTROL_HELP,
) -> bool:
    """Queue one text Hover in a Studio frame, or render immediately outside it."""
    tip_values = (tips,) if isinstance(tips, str) else tuple(tips)
    manager = current_overlay_manager()
    if manager is None:
        return _draw_text_tooltip_now(
            app,
            title,
            tip_values,
            width=width,
            auto_width=auto_width,
            anchor=anchor,
            safe_rect=safe_rect,
            preferred=preferred,
            align=align,
            gap=gap,
            estimated_height=estimated_height,
            hover_key=hover_key,
            hover_delay_ms=hover_delay_ms,
            hovered=hovered,
        )
    if not hovered:
        if hover_key is not None:
            clear_hover_delay(app, hover_key)
        return False

    manager.request_hover(
        lambda: _draw_text_tooltip_now(
            app,
            title,
            tip_values,
            width=width,
            auto_width=auto_width,
            anchor=anchor,
            safe_rect=safe_rect,
            preferred=preferred,
            align=align,
            gap=gap,
            estimated_height=estimated_height,
            hover_key=hover_key,
            hover_delay_ms=hover_delay_ms,
            hovered=True,
        ),
        priority=priority,
        reject=(
            (lambda: clear_hover_delay(app, hover_key))
            if hover_key is not None
            else None
        ),
    )
    return True


def request_item_tooltip(
    text: str,
    *,
    priority: HoverPriority = HoverPriority.CONTROL_HELP,
    max_width: float | None = None,
    anchor: HoverRect | tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> bool:
    """Queue one themed text Hover for the item checked by the caller.

    The first line is the title and further lines wrap under it. Without
    ``max_width`` the Hover is as wide as its longest line, up to the screen;
    with it, a long explanation wraps at that width instead, while the title,
    which never wraps, still widens the Hover to show it whole. ``anchor``
    places the Hover below that rectangle inside the safe viewport, clear of
    Blender's toolbars, instead of at the pointer.
    """
    value = str(text)
    if not value:
        return False
    manager = current_frame_overlay_manager()
    if manager is None:
        imgui.set_tooltip(value)
        return True
    lines = value.splitlines()
    title = lines[0]
    tips = tuple(lines[1:])

    def draw() -> bool:
        width = None
        if max_width is not None:
            padding = float(get_theme().spacing.window_padding[0])
            width = max(min(float(max_width), _auto_tooltip_width(manager.app, title, tips, padding)),
                        _auto_tooltip_width(manager.app, title, (), padding))
        return _draw_text_tooltip_now(manager.app, title, tips, width=width, anchor=anchor)

    manager.request_hover(draw, priority=priority)
    return True


def request_custom_hover(
    draw: Callable[[], None],
    *,
    priority: HoverPriority = HoverPriority.CONTENT_PREVIEW,
    reject: Callable[[], None] | None = None,
    select: Callable[[], None] | None = None,
) -> bool:
    """Queue a self-contained custom Hover renderer."""
    manager = current_overlay_manager()
    if manager is None:
        if select is not None:
            select()
        draw()
        return True
    manager.request_hover(
        draw,
        priority=priority,
        reject=reject,
        select=select,
    )
    return True


def draw_item_tooltip(
    app,
    title: str,
    tips: Iterable[str] = (),
    *,
    hover_key: str,
    preferred: str = "BELOW",
    align: str = "CENTER",
    gap: float = HOVER_GAP,
    hover_delay_ms: float = 0.0,
    area_origin: bool = False,
    auto_width: bool = True,
) -> bool:
    """Draw one shared tooltip for the ImGui item submitted immediately before it."""
    hovered = imgui.is_item_hovered()
    if not hovered:
        clear_hover_delay(app, hover_key)
        return False
    anchor = HoverRect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
    screen_width = float(getattr(app, "screen_width", 0.0) or 0.0)
    screen_height = float(getattr(app, "screen_height", 0.0) or 0.0)
    screen_scale = float(getattr(app, "screen_scale", 1.0) or 1.0)
    safe_rect = None
    if screen_width > 0.0 and screen_height > 0.0:
        from .window_bounds import get_viewport_safe_rect

        safe_rect = get_viewport_safe_rect(
            screen_width,
            screen_height,
            screen_scale,
            area_origin=area_origin,
        )
    return draw_text_tooltip(
        app,
        title,
        tips,
        auto_width=auto_width,
        anchor=anchor,
        safe_rect=safe_rect,
        preferred=preferred,
        align=align,
        gap=gap,
        hover_key=hover_key,
        hover_delay_ms=hover_delay_ms,
        hovered=hovered,
    )
