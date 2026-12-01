from __future__ import annotations

from typing import TYPE_CHECKING

from .app.renderer import imgui
from .app.themes import get_theme

if TYPE_CHECKING:
    from .app.themes.base import Theme
    from .app.themes.scheme import Color


def draw_window_drag_handle(
    identifier: str,
    size: tuple[float, float],
) -> tuple[bool, tuple[float, float]]:
    """Draw the standard custom-window title drag target.

    Custom Studio floating windows own their movement rather than relying on
    ImGui's native window dragging.  Call this from the visible header row and
    apply the returned delta to the window's stored position.
    """
    imgui.invisible_button(identifier, size)
    hovered = imgui.is_item_hovered()
    active = imgui.is_item_active()
    if hovered or active:
        cursor = getattr(imgui.MouseCursor, "RESIZE_ALL", None)
        if cursor is not None:
            imgui.set_mouse_cursor(cursor)
    if not active or not imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
        return hovered, (0.0, 0.0)
    delta = getattr(imgui.get_io(), "mouse_delta", (0.0, 0.0))
    return hovered, (float(delta[0]), float(delta[1]))


def draw_window_resize_handles(
    identifier_prefix: str,
    on_drag,
    *,
    handle: float = 12.0,
) -> None:
    """Draw the standard custom edge/corner resize targets for a window."""
    entry_cursor = imgui.get_cursor_screen_pos()
    wp = imgui.get_window_pos()
    ww, wh = imgui.get_window_size()
    io = imgui.get_io()
    edge_h = max(1.0, wh - handle * 2.0)
    edge_w = max(1.0, ww - handle * 2.0)
    highlights = {"left": False, "right": False, "top": False, "bottom": False}
    highlight_active = False

    def draw_handle(name, pos, size, cursor, edges):
        nonlocal highlight_active
        imgui.set_cursor_screen_pos(pos)
        imgui.invisible_button(f"{identifier_prefix}{name}", size)
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        if hovered or active:
            imgui.set_mouse_cursor(cursor)
            for edge in edges:
                highlights[edge] = True
            highlight_active = highlight_active or active
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
            delta = getattr(io, "mouse_delta", (0.0, 0.0))
            on_drag(
                (float(delta[0]), float(delta[1])),
                edges,
            )

    draw_handle(
        "ResizeL",
        (wp[0], wp[1] + handle),
        (handle, edge_h),
        imgui.MouseCursor.RESIZE_EW,
        ("left",),
    )
    draw_handle(
        "ResizeR",
        (wp[0] + ww - handle, wp[1] + handle),
        (handle, edge_h),
        imgui.MouseCursor.RESIZE_EW,
        ("right",),
    )
    draw_handle(
        "ResizeT",
        (wp[0] + handle, wp[1]),
        (edge_w, handle),
        imgui.MouseCursor.RESIZE_NS,
        ("top",),
    )
    draw_handle(
        "ResizeB",
        (wp[0] + handle, wp[1] + wh - handle),
        (edge_w, handle),
        imgui.MouseCursor.RESIZE_NS,
        ("bottom",),
    )
    for suffix, pos, cursor, x_edge, y_edge in (
        (
            "TL",
            (wp[0], wp[1]),
            imgui.MouseCursor.RESIZE_NWSE,
            "left",
            "top",
        ),
        (
            "TR",
            (wp[0] + ww - handle, wp[1]),
            imgui.MouseCursor.RESIZE_NESW,
            "right",
            "top",
        ),
        (
            "BL",
            (wp[0], wp[1] + wh - handle),
            imgui.MouseCursor.RESIZE_NESW,
            "left",
            "bottom",
        ),
        (
            "BR",
            (wp[0] + ww - handle, wp[1] + wh - handle),
            imgui.MouseCursor.RESIZE_NWSE,
            "right",
            "bottom",
        ),
    ):
        draw_handle(
            f"Resize{suffix}",
            pos,
            (handle, handle),
            cursor,
            (x_edge, y_edge),
        )

    if any(highlights.values()):
        draw_resize_edge_highlights(
            imgui.get_window_draw_list(),
            wp,
            ww,
            wh,
            active=highlight_active,
            **highlights,
        )
    imgui.set_cursor_screen_pos(entry_cursor)


def resize_accent_gradient(*, active: bool) -> tuple[int, int]:
    theme = get_theme()
    accent = theme.palette.accent_active if active else theme.palette.accent_hovered
    r, g, b, _ = accent
    transparent = imgui.get_color_u32((r, g, b, 0.0))
    return transparent, imgui.get_color_u32(accent)


def draw_gradient_bar_h(
    dl,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    col_transparent: int,
    col_strong: int,
) -> None:
    if x1 <= x0:
        return
    mid_x = (x0 + x1) * 0.5
    dl.add_rect_filled_multi_color(
        (x0, y0), (mid_x, y1), col_transparent, col_strong, col_strong, col_transparent,
    )
    dl.add_rect_filled_multi_color(
        (mid_x, y0), (x1, y1), col_strong, col_transparent, col_transparent, col_strong,
    )


def draw_gradient_bar_v(
    dl,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    col_transparent: int,
    col_strong: int,
) -> None:
    if y1 <= y0:
        return
    mid_y = (y0 + y1) * 0.5
    dl.add_rect_filled_multi_color(
        (x0, y0), (x1, mid_y), col_transparent, col_transparent, col_strong, col_strong,
    )
    dl.add_rect_filled_multi_color(
        (x0, mid_y), (x1, y1), col_strong, col_strong, col_transparent, col_transparent,
    )


_grip_colors_cache: tuple[Theme, Color, Color, Color] | None = None


def _grip_colors() -> tuple[Color, Color, Color]:
    """Idle pill, hovered accent and active accent of the current theme."""
    global _grip_colors_cache
    theme = get_theme()
    cached = _grip_colors_cache
    if cached is not None and cached[0] is theme:
        return cached[1], cached[2], cached[3]
    palette = theme.palette
    _grip_colors_cache = (theme, palette.text_disabled, palette.accent_hovered, palette.accent_active)
    return palette.text_disabled, palette.accent_hovered, palette.accent_active


def draw_splitter_grip(
    dl: imgui.DrawList,
    rect: tuple[float, float, float, float],
    *,
    vertical: bool,
    hovered: bool,
    active: bool,
    unit: float = 1.0,
    handle: bool = True,
    edge: float = 0.5,
) -> None:
    """The shared panel splitter grip: a quiet pill that lights up as an accent bar.

    ``vertical`` splitters divide columns (drag left/right); horizontal ones
    divide rows (drag up/down). The same renderer serves every docked splitter.
    ``handle=False`` is the edge variant: nothing at rest, and the accent bar
    hugs the panel edge at ``edge`` (0 = leading side, 1 = trailing side).
    """
    x, y, w, h = rect
    if w <= 0.0 or h <= 0.0:
        return
    idle, hover, pressed = _grip_colors()
    cx, cy = x + w * 0.5, y + h * 0.5
    if not handle and (hovered or active):
        accent = pressed if active else hover
        transparent = imgui.get_color_u32((accent[0], accent[1], accent[2], 0.0))
        strong = imgui.get_color_u32(accent)
        bar = 2.0 * unit
        if vertical:
            bx = x + min(max(0.0, w * edge - bar * 0.5), w - bar)
            draw_gradient_bar_v(dl, bx, y, bx + bar, y + h, transparent, strong)
        else:
            by = y + min(max(0.0, h * edge - bar * 0.5), h - bar)
            draw_gradient_bar_h(dl, x, by, x + w, by + bar, transparent, strong)
        return
    if not handle:
        return
    if hovered or active:
        accent = pressed if active else hover
        transparent = imgui.get_color_u32((accent[0], accent[1], accent[2], 0.0))
        strong = imgui.get_color_u32(accent)
        bar = 2.0 * unit
        if vertical:
            draw_gradient_bar_v(dl, cx - bar * 0.5, y, cx + bar * 0.5, y + h, transparent, strong)
        else:
            draw_gradient_bar_h(dl, x, cy - bar * 0.5, x + w, cy + bar * 0.5, transparent, strong)
        color = strong
    else:
        color = imgui.get_color_u32(idle)
    thickness = 3.0 * unit
    length = min(28.0 * unit, (h if vertical else w) * 0.5)
    if vertical:
        lo, hi = (cx - thickness * 0.5, cy - length * 0.5), (cx + thickness * 0.5, cy + length * 0.5)
    else:
        lo, hi = (cx - length * 0.5, cy - thickness * 0.5), (cx + length * 0.5, cy + thickness * 0.5)
    dl.add_rect_filled(lo, hi, color, thickness * 0.5)


def splitter_grip(
    identifier: str,
    rect: tuple[float, float, float, float],
    *,
    vertical: bool,
    unit: float = 1.0,
    handle: bool = True,
    edge: float = 0.5,
) -> tuple[bool, bool]:
    """Submit a splitter's hit target and draw its grip; returns ``(active, deactivated)``."""
    imgui.set_cursor_screen_pos(rect[:2])
    imgui.invisible_button(identifier, (max(1.0, rect[2]), max(1.0, rect[3])))
    hovered = imgui.is_item_hovered()
    active = imgui.is_item_active()
    if hovered or active:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW if vertical else imgui.MouseCursor.RESIZE_NS)
    draw_splitter_grip(imgui.get_window_draw_list(), rect, vertical=vertical,
                       hovered=hovered, active=active, unit=unit, handle=handle, edge=edge)
    return active, imgui.is_item_deactivated()


def draw_resize_edge_highlights(
    dl,
    wp: tuple[float, float],
    ww: float,
    wh: float,
    *,
    left: bool = False,
    right: bool = False,
    top: bool = False,
    bottom: bool = False,
    active: bool = False,
    bar: float = 6.0,
) -> None:
    col_transparent, col_strong = resize_accent_gradient(active=active)
    theme = get_theme()
    corner_r = min(theme.radius.window, ww * 0.5, wh * 0.5)
    x0, y0 = wp[0], wp[1]
    x1, y1 = wp[0] + ww, wp[1] + wh
    hx0, hx1 = x0 + corner_r, x1 - corner_r
    vy0, vy1 = y0 + corner_r, y1 - corner_r

    if top and hx1 > hx0:
        draw_gradient_bar_h(dl, hx0, y0, hx1, y0 + bar, col_transparent, col_strong)
    if bottom and hx1 > hx0:
        draw_gradient_bar_h(dl, hx0, y1 - bar, hx1, y1, col_transparent, col_strong)
    if left and vy1 > vy0:
        draw_gradient_bar_v(dl, x0, vy0, x0 + bar, vy1, col_transparent, col_strong)
    if right and vy1 > vy0:
        draw_gradient_bar_v(dl, x1 - bar, vy0, x1, vy1, col_transparent, col_strong)
