"""Reference-matched viewport role, talent, and command visuals."""

from __future__ import annotations

import ctypes
import math
import time

import numpy as np

from slimgui import imgui

from ...gui.app.themes import get_theme
from ...gui.paint import draw_centered_icon, draw_smooth_rect_filled, draw_smooth_rect_fills
from ...gui.texture import TexturePool


_REFERENCE_BORDER = (48.0 / 255.0, 48.0 / 255.0, 48.0 / 255.0, 1.0)
_REFERENCE_TEXT = (166.0 / 255.0, 166.0 / 255.0, 166.0 / 255.0, 1.0)
_ROLE_BLUE_LEFT = (42.0 / 255.0, 130.0 / 255.0, 228.0 / 255.0, 1.0)
_ROLE_BLUE_RIGHT = (74.0 / 255.0, 158.0 / 255.0, 255.0 / 255.0, 1.0)
_AVATAR_RING_FALLBACK = (_ROLE_BLUE_LEFT, _ROLE_BLUE_RIGHT)
_AVATAR_RING_COLORS: dict[str, tuple[tuple[float, float, float, float], tuple[float, float, float, float]]] = {}
_TINTED_COMMAND_TEXTURES: dict[str, int] = {}
_CACHED_THEME = None
_CACHED_THEME_VISUAL_COLORS: dict[str, tuple[float, float, float, float]] | None = None
_ANNULUS_VERTEX_DTYPE = np.dtype([
    ("pos", "<f4", (2,)), ("uv", "<f4", (2,)), ("col", "<u4"),
])


def _clamp_color(values) -> tuple[float, float, float, float]:
    return tuple(float(max(0.0, min(1.0, value))) for value in (*values[:3], 1.0))


def _with_alpha(
    color: tuple[float, float, float, float],
    alpha: float,
) -> tuple[float, float, float, float]:
    """Keep a theme color's hue while applying a draw-state alpha."""
    return (*color[:3], max(0.0, min(1.0, float(alpha))))


def _theme_visual_colors(theme=None) -> dict[str, tuple[float, float, float, float]]:
    """Resolve slot colors at draw time so a theme switch is immediate.

    The old reference artwork used a single dark palette.  Geometry remains
    reference-matched, but all structural colors now come from the active
    Studio palette.  Portrait-derived rings intentionally remain independent
    of this mapping so role identity is still visible across themes.
    """
    global _CACHED_THEME, _CACHED_THEME_VISUAL_COLORS
    theme = get_theme() if theme is None else theme
    if theme is _CACHED_THEME and _CACHED_THEME_VISUAL_COLORS is not None:
        return _CACHED_THEME_VISUAL_COLORS
    palette = theme.palette
    # Keep the artwork fallback for third-party palettes that predate the
    # semantic text token; normal Studio themes always provide text_muted.
    legacy_text = (*_REFERENCE_TEXT[:3], _REFERENCE_TEXT[3])
    colors = {
        "outer": palette.bg_base,
        "surface": palette.surface,
        "surface_hovered": palette.surface_hovered,
        "surface_active": palette.surface_raised,
        "border": palette.border,
        "text": palette.text,
        "text_muted": getattr(palette, "text_muted", legacy_text),
        "accent": palette.accent,
        "accent_hovered": palette.accent_hovered,
        "accent_active": palette.accent_active,
        "warning": palette.warning,
    }
    _CACHED_THEME = theme
    _CACHED_THEME_VISUAL_COLORS = colors
    return colors


def _avatar_ring_colors(icon: str) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Extract two vivid ring colors from the role portrait once per icon."""
    cached = _AVATAR_RING_COLORS.get(icon)
    if cached is not None:
        return cached
    try:
        data = TexturePool.read_image_data(icon)
        pixels = np.asarray(data.pixels, dtype=np.float32)
        if not data.success or pixels.size == 0 or pixels.shape[-1] < 3:
            raise ValueError("portrait pixels unavailable")
        rows = pixels.reshape(-1, pixels.shape[-1])
        rgb = rows[:, :3]
        if float(np.nanmax(rgb)) > 1.5:
            rgb = rgb / 255.0
        alpha = rows[:, 3] if rows.shape[1] >= 4 else np.ones(len(rows), dtype=np.float32)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
        alpha = np.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0)
        chroma = rgb.max(axis=1) - rgb.min(axis=1)
        luminance = rgb.mean(axis=1)
        mask = (alpha > 0.35) & (luminance > 0.10) & (chroma > 0.06)
        if not np.any(mask):
            mask = alpha > 0.35
        selected = rgb[mask]
        weights = np.maximum(chroma[mask], 0.08) ** 1.5
        base = np.average(selected, axis=0, weights=weights)
        base = np.clip(base, 0.08, 0.92)
        # Keep the ring lively while reducing the light/dark spread.
        dark = _clamp_color(base * 0.86)
        bright = _clamp_color(np.minimum(1.0, base * 1.10 + 0.06))
        result = (dark, bright)
    except Exception:
        # Missing/custom portraits still follow the active theme instead of
        # falling back to the historical blue ring forever after a switch.
        try:
            colors = _theme_visual_colors()
            return colors["accent"], colors["accent_hovered"]
        except Exception:
            return _AVATAR_RING_FALLBACK
    _AVATAR_RING_COLORS[icon] = result
    return result


def _tinted_command_texture(icon: str) -> int | None:
    """Return a white-alpha copy so command artwork can use one exact tint."""
    cached = _TINTED_COMMAND_TEXTURES.get(icon)
    if cached is not None and TexturePool.get_tex(cached) is not None:
        return cached
    try:
        data = TexturePool.read_image_data(icon)
        pixels = np.asarray(data.pixels, dtype=np.float32)
        if not data.success or pixels.size == 0 or pixels.ndim != 3:
            raise ValueError("command icon pixels unavailable")
        if float(np.nanmax(pixels[..., :3])) > 1.5:
            pixels[..., :3] /= 255.0
        if pixels.shape[-1] >= 4:
            alpha = pixels[..., 3:4]
            if float(np.nanmax(alpha)) > 1.5:
                alpha = alpha / 255.0
        else:
            alpha = np.ones((*pixels.shape[:2], 1), dtype=np.float32)
        rgba = np.ones((*pixels.shape[:2], 4), dtype=np.float32)
        rgba[..., 3:4] = np.clip(alpha, 0.0, 1.0)
        import gpu

        buffer = gpu.types.Buffer("FLOAT", rgba.shape, rgba)
        texture = gpu.types.GPUTexture(
            (data.width, data.height),
            format="RGBA8",
            data=buffer,
        )
        apply_filter = getattr(TexturePool, "_apply_gpu_texture_filter", None)
        if apply_filter is not None:
            apply_filter(texture)
        texture_id = TexturePool.push_tex(texture)
        _TINTED_COMMAND_TEXTURES[icon] = texture_id
        return texture_id
    except Exception:
        return None


def _inset_rect(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    inset: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (pmin[0] + inset, pmin[1] + inset),
        (pmax[0] - inset, pmax[1] - inset),
    )


def _draw_reference_frame(
    dl,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    rounding: float,
    border_width: float,
    border_color: tuple[float, float, float, float] | None = None,
    fill_color: tuple[float, float, float, float] | None = None,
    outer_color: tuple[float, float, float, float] | None = None,
    colors: dict[str, tuple[float, float, float, float]] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Draw the artwork's three layers using the active theme palette."""
    colors = _theme_visual_colors() if colors is None else colors
    border_color = colors["border"] if border_color is None else border_color
    fill_color = colors["surface"] if fill_color is None else fill_color
    outer_color = colors["outer"] if outer_color is None else outer_color
    # Degenerate slot geometry is only reachable during a resize transition;
    # retain a native fallback so a zero-size frame never feeds invalid path
    # coordinates to the custom renderer.
    if pmax[0] <= pmin[0] or pmax[1] <= pmin[1]:
        dl.add_rect_filled(
            pmin,
            pmax,
            imgui.get_color_u32(fill_color),
            0.0,
        )
        return pmin, pmax
    middle_min, middle_max = _inset_rect(pmin, pmax, border_width)
    inner_min, inner_max = _inset_rect(pmin, pmax, border_width * 2.0)
    draw_smooth_rect_fills(dl, (
        (pmin, pmax, imgui.get_color_u32(outer_color), rounding),
        (middle_min, middle_max, imgui.get_color_u32(border_color), max(0.0, rounding - border_width)),
        (inner_min, inner_max, imgui.get_color_u32(fill_color), max(0.0, rounding - border_width * 2.0)),
    ))
    return inner_min, inner_max


def _mix(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
    amount: float,
) -> tuple[float, float, float, float]:
    return tuple(
        left[index] + (right[index] - left[index]) * amount
        for index in range(4)
    )


def _draw_list_buffer_value(dl, name: str) -> int | None:
    try:
        value = getattr(dl, name)
        return int(value() if callable(value) else value)
    except (AttributeError, TypeError, ValueError):
        return None


def _shade_annulus_vertices(
    dl,
    start: int,
    center: tuple[float, float],
    left_color: tuple[float, float, float, float],
    right_color: tuple[float, float, float, float],
    phase: float,
) -> bool:
    """Apply the original angular gradient to one native circle mesh."""
    vertex_count = _draw_list_buffer_value(dl, "vtx_buffer_size")
    vertex_address = _draw_list_buffer_value(dl, "vtx_buffer_data")
    vertex_size = int(getattr(imgui, "VERTEX_SIZE", 0))
    if (
        vertex_count is None
        or vertex_address is None
        or vertex_address <= 0
        or vertex_size != 20
        or vertex_count <= start
    ):
        return False

    raw_type = ctypes.c_ubyte * (vertex_count * vertex_size)
    raw = raw_type.from_address(vertex_address)
    vertices = np.frombuffer(
        raw,
        dtype=_ANNULUS_VERTEX_DTYPE,
        count=vertex_count,
    )
    target = vertices[start:vertex_count]
    positions = target["pos"]
    angles = np.arctan2(
        positions[:, 1] - center[1],
        positions[:, 0] - center[0],
    )
    amount = (np.cos(angles - phase * math.tau) + 1.0) * 0.5
    left = np.asarray(left_color, dtype=np.float32)
    right = np.asarray(right_color, dtype=np.float32)
    rgba = (right - left) * amount[:, None]
    # Reuse this owned temporary while keeping each operation and its order.
    # The draw-list memory and input colors remain untouched until final packing.
    np.add(left, rgba, out=rgba)
    rgba *= 255.0
    np.rint(rgba, out=rgba)
    np.clip(rgba, 0.0, 255.0, out=rgba)
    channels = rgba.astype(np.uint32)
    original_alpha = target["col"] >> np.uint32(24)
    alpha = (
        original_alpha * channels[:, 3] + np.uint32(127)
    ) // np.uint32(255)
    target["col"] = (
        channels[:, 0]
        | (channels[:, 1] << np.uint32(8))
        | (channels[:, 2] << np.uint32(16))
        | (alpha << np.uint32(24))
    )
    return True


def _draw_annulus(
    dl,
    center: tuple[float, float],
    outer_radius: float,
    inner_radius: float,
    left_color: tuple[float, float, float, float],
    right_color: tuple[float, float, float, float] | None = None,
    phase: float = 0.0,
    animated: bool = False,
) -> None:
    """Draw a circular ring with an optional moving color gradient."""
    right_color = right_color or left_color
    radius = (outer_radius + inner_radius) * 0.5
    thickness = max(1.0, outer_radius - inner_radius)
    segments = max(48, int(outer_radius * 1.1))
    if right_color == left_color:
        dl.add_circle(
            center,
            radius,
            imgui.get_color_u32(left_color),
            segments,
            thickness,
        )
        return

    start = _draw_list_buffer_value(dl, "vtx_buffer_size")
    vertex_address = _draw_list_buffer_value(dl, "vtx_buffer_data")
    if (
        start is not None
        and vertex_address is not None
        and vertex_address > 0
        and int(getattr(imgui, "VERTEX_SIZE", 0)) == 20
    ):
        dl.add_circle(center, radius, 0xFFFFFFFF, segments, thickness)
        if _shade_annulus_vertices(
            dl,
            start,
            center,
            left_color,
            right_color,
            phase if animated else 0.0,
        ):
            return
    for index in range(segments):
        a0 = math.tau * index / segments
        a1 = math.tau * (index + 1) / segments
        am = (a0 + a1) * 0.5
        gradient_angle = am - phase * math.tau if animated else am
        color = _mix(
            left_color,
            right_color,
            (math.cos(gradient_angle) + 1.0) * 0.5,
        )
        points = [
            (
                center[0] + math.cos(a0) * outer_radius,
                center[1] + math.sin(a0) * outer_radius,
            ),
            (
                center[0] + math.cos(a1) * outer_radius,
                center[1] + math.sin(a1) * outer_radius,
            ),
            (
                center[0] + math.cos(a1) * inner_radius,
                center[1] + math.sin(a1) * inner_radius,
            ),
            (
                center[0] + math.cos(a0) * inner_radius,
                center[1] + math.sin(a0) * inner_radius,
            ),
        ]
        dl.add_convex_poly_filled(points, imgui.get_color_u32(color))


def draw_command_slot_visual(
    dl,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    icon: str = "",
    number: str = "",
    hovered: bool = False,
    active: bool = False,
    empty: bool = False,
    invalid: bool = False,
    insert_mode: bool = False,
    theme=None,
) -> None:
    """Draw one 80 px artwork slot plus its 3 px black and gray rims."""
    del number, insert_mode
    theme = get_theme() if theme is None else theme
    colors = _theme_visual_colors(theme)
    height = pmax[1] - pmin[1]
    border_width = height * (3.0 / 86.0)
    rounding = min(height * 0.5, max(height * (16.0 / 86.0), theme.radius.control))
    if invalid:
        border = colors["warning"]
    elif hovered or active:
        border = colors["accent_hovered"] if hovered else colors["accent_active"]
    else:
        border = colors["border"]
    fill = (
        colors["surface_active"]
        if active
        else (colors["surface_hovered"] if hovered else colors["surface"])
    )
    inner_min, inner_max = _draw_reference_frame(
        dl,
        pmin,
        pmax,
        rounding=rounding,
        border_width=border_width,
        border_color=border,
        fill_color=fill,
        colors=colors,
    )
    # Empty reference slots are intentionally blank: no number or plus glyph.
    if not empty and icon:
        icon_d = height * (0.64 if hovered or active else 0.60)
        icon_id = None if invalid else _tinted_command_texture(icon)
        if icon_id is None:
            fallback_tint = (
                _with_alpha(colors["text"], 1.0 if hovered or active else 0.88)
                if invalid
                else _with_alpha(
                    colors["text"] if hovered or active else colors["text_muted"],
                    1.0 if hovered or active else 0.88,
                )
            )
            draw_centered_icon(
                dl,
                inner_min,
                inner_max,
                icon,
                (icon_d, icon_d),
                fallback_tint,
            )
        else:
            icon_x = inner_min[0] + ((inner_max[0] - inner_min[0]) - icon_d) * 0.5
            icon_y = inner_min[1] + ((inner_max[1] - inner_min[1]) - icon_d) * 0.5
            dl.add_image(
                icon_id,
                (icon_x, icon_y),
                (icon_x + icon_d, icon_y + icon_d),
                col=imgui.get_color_u32(
                    _with_alpha(
                        colors["text"] if hovered or active else colors["text_muted"],
                        1.0 if hovered or active else 0.88,
                    )
                ),
            )


def draw_role_slot_visual(
    dl,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    icon: str,
    status_icon: str = "",
    hovered: bool = False,
    active: bool = False,
    missing: bool = False,
    custom: bool = False,
    theme=None,
) -> None:
    """Draw the 154 px portrait and concentric ring stack from the artwork."""
    del custom
    colors = _theme_visual_colors(theme)
    size = min(pmax[0] - pmin[0], pmax[1] - pmin[1])
    scale = size / 154.0
    center = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5)
    ring_left, ring_right = _avatar_ring_colors(icon)
    animate_ring = hovered or active
    ring_phase = (time.perf_counter() * 0.22) % 1.0 if animate_ring else 0.0

    # The portrait stops at the inner radius. Rings are separate opaque
    # foreground layers, so a texture batch can never draw through them.
    dl.add_circle_filled(center, 77.0 * scale, imgui.get_color_u32(colors["outer"]), 96)
    portrait_min = (center[0] - 49.0 * scale, center[1] - 49.0 * scale)
    portrait_max = (center[0] + 49.0 * scale, center[1] + 49.0 * scale)
    dl.add_image_rounded(
        TexturePool.get_tex_id(icon),
        portrait_min,
        portrait_max,
        (0.0, 0.0),
        (1.0, 1.0),
        imgui.get_color_u32(
            (1.0, 1.0, 1.0, 0.98 if hovered or active else 0.94)
        ),
        49.0 * scale,
    )
    _draw_annulus(dl, center, 70.0 * scale, 64.0 * scale, colors["border"])
    _draw_annulus(
        dl,
        center,
        64.0 * scale,
        53.0 * scale,
        ring_left,
        ring_right,
        phase=ring_phase,
        animated=animate_ring,
    )
    _draw_annulus(
        dl,
        center,
        53.0 * scale,
        49.0 * scale,
        colors["warning"] if missing else colors["outer"],
    )

    if status_icon:
        badge_d = 22.0 * scale
        badge_center = (center[0] + 45.0 * scale, center[1] - 45.0 * scale)
        badge_min = (badge_center[0] - badge_d * 0.5, badge_center[1] - badge_d * 0.5)
        badge_max = (badge_center[0] + badge_d * 0.5, badge_center[1] + badge_d * 0.5)
        dl.add_circle_filled(
            badge_center,
            badge_d * 0.62,
            imgui.get_color_u32(colors["outer"]),
            24,
        )
        draw_centered_icon(
            dl,
            badge_min,
            badge_max,
            status_icon,
            (badge_d, badge_d),
            colors["text"],
        )


def draw_talent_slot_visual(
    dl,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    icon: str = "",
    number: str = "",
    label: str = "",
    font=None,
    font_size: float = 0.0,
    hovered: bool = False,
    active: bool = False,
    empty: bool = False,
    theme=None,
) -> None:
    """Draw the single circular talent entry shown in the reference artwork."""
    del icon, number, empty
    colors = _theme_visual_colors(theme)
    height = pmax[1] - pmin[1]
    border_width = height * (3.0 / 86.0)
    border = (
        colors["accent_hovered"] if hovered else colors["accent_active"]
        if active
        else colors["border"]
    )
    fill = (
        colors["surface_active"]
        if active
        else (colors["surface_hovered"] if hovered else colors["surface"])
    )
    _draw_reference_frame(
        dl,
        pmin,
        pmax,
        rounding=height * 0.5,
        border_width=border_width,
        border_color=border,
        fill_color=fill,
        colors=colors,
    )
    if not label:
        return

    pushed_font = font is not None and font_size > 0.0
    if pushed_font:
        imgui.push_font(font, font_size)
    text_size = imgui.calc_text_size(label)
    max_width = height * 0.72
    if pushed_font and text_size[0] > max_width:
        imgui.pop_font()
        font_size *= max_width / max(1.0, text_size[0])
        imgui.push_font(font, font_size)
        text_size = imgui.calc_text_size(label)
    text_pos = (
        (pmin[0] + pmax[0] - text_size[0]) * 0.5,
        (pmin[1] + pmax[1] - text_size[1]) * 0.5,
    )
    dl.add_text(
        text_pos,
        imgui.get_color_u32(colors["text"] if hovered or active else colors["text_muted"]),
        label,
    )
    if pushed_font:
        imgui.pop_font()


def draw_action_bar_backdrop(
    dl,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    *,
    identity: bool = False,
    theme=None,
) -> None:
    """Draw either the 242 x 106 identity pill or 916 x 106 command panel."""
    height = pmax[1] - pmin[1]
    theme = get_theme() if theme is None else theme
    colors = _theme_visual_colors(theme)
    # The identity plate is deliberately a pill. The command panel is a
    # surface and therefore follows the global semantic panel radius.
    rounding = height * 0.5 if identity else min(
        height * 0.5,
        max(height * (16.0 / 106.0), theme.radius.panel),
    )
    _draw_reference_frame(
        dl,
        pmin,
        pmax,
        rounding=rounding,
        border_width=height * (3.0 / 106.0),
        border_color=colors["border"],
        fill_color=colors["surface"],
        outer_color=colors["outer"],
        colors=colors,
    )
