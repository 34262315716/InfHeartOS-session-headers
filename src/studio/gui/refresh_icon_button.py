from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .app.renderer import imgui
from .app.style_scopes import push_button_style
from .app.themes import get_theme
from .app.themes.const import _TRANSPARENT
from .texture import TexturePool
from .widgets import CustomWidgets

if TYPE_CHECKING:
    from .app.themes.scheme import Color

_SPIN_RAD_PER_SEC = math.tau * 0.9
_HOVER_SCALE = 1.1
_SPIN_RAMP = 14.0
_DECEL = 10.0
_SCALE_RAMP = 12.0
_STOP_EPS = 0.02


@dataclass
class _AnimState:
    angle: float = 0.0
    spin_vel: float = 0.0
    scale: float = 1.0


_states: dict[str, _AnimState] = {}


def _update_anim(state: _AnimState, hovered: bool, dt: float) -> None:
    if hovered:
        state.spin_vel += (_SPIN_RAD_PER_SEC - state.spin_vel) * min(1.0, _SPIN_RAMP * dt)
        target_scale = _HOVER_SCALE
    else:
        state.spin_vel *= math.exp(-_DECEL * dt)
        if abs(state.spin_vel) < _STOP_EPS:
            state.spin_vel = 0.0
        target_scale = 1.0

    state.angle = (state.angle + state.spin_vel * dt) % math.tau
    state.scale += (target_scale - state.scale) * min(1.0, _SCALE_RAMP * dt)


def _draw_rotated_image(
    dl: imgui.DrawList,
    tex_id: int,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    angle: float,
    col: int,
) -> None:
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    corners = (
        (-half_w, -half_h),
        (half_w, -half_h),
        (half_w, half_h),
        (-half_w, half_h),
    )
    pts = []
    for x, y in corners:
        pts.append((cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a))
    dl.add_image_quad(
        tex_id,
        pts[0],
        pts[1],
        pts[2],
        pts[3],
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        col=col,
    )


def draw_refresh_icon_visual(
    state_id: str,
    icon_name: str,
    cx: float,
    cy: float,
    icon_size: float,
    *,
    hovered: bool,
    tint_col: Color | None = None,
) -> None:
    """仅绘制旋转刷新图标（无交互），hover 状态由调用方传入。"""
    dt = max(imgui.get_io().delta_time, 0.0)
    state = _states.setdefault(state_id, _AnimState())
    _update_anim(state, hovered, dt)

    tex_id = TexturePool.get_tex_id(icon_name)
    half_w = half_h = icon_size * state.scale * 0.5
    col = imgui.get_color_u32(tint_col) if tint_col is not None else 0xFFFFFFFF
    _draw_rotated_image(
        imgui.get_window_draw_list(),
        tex_id,
        cx,
        cy,
        half_w,
        half_h,
        state.angle,
        col,
    )


def draw_refresh_icon_button(
    btn_id: str,
    icon_name: str,
    size: tuple[float, float],
    *,
    tint_col: Color | None = None,
    sound_key: str | None = None,
    selected: bool = False,
    transparent: bool = False,
    icon_size: float | None = None,
    center_y: float | None = None,
) -> bool:
    """悬停时旋转并略放大；移出后转速缓停、缩放还原。"""
    theme = get_theme()
    scope = push_button_style(theme.controls.buttons.selected if selected else theme.controls.buttons.default)
    screen_pos = imgui.get_cursor_screen_pos()

    if transparent:
        imgui.push_style_color(imgui.Col.BUTTON, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, _TRANSPARENT)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, _TRANSPARENT)
    try:
        clicked = CustomWidgets.button(btn_id, size, sound_key=sound_key or icon_name)
    finally:
        if transparent:
            imgui.pop_style_color(3)
        scope.pop()

    hovered = imgui.is_item_hovered() or imgui.is_item_active()
    cx = screen_pos[0] + size[0] * 0.5
    cy = center_y if center_y is not None else screen_pos[1] + size[1] * 0.5

    if icon_size is not None:
        draw_refresh_icon_visual(
            btn_id,
            icon_name,
            cx,
            cy,
            icon_size,
            hovered=hovered,
            tint_col=tint_col,
        )
        return clicked

    dt = max(imgui.get_io().delta_time, 0.0)
    state = _states.setdefault(btn_id, _AnimState())
    _update_anim(state, hovered, dt)

    tex_id = TexturePool.get_tex_id(icon_name)
    tex = TexturePool.get_tex(tex_id)
    if tex is not None:
        scale = (size[1] / max(tex.height, 1)) * state.scale
        half_w = tex.width * scale * 0.5
        half_h = tex.height * scale * 0.5
    else:
        fp = imgui.get_style().frame_padding
        inner = min(max(1.0, size[0] - fp[1] * 2 - 2), max(1.0, size[1] - fp[1] * 2 - 2))
        half_w = half_h = inner * state.scale * 0.5

    col = imgui.get_color_u32(tint_col) if tint_col is not None else 0xFFFFFFFF
    _draw_rotated_image(
        imgui.get_window_draw_list(),
        tex_id,
        cx,
        cy,
        half_w,
        half_h,
        state.angle,
        col,
    )
    return clicked
