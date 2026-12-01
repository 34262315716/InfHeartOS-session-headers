"""Hover 缩放动画：hover / active 时平滑放大，供滑条 thumb、图标等复用。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .app.renderer import imgui

DEFAULT_HOVER_SCALE = 1.1
DEFAULT_SCALE_RAMP = 12.0


@dataclass
class HoverScaleAnim:
    """单控件 hover 缩放状态。"""

    scale: float = 1.0

    def update(
        self,
        hovered: bool,
        *,
        hover_scale: float = DEFAULT_HOVER_SCALE,
        ramp: float = DEFAULT_SCALE_RAMP,
        dt: float | None = None,
    ) -> float:
        if dt is None:
            dt = max(imgui.get_io().delta_time, 0.0)
        target = hover_scale if hovered else 1.0
        self.scale += (target - self.scale) * min(1.0, ramp * dt)
        return self.scale


@dataclass
class HoverScaleGroup:
    """按 state_id 管理多路 hover 缩放动画。"""

    _states: dict[str, HoverScaleAnim] = field(default_factory=dict)

    def update(
        self,
        state_id: str,
        hovered: bool,
        *,
        hover_scale: float = DEFAULT_HOVER_SCALE,
        ramp: float = DEFAULT_SCALE_RAMP,
        dt: float | None = None,
    ) -> float:
        anim = self._states.setdefault(state_id, HoverScaleAnim())
        return anim.update(hovered, hover_scale=hover_scale, ramp=ramp, dt=dt)


def scale_value(base: float, scale: float) -> float:
    return base * scale


def hover_mix_from_scale(scale: float, hover_scale: float = DEFAULT_HOVER_SCALE) -> float:
    """由缩放动画进度得到 0~1 混合系数，用于灰度→彩色交叉淡入。"""
    if hover_scale <= 1.0 + 1e-6:
        return 1.0 if scale > 1.0 else 0.0
    return max(0.0, min(1.0, (scale - 1.0) / (hover_scale - 1.0)))


def lerp_rgba(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    t: float,
) -> tuple[float, float, float, float]:
    t = max(0.0, min(1.0, t))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    )


def center_scaled_rect(
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    scale: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """以矩形中心为原点等比缩放。"""
    cx = (pmin[0] + pmax[0]) * 0.5
    cy = (pmin[1] + pmax[1]) * 0.5
    w = max(pmax[0] - pmin[0], 0.0) * scale
    h = max(pmax[1] - pmin[1], 0.0) * scale
    return ((cx - w * 0.5, cy - h * 0.5), (cx + w * 0.5, cy + h * 0.5))


def hover_uv_range(scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """在固定圆角矩形内通过 UV 缩放实现 hover 放大，避免几何放大后被矩形 clip 切掉圆角。"""
    if abs(scale - 1.0) < 1e-4:
        return (0.0, 0.0), (1.0, 1.0)
    half = 0.5 / scale
    return (0.5 - half, 0.5 - half), (0.5 + half, 0.5 + half)


def draw_image_rounded_hover_scale(
    dl,
    tex_id: int,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    rounding: float,
    scale: float,
    *,
    clip: bool = True,
) -> None:
    """在 bounds 内居中绘制 hover 缩放后的圆角图片。"""
    if clip:
        imgui.push_clip_rect(pmin, pmax, True)
    uv0, uv1 = hover_uv_range(scale)
    dl.add_image_rounded(
        tex_id,
        pmin,
        pmax,
        uv0,
        uv1,
        0xFFFFFFFF,
        rounding,
    )
    if clip:
        imgui.pop_clip_rect()


def draw_image_rounded_hover_crossfade(
    dl,
    gray_tex_id: int,
    color_tex_id: int,
    pmin: tuple[float, float],
    pmax: tuple[float, float],
    rounding: float,
    scale: float,
    mix: float,
    *,
    clip: bool = True,
    rounding_corners: int | None = None,
) -> None:
    """灰度底图 + 彩色叠层（mix 0~1），与 hover 缩放同步交叉淡入。"""
    corners = (
        rounding_corners
        if rounding_corners is not None
        else imgui.DrawFlags.ROUND_CORNERS_ALL
    )
    if clip:
        imgui.push_clip_rect(pmin, pmax, True)
    uv0, uv1 = hover_uv_range(scale)
    dl.add_image_rounded(
        gray_tex_id, pmin, pmax, uv0, uv1, 0xFFFFFFFF, rounding, corners
    )
    if mix > 1e-3:
        tint = imgui.get_color_u32((1.0, 1.0, 1.0, mix))
        dl.add_image_rounded(
            color_tex_id, pmin, pmax, uv0, uv1, tint, rounding, corners
        )
    if clip:
        imgui.pop_clip_rect()
