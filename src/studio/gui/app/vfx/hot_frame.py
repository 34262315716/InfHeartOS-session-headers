"""「热门」外框特效(fragfx): 细描边轨道 + 沿边框巡游的光束 + 偶发的斜向光泽扫过。

参照当前产品界面的 border beam 惯例(1~2px 暗轨道上一段短亮光束匀速绕行,
4s 一圈, 不呼吸不闪烁)与游戏商店 HOT 卡的做法(每隔几秒一道柔和的斜向
高光扫过卡面)。

三层颜色全部由主题语义调色板派生(见 ``frame_rgb``): 压暗的 accent 轨道、
向文字色提亮的 accent_hovered 光束、近乎文字色的扫光。换主题时随主题换色,
模块内不写死色值。只组合预设并经 ``emit`` 入 draw list, 不做布局。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fragfx import effects as fxe

from .vfx import emit

if TYPE_CHECKING:
    from slimgui import imgui

    from ..themes.base import Color, Palette

Point = tuple[float, float]
Rgb = tuple[float, float, float]

BEAM_LOOP_SECONDS = 3.6  # 光束绕行一圈
SWEEP_PERIOD_SECONDS = 5.0  # 光泽扫过的间隔
SWEEP_DURATION_SECONDS = 0.8  # 单次扫过时长
_SWEEP_ANGLE = -0.35  # 弧度, 约 -20°, 自左下向右上

# 主题派生配方: 轨道停在"暗轨"档位, 光束要一段柔和的亮核, 扫光是近乎无色的光泽。
_TRACK_BG_MIX = 0.25  # 轨道 = accent 掺底色
_BEAM_TEXT_MIX = 0.45  # 光束 = accent_hovered 掺文字色
_SWEEP_TEXT_MIX = 0.85  # 扫光 = accent_hovered 掺文字色(几乎全白)


def _mix(first: Color, second: Color, amount: float) -> Rgb:
    """把 ``first`` 的 RGB 按 ``amount`` 线性插值到 ``second``; alpha 由调用方决定。"""
    return (
        first[0] + (second[0] - first[0]) * amount,
        first[1] + (second[1] - first[1]) * amount,
        first[2] + (second[2] - first[2]) * amount,
    )


def frame_rgb(palette: Palette) -> tuple[Rgb, Rgb, Rgb]:
    """(轨道, 光束, 扫光) 三层 RGB, 按主题语义调色板派生。

    纯函数, 不做记忆化: 调色板已由调用方经 ``get_theme()`` 解析好, 这里只剩
    三次通道插值, 比按调色板做缓存的键计算还便宜, 因此不需要模块级状态。
    """
    return (
        _mix(palette.accent, palette.bg_base, _TRACK_BG_MIX),
        _mix(palette.accent_hovered, palette.text, _BEAM_TEXT_MIX),
        _mix(palette.accent_hovered, palette.text, _SWEEP_TEXT_MIX),
    )


def beam_progress(now: float) -> float:
    """光束在边框路径上的归一化位置。"""
    return (now / BEAM_LOOP_SECONDS) % 1.0


def sweep_progress(now: float) -> float | None:
    """处于扫过窗口内时返回 0..1 进度, 否则 None(此时不绘制扫光)。"""
    phase = now % SWEEP_PERIOD_SECONDS
    if phase >= SWEEP_DURATION_SECONDS:
        return None
    return phase / SWEEP_DURATION_SECONDS


def emit_hot_frame(
    draw_list: "imgui.DrawList",
    p_min: Point,
    p_max: Point,
    *,
    palette: Palette,
    rounding: float,
    now: float,
    intensity: float = 1.0,
) -> None:
    """在 ``p_min..p_max`` 上绘制热门外框; 取 ``palette`` 的主题色, ``intensity`` 缩放亮度。"""
    track_rgb, beam_rgb, sweep_rgb = frame_rgb(palette)
    emit(
        draw_list,
        fxe.rounded_rect_border_glow(
            p_min,
            p_max,
            rounding=rounding,
            width=1.0,
            spread=2.5,
            intensity=0.16 * intensity,
            color=(*track_rgb, 1.0),
        ),
    )
    emit(
        draw_list,
        fxe.rounded_rect_glint(
            p_min,
            p_max,
            rounding=rounding,
            progress=beam_progress(now),
            width=2.2,
            length=0.18,
            color=(*beam_rgb, intensity),
            softness=1.3,
            inset=0.0,
        ),
    )
    sweep = sweep_progress(now)
    if sweep is None:
        return
    # 扫过用 sin 包络淡入淡出, 避免在窗口两端硬切。
    envelope = math.sin(sweep * math.pi)
    emit(
        draw_list,
        fxe.shimmer_band(
            p_min,
            p_max,
            rounding=rounding,
            progress=sweep,
            width=0.22,
            intensity=0.28 * envelope * intensity,
            angle=_SWEEP_ANGLE,
            color=(*sweep_rgb, 1.0),
        ),
    )
