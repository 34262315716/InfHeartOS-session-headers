"""主题颜色积木与控件颜色结构。

通用积木: StateColor / Stroke / ControlColors。
控件层: Slider / Dropdown / EnumTile / Progress / Checkbox / TextInput / Window。
业务皮肤与 Theme 顶层组装见 base.py。
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
from functools import cached_property
from .const import _WHITE_OVERLAY

Color = tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# 通用积木
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateColor:
    """一个值的 4 状态集合。"""

    normal: Color
    hovered: Color
    _pressed: Color | None = field(repr=False)
    disabled: Color

    @cached_property
    def pressed(self) -> Color:
        if self._pressed is not None:
            return self._pressed
        color = self.hovered
        h, s, v = colorsys.rgb_to_hsv(color[0], color[1], color[2])
        r, g, b = colorsys.hsv_to_rgb(h, s, v * 0.8)
        return (r, g, b, color[3])


def state(
    normal: Color,
    hovered: Color | None = None,
    pressed: Color | None = None,
    disabled: Color | None = None,
) -> StateColor:
    """构造 StateColor,未给的 pressed 从 hovered 降低 20% 亮度派生。"""
    return StateColor(
        normal,
        hovered if hovered is not None else normal,
        pressed,
        disabled if disabled is not None else normal,
    )


@dataclass(frozen=True)
class Stroke:
    """描边,最多两层。两个都为 None 表示无描边。

    outer 为最外层,inner 为紧贴 outer 的第二层(无间隙)。
    thickness 为每环线宽(两环共用)。
    """

    outer: StateColor | Color | None = None
    inner: StateColor | Color | None = None
    thickness: float = 3.0

    @property
    def width(self) -> float:
        """这圈描边占用的总厚度(= 环数 × thickness),作为 content inset 预算的真源。"""
        ring_count = (self.outer is not None) + (self.inner is not None)
        return ring_count * self.thickness


@dataclass(frozen=True)
class ControlColors:
    """通用交互控件单元:背景 + 文字 + 描边。

    按钮、下拉框本体、下拉项、文本框等大多数控件都是它的实例。
    """

    fill: StateColor
    label: StateColor
    stroke: Stroke = field(default_factory=Stroke)


# ---------------------------------------------------------------------------
# 控件颜色结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SliderColors:
    track: StateColor  # 轨道
    grab: StateColor  # 手柄(与 track 分开)
    label: StateColor  # 数值文字
    stroke: Stroke = field(default_factory=Stroke)
    grab_stroke: Stroke = Stroke(outer=_WHITE_OVERLAY, thickness=5.0)


@dataclass(frozen=True)
class DropdownColors:
    box: ControlColors  # 本体(闭合框)
    popup_bg: Color  # 弹窗背景
    popup_stroke: Stroke  # 弹窗外描边(一般仅 outer)
    popup_item: ControlColors  # 弹窗项(就是按钮)
    popup_selected: Color  # 当前选中项(区别于 hover/press)


@dataclass(frozen=True)
class EnumTileColors:
    container_stroke: Stroke
    item: ControlColors
    selected_fill: Color
    selected_label: Color


@dataclass(frozen=True)
class ProgressColors:
    value: Color  # 当前值填充
    track: Color  # 背景轨道


@dataclass(frozen=True)
class CheckboxColors:
    checked: Color
    unchecked: Color
    mark: Color  # 对勾
    stroke: Stroke
    label: StateColor


@dataclass(frozen=True)
class TextInputColors:
    bg: StateColor  # normal / hover / focus(pressed) / disabled
    stroke: Stroke
    text: StateColor
    selection: Color  # 选中文字高亮底色
    resize_grip: StateColor  # 多行文本框右下角拖拽柄


@dataclass(frozen=True)
class WindowColors:
    bg: Color
    stroke: Stroke = field(default_factory=Stroke)
