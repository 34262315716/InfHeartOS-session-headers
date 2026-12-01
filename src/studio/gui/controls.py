"""OOP 自绘控件层(骨架)。

设计(见聊天确认的方案):
  - 控件即对象。构造只吃一个默认 *Style,其余视觉参数走链式 fluent 方法,不塞构造函数。
  - 生命周期 config → build → run → exit:
      * 容器(Region/Box): config 链 → push()[build+run-begin] → ...内容... → pop()[exit]
        push/pop 为主形态(不增加缩进,适合多层嵌套);with 作可选糖(异常自保)。
      * 叶子(Button/Drag/IconButton): config 链 → render(data)[build+run+exit] → 返回结果。
  - 不可变 base style + 一帧性 overrides:视觉/内容 fluent 在 run/exit 后自动复位;
    ident/size/sound 与 range/speed/fmt 等行为参数保持粘性,适合 descriptor 长期持有实例。

地基:paint(画盒子/描边/内容)、widgets.CustomWidgets(音效)。样式数据类与主题构建器定义在本模块前半部。
叶子控件的"起手式"(占位+采状态+音效)收在 Control 基类的 _open() 里。
"""

from __future__ import annotations

import math as _math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from typing import Self

from .app.renderer import imgui
from .app.style_scopes import style_scopes
from .app.themes import get_theme
from .app.themes.scheme import Color, StateColor, Stroke, state
from .app.themes.const import _WHITE_OVERLAY, _TRANSPARENT
from .numeric_format import safe_numeric_format
from .paint import (
    STATIC_STATE,
    BoxStyle,
    StrokeLayer,
    WidgetState,
    draw_aligned_text,
    draw_capsule_fill,
    draw_centered_icon,
    draw_dropdown_arrow,
    draw_ellipsized_text,
    draw_label_value,
    draw_nested_box,
    draw_smooth_rect_filled,
    draw_stroke_layers,
    paint_box,
    stroke_layers,
)
from .overlay_manager import HoverPriority
from .settings_surfaces import draw_settings_selection_rim
from .tooltip import request_item_tooltip
from .widgets import (
    CustomWidgets,
    DEFAULT_CHILD_FLAGS,
    control_height,
    mouse_hovering_rect,
    try_backspace_reset,
)

__all__ = [
    "Box",
    "Button",
    "Control",
    "Drag",
    "DragStyle",
    "Dropdown",
    "DropdownItemContext",
    "DropdownStyle",
    "EnumTile",
    "EnumTileStyle",
    "Frame",
    "IconButton",
    "IconButtonStyle",
    "ImageCell",
    "ImageCellResult",
    "Item",
    "SegmentedControl",
    "SegmentedControlStyle",
    "TextButtonStyle",
    "Toggle",
    "Widget",
    "control_height",
    "control_surface_box",
    "decorated_control_metrics",
    "decorated_control_strokes",
    "drag_style",
    "dropdown_style",
    "enum_tile_style",
    "icon_button_style",
    "segmented_control_style",
    "replace",
    "text_button_style",
]

Vec2 = tuple[float, float]

# ImGui exposes the current item flags, but not this internal flag by name.
_ITEM_DISABLED = 1 << 10

# 工具栏图标的固定默认描边宽度。
_DEFAULT_TOOLBAR_ICON_STROKE = 3.0

# 下拉弹窗最多完整显示的项数,超出后弹窗定高并出现滚动条(对齐原生 combo 的 HeightRegular)。
_DROPDOWN_MAX_VISIBLE_ITEMS = 12
class _ThemeKey:
    """Identity key for theme-derived style caches.

    Hashing a resolved Theme by content would walk the whole nested dataclass
    on every call, while a bare ``id(theme)`` side table (the old
    ``_STYLE_THEMES``) leaked one Theme per settings edit and only avoided id
    reuse by never freeing anything.  This box hashes/compares by identity
    and is itself what the lru_cache retains, so eviction releases the theme
    and a reused id can never collide with a live entry.
    """

    __slots__ = ("theme",)

    def __init__(self, theme) -> None:
        self.theme = theme

    def __hash__(self) -> int:
        return id(self.theme)

    def __eq__(self, other) -> bool:
        return isinstance(other, _ThemeKey) and self.theme is other.theme


def decorated_control_strokes() -> tuple[StrokeLayer, ...]:
    """Shared double-ring decoration used by model/session selector controls."""
    theme = get_theme()
    return _decorated_control_strokes_cached(_ThemeKey(theme))


@lru_cache(maxsize=32)
def _decorated_control_strokes_cached(theme_key: _ThemeKey) -> tuple[StrokeLayer, ...]:
    theme = theme_key.theme
    thickness = max(0.0, float(theme.controls.dropdown.popup_stroke.thickness))
    return (
        (theme.palette.bg_base, thickness),
        (theme.palette.border, thickness),
    )


def decorated_control_metrics() -> tuple[float, tuple[StrokeLayer, ...]]:
    """Return the shared selector height and its matching decoration layers."""
    return control_height(), decorated_control_strokes()


def control_surface_box(
    *,
    rounding: float | None = None,
    fill: StateColor | Color | None = None,
) -> BoxStyle:
    """Shared geometry for one-line controls with an optional role-specific fill."""
    theme = get_theme()
    try:
        return _control_surface_box_cached(_ThemeKey(theme), rounding, fill)
    except TypeError:
        return _control_surface_box_cached.__wrapped__(
            _ThemeKey(theme), rounding, fill
        )


@lru_cache(maxsize=256)
def _control_surface_box_cached(theme_key: _ThemeKey, rounding, fill) -> BoxStyle:
    theme = theme_key.theme
    dropdown_box = theme.controls.dropdown.box
    radius = theme.radius.control_inner if rounding is None else float(rounding)
    return BoxStyle(
        radius,
        fill=dropdown_box.fill if fill is None else fill,
        strokes=stroke_layers(dropdown_box.stroke),
    )


def control_content_padding() -> float:
    """Return the shared horizontal inset for one-line control contents."""
    return _control_content_padding_cached(_ThemeKey(get_theme()))


@lru_cache(maxsize=32)
def _control_content_padding_cached(theme_key: _ThemeKey) -> float:
    theme = theme_key.theme
    spacing = theme.spacing
    card_padding = getattr(spacing, "card_padding", (6.0, 6.0))
    try:
        return max(0.0, float(card_padding[0]) * 2.0)
    except (TypeError, ValueError, IndexError):
        return 12.0


def _combo_popup_pos(tmin: Vec2, tmax: Vec2, size: Vec2, gap: float = 2.0) -> Vec2:
    """复刻 BeginCombo 的弹窗定位(FindBestWindowPosForPopupEx 的 ComboBox 策略)。

    以触发框 [tmin, tmax] 为锚,依次尝试:下方左对齐 → 上方左对齐 →
    下方右对齐 → 上方右对齐;全都超出视口工作区时,退化为下方左对齐
    并 clamp 进工作区(可能遮住触发框,与原生 combo 行为一致)。
    """
    vp = imgui.get_main_viewport()
    wx, wy = vp.work_pos
    ww, wh = vp.work_size
    w, h = size
    below = tmax[1] + gap
    above = tmin[1] - gap - h
    left = tmin[0]
    right = tmax[0] - w
    for x, y in ((left, below), (left, above), (right, below), (right, above)):
        if x >= wx and y >= wy and x + w <= wx + ww and y + h <= wy + wh:
            return (x, y)
    x = max(wx, min(left, wx + ww - w))
    y = max(wy, min(below, wy + wh - h))
    return (x, y)


# ---------------------------------------------------------------------------
# 样式数据类 + 主题派生构建器
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IconButtonStyle:
    """无文字、icon 居中按钮:盒子皮肤 + icon 着色(随状态)。"""

    box: BoxStyle
    icon_tint: StateColor


@dataclass(frozen=True)
class TextButtonStyle:
    """纯文字按钮:盒子皮肤 + 文字色(随状态) + 对齐。"""

    box: BoxStyle
    label: StateColor
    text_align: tuple[float, float] = (0.5, 0.5)


@dataclass(frozen=True)
class DragStyle:
    """拖拽数值控件:轨道盒子皮肤 + 当前值填充色/描边 + 文字色。"""

    box: BoxStyle
    fill: StateColor | Color
    label: StateColor
    grab_strokes: tuple[StrokeLayer, ...] = ()
    interaction_stroke: StateColor | Color | None = None
    value_align: tuple[float, float] | None = None


@dataclass(frozen=True)
class EnumTileStyle:
    """平铺枚举:块容器盒子 + 单项盒子(未选中态) + 选中态覆盖色 + 布局度量。"""

    container: BoxStyle
    item: BoxStyle
    item_label: StateColor
    selected_fill: StateColor
    selected_label: StateColor
    item_height: float = 36.0
    padding: float = 8.0
    spacing: float = 6.0


@dataclass(frozen=True)
class SegmentedControlStyle:
    """Single-row mutually exclusive selector with one continuous outer track."""

    container: BoxStyle
    item: BoxStyle
    item_label: StateColor
    selected_item: BoxStyle
    selected_label: StateColor
    item_height: float = 34.0
    container_padding: float = 3.0
    text_padding: float = 12.0
    min_item_width: float = 44.0


@dataclass(frozen=True)
class DropdownStyle:
    """下拉框:本体盒子 + 文字色 + 箭头 + 弹窗(背景/圆角/项样式/选中色)。

    圆角解耦:本体圆角在 box.rounding;弹窗窗口在 popup_rounding;项在 item.box.rounding。
    arrow_icon 为 None 时用内置三角箭头(展开/收起两态);否则用该图标名(open 可单独给)。
    """

    box: BoxStyle
    label: StateColor
    arrow_tint: Color
    popup_bg: Color | None
    popup_rounding: float
    item: TextButtonStyle
    item_selected_fill: Color
    arrow_icon: str | None = None
    arrow_icon_open: str | None = None
    arrow_size: float = 0.0
    selected_box: BoxStyle | None = None


@dataclass(frozen=True)
class DropdownItemContext:
    """下拉项 build 上下文；仅描述当前项和为外部内容预留的行尾区域。

    ``position/size`` 是完整行的屏幕矩形，``tail_position/tail_size`` 是
    ``Dropdown.item_tail`` 预留的区域。builder 在 popup 有效期间执行，可以
    直接在 tail 区域构建 ImGui 控件；所有矩形都使用屏幕坐标。无需把 popup
    生命周期或点击协议传回来。
    """

    index: int
    value: object
    text: str
    selected: bool
    hovered: bool
    position: Vec2
    size: Vec2
    tail_position: Vec2
    tail_size: Vec2


def icon_button_style(
    fill: StateColor,
    icon_tint: StateColor,
    *,
    rounding: float | None = None,
    strokes: tuple[StrokeLayer, ...] = (),
    border: StateColor | None = None,
    stroke: Stroke | None = None,
) -> IconButtonStyle:
    """构建 IconButton 样式。

    strokes 显式传入时优先;否则 border 非空则用 stroke.thickness(未提供时用模块默认宽度)构建单层描边。
    """
    th = get_theme()
    try:
        return _icon_button_style_cached(
            _ThemeKey(th), fill, icon_tint, rounding, strokes, border, stroke
        )
    except TypeError:
        return _icon_button_style_cached.__wrapped__(
            _ThemeKey(th), fill, icon_tint, rounding, strokes, border, stroke
        )


@lru_cache(maxsize=512)
def _icon_button_style_cached(
    theme_key,
    fill,
    icon_tint,
    rounding,
    strokes,
    border,
    stroke,
) -> IconButtonStyle:
    th = theme_key.theme
    r = rounding if rounding is not None else th.radius.control_inner
    if strokes:
        resolved_strokes = strokes
    elif border is not None:
        width = stroke.thickness if stroke is not None else _DEFAULT_TOOLBAR_ICON_STROKE
        resolved_strokes = ((border, width),)
    else:
        resolved_strokes = ()
    box = BoxStyle(r, fill=fill, strokes=resolved_strokes)
    return IconButtonStyle(box=box, icon_tint=icon_tint)


def text_button_style(
    fill: StateColor,
    label: StateColor,
    *,
    rounding: float | None = None,
    strokes: tuple[StrokeLayer, ...] = (),
    text_align: tuple[float, float] = (0.5, 0.5),
) -> TextButtonStyle:
    th = get_theme()
    try:
        return _text_button_style_cached(
            _ThemeKey(th), fill, label, rounding, strokes, text_align
        )
    except TypeError:
        return _text_button_style_cached.__wrapped__(
            _ThemeKey(th), fill, label, rounding, strokes, text_align
        )


@lru_cache(maxsize=512)
def _text_button_style_cached(
    theme_key,
    fill,
    label,
    rounding,
    strokes,
    text_align,
) -> TextButtonStyle:
    th = theme_key.theme
    r = rounding if rounding is not None else th.radius.control_inner
    box = BoxStyle(r, fill=fill, strokes=strokes)
    return TextButtonStyle(box=box, label=label, text_align=text_align)


def drag_style(*, rounding: float | None = None) -> DragStyle:
    """从主题构建拖拽控件默认样式(双描边 + slider 配色)。"""
    th = get_theme()
    return _drag_style_cached(_ThemeKey(th), rounding)


@lru_cache(maxsize=64)
def _drag_style_cached(theme_key: _ThemeKey, rounding) -> DragStyle:
    th = theme_key.theme
    sld = th.controls.slider
    r = rounding if rounding is not None else th.radius.control_inner
    # Keep the same geometry/stroke recipe as Dropdown, but retain the
    # slider track's neutral hover behavior so it does not merge with the
    # orange value/grab fill while hovering the control.
    # The track is a neutral surface, not the interaction indicator.  Do not
    # let a theme's track.hovered color collapse into the grab.hovered color.
    neutral_track = state(th.controls.dropdown.box.fill.normal)
    box = control_surface_box(rounding=r, fill=neutral_track)
    hover_accent = sld.grab.hovered
    active_accent = sld.grab.normal
    return DragStyle(
        box=box,
        fill=sld.grab,
        label=sld.label,
        grab_strokes=stroke_layers(sld.grab_stroke),
        # The filled portion already changes color, but that signal nearly
        # disappears for small values.  A full-width accent ring makes the
        # interaction target obvious and remains visible while an active drag
        # leaves the item rectangle.
        interaction_stroke=state(
            _TRANSPARENT,
            (*hover_accent[:3], max(0.72, hover_accent[3])),
            (*active_accent[:3], max(0.92, active_accent[3])),
        ),
    )


def enum_tile_style(
    *,
    normal: Color | None = None,
    hovered: Color | None = None,
    pressed: Color | None = None,
    active: Color | None = None,
    text: Color | None = None,
    text_active: Color | None = None,
    rounding: float | None = None,
    item_border: Color | None = _WHITE_OVERLAY,
    item_border_width: float = 4.0,
    container_border: Color | None = _WHITE_OVERLAY,
    container_border_width: float = 3.0,
) -> EnumTileStyle:
    """从主题构建平铺枚举样式;关键色可覆盖(对应旧 ui_style 的 normal/highlight/active)。"""
    th = get_theme()
    args = (
        _ThemeKey(th),
        normal,
        hovered,
        pressed,
        active,
        text,
        text_active,
        rounding,
        item_border,
        item_border_width,
        container_border,
        container_border_width,
    )
    try:
        return _enum_tile_style_cached(*args)
    except TypeError:
        return _enum_tile_style_cached.__wrapped__(*args)


@lru_cache(maxsize=256)
def _enum_tile_style_cached(
    theme_key,
    normal,
    hovered,
    pressed,
    active,
    text,
    text_active,
    rounding,
    item_border,
    item_border_width,
    container_border,
    container_border_width,
) -> EnumTileStyle:
    th = theme_key.theme
    tile = th.controls.enum_tile
    r = rounding if rounding is not None else th.radius.control_inner
    item = tile.item
    nrm = normal or item.fill.normal
    hov = hovered or item.fill.hovered
    prs = pressed or item.fill.pressed
    act = active or tile.selected_fill
    if container_border is None:
        container_strokes = ()
    elif container_border != _WHITE_OVERLAY or not _math.isclose(container_border_width, 3.0):
        container_strokes = ((container_border, container_border_width),)
    else:
        container_strokes = stroke_layers(tile.container_stroke)
    if item_border is None:
        item_strokes = ()
    elif item_border != _WHITE_OVERLAY or not _math.isclose(item_border_width, 4.0):
        item_strokes = ((item_border, item_border_width),)
    else:
        item_strokes = stroke_layers(item.stroke)
    return EnumTileStyle(
        container=BoxStyle(th.radius.card, fill=None, strokes=container_strokes),
        item=BoxStyle(r, fill=state(nrm, hov, prs), strokes=item_strokes),
        item_label=state(text or item.label.normal),
        # Selected items keep the same normal/hover/pressed state contract as
        # ordinary items.  Previously this was wrapped as ``state(color)`` at
        # draw time, making a selected render mode look different on hover.
        selected_fill=state(act, th.palette.accent_hovered, th.palette.accent_active),
        selected_label=state(text_active or tile.selected_label),
    )


def segmented_control_style(
    *,
    rounding: float | None = None,
    item_height: float = 34.0,
    container_padding: float = 3.0,
    text_padding: float = 12.0,
    min_item_width: float = 44.0,
) -> SegmentedControlStyle:
    """Build the standard single-row segmented selector from theme roles."""

    th = get_theme()
    return _segmented_control_style_cached(
        _ThemeKey(th),
        rounding,
        item_height,
        container_padding,
        text_padding,
        min_item_width,
    )


@lru_cache(maxsize=128)
def _segmented_control_style_cached(
    theme_key,
    rounding,
    item_height,
    container_padding,
    text_padding,
    min_item_width,
) -> SegmentedControlStyle:
    th = theme_key.theme
    segment = th.skins.segment
    outer_rounding = rounding if rounding is not None else th.radius.control_inner
    inner_rounding = max(0.0, outer_rounding - max(0.0, container_padding))
    return SegmentedControlStyle(
        container=BoxStyle(
            outer_rounding,
            fill=segment.default.fill,
            strokes=stroke_layers(segment.default.stroke),
        ),
        item=BoxStyle(inner_rounding, fill=segment.default.fill),
        item_label=segment.default.label,
        selected_item=BoxStyle(
            inner_rounding,
            fill=segment.selected.fill,
            strokes=stroke_layers(segment.selected.stroke),
        ),
        selected_label=segment.selected.label,
        item_height=max(1.0, float(item_height)),
        container_padding=max(0.0, float(container_padding)),
        text_padding=max(0.0, float(text_padding)),
        min_item_width=max(1.0, float(min_item_width)),
    )


def dropdown_style(
    *,
    rounding: float | None = None,
    popup_rounding: float | None = None,
    item_rounding: float | None = None,
) -> DropdownStyle:
    """从主题 dropdown 角色构建下拉框样式。"""
    th = get_theme()
    return _dropdown_style_cached(
        _ThemeKey(th), rounding, popup_rounding, item_rounding
    )


@lru_cache(maxsize=64)
def _dropdown_style_cached(
    theme_key,
    rounding,
    popup_rounding,
    item_rounding,
) -> DropdownStyle:
    th = theme_key.theme
    combo = th.controls.dropdown
    item = combo.popup_item
    r = rounding if rounding is not None else th.radius.control_inner
    ir = item_rounding if item_rounding is not None else th.radius.control_inner
    return DropdownStyle(
        box=control_surface_box(rounding=r),
        label=combo.box.label,
        arrow_tint=combo.box.label.normal,
        popup_bg=combo.popup_bg,
        popup_rounding=popup_rounding if popup_rounding is not None else th.radius.popup,
        item=TextButtonStyle(
            box=BoxStyle(
                ir,
                fill=state(_TRANSPARENT, item.fill.hovered, item.fill.pressed),
                strokes=stroke_layers(item.stroke),
            ),
            label=item.label,
            text_align=(0.0, 0.5),
        ),
        item_selected_fill=combo.popup_selected,
    )


# ---------------------------------------------------------------------------
# 控件类
# ---------------------------------------------------------------------------


class Widget:
    """控件基类:不可变 base + 一帧性 overrides(run/exit 后复位)。

    fluent 配置只改 overrides;``_resolved_box()`` 把 base 与 overrides 合成实际样式。
    子类通过 ``_get_box``/``_set_box`` 暴露自身的 BoxStyle,使通用 box 配置方法
    (rounding/fill/stroke)对所有控件统一可用。
    """

    __slots__ = ("ident", "sound_key", "_size", "_pos", "_ov", "_padding")

    def __init__(self, ident: str = ""):
        self.ident = ident
        self.sound_key: str | None = None
        self._size: tuple[float, float] = (0.0, 0.0)
        self._pos: tuple[float, float] | None = None
        self._ov: dict = {}
        self._padding: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    # —— 通用 fluent 配置(返回 self 以链式) ——
    def id(self, ident: str) -> "Self":
        self.ident = ident
        return self

    def size(self, w: float, h: float = 0.0) -> "Self":
        self._size = (w, h)
        return self

    def position(self, x: float, y: float) -> "Self":
        self._pos = (x, y)
        return self

    def sound(self, key: str | None) -> "Self":
        self.sound_key = key
        return self

    def rounding(self, r: float) -> "Self":
        self._ov["rounding"] = r
        return self

    def fill(self, color) -> "Self":
        self._ov["fill"] = color
        return self

    def stroke(self, *layers: StrokeLayer) -> "Self":
        self._ov["strokes"] = tuple(layers)
        return self

    def padding(
        self,
        x: float,
        y: float | None = None,
        right: float | None = None,
        bottom: float | None = None,
    ) -> "Self":
        """一帧性内容边距:背景/命中区不变,仅内缩支持该语义的内容区域。

        ``padding(8)`` 四边相同;``padding(12, 6)`` 为水平/垂直;
        ``padding(left, top, right, bottom)`` 分别控制四边。
        """
        if y is None:
            y = x
        if right is None:
            right = x
        if bottom is None:
            bottom = y
        self._padding = (
            max(0.0, float(x)),
            max(0.0, float(y)),
            max(0.0, float(right)),
            max(0.0, float(bottom)),
        )
        return self

    # —— 子类提供 box 读写 ——
    def _get_box(self) -> BoxStyle:
        raise NotImplementedError

    def _set_box(self, box: BoxStyle) -> None:
        raise NotImplementedError

    def _resolved_box(self) -> BoxStyle:
        box = self._get_box()
        return replace(box, **self._ov) if self._ov else box

    def _apply_cursor(self) -> None:
        if not self._pos:
            return
        imgui.set_cursor_screen_pos(self._pos)

    def _content_rect(self, pmin: Vec2, pmax: Vec2) -> tuple[Vec2, Vec2]:
        left, top, right, bottom = self._padding
        if not any(self._padding):
            return pmin, pmax
        cmin = (min(pmax[0], pmin[0] + left), min(pmax[1], pmin[1] + top))
        cmax = (max(cmin[0], pmax[0] - right), max(cmin[1], pmax[1] - bottom))
        return cmin, cmax

    def _item_ident(self, fallback: str) -> str:
        """优先用显式 ident;未配置时用内容生成 ID,避免默认 ``##btn`` 批量撞车。"""
        return self.ident or fallback

    def _reset_transient(self) -> None:
        """子类清理 render 前的一帧性配置。"""

    def _reset(self) -> None:
        """exit 阶段:清掉一帧性配置(样式 overrides + 绝对定位)。size/sound/ident 为粘性。"""
        if self._ov:
            self._ov = {}
        self._pos = None
        self._padding = (0.0, 0.0, 0.0, 0.0)
        self._reset_transient()


@dataclass
class Item:
    """一次 _open() 占位后的 item 快照:矩形/绘制列表/交互态/是否点击。"""

    pmin: Vec2
    pmax: Vec2
    dl: imgui.DrawList
    state: WidgetState
    clicked: bool
    item_id: int


class Control(Widget):
    """叶子控件基类:封装"起手式"——invisible_button 占位 + 采交互状态 + hover/click 音效。

    每个叶子开头都要做的同一件事,所以归到基类。叶子在render() 里::

        it = self._open(self.ident, self._size)
        cmin, cmax = paint_box(it.dl, it.pmin, it.pmax, self._resolved_box(), it.state)
        ...画内容...
        self._reset()
        return it.clicked

    复合控件(EnumTile/Dropdown)也用 self._open() 开子 item(同一套音效/状态)。
    click_on 控制 click 音效时机:"clicked"(按钮)/"activated"(拖拽)/None(自理)。
    """

    click_on: str | None = "clicked"
    hover_sound: bool = True

    @classmethod
    def default_height(cls) -> float:
        """Theme-controlled height for single-row text, numeric, and dropdown controls."""
        return control_height()

    def _control_size(self) -> Vec2:
        width = self._size[0]
        height = self._size[1] if self._size[1] > 0.0 else self.default_height()
        return width, height

    def _open(
        self,
        ident: str,
        size: Vec2,
        *,
        click_on: str | None = "__default__",
        hover_sound: bool | None = None,
    ) -> Item:
        cw = CustomWidgets
        click_on = self.click_on if click_on == "__default__" else click_on
        hover_sound = self.hover_sound if hover_sound is None else hover_sound

        resolved_size = (
            size[0],
            size[1] if size[1] > 0.0 else self.default_height(),
        )
        # Integer NONE keeps native defaults without repeated Enum.value conversion.
        clicked = imgui.invisible_button(ident, cw._resolved_item_size(resolved_size), 0)
        item_id = imgui.get_item_id()
        hovered = imgui.is_item_hovered(0)
        active = imgui.is_item_active()
        activated = imgui.is_item_activated()

        if hover_sound:
            if hovered:
                cw._play_widget_sound("button", "hover", sound_key=self.sound_key, item_id=item_id)
            else:
                cw.sm.clear_hover(item_id)
        if click_on == "clicked" and clicked:
            cw._play_widget_sound("button", "click", sound_key=self.sound_key)
        elif click_on == "activated" and activated:
            cw._play_widget_sound("button", "click", sound_key=self.sound_key, item_id=item_id)

        return Item(
            imgui.get_item_rect_min(),
            imgui.get_item_rect_max(),
            imgui.get_window_draw_list(),
            WidgetState(hovered, active, activated),
            clicked,
            item_id,
        )


class Box(Widget):
    """容器:圆角盒子区域,内部放任意子控件,可任意嵌套。

    push/pop 为主形态::

        outer = Box(card_style).rounding(12).push()
        Button(item_style).render("A")
        inner = Box(sub_style).fill(c).push()
        ...
        inner.pop()
        outer.pop()

    `with Box(style):` 为可选糖(异常时也能 pop)。
    """

    __slots__ = (
        "_style",
        "_child_flags",
        "_window_flags",
        "_active",
        "_stroke",
        "_stroke_rounding",
        "_color_pushed",
    )

    def __init__(self, style: BoxStyle, ident: str = "##box"):
        super().__init__(ident)
        self._style = style
        self._child_flags = DEFAULT_CHILD_FLAGS
        self._window_flags = imgui.WindowFlags.NONE
        self._active = False
        self._stroke: tuple[StrokeLayer, ...] = ()
        self._stroke_rounding = 0.0
        self._color_pushed = False

    def _get_box(self) -> BoxStyle:
        return self._style

    def _set_box(self, box: BoxStyle) -> None:
        self._style = box

    def flags(self, child_flags=None, window_flags=None) -> "Self":
        if child_flags:
            self._child_flags = child_flags
        if window_flags:
            self._window_flags = window_flags
        return self

    def push(self) -> "Self":
        if self._active:  # 幂等:重复 push 不重复 begin
            return self
        box = self._resolved_box()
        self._stroke = box.strokes
        self._stroke_rounding = box.rounding
        total = sum(max(0.0, float(w)) for _, w in box.strokes)
        if box.fill:
            imgui.push_style_color(imgui.Col.FRAME_BG, STATIC_STATE.pick(box.fill))
            self._color_pushed = True
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, box.rounding)
        fp = imgui.get_style().frame_padding
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (fp[0] + total, fp[1] + total))
        self._apply_cursor()
        imgui.begin_child(self.ident, self._size, self._child_flags, self._window_flags)
        imgui.pop_style_var()  # FRAME_PADDING 仅在 begin 时生效(描边内缩)
        self._active = True
        self._reset()
        return self

    def pop(self) -> None:
        if not self._active:  # 幂等:漏配对/重复 pop 不二次 end
            return
        if self._stroke:
            pos = imgui.get_window_pos()
            size = imgui.get_window_size()
            draw_stroke_layers(
                imgui.get_window_draw_list(),
                pos,
                (pos[0] + size[0], pos[1] + size[1]),
                self._stroke_rounding,
                self._stroke,
            )
        imgui.end_child()
        imgui.pop_style_var()  # FRAME_ROUNDING
        if self._color_pushed:
            imgui.pop_style_color()
            self._color_pushed = False
        self._active = False

    def __enter__(self) -> "Self":
        return self.push()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.pop()
        return False


class Frame(Widget):
    """手绘容器:不开子窗口,内容画在父 draw list(滚动/裁剪用 ``Box``)。

    ``style.strokes`` 在 push 时画嵌套实心外框(内容下,内缩出 content_*);
    ``overlay`` 在 pop 时画描边环叠在内容上(半透明内沿)。

    必须给高度(>0);宽 <= 0 取可用宽度::

        fr = Frame(BoxStyle(r, strokes=border)).size(w, h).overlay(*rim).push()
        CustomWidgets.button("##hit", fr.content_size)
        fr.pop()
    """

    __slots__ = (
        "_style",
        "_active",
        "_outer_min",
        "_outer_max",
        "_content_min",
        "_content_max",
        "_visual_min",
        "_visual_max",
        "_exit_cursor",
        "_overlay",
        "_visual_rounding",
    )

    def __init__(self, style: BoxStyle, ident: str = "##frame"):
        super().__init__(ident)
        self._style = style
        self._active = False
        self._outer_min: Vec2 = (0.0, 0.0)
        self._outer_max: Vec2 = (0.0, 0.0)
        self._content_min: Vec2 = (0.0, 0.0)
        self._content_max: Vec2 = (0.0, 0.0)
        self._visual_min: Vec2 = (0.0, 0.0)
        self._visual_max: Vec2 = (0.0, 0.0)
        self._exit_cursor: Vec2 = (0.0, 0.0)
        self._overlay: tuple[StrokeLayer, ...] = ()
        self._visual_rounding = 0.0

    def _get_box(self) -> BoxStyle:
        return self._style

    def _set_box(self, box: BoxStyle) -> None:
        self._style = box

    def overlay(self, *layers: StrokeLayer) -> "Self":
        """内描边/覆盖层:画在内容之上的描边环(半透明色作为覆盖层透出内容)。"""
        self._overlay = tuple(layers)
        return self

    # —— push 后可读:外描边内缩后的内容区,供手绘内容/命中区定位 ——
    @property
    def content_min(self) -> Vec2:
        return self._content_min

    @property
    def content_max(self) -> Vec2:
        return self._content_max

    @property
    def content_size(self) -> Vec2:
        return (
            self._content_max[0] - self._content_min[0],
            self._content_max[1] - self._content_min[1],
        )

    # —— push 后可读:整框(外描边最外沿)矩形 ——
    @property
    def outer_min(self) -> Vec2:
        return self._outer_min

    @property
    def outer_max(self) -> Vec2:
        return self._outer_max

    @property
    def outer_size(self) -> Vec2:
        return (
            self._outer_max[0] - self._outer_min[0],
            self._outer_max[1] - self._outer_min[1],
        )

    def push(self) -> "Self":
        if self._active:  # 幂等:重复 push 不重复占位
            return self
        box = self._resolved_box()
        self._apply_cursor()
        w = self._size[0] if self._size[0] > 0 else imgui.get_content_region_avail()[0]
        h = self._size[1]
        # 占位:整框尺寸交给布局。dummy 在最底层、且 id=0 不参与输入。
        imgui.dummy((w, h))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        self._exit_cursor = imgui.get_cursor_screen_pos()
        # 外描边:嵌套实心圆角矩形(+ 可选内容底色),由外到内逐层覆盖,无溢色;返回内容区。
        cmin, cmax = draw_nested_box(
            imgui.get_window_draw_list(), pmin, pmax, box.rounding, box.strokes, box.fill, STATIC_STATE
        )
        inset = sum(max(0.0, float(width)) for _, width in box.strokes)
        content_min, content_max = self._content_rect(cmin, cmax)
        self._outer_min, self._outer_max = pmin, pmax
        self._visual_min, self._visual_max = cmin, cmax
        self._content_min, self._content_max = content_min, content_max
        self._visual_rounding = max(0.0, box.rounding - inset)
        imgui.set_cursor_screen_pos(content_min)  # 后续内容从内容区起排
        self._active = True
        self._reset()
        return self

    def pop(self) -> None:
        if not self._active:  # 幂等:漏配对/重复 pop 不出错
            return
        if self._overlay:  # 内描边覆盖环:叠在已绘内容之上 -> 半透明色作为覆盖层生效
            draw_stroke_layers(
                imgui.get_window_draw_list(),
                self._visual_min,
                self._visual_max,
                self._visual_rounding,
                self._overlay,
            )
        imgui.set_cursor_screen_pos(self._exit_cursor)  # 回到整框下方,后续控件正常排布
        imgui.dummy((0, 0))
        self._active = False

    def __enter__(self) -> "Self":
        return self.push()

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.pop()
        return False


class Button(Control):
    """叶子:纯文字描边按钮。``render(text) -> clicked``。"""

    __slots__ = ("_style", "_align")

    def __init__(self, style: TextButtonStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._align = style.text_align

    def _get_box(self) -> BoxStyle:
        return self._style.box

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, box=box)

    def align(self, ax: float, ay: float = 0.5) -> "Self":
        self._align = (ax, ay)
        return self

    def _reset_transient(self) -> None:
        self._align = self._style.text_align

    def render(self, text: str = "") -> bool:
        self._apply_cursor()
        it = self._open(self._item_ident(text or "##btn"), self._control_size())
        cmin, cmax = paint_box(it.dl, it.pmin, it.pmax, self._resolved_box(), it.state)
        theme = get_theme()
        if (theme.name == "neon" and self._style.box.fill in (theme.controls.buttons.primary.fill,
                                                              theme.controls.buttons.selected.fill)
                and not imgui.get_item_flags() & _ITEM_DISABLED):
            draw_settings_selection_rim(it.dl, it.pmin, it.pmax, radius=self._resolved_box().rounding)
        cmin, cmax = self._content_rect(cmin, cmax)
        truncated = draw_ellipsized_text(
            it.dl,
            cmin,
            cmax,
            text,
            it.state.pick(self._style.label),
            self._align,
        )
        if truncated and it.state.hovered and text:
            request_item_tooltip(
                text,
                priority=HoverPriority.TRUNCATED_TEXT,
            )
        self._reset()
        return it.clicked


class IconButton(Control):
    """叶子:无文字、icon 居中的描边按钮。``render(icon) -> clicked``。"""

    __slots__ = ("_style", "_icon_size")

    def __init__(self, style: IconButtonStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._icon_size: tuple[float, float] = (0, 0)

    def _get_box(self) -> BoxStyle:
        return self._style.box

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, box=box)

    def icon_size(self, w: float, h: float = 0.0) -> "Self":
        self._icon_size = (w, h or w)
        return self

    def style(self, style: IconButtonStyle) -> "Self":
        self._style = style
        return self

    def _reset_transient(self) -> None:
        self._icon_size = (0, 0)

    def render(self, icon: str) -> bool:
        self._apply_cursor()
        it = self._open(self._item_ident(f"{icon}##icon_btn"), self._size)
        cmin, cmax = paint_box(it.dl, it.pmin, it.pmax, self._resolved_box(), it.state)
        theme = get_theme()
        if (theme.name == "neon" and self._style.box.fill in (theme.controls.buttons.primary.fill,
                                                              theme.controls.buttons.selected.fill)
                and not imgui.get_item_flags() & _ITEM_DISABLED):
            draw_settings_selection_rim(it.dl, it.pmin, it.pmax, radius=self._resolved_box().rounding)
        cmin, cmax = self._content_rect(cmin, cmax)
        draw_centered_icon(it.dl, cmin, cmax, icon, self._icon_size, it.state.pick(self._style.icon_tint))
        self._reset()
        return it.clicked


class Toggle(Widget):
    """叶子:主题 checkbox。``render(value, label) -> (changed, value)``。"""

    def render(self, value: bool, label: str = "") -> tuple[bool, bool]:
        text = label or self.ident or "##toggle"
        scope = style_scopes().push_checkbox(bool(value))
        changed, val = imgui.checkbox(text, bool(value))
        scope.pop()
        CustomWidgets._play_item_hover(sound_key=self.sound_key)
        if changed:
            CustomWidgets._play_widget_sound("button", "click", sound_key=self.sound_key)
        return changed, bool(val)


@dataclass(frozen=True)
class ImageCellResult:
    """ImageCell.render 返回:点击/悬停/激活态 + 占位矩形(供 drag-drop / tooltip 使用)。"""

    clicked: bool
    hovered: bool
    active: bool
    pmin: Vec2
    pmax: Vec2


class ImageCell(Control):
    """叶子:图片单元格(居中图标 + 描边 + 底栏)。``render(app, icon) -> ImageCellResult``。"""

    __slots__ = (
        "_bar_label",
        "_bar_color_u32",
        "_bar_text_color",
        "_img_rounding",
        "_tex_aspect",
        "_fit_mode",
        "_show_border",
        "_image_inset",
        "_bar_rounding",
        "_image_offset_y",
        "_selected",
    )

    def __init__(self, ident: str = ""):
        super().__init__(ident)
        self._bar_label = ""
        self._bar_color_u32 = 0
        self._bar_text_color: Color | None = None
        self._img_rounding = 12.0
        self._tex_aspect = (1.0, 1.0)
        self._fit_mode = "FIT"
        self._show_border = True
        self._image_inset = None
        self._bar_rounding = 9.0
        self._image_offset_y = 0.0
        self._selected = False

    def bar(
        self,
        label: str,
        color_u32: int,
        text_color: Color | None = None,
    ) -> "Self":
        self._bar_label = label
        self._bar_color_u32 = color_u32
        self._bar_text_color = text_color
        return self

    def image_rounding(self, r: float) -> "Self":
        self._img_rounding = r
        return self

    def tex_aspect(self, fbw: float, fbh: float) -> "Self":
        self._tex_aspect = (fbw, fbh)
        return self

    def fit_mode(self, mode: str) -> "Self":
        self._fit_mode = mode
        return self

    def show_border(self, enabled: bool) -> "Self":
        self._show_border = bool(enabled)
        return self

    def image_inset(self, inset: float | None) -> "Self":
        self._image_inset = inset
        return self

    def bar_rounding(self, rounding: float) -> "Self":
        self._bar_rounding = float(rounding)
        return self

    def image_offset_y(self, offset: float) -> "Self":
        self._image_offset_y = float(offset)
        return self

    def selected(self, selected: bool) -> "Self":
        """Keep the accent border while this cell is the chosen one, not only on hover."""
        self._selected = bool(selected)
        return self

    def _reset_transient(self) -> None:
        self._bar_label = ""
        self._bar_color_u32 = 0
        self._bar_text_color = None
        self._img_rounding = 12.0
        self._tex_aspect = (1.0, 1.0)
        self._fit_mode = "FIT"
        self._show_border = True
        self._image_inset = None
        self._bar_rounding = 9.0
        self._image_offset_y = 0.0
        self._selected = False

    def render(self, app, icon) -> ImageCellResult:
        self._apply_cursor()
        it = self._open(self.ident or "##image_cell", self._size)
        fbw, fbh = self._tex_aspect
        image_args = (it.dl, icon, it.pmin, it.pmax, fbw, fbh, self._img_rounding, self._fit_mode)
        if self._image_inset is None:
            CustomWidgets.draw_fitted_cell_image(*image_args, offset_y=self._image_offset_y)
        else:
            CustomWidgets.draw_fitted_cell_image(
                *image_args,
                inset=self._image_inset,
                offset_y=self._image_offset_y,
            )
        # 与旧 CustomWidgets.button + draw_cell_border 一致:按鼠标是否落在 cell 矩形内高亮,
        # 避免右上角重叠的关闭钮抢走 is_item_hovered 后描边熄灭。
        highlight = self._selected or it.state.active or mouse_hovering_rect(it.pmin, it.pmax)
        if self._show_border:
            CustomWidgets.draw_cell_border(
                it.dl,
                it.pmin,
                it.pmax,
                highlight,
                self._img_rounding,
            )
        if self._bar_label:
            CustomWidgets.draw_cell_bottom_bar(
                it.dl,
                app,
                it.pmin,
                it.pmax,
                self._bar_label,
                self._bar_color_u32,
                self._bar_text_color,
                rounding=self._bar_rounding,
            )
        result = ImageCellResult(it.clicked, it.state.hovered, it.state.active, it.pmin, it.pmax)
        self._reset()
        return result


class Drag(Control):
    """叶子:自绘数值条。交互使用 Blender 风格的相对数值拖动,视觉自绘。

    ``range(min,max).speed(step).render(value) -> (changed, value)``。
    ``fmt`` 为 ``%d``/``%i`` 时按整数拖动;否则连续浮点拖动。
    ``soft_range(min,max)`` 可选且每次 render 后清除，仅调整拖动映射与填充；
    文本输入和最终上下限仍由 ``range`` 决定。
    """

    click_on = None
    hover_sound = False

    __slots__ = ("_style", "_min", "_max", "_speed", "_fmt", "_text", "_reset_value", "_soft_range")

    def __init__(self, style: DragStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._min = 0.0
        self._max = 1.0
        self._speed = 0.01
        self._fmt = "%.2f"
        self._text = ""
        self._reset_value: float | None = None
        self._soft_range: tuple[float, float] | None = None

    def _get_box(self) -> BoxStyle:
        return self._style.box

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, box=box)

    def style(self, style: DragStyle) -> "Self":
        self._style = style
        return self

    def track(self, color: StateColor | Color | None) -> "Self":
        """设置轨道底色。语义化别名,避免用通用 fill() 覆盖时看不出是在改 track。"""
        self._ov["fill"] = color
        return self

    def value(self, color: StateColor | Color) -> "Self":
        """设置当前值填充色。"""
        self._style = replace(self._style, fill=color)
        return self

    def range(self, vmin: float, vmax: float) -> "Self":
        self._min, self._max = float(vmin), float(vmax)
        return self

    def speed(self, s: float) -> "Self":
        """步进(量化)间隔；整数拖动按 step 对齐，浮点拖动保持连续。"""
        self._speed = s
        return self

    def soft_range(self, vmin: float, vmax: float) -> "Self":
        """Set this render's relative scrub scale without limiting text input."""
        low, high = sorted((float(vmin), float(vmax)))
        self._soft_range = ((low, high) if _math.isfinite(low) and _math.isfinite(high) and high > low else None)
        return self

    def fmt(self, f: str) -> "Self":
        self._fmt = f
        return self

    def text(self, t: str) -> "Self":
        self._text = t
        return self

    def reset_to(self, v: float | None) -> "Self":
        self._reset_value = v
        return self

    def _reset_transient(self) -> None:
        self._text = ""
        self._reset_value = None
        self._soft_range = None

    @staticmethod
    def _snap_to_step(val: float, vmin: float, vmax: float, step: float) -> float:
        if step <= 0 or not _math.isfinite(step):
            return val
        if abs(step - round(step)) < 1e-9 and step >= 1.0:
            snapped = round(val / step) * int(round(step))
            return float(max(vmin, min(vmax, snapped)))
        n = round((val - vmin) / step)
        return max(vmin, min(vmax, vmin + n * step))

    def _uses_int_slider(self) -> bool:
        return self._fmt in ("%d", "%i")

    def render(self, value: float) -> tuple[bool, float]:
        safe_min = min(self._min, self._max)
        safe_max = max(self._min, self._max)
        safe_val = float(value)
        if not all(_math.isfinite(x) for x in (safe_min, safe_max, safe_val)):
            safe_min, safe_max, safe_val = 0.0, 1.0, 0.0
        safe_val = max(safe_min, min(safe_max, safe_val))

        box = self._resolved_box()
        rounding = box.rounding
        self._apply_cursor()
        width, height = CustomWidgets._resolved_item_size(self._control_size())
        item_ident = self._item_ident(self._text or "##drag")

        # DragScalar 保留临时文本输入；真正的拖动数值由共享的 Blender 风格
        # 相对 scrub 计算，避免按下位置直接跳值。
        expected_item_id = imgui.get_id(item_ident)
        previous_temp_input_id = CustomWidgets._num_temp_input_id
        temp_input_was_active = (
            previous_temp_input_id != 0
            and previous_temp_input_id == expected_item_id
            and imgui.temp_input_is_active(previous_temp_input_id)
        )
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
        # Keep DragScalar's native frame rectangle on the same geometry
        # contract as Dropdown/Button.  The helper uses the current font
        # metric that ImGui itself uses for GetFrameHeight().
        # Keep native TempInput text aligned with the custom label/value text
        # instead of pinning it to the control's left edge.
        content_padding = control_content_padding()
        CustomWidgets._push_control_frame_padding(height, padding_x=content_padding)
        hidden_color_count = 0
        if not temp_input_was_active:
            imgui.push_style_color(imgui.Col.FRAME_BG, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.SLIDER_GRAB, _TRANSPARENT)
            imgui.push_style_color(imgui.Col.SLIDER_GRAB_ACTIVE, _TRANSPARENT)
            # DragScalar also renders its formatted value. Hide that native
            # label while the custom row owns display, otherwise two values
            # are visible. TempInput keeps the native text color next frame.
            imgui.push_style_color(imgui.Col.TEXT, _TRANSPARENT)
            hidden_color_count = 6
        imgui.set_next_item_width(width)
        flags = imgui.SliderFlags.ALWAYS_CLAMP
        is_int = self._uses_int_slider()
        value_fmt = "%d" if is_int else safe_numeric_format(self._fmt, "%.2f")
        if is_int:
            int_min = int(_math.ceil(safe_min))
            int_max = int(_math.floor(safe_max))
            if int_min > int_max:
                int_min = int_max = int(round(safe_val))
            native_changed, raw_val = imgui.drag_int(
                item_ident,
                int(round(safe_val)),
                0.0,
                int_min,
                int_max,
                "%d",
                flags,
            )
            native_val = float(raw_val)
            if native_changed:
                native_val = self._snap_to_step(
                    native_val, safe_min, safe_max, self._speed
                )
                native_changed = CustomWidgets._slider_value_changed(
                    safe_val, native_val, safe_min, safe_max
                )
        else:
            native_changed, native_val = imgui.drag_float(
                item_ident,
                safe_val,
                0.0,
                safe_min,
                safe_max,
                value_fmt,
                flags,
            )
        item_id = imgui.get_item_id()
        CustomWidgets._play_item_hover()
        if hidden_color_count:
            imgui.pop_style_color(hidden_color_count)
        imgui.pop_style_var(2)

        temp_input_active = imgui.temp_input_is_active(item_id)

        reset = try_backspace_reset(
            self._reset_value,
            allow_active=temp_input_active,
        )
        if reset is not None:
            if temp_input_active:
                CustomWidgets._num_temp_input_id = item_id
                CustomWidgets.cancel_number_temp_input()
            CustomWidgets.cancel_number_drag()
            self._reset()
            CustomWidgets._play_widget_sound("button", "click", sound_key=self.sound_key)
            return True, max(safe_min, min(safe_max, float(reset)))

        def draw_temp_input_border() -> None:
            """Keep the self-drawn control ring visible over ImGui TempInput."""
            if not box.strokes:
                return
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            state_now = WidgetState(
                imgui.is_item_hovered(),
                imgui.is_item_active(),
                imgui.is_item_activated(),
            )
            draw_stroke_layers(
                imgui.get_window_draw_list(),
                pmin,
                pmax,
                rounding,
                box.strokes,
                state_now,
            )

        if temp_input_active:
            CustomWidgets._num_temp_input_id = item_id
            CustomWidgets.cancel_number_drag()
            draw_temp_input_border()
            if native_changed:
                CustomWidgets._play_slider_sound(
                    safe_val, float(native_val), safe_min, safe_max
                )
            self._reset()
            return native_changed, float(native_val)

        if temp_input_was_active and previous_temp_input_id == item_id:
            CustomWidgets._num_temp_input_id = 0
            CustomWidgets.cancel_number_drag()
            draw_temp_input_border()
            if native_changed:
                CustomWidgets._play_slider_sound(
                    safe_val, float(native_val), safe_min, safe_max
                )
            self._reset()
            return native_changed, float(native_val)

        changed, val = CustomWidgets._blender_number_drag(
            item_id,
            value,
            safe_val,
            safe_min,
            safe_max,
            is_int=is_int,
            soft_range=self._soft_range,
        )
        if is_int and changed:
            val = self._snap_to_step(float(val), safe_min, safe_max, self._speed)
            changed = CustomWidgets._slider_value_changed(
                safe_val, val, safe_min, safe_max
            )
        if changed:
            CustomWidgets._play_slider_sound(
                safe_val, float(val), safe_min, safe_max
            )

        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        dl = imgui.get_window_draw_list()
        it_state = WidgetState(imgui.is_item_hovered(), imgui.is_item_active(), imgui.is_item_activated())
        bar_val = max(safe_min, min(safe_max, val if changed else safe_val))

        cmin, cmax = paint_box(dl, pmin, pmax, box, it_state)
        interaction_stroke = it_state.pick(self._style.interaction_stroke)
        if interaction_stroke is not None and interaction_stroke[3] > 0.0:
            draw_stroke_layers(
                dl,
                pmin,
                pmax,
                rounding,
                ((interaction_stroke, 2.0),),
                STATIC_STATE,
            )
        content_inset = cmin[0] - pmin[0]
        fill_min, fill_max = self._soft_range or (safe_min, safe_max)
        ratio = max(0.0, min(1.0, (bar_val - fill_min) / (fill_max - fill_min))) if fill_max > fill_min else 0.0
        fill_width = max(0.0, (cmax[0] - cmin[0]) * ratio)
        grab_rounding = min(
            max(0.0, rounding - content_inset),
            max(0.0, (cmax[1] - cmin[1]) * 0.5),
            fill_width * 0.5,
        )
        draw_capsule_fill(dl, cmin, cmax, ratio, it_state.pick(self._style.fill), grab_rounding)
        if self._style.grab_strokes and ratio > 0.0:
            grab_max = (cmin[0] + (cmax[0] - cmin[0]) * ratio, cmax[1])
            draw_stroke_layers(dl, cmin, grab_max, grab_rounding, self._style.grab_strokes, it_state)

        label_text = self._text or item_ident.split("##", 1)[0]
        try:
            value_text = value_fmt % bar_val
            # Scrubbing just below zero must not flicker between "0" and "-0".
            if _math.copysign(1.0, bar_val) < 0.0 and value_fmt % -bar_val == value_fmt % 0.0:
                value_text = value_fmt % 0.0
        except (TypeError, ValueError):
            value_text = f"{bar_val:.2f}"
        if not label_text and self._style.value_align is not None:
            draw_ellipsized_text(
                dl,
                cmin,
                cmax,
                value_text,
                it_state.pick(self._style.label),
                self._style.value_align,
            )
        else:
            draw_label_value(
                dl,
                pmin,
                pmax,
                label_text,
                value_text,
                it_state.pick(self._style.label),
                pad_x=content_padding + content_inset,
            )

        self._reset()
        return changed, val


class EnumTile(Control):
    """复合:块容器(单描边) + N 个平铺的单描边纯文字按钮(begin_table 等宽)。

    ``render(items, current) -> (changed, new_value)``。items 为 [(value, text), ...]
    或 [text, ...]。选中项以 style.selected_fill/selected_label 常驻显示。
    可选 ``on_item_hovered(cb)`` 绑定项 hover 回调(粘性,与 sound 同类,非 render 参数)。

    容器尺寸按行数确定性预算(不依赖 auto-resize 子窗口),布局稳健。
    """

    __slots__ = ("_style", "_columns", "_on_item_hovered")

    def __init__(self, style: EnumTileStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._columns = 0
        self._on_item_hovered: Callable[[int, object, str], None] | None = None

    def _get_box(self) -> BoxStyle:
        return self._style.container

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, container=box)

    def style(self, style: EnumTileStyle) -> "Self":
        self._style = style
        return self

    def columns(self, n: int) -> "Self":
        self._columns = n
        return self

    def on_item_hovered(self, cb: Callable[[int, object, str], None] | None) -> "Self":
        self._on_item_hovered = cb
        return self

    def _reset_transient(self) -> None:
        self._columns = 0

    def _layout_metrics(self, rows: int, cols: int) -> tuple[float, float, float, float, float, float]:
        st = self._style
        sp = st.spacing
        pad_l, pad_t, pad_r, pad_b = self._padding if any(self._padding) else (st.padding,) * 4
        avail_w = self._size[0] if self._size[0] > 0 else imgui.get_content_region_avail()[0]
        row_gaps = max(0, rows - 1) * sp
        container_h = self._size[1] if self._size[1] > 0 else rows * st.item_height + row_gaps + pad_t + pad_b
        inner_w = max(1.0, avail_w - pad_l - pad_r)
        inner_h = max(1.0, container_h - pad_t - pad_b - row_gaps)
        btn_w = max(1.0, (inner_w - (cols - 1) * sp) / cols)
        return avail_w, container_h, btn_w, inner_h / rows, pad_l, pad_t

    def render(self, items: list, current) -> tuple[bool, object]:
        st = self._style
        norm = [it if isinstance(it, tuple) else (it, str(it)) for it in items]
        if not norm:
            self._reset()
            return False, current
        cols = self._columns if self._columns > 0 else len(norm)
        cols = max(1, cols)
        rows = (len(norm) + cols - 1) // cols
        sp = st.spacing
        avail_w, container_h, btn_w, h, pad_l, pad_t = self._layout_metrics(rows, cols)
        origin = imgui.get_cursor_screen_pos()
        cmin = origin
        cmax = (origin[0] + avail_w, origin[1] + container_h)
        dl = imgui.get_window_draw_list()
        cbox = self._resolved_box()
        if cbox.fill:
            draw_smooth_rect_filled(
                dl,
                cmin,
                cmax,
                imgui.get_color_u32(STATIC_STATE.pick(cbox.fill)),
                cbox.rounding,
                target="controls",
            )

        changed = False
        new_value = current
        imgui.push_id(self._item_ident("##enum"))
        # 手动确定性网格:逐格 set_cursor_screen_pos + 固定 btn_w,避开 begin_table 列宽塌缩。
        x0 = origin[0] + pad_l
        y0 = origin[1] + pad_t
        for idx, (value, text) in enumerate(norm):
            r, c = divmod(idx, cols)
            imgui.set_cursor_screen_pos((x0 + c * (btn_w + sp), y0 + r * (h + sp)))
            selected = value == current
            if selected:
                item_box = replace(st.item, fill=st.selected_fill)
                label = st.selected_label
            else:
                item_box = st.item
                label = st.item_label
            it = self._open(f"##i{idx}", (btn_w, h))
            text_min, text_max = paint_box(it.dl, it.pmin, it.pmax, item_box, it.state)
            text_pad = max(4.0, imgui.get_style().frame_padding[0])
            text_min = (min(text_max[0], text_min[0] + text_pad), text_min[1])
            text_max = (max(text_min[0], text_max[0] - text_pad), text_max[1])
            truncated = draw_ellipsized_text(
                it.dl,
                text_min,
                text_max,
                text,
                it.state.pick(label),
                (0.5, 0.5),
            )
            if self._on_item_hovered and it.state.hovered:
                self._on_item_hovered(idx, value, text)
            elif truncated and it.state.hovered:
                request_item_tooltip(
                    text,
                    priority=HoverPriority.TRUNCATED_TEXT,
                )
            if it.clicked and not selected:
                changed = True
                new_value = value

        if cbox.strokes:
            draw_stroke_layers(dl, cmin, cmax, cbox.rounding, cbox.strokes)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((avail_w, container_h))
        imgui.pop_id()
        self._reset()
        return changed, new_value


def configure_expanded_enum_tile(
    control: EnumTile,
    *,
    rounding: float | None = None,
    strokes: tuple[StrokeLayer, ...] = (),
    fit_labels: tuple[str, ...] = (),
) -> EnumTile:
    """Apply the shared expanded-enum layout used by model parameters."""

    theme = get_theme()
    frame_rounding = (
        theme.radius.control_inner if rounding is None else max(0.0, float(rounding))
    )
    frame_padding_x, frame_padding_y = imgui.get_style().frame_padding
    row_height = (imgui.get_text_line_height() + frame_padding_y * 2.0) * 0.8
    row_height += frame_padding_y * 2.0 + sum(
        max(0.0, float(width)) for _color, width in strokes
    )
    padding = tuple(value * 1.2 for value in theme.spacing.card_padding)
    style = enum_tile_style(rounding=frame_rounding * 0.5)
    if fit_labels:
        item_inset = sum(width for _color, width in style.item.strokes)
        min_width = max(_dropdown_text_widths(fit_labels)) + 2.0 * (max(4.0, frame_padding_x) + item_inset)
        inner_width = max(0.0, imgui.get_content_region_avail()[0] - 2.0 * padding[0])
        columns = max(1, min(len(fit_labels), int((inner_width + style.spacing) / (min_width + style.spacing))))
        rows = (len(fit_labels) + columns - 1) // columns
        row_height += (rows - 1) * (max(1.0, row_height - 2.0 * padding[1]) + style.spacing)
        control.columns(columns)
    return (
        control.style(style)
        .stroke(*strokes)
        .size(0, row_height)
        .padding(*padding)
    )


def _segmented_item_widths(
    available_width: float,
    preferred_widths: list[float] | tuple[float, ...],
    min_item_width: float,
) -> tuple[float, ...]:
    """Allocate one stable row while preserving longer labels when possible."""

    count = len(preferred_widths)
    if count == 0:
        return ()
    available = max(float(count), float(available_width))
    minimum = max(1.0, float(min_item_width))
    preferred = [max(minimum, float(width)) for width in preferred_widths]
    total_preferred = sum(preferred)
    if available >= total_preferred:
        extra = (available - total_preferred) / count
        widths = [width + extra for width in preferred]
    else:
        total_minimum = minimum * count
        if available <= total_minimum:
            widths = [available / count] * count
        else:
            scale = (available - total_minimum) / max(
                1e-6,
                total_preferred - total_minimum,
            )
            widths = [minimum + (width - minimum) * scale for width in preferred]
    widths[-1] += available - sum(widths)
    return tuple(widths)


def segmented_control_min_width(style: SegmentedControlStyle, labels) -> float:
    """The width at which ``SegmentedControl`` shows every label whole with ``style``.

    Measured with the current font, the same way ``render`` lays items out.
    """
    stroke_inset = max(
        sum(max(0.0, float(width)) for _color, width in style.item.strokes),
        sum(max(0.0, float(width)) for _color, width in style.selected_item.strokes),
    )
    preferred = [max(style.min_item_width, width + (style.text_padding + stroke_inset) * 2.0)
                 for width in _dropdown_text_widths(labels)]
    return sum(preferred) + max(0.0, style.container_padding) * 2.0 if preferred else 0.0


class SegmentedControl(Control):
    """Standard single-row control for selecting exactly one labeled option."""

    __slots__ = ("_style", "_on_item_hovered")

    def __init__(self, style: SegmentedControlStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._on_item_hovered: Callable[[int, object, str], None] | None = None

    def _get_box(self) -> BoxStyle:
        return self._style.container

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, container=box)

    def style(self, style: SegmentedControlStyle) -> "Self":
        self._style = style
        return self

    def on_item_hovered(
        self,
        callback: Callable[[int, object, str], None] | None,
    ) -> "Self":
        self._on_item_hovered = callback
        return self

    @staticmethod
    def preferred_width(
        labels: list[str] | tuple[str, ...],
        *,
        text_padding: float = 12.0,
        min_item_width: float = 44.0,
        container_padding: float = 3.0,
        item_stroke_inset: float = 3.0,
    ) -> float:
        text_pad = max(0.0, float(text_padding)) * 2.0
        stroke_pad = max(0.0, float(item_stroke_inset)) * 2.0
        minimum = max(1.0, float(min_item_width))
        label_widths = _dropdown_text_widths(labels)
        return max(0.0, float(container_padding)) * 2.0 + sum(
            max(
                minimum,
                width + text_pad + stroke_pad,
            )
            for width in label_widths
        )

    def render(self, items: list, current) -> tuple[bool, object]:
        st = self._style
        norm = [it if isinstance(it, tuple) else (it, str(it)) for it in items]
        if not norm:
            self._reset()
            return False, current

        available_width = (
            self._size[0]
            if self._size[0] > 0
            else imgui.get_content_region_avail()[0]
        )
        available_width = max(1.0, float(available_width))
        height = (
            self._size[1]
            if self._size[1] > 0
            else st.item_height + st.container_padding * 2.0
        )
        height = max(1.0, float(height))
        origin = imgui.get_cursor_screen_pos()
        cmin = origin
        cmax = (origin[0] + available_width, origin[1] + height)
        dl = imgui.get_window_draw_list()
        container = self._resolved_box()
        paint_box(dl, cmin, cmax, container, STATIC_STATE)

        inset = min(
            max(0.0, st.container_padding),
            available_width * 0.5,
            height * 0.5,
        )
        inner_width = max(1.0, available_width - inset * 2.0)
        inner_height = max(1.0, height - inset * 2.0)
        item_stroke_inset = max(
            sum(max(0.0, float(width)) for _color, width in st.item.strokes),
            sum(
                max(0.0, float(width))
                for _color, width in st.selected_item.strokes
            ),
        )
        label_widths = _dropdown_text_widths(text for _value, text in norm)
        preferred_widths = [
            max(
                st.min_item_width,
                width + (st.text_padding + item_stroke_inset) * 2.0,
            )
            for width in label_widths
        ]
        item_widths = _segmented_item_widths(
            inner_width,
            preferred_widths,
            st.min_item_width,
        )

        changed = False
        new_value = current
        x = origin[0] + inset
        y = origin[1] + inset
        imgui.push_id(self._item_ident("##segment"))
        for idx, ((value, text), item_width) in enumerate(zip(norm, item_widths)):
            imgui.set_cursor_screen_pos((x, y))
            selected = value == current
            it = self._open(f"##i{idx}", (item_width, inner_height))
            item_box = st.selected_item if selected else st.item
            label = st.selected_label if selected else st.item_label
            text_min, text_max = paint_box(
                it.dl,
                it.pmin,
                it.pmax,
                item_box,
                it.state,
            )
            if selected and get_theme().name == "neon" and not imgui.get_item_flags() & _ITEM_DISABLED:
                draw_settings_selection_rim(it.dl, it.pmin, it.pmax, radius=item_box.rounding)
            text_pad = min(
                st.text_padding,
                max(0.0, (text_max[0] - text_min[0]) * 0.25),
            )
            text_min = (min(text_max[0], text_min[0] + text_pad), text_min[1])
            text_max = (max(text_min[0], text_max[0] - text_pad), text_max[1])
            truncated = draw_ellipsized_text(
                it.dl,
                text_min,
                text_max,
                str(text),
                it.state.pick(label),
                (0.5, 0.5),
            )
            if self._on_item_hovered and it.state.hovered:
                self._on_item_hovered(idx, value, str(text))
            elif truncated and it.state.hovered:
                request_item_tooltip(
                    str(text),
                    priority=HoverPriority.TRUNCATED_TEXT,
                )
            if it.clicked and not selected:
                changed = True
                new_value = value
            x += item_width

        if container.strokes:
            draw_stroke_layers(
                dl,
                cmin,
                cmax,
                container.rounding,
                container.strokes,
            )
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((available_width, height))
        imgui.pop_id()
        self._reset()
        return changed, new_value


_dropdown_width_font = None
_dropdown_width_font_size = None


@lru_cache(maxsize=2048)
def _dropdown_label_width(text: str) -> float:
    return imgui.calc_text_size(text)[0]


def _dropdown_text_widths(labels):
    """Measure labels with the current font, reusing only font-stable widths."""
    global _dropdown_width_font, _dropdown_width_font_size
    font, size = imgui.get_font(), imgui.get_font_size()
    if font is not _dropdown_width_font or size != _dropdown_width_font_size:
        _dropdown_label_width.cache_clear()
        _dropdown_width_font, _dropdown_width_font_size = font, size
    return (_dropdown_label_width(str(text)) for text in labels)


def _dropdown_max_text_width(options) -> float:
    return max(_dropdown_text_widths(text for _, text in options), default=0.0)


def _dropdown_visible_indices(count: int, row_height: float, clip: bool):
    if not clip or count <= _DROPDOWN_MAX_VISIBLE_ITEMS or not hasattr(imgui, "ListClipper"):
        yield from range(count)
        return
    clipper = imgui.ListClipper()
    clipper.begin(count, row_height)
    try:
        while clipper.step():
            yield from range(clipper.display_start, clipper.display_end)
    finally:
        clipper.end()


class Dropdown(Control):
    """复合:自绘下拉框(本体盒子 + 箭头) + 弹窗(项为纯文字按钮)。

    ``render(preview, items, current) -> (changed, new_value)``。圆角解耦:本体在
    style.box.rounding,弹窗在 style.popup_rounding,项在 style.item.box.rounding。
    """

    __slots__ = (
        "_style",
        "_trigger_hovered",
        "_trigger_rect",
        "_popup_rect",
        "_preview_truncated",
        "_item_tail_width",
        "_item_tail_builder",
        "_item_overlay",
    )

    def __init__(self, style: DropdownStyle, ident: str = ""):
        super().__init__(ident)
        self._style = style
        self._trigger_hovered = False
        self._trigger_rect: tuple[Vec2, Vec2] | None = None
        self._popup_rect: tuple[Vec2, Vec2] | None = None
        self._preview_truncated = False
        self._item_tail_width = 0.0
        self._item_tail_builder: Callable[[DropdownItemContext], None] | None = None
        self._item_overlay: Callable[[DropdownItemContext], None] | None = None

    def _get_box(self) -> BoxStyle:
        return self._style.box

    def _set_box(self, box: BoxStyle) -> None:
        self._style = replace(self._style, box=box)

    def style(self, style: DropdownStyle) -> "Self":
        self._style = style
        return self

    def item_tail(
        self,
        width: float,
        builder: Callable[[DropdownItemContext], None] | None,
    ) -> "Self":
        """绑定下拉项行尾 builder（粘性配置）。

        Dropdown 只为行尾保留布局并提供只读上下文；调用 builder 前 cursor 已
        位于 ``tail_position``。builder 负责构建控件、处理点击，以及在需要时
        调用 ``imgui.close_current_popup()``。
        传入 ``None`` 可移除行尾内容。
        """
        self._item_tail_width = max(0.0, float(width)) if builder else 0.0
        self._item_tail_builder = builder
        return self

    def item_overlay(
        self,
        overlay: Callable[[DropdownItemContext], None] | None,
    ) -> "Self":
        """绑定下拉项装饰 overlay（粘性配置）。

        每个可见项画完底板与文字后调用一次, 只拿到只读上下文, 不占布局、
        不改变点击协议; 适合给特定项叠加徽标或外框特效。传入 ``None`` 移除。
        """
        self._item_overlay = overlay
        return self

    @property
    def trigger_hovered(self) -> bool:
        """上一帧 render 中触发器是否 hover(供 tooltip 等面板层逻辑使用)。"""
        return self._trigger_hovered

    @property
    def trigger_rect(self) -> tuple[Vec2, Vec2] | None:
        """Last rendered trigger bounds in screen space."""
        return self._trigger_rect

    @property
    def popup_rect(self) -> tuple[Vec2, Vec2] | None:
        """Last visible popup bounds in screen space."""
        return self._popup_rect

    def popup_hit_test(self, position: Vec2) -> bool:
        rect = self._popup_rect
        if rect is None:
            return False
        (x1, y1), (x2, y2) = rect
        x, y = position
        return x1 <= x <= x2 and y1 <= y <= y2

    @property
    def preview_truncated(self) -> bool:
        """上一帧 render 中当前值是否因可用宽度不足而显示了省略号。"""
        return self._preview_truncated

    def render(self, preview: str, items: list, current) -> tuple[bool, object]:
        st = self._style
        ident = self._item_ident("##dropdown")
        popup_id = f"{ident}##popup"
        is_open = imgui.is_popup_open(popup_id)
        box = self._resolved_box()

        self._apply_cursor()
        control_size = self._control_size()
        it = self._open(ident, control_size)
        box_min, box_max = it.pmin, it.pmax
        cmin, cmax = paint_box(it.dl, it.pmin, it.pmax, box, it.state)
        trigger_min, trigger_max = self._content_rect(cmin, cmax)
        pad = 0.0 if self._padding != (0.0, 0.0, 0.0, 0.0) else 12.0
        # 箭头尺寸/垂直居中基于描边内完整高度;padding 只内缩文本,不应缩小箭头。
        box_h = cmax[1] - cmin[1]
        arrow = min(box_h, st.arrow_size) if st.arrow_size > 0 else box_h * 0.4
        rmin = (trigger_max[0] - pad - arrow, cmin[1])
        rmax = (trigger_max[0] - pad, cmax[1])
        arrow_gap = max(4.0, imgui.get_style().frame_padding[0])
        # padding 只约束横向文字空间；Y 继续使用描边内完整高度，保持原有垂直居中。
        text_min = (min(trigger_max[0], trigger_min[0] + pad), cmin[1])
        text_max = (max(text_min[0], rmin[0] - arrow_gap), cmax[1])
        self._preview_truncated = draw_ellipsized_text(
            it.dl,
            text_min,
            text_max,
            preview,
            it.state.pick(st.label),
        )
        if st.arrow_icon is None:
            draw_dropdown_arrow(it.dl, rmin, rmax, st.arrow_tint, expanded=is_open)
        else:
            icon = (st.arrow_icon_open or st.arrow_icon) if is_open else st.arrow_icon
            draw_centered_icon(it.dl, rmin, rmax, icon, (arrow, arrow), st.arrow_tint)
        if it.clicked:
            imgui.open_popup(popup_id)
        self._trigger_hovered = it.state.hovered
        self._trigger_rect = (box_min, box_max)
        if not is_open and not it.clicked:
            self._popup_rect = None
            self._reset()
            return False, current

        norm = [it if isinstance(it, tuple) else (it, str(it)) for it in items]
        changed = False
        new_value = current
        th = get_theme()
        dropdown = th.controls.dropdown
        stroke = dropdown.popup_stroke
        border = stroke.outer
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, th.spacing.child_item_spacing)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, stroke.thickness or 0.0)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, th.spacing.window_padding)
        popup_bg = st.popup_bg or dropdown.popup_bg
        imgui.push_style_color(imgui.Col.POPUP_BG, popup_bg)
        imgui.push_style_color(imgui.Col.BORDER, border or _TRANSPARENT)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, st.popup_rounding)
        fp = imgui.get_style().frame_padding
        # Popup rows are the same control family as the trigger.  Reuse the
        # effective trigger height so an explicit positive height remains
        # consistent; omitted/non-positive heights already resolve to the
        # theme token in ``_control_size``.
        # The popup's invisible item is laid out inside ImGui's framed popup
        # row.  Reserve the two edge pixels consumed by that native row so
        # the painted option surface has the same visible height as its
        # trigger instead of appearing a few pixels taller.
        popup_item_h = max(1.0, control_size[1] - 2.0)
        popup_w = box_max[0] - box_min[0]
        max_popup_w = popup_w
        tail_width = self._item_tail_width if self._item_tail_builder else 0.0
        # set_next_window_size 接收的是整个 popup 的宽度，而选项实际绘制在
        # window_padding 内侧。之前这里只预算了文字和 frame padding，紧凑
        # 下拉框中的最长选项会因此少掉左右 window padding 并被省略号裁剪。
        window_pad_x = imgui.get_style().window_padding[0]
        # 选中项会常驻 popup_item 的描边；paint_box 会把这层描边从左右
        # 内容区各内缩一次。Neon 等主题的描边较粗（5px），必须一并预算。
        selected_stroke_x = dropdown.popup_item.stroke.width * 2
        text_safety_x = max(4.0, fp[0] * 0.25)
        if norm:
            max_popup_w = max(
                max_popup_w,
                _dropdown_max_text_width(norm)
                + fp[0] * 2
                + tail_width
                + window_pad_x * 2
                + selected_stroke_x
                + text_safety_x,
            )
        vp = imgui.get_main_viewport()
        popup_margin = max(4.0, fp[0])
        max_popup_w = min(max_popup_w, max(1.0, vp.work_size[0] - popup_margin * 2))
        # 预估弹窗高度(项高 + item_spacing + 上下 window_padding),超过可见项上限则定高滚动;
        # 定位交给 _combo_popup_pos 做"放不下就翻转/换边"的避让。
        gstyle = imgui.get_style()
        spacing_y = gstyle.item_spacing[1]
        pad_y = gstyle.window_padding[1]
        n = max(1, len(norm))
        est_h = (popup_item_h + spacing_y) * n - spacing_y + pad_y * 2
        max_h = (popup_item_h + spacing_y) * _DROPDOWN_MAX_VISIBLE_ITEMS - spacing_y + pad_y * 2
        popup_h = min(est_h, max_h)
        imgui.set_next_window_pos(_combo_popup_pos(box_min, box_max, (max_popup_w, popup_h)))
        imgui.set_next_window_size((max_popup_w, max_h if est_h > max_h else 0))
        popup_visible = imgui.begin_popup(popup_id)
        if popup_visible:
            popup_pos = tuple(imgui.get_window_pos())
            popup_size = tuple(imgui.get_window_size())
            self._popup_rect = (
                popup_pos,
                (popup_pos[0] + popup_size[0], popup_pos[1] + popup_size[1]),
            )
            item = st.item
            # Tail builders may own child popups or submit variable-height items.
            # Keep their lifecycle intact until they expose a clipping contract.
            for idx in _dropdown_visible_indices(
                len(norm), popup_item_h + spacing_y, self._item_tail_builder is None,
            ):
                value, text = norm[idx]
                selected = value == current
                ibox = item.box
                if selected and st.selected_box is not None:
                    ibox = st.selected_box
                elif selected:
                    item_stroke = dropdown.popup_item.stroke
                    # 从 StateColor 里取 hover 色作为"始终可见"的描边
                    outer = item_stroke.outer
                    if isinstance(outer, StateColor):
                        outer = outer.hovered
                    strokes = stroke_layers(replace(item_stroke, outer=outer))
                    ibox = replace(item.box, fill=state(st.item_selected_fill), strokes=strokes)
                item_tail_width = (
                    min(
                        tail_width,
                        max(0.0, imgui.get_content_region_avail()[0] - 1.0),
                    )
                    if self._item_tail_builder
                    else 0.0
                )
                select_width = (
                    max(1.0, imgui.get_content_region_avail()[0] - item_tail_width)
                    if self._item_tail_builder
                    else -1.0
                )
                it = self._open(f"##di{idx}", (select_width, popup_item_h))
                visual_max = (it.pmax[0] + item_tail_width, it.pmax[1])
                # is_mouse_hovering_rect 只做几何测试，会穿过位于上层的子 popup。
                # 先检查当前 popup 窗口是否可 hover，才能安全地把行尾区域并入
                # 整行 hover；二级下拉打开时一级列表不得跟随其后的鼠标移动。
                tail_hovered = (
                    imgui.is_window_hovered()
                    and imgui.is_mouse_hovering_rect(
                        it.pmin,
                        visual_max,
                    )
                )
                item_hovered = it.state.hovered or tail_hovered
                visual_state = WidgetState(
                    hovered=item_hovered,
                    active=it.state.active,
                    activated=it.state.activated,
                )
                text_min, text_max = paint_box(
                    it.dl,
                    it.pmin,
                    visual_max,
                    ibox,
                    visual_state,
                )
                text_min = (min(text_max[0], text_min[0] + fp[0]), text_min[1])
                text_max = (
                    max(text_min[0], text_max[0] - fp[0] - item_tail_width),
                    text_max[1],
                )
                truncated = draw_ellipsized_text(
                    it.dl,
                    text_min,
                    text_max,
                    str(text),
                    it.state.pick(item.label),
                )
                if truncated and it.state.hovered:
                    request_item_tooltip(
                        str(text),
                        priority=HoverPriority.TRUNCATED_TEXT,
                    )
                if self._item_overlay is not None or self._item_tail_builder is not None:
                    if self._item_tail_builder is not None:
                        imgui.same_line(0.0, 0.0)
                    tail_position = imgui.get_cursor_screen_pos()
                    context = DropdownItemContext(
                        index=idx,
                        value=value,
                        text=str(text),
                        selected=selected,
                        hovered=item_hovered,
                        position=it.pmin,
                        size=(
                            visual_max[0] - it.pmin[0],
                            visual_max[1] - it.pmin[1],
                        ),
                        tail_position=tail_position,
                        tail_size=(item_tail_width, popup_item_h),
                    )
                    if self._item_overlay is not None:
                        self._item_overlay(context)
                    if self._item_tail_builder is not None:
                        imgui.push_id(f"##tail{idx}")
                        try:
                            self._item_tail_builder(context)
                        finally:
                            imgui.pop_id()
                if it.clicked:
                    changed = True
                    new_value = value
                    imgui.close_current_popup()
            imgui.end_popup()
        else:
            self._popup_rect = None
        imgui.pop_style_var()
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)
        self._reset()
        return changed, new_value
