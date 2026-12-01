"""视口通知栈 (macOS 通知中心风格) 的 ImGui 渲染层。

数据来自全局 NotificationCenter (src/notification), 它是通用设施: agent
回合结束 / 定时任务失败是内置事件源, 生成任务等其他子系统可经
``notification.notify()`` 推送同样的卡片 (带 key 时复用卡片做进度更新)。
每个 AIStudio 实例持有独立的动画状态, 因此每个打开 Studio 的视口都在
右上角显示同一份通知栈。交互直接走 ImGui (与 Bubble toast 相同的窗口 +
invisible_button 模式), 无需额外的事件拦截。

交互约定:
- hover 卡片正文区域: 内容被截断时在卡片左侧弹出完整预览 (列表宽高
  不变), 预览左滑进场 / 右滑出场并伴随透明渐变
- 右上角控件: 图钉按钮点击切换锁定; × 关闭 (锁定时隐藏, 不可关闭)
- 左滑过阈值松开: 切换锁定; 锁定的通知不会被关闭 / 全部清除 / 溢出淘汰
- 右滑过阈值松开: 关闭, 出场动效与点 × 一致 (从滑动位置继续滑出)
- 卡片随拖拽整体平移不被裁剪; 滑动露出的槽位空隙显示动作提示图标
- 拖拽带橡皮筋阻尼: 阈值内 1:1, 超出后阻力渐增至上限, 松手回弹
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ..gui.app.themes import get_theme
from ..gui.app.themes.base import Palette
from ..gui.paint import draw_circle_filled, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.viewport_regions import get_chrome_insets
from ...notification.center import (
    DISMISS_SECONDS,
    Notification,
    NotificationCenter,
)
from .utils import _T

if TYPE_CHECKING:
    from .app import AIStudio

_MAX_VISIBLE = 5
_MAX_BODY_LINES = 3
_WIDTH = 332.0
_MIN_WIDTH = 150.0
_MARGIN = 14.0
_GAP = 8.0
_PAD_X = 12.0
_PAD_Y = 9.0
_ACCENT_WIDTH = 3.0
_ICON_SIZE = 14.0
_ICON_TEXT_GAP = 6.0
_CLOSE_SIZE = 20.0
_CLOSE_CROSS = 3.5
_CONTROL_GAP = 2.0
_BODY_GAP = 3.0
_FOOTER_PAD_X = 10.0
_FOOTER_PAD_Y = 4.0
_ENTER_DURATION = 0.28
_ENTER_STAGGER = 0.06
_STACK_LERP_SPEED = 14.0
_SPRING_SPEED = 16.0
# 滑动手势: 位移超过卡片宽度该比例后松开才触发动作, 否则回弹。
_SWIPE_THRESHOLD_FRAC = 0.32
_SWIPE_HINT_MIN_DRAG = 6.0
# 橡皮筋阻尼: 阈值内 1:1 跟手, 超出后阻力渐增, 视觉位移渐近于
# threshold * (1 + _RUBBER_MAX_OVERSHOOT_FRAC), 不会无限拖走也没有硬卡死。
_RUBBER_FACTOR = 0.55
_RUBBER_MAX_OVERSHOOT_FRAC = 0.45
# 原始拖拽量的记录上限 (阈值倍数): 视觉早已饱和, 限制它让回弹立即启动。
_RAW_DRAG_LIMIT_MULT = 3.0
_HINT_ICON_SIZE = 16.0
_HINT_CROSS = 5.0
# hover 预览: 卡片左侧的完整内容弹层 (不改变列表布局)。
_PREVIEW_MAX_BODY_LINES = 16
_PREVIEW_TITLE_LINES = 2
_PREVIEW_ENTER_SECONDS = 0.16
_PREVIEW_EXIT_SECONDS = 0.14
_PREVIEW_SLIDE = 28.0

_SEVERITY_ICONS = {
    "info": "common/status/info",
    "success": "common/status/check_success",
    "warning": "common/status/warning",
    "error": "common/status/warning",
}
_PIN_ICON = "prompt/picker_pinned"
_UNPIN_ICON = "prompt/picker_unpinned"

_WINDOW_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_BACKGROUND
    | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
)
# 预览弹层只做展示, 不参与命中 (指针移入等同离开卡片, 预览自然关闭)。
_PREVIEW_FLAGS = _WINDOW_FLAGS | imgui.WindowFlags.NO_INPUTS


@contextmanager
def _toast_window(
    window_id: str,
    x: float,
    y: float,
    width: float,
    height: float,
    flags: int,
) -> Iterator[bool]:
    """通知窗口的公共样板: 固定位置/尺寸/零边距, 异常安全地配对 end。"""
    imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
    imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
    try:
        yield imgui.begin(window_id, False, flags)[0]
    finally:
        imgui.end()
        imgui.pop_style_var(2)


def _rubber_band(value: float, threshold: float) -> float:
    """滑动位移的阻尼映射 (iOS 橡皮筋手感)。

    阈值内 1:1 跟手; 超出后每多拖一段, 视觉位移增量递减,
    渐近于 ``threshold * (1 + _RUBBER_MAX_OVERSHOOT_FRAC)``。
    """
    magnitude = abs(value)
    if magnitude <= threshold:
        return value
    max_overshoot = threshold * _RUBBER_MAX_OVERSHOOT_FRAC
    overshoot = magnitude - threshold
    ratio = overshoot * _RUBBER_FACTOR / max_overshoot
    damped = max_overshoot * (ratio / (ratio + 1.0))
    magnitude = threshold + damped
    return magnitude if value >= 0.0 else -magnitude


def _severity_color(palette: Palette, severity: str) -> tuple[float, float, float, float]:
    if severity == "success":
        return palette.success
    if severity == "warning":
        return palette.warning
    if severity == "error":
        return palette.danger
    return palette.accent


def _ellipsize(
    text: str,
    max_width: float,
    calc_text_size: Callable[[str], tuple[float, float]],
) -> str:
    if calc_text_size(text)[0] <= max_width:
        return text
    ellipsis = "…"
    if calc_text_size(ellipsis)[0] > max_width:
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if calc_text_size(text[:mid] + ellipsis)[0] <= max_width:
            low = mid
        else:
            high = mid - 1
    return (text[:low].rstrip() + ellipsis) if low > 0 else ellipsis


def _wrap_lines(
    text: str,
    max_width: float,
    max_lines: int,
    calc_text_size: Callable[[str], tuple[float, float]],
) -> list[str]:
    """按渲染宽度逐字换行 (中英文混排), 超出行数时末行加省略号。"""
    if not text:
        return []
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if current and calc_text_size(candidate)[0] > max_width:
            lines.append(current)
            if len(lines) >= max_lines:
                break
            current = char
        else:
            current = candidate
    else:
        if current:
            lines.append(current)
        return lines
    remainder = text[sum(len(line) for line in lines):]
    if remainder:
        lines[-1] = _ellipsize(lines[-1] + remainder, max_width, calc_text_size)
    return lines


@dataclass
class _CardAnim:
    seen_at: float
    stack_y: float
    drag_x: float = 0.0
    dragging: bool = False
    drag_origin: float = 0.0
    press_x: float = 0.0
    # 上一帧的 hover 状态: hovered 用于整卡高亮, body_hovered 只覆盖
    # 正文区域, 是预览弹层的触发条件。
    hovered: bool = False
    body_hovered: bool = False
    # 折叠态文本的度量缓存 (逐字换行较贵, 内容/宽度/字号不变时复用)。
    text_key: tuple[str, str, float, float] | None = None
    title_text: str = ""
    body_lines: list[str] = field(default_factory=list)


@dataclass
class _PreviewState:
    """预览弹层的栈级状态机: 支撑进场/出场动画 (出场时源卡片可能已消失)。"""

    item: Notification
    title_lines: list[str]
    body_lines: list[str]
    slot_y: float
    enter_at: float
    content_key: tuple[str, str, float]
    exit_at: float | None = None


class NotificationStack:
    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self._anims: dict[str, _CardAnim] = {}
        self._preview: _PreviewState | None = None
        self._last_time = time.time()

    # ------------------------------------------------------------------
    # 布局与文本
    def _anim_for(
        self,
        item: Notification,
        slot: int,
        target_y: float,
        now: float,
    ) -> _CardAnim:
        anim = self._anims.get(item.id)
        if anim is None:
            anim = _CardAnim(seen_at=now + slot * _ENTER_STAGGER, stack_y=target_y)
            self._anims[item.id] = anim
        return anim

    def _right_anchor(self, display_w: float, right_inset: float) -> float:
        """通知右缘: 视口右缘减 chrome, 并避让右侧面板列 (历史面板 / 侧边栏)。

        右列面板是可聚焦窗口, 点击后会被 ImGui 提到通知之上; 靠避让而不是
        叠放, 通知就不会被后聚焦的面板遮挡。
        """
        anchor = display_w - right_inset
        history_rect = self.app.history_panel.window_rect
        if history_rect is not None and history_rect[2] > 0.0:
            anchor = min(anchor, history_rect[0])
        sidebar_rect = self.app.sidebar_panel.win_rect
        if sidebar_rect[2] > 0.0:
            anchor = min(anchor, sidebar_rect[0])
        return anchor - _MARGIN

    @staticmethod
    def _select_visible(items: list[Notification]) -> tuple[list[Notification], int]:
        """可见条目 (新→旧) 与隐藏数。

        锁定条目始终保留 (否则被新消息顶出视野后无法解锁),
        剩余槽位给最新的未锁定条目。
        """
        locked_ids = {item.id for item in items if item.locked}
        unlocked = [item for item in items if not item.locked]
        slots_left = max(0, _MAX_VISIBLE - len(locked_ids))
        selected_ids = set(locked_ids)
        if slots_left:
            selected_ids.update(item.id for item in unlocked[-slots_left:])
        visible = [item for item in reversed(items) if item.id in selected_ids]
        return visible, len(items) - len(visible)

    @staticmethod
    def _card_text(
        item: Notification,
        anim: _CardAnim,
        text_width: float,
        font_size: float,
    ) -> tuple[str, list[str]]:
        """卡片折叠态文本: 标题单行省略 + 正文 ≤ _MAX_BODY_LINES 行。"""
        key = (item.title, item.body, text_width, font_size)
        if anim.text_key != key:
            calc = imgui.calc_text_size
            anim.text_key = key
            anim.title_text = _ellipsize(item.title, text_width - _CLOSE_SIZE, calc)
            anim.body_lines = _wrap_lines(
                item.body, text_width, _MAX_BODY_LINES, calc
            )
        return anim.title_text, anim.body_lines

    @staticmethod
    def _preview_content(
        item: Notification,
        text_width: float,
        collapsed_body: list[str],
    ) -> tuple[list[str], list[str]] | None:
        """预览的标题/正文行; 卡片已完整展示 (无截断) 时返回 None。"""
        calc = imgui.calc_text_size
        card_title = _ellipsize(item.title, text_width - _CLOSE_SIZE, calc)
        body_lines = _wrap_lines(
            item.body, text_width, _PREVIEW_MAX_BODY_LINES, calc
        )
        if card_title == item.title and body_lines == collapsed_body:
            return None
        title_lines = _wrap_lines(
            item.title, text_width, _PREVIEW_TITLE_LINES, calc
        )
        return title_lines, body_lines

    # ------------------------------------------------------------------
    # 主入口
    def draw_and_update(self) -> None:
        now = time.time()
        items = [item for item in NotificationCenter.snapshot(now) if item.presentation == "stack"]
        if not items:
            self._anims.clear()
            self._preview = None
            self._last_time = now
            return

        app = self.app
        display_w = float(app.io.display_size[0])
        display_h = float(app.io.display_size[1])
        scale = max(app.screen_scale, 1e-6)
        insets = get_chrome_insets()
        left_inset = insets.left / scale
        right_inset = insets.right / scale
        top_inset = insets.top / scale
        anchor_x = self._right_anchor(display_w, right_inset)
        width = min(_WIDTH, anchor_x - left_inset - _MARGIN)
        if width < _MIN_WIDTH:
            # 空余画布过窄时退回视口右缘 (覆盖面板绘制), 保证通知仍然可见。
            anchor_x = display_w - right_inset - _MARGIN
            width = min(_WIDTH, display_w - left_inset - right_inset - _MARGIN * 2.0)
            if width < _MIN_WIDTH:
                self._preview = None
                return

        dt = min(max(now - self._last_time, 0.0), 0.05)
        self._last_time = now
        lerp = min(1.0, _STACK_LERP_SPEED * dt)
        spring = min(1.0, _SPRING_SPEED * dt)

        line_h = imgui.get_text_line_height_with_spacing()
        font_size = imgui.get_font_size()
        text_width = width - _ACCENT_WIDTH - _PAD_X * 2.0
        threshold = width * _SWIPE_THRESHOLD_FRAC

        visible, hidden_count = self._select_visible(items)
        slot_x = anchor_x - width
        anchor_y = top_inset + _MARGIN
        stack_cursor = 0.0
        footer_y = anchor_y
        preview_item: Notification | None = None
        preview_collapsed: list[str] = []
        preview_y = anchor_y

        for slot, item in enumerate(visible):
            anim = self._anim_for(item, slot, stack_cursor, now)
            _title, body_lines = self._card_text(item, anim, text_width, font_size)
            height = _PAD_Y * 2.0 + line_h * (1 + (1 if item.title else 0))
            if body_lines:
                height += _BODY_GAP + line_h * len(body_lines)

            anim.stack_y += (stack_cursor - anim.stack_y) * lerp
            if abs(stack_cursor - anim.stack_y) < 0.5:
                anim.stack_y = stack_cursor
            stack_cursor += height + _GAP

            enter = min(1.0, max(0.0, (now - anim.seen_at) / _ENTER_DURATION))
            eased = 1.0 - (1.0 - enter) ** 3
            alpha = eased
            # 松手回弹; 关闭中冻结拖拽偏移, 让出场从滑动位置继续。
            if not anim.dragging and not item.is_dismissing and anim.drag_x:
                anim.drag_x += (0.0 - anim.drag_x) * spring
                if abs(anim.drag_x) < 0.5:
                    anim.drag_x = 0.0
            offset_x = (1.0 - eased) * (width + _MARGIN * 1.5) + _rubber_band(
                anim.drag_x, threshold
            )
            if item.is_dismissing:
                fade = min(1.0, (now - item.dismissed_at) / DISMISS_SECONDS)
                alpha *= 1.0 - fade
                offset_x += fade * fade * width * 0.45
            if alpha <= 0.01:
                continue

            y = anchor_y + anim.stack_y
            footer_y = max(footer_y, y + height)
            self._draw_card(
                item,
                anim,
                slot_x,
                y,
                width,
                height,
                alpha,
                offset_x,
                line_h,
                font_size,
            )
            if (
                anim.body_hovered
                and not item.is_dismissing
                and not anim.dragging
                and abs(anim.drag_x) < 1.0
            ):
                preview_item = item
                preview_collapsed = body_lines
                preview_y = y

        active_count = sum(1 for item in items if not item.is_dismissing)
        clearable = any(
            not item.is_dismissing and not item.locked for item in items
        )
        if active_count > 1 and clearable:
            self._draw_clear_all(anchor_x, footer_y + _GAP * 0.8, hidden_count)

        self._update_preview_state(
            preview_item, preview_collapsed, preview_y, text_width, now
        )
        if self._preview is not None:
            finished = self._draw_preview(
                self._preview,
                slot_x,
                width,
                left_bound=left_inset + _MARGIN,
                bottom_bound=display_h - _MARGIN,
                line_h=line_h,
                font_size=font_size,
                now=now,
            )
            if finished:
                self._preview = None

        live_ids = {item.id for item in items}
        for stale_id in tuple(self._anims):
            if stale_id not in live_ids:
                self._anims.pop(stale_id)

    def _update_preview_state(
        self,
        preview_item: Notification | None,
        collapsed_body: list[str],
        slot_y: float,
        text_width: float,
        now: float,
    ) -> None:
        """预览状态机: hover 正文且内容被截断 → 进场; 否则 → 标记出场。"""
        state = self._preview
        if preview_item is not None:
            content_key = (preview_item.title, preview_item.body, text_width)
            if state is not None and state.item.id == preview_item.id:
                if state.content_key != content_key:
                    content = self._preview_content(
                        preview_item, text_width, collapsed_body
                    )
                    if content is None:
                        preview_item = None  # 内容更新后不再截断
                    else:
                        state.title_lines, state.body_lines = content
                        state.content_key = content_key
                if preview_item is not None:
                    state.item = preview_item
                    state.slot_y = slot_y
                    state.exit_at = None
            else:
                content = self._preview_content(
                    preview_item, text_width, collapsed_body
                )
                if content is None:
                    preview_item = None
                else:
                    state = _PreviewState(
                        item=preview_item,
                        title_lines=content[0],
                        body_lines=content[1],
                        slot_y=slot_y,
                        enter_at=now,
                        content_key=content_key,
                    )
        if preview_item is None and state is not None and state.exit_at is None:
            state.exit_at = now
        self._preview = state

    # ------------------------------------------------------------------
    # 手势
    def _update_drag(
        self,
        item: Notification,
        anim: _CardAnim,
        threshold: float,
    ) -> None:
        """卡片左右滑手势: 右滑过阈值松开=关闭, 左滑过阈值松开=切换锁定。

        drag_x 记录原始位移 (用于动作判定), 视觉位移经 _rubber_band 阻尼;
        原始量被限制在阈值的数倍内, 保证松手后的回弹立即可见。
        """
        if imgui.is_item_active() and imgui.is_mouse_down(imgui.MouseButton.LEFT):
            mouse_x = imgui.get_mouse_pos()[0]
            if not anim.dragging:
                anim.dragging = True
                anim.press_x = mouse_x
                anim.drag_origin = anim.drag_x
            limit = threshold * _RAW_DRAG_LIMIT_MULT
            raw = anim.drag_origin + (mouse_x - anim.press_x)
            anim.drag_x = max(-limit, min(limit, raw))
            return
        if not anim.dragging:
            return
        anim.dragging = False
        if not imgui.is_mouse_released(imgui.MouseButton.LEFT):
            return  # 焦点丢失等异常结束: 直接回弹
        if anim.drag_x >= threshold and not item.locked:
            # 与右上角 × 一致的出场动效; drag_x 被冻结, 从滑动位置继续滑出。
            NotificationCenter.dismiss(item.id)
        elif anim.drag_x <= -threshold:
            NotificationCenter.toggle_locked(item.id)

    # ------------------------------------------------------------------
    # 绘制原语 (卡片与预览共用)
    @staticmethod
    def _control_button(str_id: str, x: float, y: float) -> tuple[bool, bool]:
        """右上角小控件的输入项; 返回 (clicked, hovered)。

        ImGui 对同窗口重叠 item 的命中规则是 "先提交者优先", 因此
        控件必须先于覆盖全卡的拖拽面提交, 否则永远收不到点击。
        """
        imgui.set_cursor_screen_pos((x, y))
        clicked = imgui.invisible_button(str_id, (_CLOSE_SIZE, _CLOSE_SIZE))
        return clicked, imgui.is_item_hovered()

    @staticmethod
    def _draw_icon(
        dl: imgui.DrawList,
        icon_key: str,
        center_x: float,
        center_y: float,
        color: tuple[float, float, float, float],
    ) -> None:
        half = _HINT_ICON_SIZE * 0.5
        dl.add_image(
            TexturePool.get_tex_id(icon_key),
            (center_x - half, center_y - half),
            (center_x + half, center_y + half),
            col=imgui.get_color_u32(color),
        )

    @staticmethod
    def _draw_cross(
        dl: imgui.DrawList,
        center_x: float,
        center_y: float,
        half: float,
        color: int,
        thickness: float,
    ) -> None:
        dl.add_line(
            (center_x - half, center_y - half),
            (center_x + half, center_y + half),
            color,
            thickness,
        )
        dl.add_line(
            (center_x - half, center_y + half),
            (center_x + half, center_y - half),
            color,
            thickness,
        )

    @staticmethod
    def _draw_control_hover_bg(
        dl: imgui.DrawList,
        palette: Palette,
        center: tuple[float, float],
        alpha: float,
    ) -> None:
        draw_circle_filled(
            dl,
            center,
            _CLOSE_SIZE * 0.5,
            (*palette.border[:3], 0.5 * alpha),
        )

    def _draw_card_frame(
        self,
        dl: imgui.DrawList,
        palette: Palette,
        severity_color: tuple[float, float, float, float],
        pmin: tuple[float, float],
        pmax: tuple[float, float],
        rounding: float,
        alpha: float,
        hovered: bool,
    ) -> None:
        """卡片底板: 背景 + 左侧状态色条 + 描边。"""
        bg = imgui.get_color_u32((*palette.surface_raised[:3], 0.97 * alpha))
        draw_smooth_rect_filled(
            dl,
            pmin,
            pmax,
            bg,
            rounding,
            target="surfaces",
        )
        accent_alpha = min(1.0, alpha * 1.2) if hovered else alpha
        dl.add_rect_filled(
            (pmin[0] + 1.0, pmin[1] + rounding * 0.8),
            (pmin[0] + 1.0 + _ACCENT_WIDTH, pmax[1] - rounding * 0.8),
            imgui.get_color_u32((*severity_color[:3], accent_alpha)),
            rounding=1.5,
        )
        border_alpha = 0.9 if hovered else 0.72
        draw_smooth_rect(
            dl,
            pmin,
            pmax,
            imgui.get_color_u32((*palette.border[:3], border_alpha * alpha)),
            rounding,
            1.0,
            target="surfaces",
        )

    def _draw_meta_row(
        self,
        dl: imgui.DrawList,
        palette: Palette,
        severity_color: tuple[float, float, float, float],
        item: Notification,
        text_x: float,
        meta_y: float,
        right_x: float,
        line_h: float,
        font_size: float,
        text_y_offset: float,
        alpha: float,
    ) -> None:
        """meta 行: 状态图标 + 来源标签 ... 时间 (右对齐到 right_x)。"""
        icon_size = min(_ICON_SIZE, font_size)
        icon = TexturePool.get_tex_id(_SEVERITY_ICONS[item.severity])
        icon_y = meta_y + max(0.0, (line_h - icon_size) * 0.5) - 1.0
        dl.add_image(
            icon,
            (text_x, icon_y),
            (text_x + icon_size, icon_y + icon_size),
            col=imgui.get_color_u32((*severity_color[:3], alpha)),
        )
        if item.source:
            dl.add_text(
                (text_x + icon_size + _ICON_TEXT_GAP, meta_y + text_y_offset),
                imgui.get_color_u32((*severity_color[:3], 0.9 * alpha)),
                item.source.upper(),
            )
        time_text = time.strftime("%H:%M", time.localtime(item.created_at))
        time_w = imgui.calc_text_size(time_text)[0]
        dl.add_text(
            (right_x - time_w, meta_y + text_y_offset),
            imgui.get_color_u32((*palette.text_muted[:3], alpha)),
            time_text,
        )

    def _draw_card_body_text(
        self,
        dl: imgui.DrawList,
        palette: Palette,
        origin: tuple[float, float],
        title_lines: list[str],
        body_lines: list[str],
        line_h: float,
        text_y_offset: float,
        alpha: float,
    ) -> None:
        """meta 行之后的标题与正文文本。"""
        text_x, cursor_y = origin
        title_color = imgui.get_color_u32((*palette.text[:3], alpha))
        for line in title_lines:
            dl.add_text((text_x, cursor_y + text_y_offset), title_color, line)
            cursor_y += line_h
        if body_lines:
            cursor_y += _BODY_GAP
            body_color = imgui.get_color_u32((*palette.text_muted[:3], alpha))
            for line in body_lines:
                dl.add_text((text_x, cursor_y + text_y_offset), body_color, line)
                cursor_y += line_h

    def _draw_controls(
        self,
        dl: imgui.DrawList,
        palette: Palette,
        item: Notification,
        pin_x: float,
        close_x: float,
        control_y: float,
        pin_hovered: bool,
        close_hovered: bool,
        show_close: bool,
        alpha: float,
    ) -> None:
        """右上角控件视觉: 图钉 (锁定为主题色实钉, 未锁定为暗色虚钉) + ×。"""
        pin_center = (pin_x + _CLOSE_SIZE * 0.5, control_y + _CLOSE_SIZE * 0.5)
        if pin_hovered:
            self._draw_control_hover_bg(dl, palette, pin_center, alpha)
        if item.locked:
            pin_color = (
                *palette.accent[:3],
                alpha if pin_hovered else 0.85 * alpha,
            )
        else:
            pin_rgb = palette.accent[:3] if pin_hovered else palette.text_muted[:3]
            pin_color = (*pin_rgb, alpha if pin_hovered else 0.45 * alpha)
        self._draw_icon(
            dl,
            _PIN_ICON if item.locked else _UNPIN_ICON,
            pin_center[0],
            pin_center[1],
            pin_color,
        )
        if not show_close:
            return
        close_center = (close_x + _CLOSE_SIZE * 0.5, control_y + _CLOSE_SIZE * 0.5)
        if close_hovered:
            self._draw_control_hover_bg(dl, palette, close_center, alpha)
        close_color = imgui.get_color_u32(
            (*palette.text[:3], alpha if close_hovered else 0.55 * alpha)
        )
        self._draw_cross(
            dl, close_center[0], close_center[1], _CLOSE_CROSS, close_color, 1.4
        )

    def _draw_swipe_hints(
        self,
        dl: imgui.DrawList,
        palette: Palette,
        item: Notification,
        anim: _CardAnim,
        slot_min: tuple[float, float],
        slot_max: tuple[float, float],
        threshold: float,
        alpha: float,
    ) -> None:
        """在滑动露出的槽位空隙里绘制动作提示 (删除 / 锁定)。

        卡片窗口随拖拽整体平移, 提示画在前景 DrawList 的固定槽位上,
        不会跟随卡片移动, 也不会被卡片窗口裁剪。
        """
        drag = anim.drag_x
        if abs(drag) < _SWIPE_HINT_MIN_DRAG:
            return
        progress = min(1.0, abs(drag) / threshold)
        strength = progress * progress * alpha
        center_y = (slot_min[1] + slot_max[1]) * 0.5
        past = progress >= 1.0
        if drag > 0.0:
            # 右滑 = 删除; 锁定时改为图钉提示 "不可删除"。
            center_x = slot_min[0] + min(drag, threshold) * 0.5
            if item.locked:
                self._draw_icon(
                    dl,
                    _PIN_ICON,
                    center_x,
                    center_y,
                    (*palette.warning[:3], strength),
                )
                return
            cross_rgb = palette.danger[:3] if past else palette.text_muted[:3]
            self._draw_cross(
                dl,
                center_x,
                center_y,
                _HINT_CROSS,
                imgui.get_color_u32((*cross_rgb, strength)),
                1.6,
            )
            return
        # 左滑 = 切换锁定; 图标显示目标状态。
        center_x = slot_max[0] + max(drag, -threshold) * 0.5
        icon_rgb = palette.accent[:3] if past else palette.text_muted[:3]
        self._draw_icon(
            dl,
            _UNPIN_ICON if item.locked else _PIN_ICON,
            center_x,
            center_y,
            (*icon_rgb, strength),
        )

    # ------------------------------------------------------------------
    # 窗口
    def _draw_card(
        self,
        item: Notification,
        anim: _CardAnim,
        slot_x: float,
        y: float,
        width: float,
        height: float,
        alpha: float,
        offset_x: float,
        line_h: float,
        font_size: float,
    ) -> None:
        theme = get_theme()
        palette = theme.palette
        severity_color = _severity_color(palette, item.severity)
        text_width = width - _ACCENT_WIDTH - _PAD_X * 2.0
        threshold = width * _SWIPE_THRESHOLD_FRAC

        # 窗口随拖拽/入场/出场整体平移, 不裁剪卡片内容。
        with _toast_window(
            f"##BAS_Notification_{item.id}",
            slot_x + offset_x,
            y,
            width,
            height,
            _WINDOW_FLAGS,
        ) as opened:
            if not opened:
                anim.hovered = False
                anim.body_hovered = False
                return
            interactive = not item.is_dismissing
            dl = imgui.get_window_draw_list()
            pmin = imgui.get_window_pos()
            pmax = (pmin[0] + width, pmin[1] + height)
            # 右上角控件槽位固定: [图钉] [×]; 锁定时 × 隐藏 (不可关闭)。
            close_x = pmax[0] - _PAD_X * 0.5 - _CLOSE_SIZE
            pin_x = close_x - _CLOSE_SIZE - _CONTROL_GAP
            control_y = pmin[1] + _PAD_Y * 0.5

            # 输入项提交顺序 = 命中优先级 (先提交者优先):
            # 小控件必须在覆盖全卡的拖拽面之前提交。
            pin_clicked, pin_hovered = self._control_button(
                f"##notify_pin_{item.id}", pin_x, control_y
            )
            show_close = not item.locked
            close_clicked = False
            close_hovered = False
            if show_close:
                close_clicked, close_hovered = self._control_button(
                    f"##notify_close_{item.id}", close_x, control_y
                )

            imgui.set_cursor_screen_pos(pmin)
            imgui.invisible_button(f"##notify_card_{item.id}", (width, height))
            if interactive:
                self._update_drag(item, anim, threshold)

            if interactive and abs(anim.drag_x) >= _SWIPE_HINT_MIN_DRAG:
                # 提示画在固定槽位 (前景 DrawList), 不随卡片移动。
                self._draw_swipe_hints(
                    imgui.get_foreground_draw_list(),
                    palette,
                    item,
                    anim,
                    (slot_x, y),
                    (slot_x + width, y + height),
                    threshold,
                    alpha,
                )

            self._draw_card_frame(
                dl,
                palette,
                severity_color,
                pmin,
                pmax,
                theme.radius.card,
                alpha,
                anim.hovered and interactive,
            )

            text_x = pmin[0] + 1.0 + _ACCENT_WIDTH + _PAD_X
            meta_y = pmin[1] + _PAD_Y
            text_y_offset = max(0.0, (line_h - font_size) * 0.5)
            self._draw_meta_row(
                dl,
                palette,
                severity_color,
                item,
                text_x,
                meta_y,
                pin_x - _ICON_TEXT_GAP,
                line_h,
                font_size,
                text_y_offset,
                alpha,
            )
            self._draw_controls(
                dl,
                palette,
                item,
                pin_x,
                close_x,
                control_y,
                pin_hovered,
                close_hovered,
                show_close,
                alpha,
            )

            title, body_lines = self._card_text(item, anim, text_width, font_size)
            content_top = meta_y + line_h
            self._draw_card_body_text(
                dl,
                palette,
                (text_x, content_top),
                [title] if title else [],
                body_lines,
                line_h,
                text_y_offset,
                alpha,
            )

            # hover 状态供下一帧使用: 整卡 hover 驱动高亮;
            # 正文区域 (meta 行以下的文本区) hover 才触发预览弹层。
            window_hovered = imgui.is_window_hovered()
            mouse = imgui.get_mouse_pos()
            anim.hovered = interactive and (window_hovered or anim.dragging)
            anim.body_hovered = (
                interactive
                and not anim.dragging
                and window_hovered
                and text_x <= mouse[0] <= pmax[0] - _PAD_X
                and content_top <= mouse[1] <= pmax[1] - _PAD_Y * 0.5
            )

            # 点击动作最后统一处理, 本帧视觉与提交时的锁定状态保持一致。
            if interactive and pin_clicked:
                NotificationCenter.toggle_locked(item.id)
            if interactive and close_clicked:
                NotificationCenter.dismiss(item.id)

    def _draw_preview(
        self,
        state: _PreviewState,
        slot_x: float,
        width: float,
        *,
        left_bound: float,
        bottom_bound: float,
        line_h: float,
        font_size: float,
        now: float,
    ) -> bool:
        """hover 预览弹层: 左滑进场 / 右滑出场, 伴随透明渐变。

        返回 True 表示出场动画播放完毕, 调用方应丢弃状态。
        """
        item = state.item
        enter = min(1.0, max(0.0, (now - state.enter_at) / _PREVIEW_ENTER_SECONDS))
        eased = 1.0 - (1.0 - enter) ** 3
        alpha = eased
        slide = (1.0 - eased) * _PREVIEW_SLIDE
        if state.exit_at is not None:
            fade = min(1.0, (now - state.exit_at) / _PREVIEW_EXIT_SECONDS)
            if fade >= 1.0:
                return True
            alpha *= 1.0 - fade
            slide += fade * fade * _PREVIEW_SLIDE
        if alpha <= 0.01:
            return False

        height = _PAD_Y * 2.0 + line_h * (1 + len(state.title_lines))
        if state.body_lines:
            height += _BODY_GAP + line_h * len(state.body_lines)
        x = max(slot_x - width - _GAP, left_bound) + slide
        y = min(state.slot_y, max(0.0, bottom_bound - height))

        theme = get_theme()
        palette = theme.palette
        severity_color = _severity_color(palette, item.severity)

        with _toast_window(
            "##BAS_NotificationPreview", x, y, width, height, _PREVIEW_FLAGS
        ) as opened:
            if not opened:
                return False
            dl = imgui.get_window_draw_list()
            pmin = imgui.get_window_pos()
            pmax = (pmin[0] + width, pmin[1] + height)
            self._draw_card_frame(
                dl,
                palette,
                severity_color,
                pmin,
                pmax,
                theme.radius.card,
                alpha,
                False,
            )
            text_x = pmin[0] + 1.0 + _ACCENT_WIDTH + _PAD_X
            meta_y = pmin[1] + _PAD_Y
            text_y_offset = max(0.0, (line_h - font_size) * 0.5)
            right_x = pmax[0] - _PAD_X
            if item.locked:
                # 预览右上角回显锁定标识 (仅展示)。
                self._draw_icon(
                    dl,
                    _PIN_ICON,
                    right_x - _ICON_SIZE * 0.5,
                    meta_y + line_h * 0.5,
                    (*palette.accent[:3], 0.85 * alpha),
                )
                right_x -= _ICON_SIZE + _ICON_TEXT_GAP
            self._draw_meta_row(
                dl,
                palette,
                severity_color,
                item,
                text_x,
                meta_y,
                right_x,
                line_h,
                font_size,
                text_y_offset,
                alpha,
            )
            self._draw_card_body_text(
                dl,
                palette,
                (text_x, meta_y + line_h),
                state.title_lines,
                state.body_lines,
                line_h,
                text_y_offset,
                alpha,
            )
        return False

    def _draw_clear_all(self, anchor_x: float, y: float, hidden_count: int) -> None:
        theme = get_theme()
        palette = theme.palette
        label = _T("Clear All")
        if hidden_count > 0:
            label = (_T("%d more") % hidden_count) + "  ·  " + label
        label_w = imgui.calc_text_size(label)[0]
        line_h = imgui.get_text_line_height_with_spacing()
        width = label_w + _FOOTER_PAD_X * 2.0
        height = line_h + _FOOTER_PAD_Y * 2.0

        with _toast_window(
            "##BAS_NotificationClearAll",
            anchor_x - width,
            y,
            width,
            height,
            _WINDOW_FLAGS,
        ) as opened:
            if not opened:
                return
            if imgui.invisible_button("##notify_clear_all", (width, height)):
                NotificationCenter.clear_all(presentation="stack")
            hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            pmin = imgui.get_window_pos()
            pmax = (pmin[0] + width, pmin[1] + height)
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32(
                    (*palette.surface_raised[:3], 0.97 if hovered else 0.88)
                ),
                height * 0.5,
                target="surfaces",
            )
            draw_smooth_rect(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32((*palette.border[:3], 0.9 if hovered else 0.72)),
                height * 0.5,
                1.0,
                target="surfaces",
            )
            text_color = palette.text if hovered else palette.text_muted
            font_size = imgui.get_font_size()
            dl.add_text(
                (
                    pmin[0] + _FOOTER_PAD_X,
                    pmin[1] + _FOOTER_PAD_Y + max(0.0, (line_h - font_size) * 0.5),
                ),
                imgui.get_color_u32(text_color),
                label,
            )
