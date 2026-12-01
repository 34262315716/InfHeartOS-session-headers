"""SlimGUI management modal for Agent scheduled messages."""

from __future__ import annotations

import time
from datetime import datetime, timedelta

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip
from ...gui.task_status_text import task_state_text
from ... import task_status

from ..scheduled import (
    CreateScheduledTaskRequest,
    DailySchedule,
    IntervalSchedule,
    OnceSchedule,
    ScheduledMessageService,
    UpdateScheduledTaskRequest,
    WeeklySchedule,
    next_fire_at,
)
from ..scheduled.timezone import local_timezone_name, resolve_tzinfo
from ...gui.app.themes import get_theme
from ...gui.app.themes.scheme import state
from ...gui.app.style_scopes import push_scrollbar, push_text_input
from ...gui.controls import (
    Button,
    Dropdown,
    Frame,
    SegmentedControl,
    dropdown_style,
    segmented_control_style,
    text_button_style,
)
from ...gui.paint import BoxStyle, draw_centered_icon
from ...gui.panel_header import PanelHeaderState, draw_panel_header
from ....i18n import _T


_POPUP_ID = "##AgentScheduledTasks"
_LIST_WIDTH = 560.0
_EDITOR_WIDTH = 520.0
_LIST_MAX_H = 460.0
_CARD_PAD_X = 14.0
_CARD_PAD_Y = 11.0
_CARD_STROKE = 1.0
_CARD_GAP = 12.0
_CARD_INDENT = 18.0
_EXPAND_ANIM_SECONDS = 0.16
_ACTION_BTN_H = 30.0
_FOOTER_BTN_H = 34.0
_EMPTY_ICON = "panels/channel_filter/time"

_TARGETS = ("current_session", "new_session")
_TARGET_LABELS = ("Current chat", "New chat each time")
_SCHEDULES = ("once", "interval", "daily", "weekly")
_SCHEDULE_LABELS = ("Once", "Interval", "Daily", "Weekly")
_WEEKDAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_TIME_OPTIONS = tuple(
    f"{hour:02d}:{minute:02d}:00"
    for hour in range(24)
    for minute in (0, 30)
)
_DELIVERY_LABELS = {
    "never": "Never sent",
    "delivered": "Delivered",
    "queued": task_status.QUEUED,
    "missed": "Missed",
    "failed": task_status.FAILED,
}


def _format_fire_at(task, value: float | None) -> str:
    """卡片里的紧凑时间戳: 省略年份, 只保留月-日 时:分。"""

    if value is None:
        return _T("None")
    try:
        return datetime.fromtimestamp(value, resolve_tzinfo(task.timezone)).strftime(
            "%m-%d %H:%M"
        )
    except (OSError, OverflowError, ValueError):
        return str(value)


def _ellipsize(text: str, max_width: float) -> str:
    """按像素宽度截断文本, 尾部加省略号(使用当前字体测量)。"""

    text = " ".join(str(text).split())
    if not text or imgui.calc_text_size(text)[0] <= max_width:
        return text
    suffix = "…"
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if imgui.calc_text_size(text[:middle] + suffix)[0] <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low] + suffix


def _muted_wrapped(text: str) -> None:
    imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def _danger_wrapped(text: str) -> None:
    imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.danger)
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def _wrapped_text(text: str, width: float, color=None) -> None:
    """在当前光标处按显式宽度换行绘制文本。

    ``imgui.text_wrapped`` 会自己 push 换行位置 0(窗口右缘), 在卡片内会
    溢出内容区; 这里用显式 wrap pos + ``imgui.text``, 与测量宽度严格一致。
    """

    if color is not None:
        imgui.push_style_color(imgui.Col.TEXT, color)
    imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + width)
    imgui.text(text)
    imgui.pop_text_wrap_pos()
    if color is not None:
        imgui.pop_style_color()


class ScheduledTasksUI:
    def __init__(self, agent_panel):
        self.agent_panel = agent_panel
        self.app = agent_panel.app
        self.service = ScheduledMessageService.get_instance()
        self._open_requested = False
        self._header_state = PanelHeaderState()
        self._show_editor = False
        self._return_to_list = True
        self._editing_id = ""
        self._error = ""
        self._name = ""
        self._prompt = ""
        self._target_mode = "current_session"
        self._schedule_kind = "once"
        self._timezone = local_timezone_name()
        self._once_datetime = ""
        self._once_date = ""
        self._once_time = "09:00:00"
        self._interval_minutes = "60"
        self._daily_time = "09:00:00"
        self._weekly_days = [True, False, False, False, False, False, False]
        self._weekly_time = "09:00:00"
        self._expanded: dict[str, bool] = {}
        self._expand_anim: dict[str, float] = {}
        self._confirm_delete_id = ""
        self._target_segment = SegmentedControl(
            segmented_control_style(), "##ScheduledTarget"
        )
        self._schedule_segment = SegmentedControl(
            segmented_control_style(), "##ScheduledKind"
        )
        self._time_dropdown = Dropdown(dropdown_style(), "##ScheduledTime")
        self._reset_editor()

    # ------------------------------------------------------------------
    # 打开入口
    # ------------------------------------------------------------------
    def toggle_list(self) -> None:
        self._show_editor = False
        self._return_to_list = True
        self._error = ""
        self._confirm_delete_id = ""
        self._open_requested = True

    def open_editor(
        self,
        task_id: str = "",
        *,
        prompt: str = "",
        return_to_list: bool = True,
    ) -> None:
        self._return_to_list = return_to_list
        self._reset_editor(task_id, prompt=prompt)
        self._show_editor = True
        self._confirm_delete_id = ""
        self._open_requested = True

    def _reset_editor(self, task_id: str = "", *, prompt: str = "") -> None:
        task = self.service.get_task(task_id) if task_id else None
        self._editing_id = task.id if task else ""
        self._error = ""
        self._timezone = task.timezone if task else local_timezone_name()
        self._name = task.name if task else ""
        self._prompt = task.prompt if task else prompt
        self._target_mode = task.target_mode if task else "current_session"
        self._schedule_kind = task.schedule.kind if task else "once"
        future = datetime.now(resolve_tzinfo(self._timezone)) + timedelta(hours=1)
        default_once = future.replace(second=0, microsecond=0, tzinfo=None).isoformat(
            timespec="seconds"
        )
        schedule = task.schedule if task else None
        self._once_datetime = getattr(schedule, "local_datetime", default_once)
        self._once_date = self._once_datetime[:10]
        self._once_time = self._nearest_time_option(self._once_datetime[11:])
        self._interval_minutes = str(getattr(schedule, "minutes", 60))
        self._daily_time = self._nearest_time_option(
            getattr(schedule, "local_time", "09:00:00")
        )
        selected_days = set(getattr(schedule, "weekdays", (0,)))
        self._weekly_days = [day in selected_days for day in range(7)]
        self._weekly_time = self._nearest_time_option(
            getattr(schedule, "local_time", "09:00:00")
        )

    @staticmethod
    def _nearest_time_option(value: str) -> str:
        """Map persisted second-level times to the 30-minute UI grid."""

        try:
            parsed = datetime.strptime(str(value), "%H:%M:%S")
            minutes = parsed.hour * 60 + parsed.minute
        except ValueError:
            return "09:00:00"
        rounded = int((minutes + 15) // 30) * 30
        rounded %= 24 * 60
        return f"{rounded // 60:02d}:{rounded % 60:02d}:00"

    # ------------------------------------------------------------------
    # modal 外壳
    # ------------------------------------------------------------------
    def draw(self) -> None:
        if self._open_requested:
            imgui.open_popup(_POPUP_ID)
            self._open_requested = False
        self._draw_modal()

    def _draw_modal(self) -> None:
        theme = get_theme()
        width = _EDITOR_WIDTH if self._show_editor else _LIST_WIDTH
        imgui.set_next_window_size((width, -imgui.FLT_MIN), imgui.Cond.ALWAYS)
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
        )
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18.0, 16.0))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        opened = imgui.begin_popup_modal(_POPUP_ID, False, flags)[0]
        if opened:
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8.0, 6.0))
            if not self._draw_header():
                if self._show_editor:
                    self._draw_editor()
                else:
                    self._draw_list()
            imgui.pop_style_var()
            imgui.end_popup()
        imgui.pop_style_color(2)
        imgui.pop_style_var(2)

    def _draw_header(self) -> bool:
        if self._show_editor:
            title = (
                "Edit scheduled message"
                if self._editing_id
                else "New scheduled message"
            )
        else:
            title = "Scheduled messages"
        header = draw_panel_header(
            self.app.font_manager, self._header_state, "##ScheduledMessagesHeader", title,
            "panels/channel_filter/time",
        )
        if header.closed:
            imgui.close_current_popup()
            return True
        if not self._show_editor:
            _muted_wrapped(
                _T("Send messages to the Agent automatically on a schedule.")
            )
        imgui.dummy((0, 6.0))
        return False

    # ------------------------------------------------------------------
    # 列表视图
    # ------------------------------------------------------------------
    def _draw_list(self) -> None:
        theme = get_theme()
        if self.service.load_error:
            _danger_wrapped(self.service.load_error)
            imgui.dummy((0, 4.0))
        tasks = self.service.list_tasks()
        if not tasks:
            self._draw_empty_state(theme)
        else:
            line_h = imgui.get_text_line_height()
            avail_w = imgui.get_content_region_avail()[0]
            wrap_w = avail_w - 2.0 * (_CARD_PAD_X + _CARD_STROKE)
            # 动画每帧只在这里推进一次; 卡片绘制只读取当前进度。
            for task in tasks:
                self._advance_expand_anim(task.id)
            total = sum(
                self._card_height(task, wrap_w, line_h) + _CARD_GAP
                for task in tasks
            )
            list_h = min(_LIST_MAX_H, total)
            scroll_scope = push_scrollbar(theme.palette.bg_base)
            imgui.begin_child(
                "##ScheduledTaskList",
                (0.0, list_h),
                imgui.ChildFlags.NONE,
            )
            for task in tasks:
                self._draw_task_card(task)
            imgui.end_child()
            scroll_scope.pop()
        if self._error:
            _danger_wrapped(self._error)
        self._draw_list_footer(theme)

    def _draw_empty_state(self, theme) -> None:
        imgui.dummy((0, 12.0))
        origin = imgui.get_cursor_screen_pos()
        avail_w = imgui.get_content_region_avail()[0]
        draw_centered_icon(
            imgui.get_window_draw_list(),
            origin,
            (origin[0] + avail_w, origin[1] + 44.0),
            _EMPTY_ICON,
            (40.0, 40.0),
            theme.palette.icon_inactive,
        )
        imgui.dummy((0, 48.0))
        self._centered_text(_T("No scheduled messages"))
        self._centered_text(
            _T("Create your first scheduled message to get started."),
            theme.palette.text_muted,
        )
        imgui.dummy((0, 12.0))

    @staticmethod
    def _centered_text(text: str, color=None) -> None:
        avail_w = imgui.get_content_region_avail()[0]
        text_w = imgui.calc_text_size(text)[0]
        imgui.set_cursor_pos_x(
            imgui.get_cursor_pos_x() + max(0.0, (avail_w - text_w) * 0.5)
        )
        if color is not None:
            imgui.push_style_color(imgui.Col.TEXT, color)
        imgui.text(text)
        if color is not None:
            imgui.pop_style_color()

    def _draw_list_footer(self, theme) -> None:
        imgui.dummy((0, 4.0))
        label = _T("New scheduled message")
        button_w = imgui.calc_text_size(label)[0] + 36.0
        imgui.set_cursor_pos_x(
            imgui.get_cursor_pos_x()
            + max(0.0, imgui.get_content_region_avail()[0] - button_w)
        )
        button = Button(
            text_button_style(
                theme.controls.buttons.primary.fill,
                theme.controls.buttons.primary.label,
                rounding=theme.radius.pill,
            ),
            "##AgentNewScheduledTask",
        )
        if button.size(button_w, _FOOTER_BTN_H).sound("switch").render(label):
            self.open_editor(return_to_list=True)

    # ------------------------------------------------------------------
    # 任务卡片
    # ------------------------------------------------------------------
    def _advance_expand_anim(self, task_id: str) -> None:
        """Advance the expand animation toward the task's target state."""

        target = 1.0 if self._expanded.get(task_id, False) else 0.0
        # 新任务直接落在目标态, 只有状态切换才产生动画。
        progress = self._expand_anim.get(task_id, target)
        dt = max(imgui.get_io().delta_time, 0.0)
        step = dt / _EXPAND_ANIM_SECONDS
        if progress < target:
            progress = min(target, progress + step)
        elif progress > target:
            progress = max(target, progress - step)
        self._expand_anim[task_id] = progress

    def _expand_fraction(self, task_id: str) -> float:
        """Smoothstep-eased expand progress in [0, 1]."""

        progress = self._expand_anim.get(
            task_id, 1.0 if self._expanded.get(task_id, False) else 0.0
        )
        return progress * progress * (3.0 - 2.0 * progress)

    def _card_heights(
        self, task, wrap_w: float, line_h: float
    ) -> tuple[float, float]:
        """Return exact (collapsed, expanded) outer card heights."""

        chip_h = line_h + 10.0
        header_h = chip_h + 4.0 + line_h
        collapsed = header_h + 2.0 * (_CARD_PAD_Y + _CARD_STROKE)
        inner_w = max(1.0, wrap_w - _CARD_INDENT)
        extra = 9.0 + 1.0 + 10.0
        preview = self._prompt_preview(task)
        if preview:
            extra += imgui.calc_text_size(preview, False, inner_w)[1] + 6.0
        extra += imgui.calc_text_size(self._task_meta(task), False, inner_w)[1]
        error = self._task_error(task)
        if error:
            extra += 6.0 + imgui.calc_text_size(error, False, inner_w)[1]
        extra += 12.0 + _ACTION_BTN_H
        return collapsed, collapsed + extra

    def _card_height(self, task, wrap_w: float, line_h: float) -> float:
        collapsed, expanded = self._card_heights(task, wrap_w, line_h)
        fraction = self._expand_fraction(task.id)
        return collapsed + (expanded - collapsed) * fraction

    def _draw_task_card(self, task) -> None:
        theme = get_theme()
        line_h = imgui.get_text_line_height()
        avail_w = imgui.get_content_region_avail()[0]
        wrap_w = avail_w - 2.0 * (_CARD_PAD_X + _CARD_STROKE)
        height = self._card_height(task, wrap_w, line_h)
        fraction = self._expand_fraction(task.id)
        expanded = self._expanded.get(task.id, False)
        imgui.push_id(task.id)
        card = Frame(
            BoxStyle(
                theme.radius.card,
                fill=theme.palette.surface_raised,
                strokes=((theme.palette.border, _CARD_STROKE),),
            ),
            "##ScheduledCard",
        )
        card.size(0, height).padding(_CARD_PAD_X, _CARD_PAD_Y).push()
        cmin, cmax = card.content_min, card.content_max
        width = max(1.0, cmax[0] - cmin[0])
        dl = imgui.get_window_draw_list()

        chip_label = _T("Active") if task.enabled else _T("Paused")
        chip_w = imgui.calc_text_size(chip_label)[0] + 26.0
        chip_h = line_h + 10.0
        header_h = chip_h + 4.0 + line_h

        # 点击标题区域展开/收起(右侧留给启用胶囊)。
        imgui.set_cursor_screen_pos(cmin)
        imgui.invisible_button(
            "##CardExpand",
            (max(1.0, width - chip_w - 10.0), header_h),
        )
        if imgui.is_item_hovered():
            request_item_tooltip(
                _T("Click to collapse") if expanded else _T("Click to expand")
            )
        if imgui.is_item_clicked(imgui.MouseButton.LEFT):
            # 高度动画从下一帧起向新目标推进。
            self._expanded[task.id] = not expanded
            self._confirm_delete_id = ""

        # 状态圆点 + 标题
        dl.add_circle_filled(
            (cmin[0] + 5.0, cmin[1] + chip_h * 0.5),
            4.0,
            imgui.get_color_u32(self._dot_color(task, theme)),
            12,
        )
        title_x = cmin[0] + 18.0
        title_max_w = max(1.0, width - chip_w - 12.0 - 18.0)
        imgui.push_font(
            self.app.font_manager.bold_font, imgui.get_font_size() * 1.06
        )
        title = _ellipsize(task.name or task.prompt, title_max_w)
        title_h = imgui.get_text_line_height()
        imgui.set_cursor_screen_pos(
            (title_x, cmin[1] + (chip_h - title_h) * 0.5)
        )
        imgui.text(title)
        imgui.pop_font()

        # 启用/暂停胶囊(点击即切换)
        imgui.set_cursor_screen_pos((cmax[0] - chip_w, cmin[1]))
        if self._draw_enable_chip(task, chip_label, chip_w, chip_h, theme):
            self._run_action(
                lambda: self.service.set_enabled(task.id, not task.enabled)
            )

        # 摘要行
        imgui.set_cursor_screen_pos((title_x, cmin[1] + chip_h + 4.0))
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(
            _ellipsize(self._task_summary(task), max(1.0, width - 18.0))
        )
        imgui.pop_style_color()

        if fraction > 0.001:
            # 展开内容随高度动画淡入, 并裁剪到卡片内容区, 不会画出卡片。
            imgui.push_clip_rect(cmin, cmax, True)
            imgui.push_style_var(
                imgui.StyleVar.ALPHA, imgui.get_style().alpha * fraction
            )
            divider_y = cmin[1] + header_h + 9.0
            dl.add_rect_filled(
                (cmin[0], divider_y),
                (cmax[0], divider_y + 1.0),
                imgui.get_color_u32(theme.palette.divider),
            )
            # 与标题/摘要同一左缘对齐; begin_group 让折行后的行首不回退。
            inner_w = max(1.0, width - _CARD_INDENT)
            imgui.set_cursor_screen_pos(
                (cmin[0] + _CARD_INDENT, divider_y + 11.0)
            )
            imgui.begin_group()
            preview = self._prompt_preview(task)
            if preview:
                _wrapped_text(preview, inner_w)
            _wrapped_text(
                self._task_meta(task), inner_w, theme.palette.text_muted
            )
            error = self._task_error(task)
            if error:
                _wrapped_text(error, inner_w, theme.palette.danger)
            imgui.end_group()
            imgui.set_cursor_screen_pos(
                (cmin[0] + _CARD_INDENT, cmax[1] - _ACTION_BTN_H)
            )
            self._draw_task_actions(task, cmin, cmax)
            imgui.pop_style_var()
            imgui.pop_clip_rect()
        card.pop()
        imgui.pop_id()

    @staticmethod
    def _dot_color(task, theme):
        if not task.enabled:
            return theme.palette.text_disabled
        status = task.last_delivery_status
        if status == "failed":
            return theme.palette.danger
        if status == "missed":
            return theme.palette.warning
        if status == "delivered":
            return theme.palette.success
        return theme.palette.accent

    def _draw_enable_chip(
        self, task, label: str, width: float, height: float, theme
    ) -> bool:
        accent = theme.palette.accent
        if task.enabled and theme.name == "neon":
            fill = theme.controls.buttons.primary.fill
            label_color = state((1., 1., 1., 1.))
        elif task.enabled:
            fill = state(
                (*accent[:3], 0.16),
                (*accent[:3], 0.26),
                (*accent[:3], 0.34),
            )
            label_color = state((*accent[:3], 1.0))
        else:
            fill = theme.controls.buttons.secondary.fill
            label_color = state(theme.palette.text_muted)
        button = Button(
            text_button_style(fill, label_color, rounding=theme.radius.pill),
            "##EnableChip",
        )
        clicked = button.size(width, height).sound("switch").render(label)
        if imgui.is_item_hovered():
            request_item_tooltip(
                _T("Click to pause") if task.enabled else _T("Click to enable")
            )
        return clicked

    def _task_summary(self, task) -> str:
        summary = self._schedule_summary(task)
        if task.enabled and task.next_fire_at is not None:
            summary += " · " + _T("Next {next}").format(
                next=_format_fire_at(task, task.next_fire_at)
            )
        return summary

    @staticmethod
    def _schedule_summary(task) -> str:
        schedule = task.schedule
        if schedule.kind == "once":
            stamp = schedule.local_datetime
            if len(stamp) >= 16:
                stamp = f"{stamp[5:10]} {stamp[11:16]}"
            else:
                stamp = stamp.replace("T", " ")
            return _T("Once") + f" · {stamp}"
        if schedule.kind == "interval":
            return _T("Every {minutes} minutes").format(minutes=schedule.minutes)
        if schedule.kind == "daily":
            return _T("Daily") + f" · {schedule.local_time[:5]}"
        days = ", ".join(_T(_WEEKDAY_LABELS[day]) for day in schedule.weekdays)
        return _T("Weekly") + f" · {days} · {schedule.local_time[:5]}"

    @staticmethod
    def _prompt_preview(task) -> str:
        preview = " ".join(task.prompt.split())
        if len(preview) > 220:
            preview = preview[:217] + "…"
        return preview

    def _task_meta(self, task) -> str:
        target = _T(
            "Current chat"
            if task.target_mode == "current_session"
            else "New chat each time"
        )
        status = task_state_text(_DELIVERY_LABELS.get(task.last_delivery_status, task_status.FAILED))
        return _T("{target} · Next: {next} · Last: {last} · {status}").format(
            target=target,
            next=_format_fire_at(task, task.next_fire_at),
            last=_format_fire_at(task, task.last_fire_at),
            status=status,
        )

    @staticmethod
    def _task_error(task) -> str:
        return str(task.last_error or "")[:300]

    def _draw_task_actions(self, task, cmin, cmax) -> None:
        gap = 7.0
        actions_y = cmax[1] - _ACTION_BTN_H
        if self._small_button(_T("Send now"), "##SendNow", primary=True):
            self._run_action(lambda: self.service.send_now(task.id))
        imgui.same_line(0.0, gap)
        if self._small_button(_T("Edit"), "##Edit"):
            self.open_editor(task.id, return_to_list=True)
        if task.last_created_session_id and self.agent_panel.service.get_session(
            task.last_created_session_id
        ) is not None:
            imgui.same_line(0.0, gap)
            if self._small_button(_T("Open chat"), "##OpenLastChat"):
                self.agent_panel._switch_session(task.last_created_session_id)
                imgui.close_current_popup()
        confirming = self._confirm_delete_id == task.id
        delete_label = _T("Confirm deletion?") if confirming else _T("Delete")
        delete_w = imgui.calc_text_size(delete_label)[0] + 24.0
        imgui.set_cursor_screen_pos((cmax[0] - delete_w, actions_y))
        if self._small_button(
            delete_label, "##DeleteTask", danger=True, width=delete_w
        ):
            if confirming:
                self._confirm_delete_id = ""
                self._run_action(lambda: self.service.delete_task(task.id))
            else:
                self._confirm_delete_id = task.id

    def _run_action(self, action) -> None:
        try:
            action()
            self._error = ""
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self.app.push_error_message(self._error)

    def _small_button(
        self,
        label: str,
        ident: str,
        *,
        danger: bool = False,
        primary: bool = False,
        width: float | None = None,
        height: float = _ACTION_BTN_H,
    ) -> bool:
        theme = get_theme()
        if danger:
            danger_color = theme.palette.danger
            fill = state(
                (*danger_color[:3], 0.12),
                (*danger_color[:3], 0.24),
                (*danger_color[:3], 0.32),
            )
            label_color = state(
                (*danger_color[:3], 0.92),
                (*danger_color[:3], 1.0),
                (*danger_color[:3], 1.0),
            )
        else:
            colors = (
                theme.controls.buttons.primary
                if primary
                else theme.controls.buttons.secondary
            )
            fill = colors.fill
            label_color = colors.label
        button = Button(
            text_button_style(
                fill,
                label_color,
                rounding=theme.radius.pill,
            ),
            ident,
        )
        button_width = width or (imgui.calc_text_size(label)[0] + 24.0)
        return (
            button.size(button_width, height)
            .sound("delete" if danger else "switch")
            .render(label)
        )

    # ------------------------------------------------------------------
    # 编辑器视图
    # ------------------------------------------------------------------
    def _draw_label(self, text: str) -> None:
        imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
        imgui.text(_T(text))
        imgui.pop_style_color()

    def _draw_editor(self) -> None:
        theme = get_theme()
        self.app.font_manager.push_content_font()
        # 外层 shell 把全局 FRAME_PADDING 压成 (0,0), 输入文字会贴边框、
        # 空输入框的光标也会被边框盖住; 这里恢复正常内边距。
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (10.0, 8.0))
        line_h = imgui.get_text_line_height()
        self._draw_label("Name")
        _, self._name = self._draw_text_input("##ScheduledName", self._name)
        imgui.dummy((0, 4.0))
        self._draw_label("Message")
        _, self._prompt = self._draw_text_input(
            "##ScheduledPrompt",
            self._prompt,
            multiline=True,
            height=line_h * 3.0 + 16.0,
        )

        imgui.dummy((0, 4.0))
        self._draw_label("Target")
        changed, target_value = self._draw_segment(
            self._target_segment, _TARGETS, _TARGET_LABELS, self._target_mode
        )
        if changed:
            self._target_mode = str(target_value)
        if self._target_mode == "current_session":
            session = self.agent_panel._current_session()
            _muted_wrapped(
                _T('Bound to this chat: "{title}"').format(
                    title=session.display_title
                )
            )

        imgui.dummy((0, 4.0))
        self._draw_label("Schedule")
        changed, schedule_value = self._draw_segment(
            self._schedule_segment,
            _SCHEDULES,
            _SCHEDULE_LABELS,
            self._schedule_kind,
        )
        if changed:
            self._schedule_kind = str(schedule_value)
        imgui.dummy((0, 2.0))
        self._draw_schedule_fields(theme)

        imgui.dummy((0, 4.0))
        self._draw_next_run_preview(theme)
        imgui.pop_style_var()
        self.app.font_manager.pop_font()

        if self._error:
            _danger_wrapped(self._error)
        imgui.dummy((0, 8.0))
        self._draw_editor_footer(theme)

    def _draw_segment(self, control, values, labels, current):
        theme = get_theme()
        control.style(
            segmented_control_style(
                rounding=theme.radius.control_inner,
                item_height=imgui.get_text_line_height() + 12.0,
            )
        )
        items = [(value, _T(label)) for value, label in zip(values, labels)]
        return control.render(items, current)

    def _draw_schedule_fields(self, theme) -> None:
        avail_w = imgui.get_content_region_avail()[0]
        half = max(60.0, (avail_w - 8.0) * 0.5)
        if self._schedule_kind == "once":
            start_x = imgui.get_cursor_pos_x()
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text(_T("Date (YYYY-MM-DD)"))
            imgui.same_line()
            imgui.set_cursor_pos_x(start_x + half + 8.0)
            imgui.text(_T("Time"))
            imgui.pop_style_color()
            _, self._once_date = self._draw_text_input(
                "##OnceDate", self._once_date, width=half
            )
            imgui.same_line(0.0, 8.0)
            changed, once_time = self._draw_time_dropdown(
                self._once_time, width=half
            )
            if changed:
                self._once_time = str(once_time)
        elif self._schedule_kind == "interval":
            self._draw_label("Interval (minutes)")
            _, self._interval_minutes = self._draw_text_input(
                "##IntervalMinutes", self._interval_minutes, width=half
            )
        elif self._schedule_kind == "daily":
            self._draw_label("Time")
            changed, daily_time = self._draw_time_dropdown(
                self._daily_time, width=half
            )
            if changed:
                self._daily_time = str(daily_time)
        else:
            self._draw_label("Weekdays")
            self._draw_weekday_pills(theme)
            imgui.dummy((0, 4.0))
            self._draw_label("Time")
            changed, weekly_time = self._draw_time_dropdown(
                self._weekly_time, width=half
            )
            if changed:
                self._weekly_time = str(weekly_time)

    def _draw_weekday_pills(self, theme) -> None:
        gap = 6.0
        avail_w = imgui.get_content_region_avail()[0]
        pill_w = max(34.0, (avail_w - gap * 6.0) / 7.0)
        primary = theme.controls.buttons.primary
        secondary = theme.controls.buttons.secondary
        for day, label in enumerate(_WEEKDAY_LABELS):
            if day:
                imgui.same_line(0.0, gap)
            selected = self._weekly_days[day]
            colors = primary if selected else secondary
            button = Button(
                text_button_style(
                    colors.fill,
                    colors.label,
                    rounding=theme.radius.pill,
                ),
                f"##ScheduledWeekday{day}",
            )
            pill_h = imgui.get_text_line_height() + 10.0
            if button.size(pill_w, pill_h).sound("switch").render(_T(label)):
                self._weekly_days[day] = not selected

    def _draw_next_run_preview(self, theme) -> None:
        try:
            schedule = self._collect_schedule()
            fire_at = next_fire_at(
                schedule, self._timezone, strictly_after=time.time()
            )
        except Exception:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
            imgui.text_wrapped(_T("Cannot compute the next run time yet."))
            imgui.pop_style_color()
            return
        if fire_at is None:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
            imgui.text_wrapped(_T("The selected time is already in the past."))
            imgui.pop_style_color()
            return
        try:
            stamp = datetime.fromtimestamp(
                fire_at, resolve_tzinfo(self._timezone)
            ).strftime("%Y-%m-%d %H:%M")
        except (OSError, OverflowError, ValueError):
            stamp = str(fire_at)
        _muted_wrapped(_T("Next run: {next}").format(next=stamp))

    def _draw_editor_footer(self, theme) -> None:
        cancel_label = _T("Back") if self._return_to_list else _T("Cancel")
        save_label = _T("Save")
        cancel_w = max(96.0, imgui.calc_text_size(cancel_label)[0] + 28.0)
        save_w = max(96.0, imgui.calc_text_size(save_label)[0] + 28.0)
        gap = imgui.get_style().item_spacing[0]
        imgui.set_cursor_pos_x(
            imgui.get_cursor_pos_x()
            + max(
                0.0,
                imgui.get_content_region_avail()[0] - cancel_w - save_w - gap,
            )
        )
        cancel_btn = Button(
            text_button_style(
                theme.controls.buttons.secondary.fill,
                theme.controls.buttons.secondary.label,
                rounding=theme.radius.pill,
            ),
            "##CancelScheduledEditor",
        )
        if cancel_btn.size(cancel_w, _FOOTER_BTN_H).render(cancel_label):
            if self._return_to_list:
                self._show_editor = False
                self._error = ""
            else:
                imgui.close_current_popup()
        imgui.same_line()
        save_btn = Button(
            text_button_style(
                theme.controls.buttons.primary.fill,
                theme.controls.buttons.primary.label,
                rounding=theme.radius.pill,
            ),
            "##SaveScheduledTask",
        )
        if save_btn.size(save_w, _FOOTER_BTN_H).sound("switch").render(save_label):
            if self._save_editor():
                if self._return_to_list:
                    self._show_editor = False
                else:
                    imgui.close_current_popup()

    # ------------------------------------------------------------------
    # 输入控件
    # ------------------------------------------------------------------
    def _draw_text_input(
        self,
        ident: str,
        value: str,
        *,
        multiline: bool = False,
        height: float = 0.0,
        width: float | None = None,
    ):
        """Render a themed text field; full width unless ``width`` is given."""

        theme = get_theme()
        imgui.set_next_item_width(
            width
            if width is not None
            else max(1.0, imgui.get_content_region_avail()[0])
        )
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, theme.radius.control_inner)
        scope = push_text_input()
        try:
            if multiline:
                return imgui.input_text_multiline(
                    ident,
                    value,
                    (-1.0, height),
                    imgui.InputTextFlags.WORD_WRAP,
                )
            return imgui.input_text(ident, value)
        finally:
            scope.pop()
            imgui.pop_style_var()

    def _draw_time_dropdown(self, current: str, *, width: float = -1.0):
        theme = get_theme()
        items = tuple((value, value[:5]) for value in _TIME_OPTIONS)
        values = tuple(value for value, _label in items)
        selected = current if current in values else values[0]
        control = self._time_dropdown
        control.style(dropdown_style(rounding=theme.radius.control_inner))
        # Let the shared Dropdown resolve the row height from the theme token;
        # the surrounding editor's FRAME_PADDING must not leak into control geometry.
        control.size(width)
        control.padding(theme.spacing.card_padding[0] * 0.5, 0.0)
        return control.render(selected[:5], list(items), selected)

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    def _collect_schedule(self):
        if self._schedule_kind == "once":
            return OnceSchedule(f"{self._once_date}T{self._once_time}")
        if self._schedule_kind == "interval":
            return IntervalSchedule(int(self._interval_minutes), time.time())
        if self._schedule_kind == "daily":
            return DailySchedule(self._daily_time)
        return WeeklySchedule(
            tuple(
                day
                for day, selected in enumerate(self._weekly_days)
                if selected
            ),
            self._weekly_time,
        )

    def _save_editor(self) -> bool:
        try:
            schedule = self._collect_schedule()
            target_session_id = ""
            if self._target_mode == "current_session":
                target_session_id = self.agent_panel._current_session().id
            if self._editing_id:
                self.service.update_task(
                    self._editing_id,
                    UpdateScheduledTaskRequest(
                        name=self._name,
                        prompt=self._prompt,
                        target_mode=self._target_mode,
                        target_session_id=target_session_id,
                        schedule=schedule,
                        timezone=self._timezone,
                    ),
                )
            else:
                self.service.create_task(
                    CreateScheduledTaskRequest(
                        name=self._name,
                        prompt=self._prompt,
                        target_mode=self._target_mode,
                        target_session_id=target_session_id,
                        schedule=schedule,
                        timezone=self._timezone,
                    )
                )
            self._error = ""
            return True
        except (TypeError, ValueError) as exc:
            self._error = str(exc) or _T("Invalid schedule input")
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
        return False
