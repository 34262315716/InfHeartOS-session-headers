"""Per-viewport subagent conversation windows.

Runtime sessions remain global in AgentService. Window visibility, focus, animation,
composer text and scroll state belong to one AIStudio/Viewport instance.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.app.animation import Easing, Tween
from ...gui.app.style_scopes import (
    push_panel_body,
    push_shell_window,
)
from ...gui.app.themes import get_theme
from ...gui.feedback_policy import focus_enabled
from ...gui.window_bounds import (
    ViewportSafeRect,
    clamp_pos,
    get_viewport_safe_rect,
    history_panel_layout,
)
from ...gui.panel_header import PanelHeaderState, draw_panel_header
from ....i18n import _T
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....utils import get_pref

if TYPE_CHECKING:
    from .agent_panel import AgentPanel
    from ..sessions import Session


_WINDOW_WIDTH = 440.0
_WINDOW_MIN_WIDTH = 320.0
_WINDOW_GAP = 12.0
_CASCADE_X = 26.0
_CASCADE_Y = 22.0
_OPEN_DURATION = 0.34
_CLOSE_DURATION = 0.22
_SLIDE_DISTANCE = 64.0


@dataclass
class SubagentWindowState:
    agent_id: str
    panel: "AgentPanel"
    width: float = _WINDOW_WIDTH
    progress: float = 0.0
    closing: bool = False
    focus_requested: bool = True
    tween: Tween | None = None
    header_state: PanelHeaderState = field(default_factory=PanelHeaderState)


class SubagentWindowManager:
    """Owns all subagent window state for one AgentPanel/Viewport."""

    def __init__(self, owner: "AgentPanel"):
        self.owner = owner
        self.app = owner.app
        self.service = owner.service
        self._windows_by_root: dict[
            str, OrderedDict[str, SubagentWindowState]
        ] = {}
        self._synced_revision = self.service.session_revision
        self._known_subagent_ids = self._snapshot_subagent_ids()
        self._next_sync = 0.0

    def _snapshot_subagent_ids(self) -> set[str]:
        ids: set[str] = set()
        for root in self.service.list_sessions():
            ids.update(
                child.id
                for child in self.service.list_subagents(root.id, recursive=True)
            )
        return ids

    @staticmethod
    def _root_id(session: "Session") -> str:
        return session.root_session_id or session.id

    def is_open(self, agent_id: str) -> bool:
        child = self.service.get_session(agent_id)
        if child is None:
            return False
        windows = self._windows_by_root.get(self._root_id(child))
        return windows is not None and agent_id in windows

    def open(self, agent_id: str) -> None:
        child = self.service.get_session(agent_id)
        if child is None or child.kind != "subagent":
            return
        root_id = self._root_id(child)
        windows = self._windows_by_root.setdefault(root_id, OrderedDict())
        state = windows.get(agent_id)
        if state is not None:
            state.focus_requested = True
            if state.closing:
                state.closing = False
                self._animate(state, 1.0, _OPEN_DURATION, Easing.ease_out_back)
            return

        # Import lazily to avoid the AgentPanel <-> manager module cycle.
        from .agent_panel import AgentPanel

        state = SubagentWindowState(
            agent_id=agent_id,
            panel=AgentPanel(self.app, manage_subagent_windows=False),
        )
        windows[agent_id] = state
        self._animate(state, 1.0, _OPEN_DURATION, Easing.ease_out_back)

    def close(self, agent_id: str) -> None:
        child = self.service.get_session(agent_id)
        if child is None:
            self._remove(agent_id)
            return
        state = self._windows_by_root.get(self._root_id(child), {}).get(agent_id)
        if state is None or state.closing:
            return
        state.closing = True
        self._animate(
            state,
            0.0,
            _CLOSE_DURATION,
            Easing.ease_in_quad,
            on_complete=lambda: self._remove(agent_id),
        )

    def _animate(
        self,
        state: SubagentWindowState,
        target: float,
        duration: float,
        easing,
        *,
        on_complete=None,
    ) -> None:
        if state.tween is not None:
            state.tween.stop()
        tween = Tween(
            state.progress,
            target,
            duration=duration,
            easing=easing,
            on_update=lambda value: setattr(state, "progress", value),
        )
        if on_complete is not None:
            tween.on_complete(on_complete)
        state.tween = self.app.animation_system.add(tween)

    def _remove(self, agent_id: str) -> None:
        for root_id, windows in list(self._windows_by_root.items()):
            state = windows.pop(agent_id, None)
            if state is None:
                continue
            if state.tween is not None:
                state.tween.stop()
            state.panel.shutdown()
            if not windows:
                self._windows_by_root.pop(root_id, None)
            return

    def prune_missing(self, live_session_ids) -> None:
        """Immediately release per-viewport windows for deleted sessions."""

        live = set(live_session_ids)
        missing = [
            agent_id
            for windows in self._windows_by_root.values()
            for agent_id in windows
            if agent_id not in live
        ]
        for agent_id in missing:
            self._remove(agent_id)
        self._known_subagent_ids.intersection_update(live)

    def pause_media(self) -> None:
        for windows in self._windows_by_root.values():
            for state in windows.values():
                state.panel.pause_media()

    def _sync_new_subagents(self, active_root_id: str) -> None:
        # 全量递归扫描较重(每会话加锁线性扫), 只为发现新 subagent, 节流到 4Hz 足够
        now = time.monotonic()
        if now < self._next_sync:
            return
        self._next_sync = now + 0.25
        # 新 subagent 一定经过会话注册, 注册表未变化时不会有新会话
        revision = self.service.session_revision
        if revision == self._synced_revision:
            return
        self._synced_revision = revision
        current: list["Session"] = []
        for root in self.service.list_sessions():
            for child in self.service.list_subagents(root.id, recursive=True):
                current.append(child)

        new_children = [
            child
            for child in current
            if child.id not in self._known_subagent_ids
        ]
        self._known_subagent_ids.update(child.id for child in current)
        if focus_enabled() or not get_pref().auto_open_subagent_windows:
            return
        for child in reversed(new_children):
            if self._root_id(child) == active_root_id:
                self.open(child.id)

    def draw(self, active_root_id: str) -> None:
        self._sync_new_subagents(active_root_id)
        states: list[SubagentWindowState] = []
        seen: set[str] = set()
        for root_id, windows in self._windows_by_root.items():
            if root_id != active_root_id:
                windows = OrderedDict(
                    (
                        agent_id,
                        state,
                    )
                    for agent_id, state in windows.items()
                    if self.service.is_orphan_lineage(agent_id)
                )
            for state in windows.values():
                if state.agent_id in seen:
                    continue
                seen.add(state.agent_id)
                states.append(state)
        if not states:
            return

        targets = self._layout_targets(states)
        for state, (target_pos, target_size) in zip(
            states,
            targets,
        ):
            self._draw_window(state, target_pos, target_size)

    def _layout_targets(
        self,
        states: list[SubagentWindowState],
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        main_x, main_y, main_w, main_h = self.app.studio_shell.win_rect
        base_x = main_x + main_w + _WINDOW_GAP
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
            area_origin=True,
        )
        history_x, _, _, _ = history_panel_layout(
            self.app,
            panel_width=self.app.history_panel.width,
            margin_top=self.app.history_panel.margin_top,
            margin_bottom=self.app.history_panel.margin_bottom,
            min_height=self.app.history_panel.min_height,
        )
        right_bound = min(safe.x_max, history_x - _WINDOW_GAP)
        available_w = max(0.0, right_bound - base_x)
        if available_w >= _WINDOW_MIN_WIDTH:
            layout_safe = ViewportSafeRect(
                x_min=safe.x_min,
                y_min=safe.y_min,
                x_max=right_bound,
                y_max=safe.y_max,
            )
        else:
            # A narrow viewport cannot keep all three panels disjoint. Prefer a
            # usable, fully visible conversation window over extending off-screen.
            layout_safe = safe
            base_x = min(base_x, safe.x_max - min(_WINDOW_WIDTH, safe.width))

        max_window_w = (
            available_w
            if available_w >= _WINDOW_MIN_WIDTH
            else safe.width
        )
        min_window_w = min(_WINDOW_MIN_WIDTH, max_window_w)
        targets = []
        next_x = base_x
        last_slot_x = base_x
        overflow = 0
        for index, state in enumerate(states):
            window_w = min(max(state.width, min_window_w), max_window_w)
            if index == 0 or next_x + window_w <= layout_safe.x_max:
                x = next_x
                y = main_y
                last_slot_x = x
                next_x = x + window_w + _WINDOW_GAP
            else:
                overflow += 1
                x = last_slot_x + min(overflow, 5) * _CASCADE_X
                y = main_y + min(overflow, 8) * _CASCADE_Y
            size = (window_w, min(main_h, layout_safe.height))
            pos = clamp_pos((x, y), size, layout_safe)
            targets.append((pos, size))
        return targets

    def _draw_window(
        self,
        state: SubagentWindowState,
        target_pos: tuple[float, float],
        target_size: tuple[float, float],
    ) -> None:
        session = self.service.get_session(state.agent_id)
        if session is None:
            self._remove(state.agent_id)
            return

        progress = max(0.0, min(1.0, state.progress))
        scale = 0.96 + progress * 0.04
        width = target_size[0] * scale
        height = target_size[1] * scale
        pos = (
            target_pos[0] + (1.0 - state.progress) * _SLIDE_DISTANCE,
            target_pos[1] + (1.0 - progress) * 14.0,
        )
        imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        if state.focus_requested and progress >= 0.2:
            imgui.set_next_window_focus()
            state.focus_requested = False

        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
        )
        if state.closing or progress < 0.2:
            flags |= imgui.WindowFlags.NO_INPUTS

        theme = get_theme()
        shell_scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.ALPHA, max(0.01, progress))
        visible, _ = imgui.begin(
            f"##SubagentWindow_{state.agent_id}",
            False,
            flags,
        )
        try:
            if not visible:
                return
            self._draw_header(session, state.header_state)
            imgui.push_id(state.agent_id)
            body_scope = push_panel_body()
            try:
                state.panel.draw_session_content(
                    session,
                    inspect_subagent=self.open,
                    is_subagent_open=self.is_open,
                )
            finally:
                body_scope.pop()
                imgui.pop_id()
            if not state.closing and progress >= 0.999:
                self._draw_resize_handle(state)
        finally:
            imgui.end()
            imgui.pop_style_var()
            shell_scope.pop()

    def _draw_resize_handle(self, state: SubagentWindowState) -> None:
        """右边缘拖拽调宽；宽度属于当前子窗口，不影响其他会话。"""
        handle_w = 12.0
        header_reserve = 46.0
        window_pos = imgui.get_window_pos()
        window_size = imgui.get_window_size()
        handle_h = max(1.0, window_size[1] - header_reserve - handle_w)

        imgui.set_cursor_screen_pos(
            (
                window_pos[0] + window_size[0] - handle_w,
                window_pos[1] + header_reserve,
            )
        )
        imgui.set_next_item_allow_overlap()
        imgui.invisible_button(
            "##SubagentWindowResizeRight",
            (handle_w, handle_h),
        )
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        if imgui.is_item_activated():
            # The viewport may have temporarily clamped the preferred width.
            # Start the drag from what the user actually sees.
            state.width = window_size[0]
        if hovered or active:
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW)
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
            max_width = self._max_resizable_width()
            min_width = min(_WINDOW_MIN_WIDTH, max_width)
            state.width = min(
                max(state.width + imgui.get_io().mouse_delta[0], min_width),
                max_width,
            )

        if hovered or active:
            color = (
                get_theme().palette.accent_active
                if active
                else get_theme().palette.accent_hovered
            )
            x = window_pos[0] + window_size[0] - 1.0
            imgui.get_window_draw_list().add_line(
                (x, window_pos[1] + header_reserve),
                (x, window_pos[1] + window_size[1] - handle_w),
                imgui.get_color_u32(color),
                3.0 if active else 2.0,
            )

    def _max_resizable_width(self) -> float:
        main_x, _, main_w, _ = self.app.studio_shell.win_rect
        base_x = main_x + main_w + _WINDOW_GAP
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
            area_origin=True,
        )
        history_x, _, _, _ = history_panel_layout(
            self.app,
            panel_width=self.app.history_panel.width,
            margin_top=self.app.history_panel.margin_top,
            margin_bottom=self.app.history_panel.margin_bottom,
            min_height=self.app.history_panel.min_height,
        )
        available_w = max(
            0.0,
            min(safe.x_max, history_x - _WINDOW_GAP) - base_x,
        )
        if available_w >= _WINDOW_MIN_WIDTH:
            return available_w
        return max(1.0, safe.width)

    def _draw_header(self, session: "Session", header_state: PanelHeaderState) -> None:
        theme = get_theme()
        status = session.run_status
        status_label = task_state_text(task_status.RUN_STATES.get(status, status))
        title = session.task_name or session.display_title or _T("Subagent")
        parent_unavailable = (
            not session.parent_session_id
            or self.service.get_session(session.parent_session_id) is None
        )
        header = draw_panel_header(
            self.app.font_manager, header_state, "##SubagentHeader:" + session.id,
            title, "generation/genesis", compact=True, theme=theme,
            close_id="##SubagentWindowClose", close_tooltip="Close conversation",
        )
        # Status remains visible even when a long conversation title is elided.
        status_color = {
            "running": theme.palette.accent,
            "completed": theme.palette.success,
            "error": theme.palette.danger,
        }.get(status, theme.palette.text_muted)
        label = status_label
        if parent_unavailable:
            label = f"{_T('Parent unavailable')} · {label}"
        imgui.text_colored(status_color, label)
        if header.closed:
            # Hiding this view never stops its session or its parent.
            self.close(session.id)

    def shutdown(self) -> None:
        for windows in self._windows_by_root.values():
            for state in windows.values():
                if state.tween is not None:
                    state.tween.stop()
                state.panel.shutdown()
        self._windows_by_root.clear()
